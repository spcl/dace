# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CloudSC monolith from Fortran, canonicalized, rendered as CPF and offloaded: the structure the pipeline leaves,
checked and pinned.

dace-fortran parses ECMWF's ``cloudsc.F90`` (``CLOUDSCOUTER`` driving ``CLOUDSC`` over the blocks), canonicalization
specializes ``nclv = 5``, and the GPU offload plus its finalization run it as a kernel. Structural only: nothing is
compiled or run. After canonicalization few loops are left, each named below by what it carries; the block loop and
the column loops are maps. After the offload one kernel runs the whole column physics, a thread block per block of
columns and a lane per column (nproma), the level loops in step on every lane; the host reads back the start level
once, at the start.

The CPF rendering of the canonical form classes every loop (it raises on one without a class). The per-column 5x5
solve -- the LU pivots over ``zqlhs`` and the forward and backward substitutions over ``zqxn`` -- is a genuine
recurrence over its columns and must read ``sequential`` with a proof. ``UNKNOWN_BOUND`` is the number of loops still
``unknown``: a change may lower it, never raise it. One build serves both checks: the rendering reads a copy, the
offload the original.

The counts are pinned: a change to one is a change in what the pipeline does, to be explained in the commit.

Needs a dace-fortran checkout in ``DACE_FORTRAN_ROOT`` with dace-fortran installed over this DaCe; the
``dace-fortran`` workflow provides both.
"""

import copy
import os
import re
from collections import Counter
from pathlib import Path

import pytest

import dace
from dace import dtypes, symbolic
from dace.codegen.cpf import render
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.sdfg.utils import specialize_symbols
from dace.transformation.passes.analysis.loop_analysis import get_init_assignment, get_loop_end
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.column_lane_kernels import BLOCK_LANES, COLUMN_LANES_HINT

pytestmark = [pytest.mark.long, pytest.mark.llvm22]

#: The loops canonicalization leaves (measured 2026-12-22), as (Fortran loop variable, trip count) with what each
#: carries; ``outer`` is the variable of the enclosing loop.
LOOPS = Counter(
    {
        # The column sweep from NCLDTOP down to KLEV: every level reads what the level above left (zqxnm1, fluxes)
        ("jk", "klev - scal_ncldtop + 1"): 1,
        # The fluxes down the column: pfsqlf(jk + 1) = pfsqlf(jk) + ...
        ("jk", "klev"): 1,
        # The per-column 5x5 solve: the LU pivot loop over zqlhs, the forward and backward substitutions over zqxn
        # (an outer jn loop each; the triangular jm loop inside is a map that sums into the solved column)
        ("jn", "4"): 3,
        # Over the five species: sedimentation accumulating zqpretot, the iorder selection sort (each pick excludes
        # the earlier ones), and the sink scaling in that order
        ("jm", "5"): 3,
    }
)

#: Loops left ``unknown`` in the rendering's header (measured 2026-11-25): may go down, never up. All four are unproven
#: loops over a small extent (j17, l19, k, k#3), which the CPF comments report as unknown, not sequential.
UNKNOWN_BOUND = 4
#: Loops of CloudSC's per-column 5x5 solve proven sequential, per array: the outer loops of the two
#: substitutions over ``zqxn`` and the LU pivot loop over ``zqlhs``.
SOLVE_PROOFS = {"zqxn": 2, "zqlhs": 1}

#: The loops left in the kernel after the offload: the level sweep and the flux scan. ShortLoopUnroll unrolls every
#: short loop of the solve (the substitutions, the LU pivots, the evaporation, the species scans).
KERNEL_LOOPS = Counter({("jk", "klev - scal_ncldtop + 1"): 1, ("jk", "klev"): 1})

#: Maps over the columns (a unit-step ``0:klon`` dimension) inside the level sweep after canonicalization.
#: The two clean-ups of small ``zqx`` (cloud water, then ice) into ``zsolqa`` are one map.
SWEEP_COLUMN_MAPS = 52

#: GPU kernels after the offload: the block kernel and the prologue the host launches before it (the tendency
#: initializations over (nblocks, klev, klon), the pextra fill, the zero of the top flux level over (nblocks, klon),
#: and the size-one kernel of the hoisted constants).
KERNELS = 6
#: Column maps the block kernel's lanes stride over, ``__tid : klon : BLOCK_LANES``: the canonical
#: ones inside the block map, with those of a short loop counted once per unrolled trip. The zero fills of zlneg
#: and zsinksum_0 are maps of their own: later maps read both arrays again, so fusing a fill over the shared axes
#: would save no storage and walk the array across its layout. The last step of the LU elimination and the first of the
#: forward substitution are one map, and ``zdqs`` is computed in a map of each arm of the guard around its first use.
LANE_COLUMN_MAPS = 86
#: Copies between host and device, all in the start state: ncldtop, a device argument the host reads because it bounds
#: the level sweep. The physics constants are length-1 device arguments only the kernels read.
COPIES = 1


def cloudsc_source() -> Path:
    root = Path(os.environ.get("DACE_FORTRAN_ROOT", ""))
    assert (root / "dace_fortran").is_dir(), "DACE_FORTRAN_ROOT must name a dace-fortran checkout"
    return root / "tests" / "cloudsc" / "full" / "cloudsc.F90"


def header_loops(code: str, kind: str) -> dict[str, str]:
    """``{loop: reason}`` for every ``kind`` loop the rendering's summary header lists."""
    return dict(re.findall(rf"^//   {kind}: ([^,\n]+), (.*)$", code, re.MULTILINE))


def enclosing_iterators(loop: LoopRegion) -> list[str]:
    """The iterators of the loops and the parameters of the maps around ``loop``, across nested SDFGs."""
    names = []
    current = loop.parent_graph
    while current is not None:
        if isinstance(current, LoopRegion):
            if current.loop_variable:
                names.append(current.loop_variable)
            current = current.parent_graph
        elif isinstance(current, dace.SDFG):
            state, node = current.parent, current.parent_nsdfg_node
            if node is None:
                break
            entry = state.entry_node(node)
            while entry is not None:
                names.extend(entry.map.params)
                entry = state.entry_node(entry)
            current = state
        else:
            current = getattr(current, "parent_graph", None)
    return names


def loop_shape(loop: LoopRegion) -> tuple[str, str]:
    """``(Fortran loop variable, trip count)`` of ``loop``: the variable from dace-fortran's ``loop_<var>_<n>``
    label, the trip count with every enclosing iterator spelled ``outer``."""
    match = re.match(r"loop_([a-z]+)_", loop.label)
    trips = symbolic.simplify(get_loop_end(loop) - get_init_assignment(loop) + 1)
    text = str(trips)
    for name in enclosing_iterators(loop):
        text = re.sub(rf"\b{re.escape(name)}\b", "outer", text)
    return (match.group(1) if match else loop.label, text)


def is_column_dim(rng: tuple, begin: str = "0", step: int = 1) -> bool:
    return str(rng[0]) == begin and str(rng[1]) in ("klon - 1", "klon") and rng[2] == step


def column_maps(graph, begin: str = "0", step: int = 1) -> int:
    return sum(
        1
        for node, parent in graph.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and any(is_column_dim(r, begin, step) for r in node.map.range.ranges)
    )


def host_copies(sdfg: dace.SDFG) -> dict[str, int]:
    """Copies between host and device memory in the host code, per state."""
    gpu = dtypes.StorageType.GPU_Global
    found: dict[str, int] = {}
    for state in sdfg.states():
        for edge in state.edges():
            if not (isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)):
                continue
            if state.entry_node(edge.src) is not None or edge.data.is_empty():
                continue
            if (sdfg.arrays[edge.src.data].storage == gpu) != (sdfg.arrays[edge.dst.data].storage == gpu):
                found[state.label] = found.get(state.label, 0) + 1
    return found


def test_cloudsc_monolith_canonicalizes_classes_every_loop_and_offloads_to_one_column_kernel():
    import dace_fortran  # Optional: only the dace-fortran workflow installs it

    sdfg = dace_fortran.build_sdfg(cloudsc_source().read_text(), entry="cloudscouter", name="cloudsc_structure")
    specialize_symbols(sdfg, {"nclv": 5})
    canonicalize(sdfg)

    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert Counter(loop_shape(loop) for loop in loops) == LOOPS, [loop.label for loop in loops]
    # The block loop is a top-level map over the blocks, around everything else
    (block,) = [
        node
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, nodes.MapEntry) and state.entry_node(node) is None and str(node.map.range) == "0:nblocks"
    ]
    (sweep,) = [loop for loop in loops if loop_shape(loop) == ("jk", "klev - scal_ncldtop + 1")]
    assert column_maps(sweep) == SWEEP_COLUMN_MAPS

    # Every loop classed, the column solve proven sequential, the unknown loops capped
    code = render(copy.deepcopy(sdfg), language="c").code
    sequential = header_loops(code, "sequential").values()
    proofs = {
        name: sum(reason.startswith(f"proven dependence on {name}[") for reason in sequential) for name in SOLVE_PROOFS
    }
    assert proofs == SOLVE_PROOFS, sequential
    unknown = header_loops(code, "unknown")
    assert len(unknown) <= UNKNOWN_BOUND, unknown

    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")

    kernels = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert len(kernels) == KERNELS, [node.map.label for node, state in kernels]
    # The column physics is one kernel over the blocks, a thread block each, and a lane per column inside it
    (block_kernel, host) = next((n, s) for n, s in kernels if n.map.label == block.map.label)
    assert str(block_kernel.map.range) == "0:nblocks"
    (lanes,) = [n for n in host.scope_children()[block_kernel] if isinstance(n, nodes.MapEntry)]
    assert lanes.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
    assert lanes.specialization_hint == COLUMN_LANES_HINT.format(lanes=BLOCK_LANES)
    assert column_maps(sdfg, begin="__tid", step=BLOCK_LANES) == LANE_COLUMN_MAPS
    assert column_maps(sdfg) == 0, "a map over all columns is left: some lane would run every column"
    # The level loops run inside the kernel, on every lane
    kernel_sdfgs = [n.sdfg for n in host.scope_subgraph(block_kernel).nodes() if isinstance(n, nodes.NestedSDFG)]
    inside = [r for nested in kernel_sdfgs for r in nested.all_control_flow_regions(recursive=True)]
    assert Counter(loop_shape(r) for r in inside if isinstance(r, LoopRegion)) == KERNEL_LOOPS
    # Every other kernel runs in the block kernel's state: the prologue, launched once
    assert all(state is host for node, state in kernels)

    copies = host_copies(sdfg)
    assert copies == {sdfg.start_block.label: COPIES}, copies


if __name__ == "__main__":
    test_cloudsc_monolith_canonicalizes_classes_every_loop_and_offloads_to_one_column_kernel()
