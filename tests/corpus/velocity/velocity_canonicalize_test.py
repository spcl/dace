# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON velocity tendencies through CPF canonicalization and the GPU offload, checked by structure only: nothing is
compiled or run.

dace-fortran parses the Fortran and ``specialize_variant`` bakes one namelist configuration (the full predictor
step, ``lvn_only = 0``, ``istep = 1``). The block counts are declared ``SMALL``: every extent of a dimension a block
loop indexes, so ``canonicalize`` keeps the block maps around the column work and ``offload_to_gpu`` keeps them on
the host, launching the kernels inside them. The canonical form holds one loop, the
in-order version of a block map behind a run-time check; the offloaded one moves data between
host and device only at entry.

Needs a dace-fortran checkout in ``DACE_FORTRAN_ROOT`` with dace-fortran installed over this DaCe; the
``dace-fortran`` workflow provides both.
"""

import copy
import functools
import tempfile
from collections import Counter
from pathlib import Path

import pytest

import dace
from dace import dtypes, symbolic
from dace.libraries.standard import nodes as library
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.config_propagation import specialize_variant
from dace.transformation.passes.cpu_specialization.demote_level_maps import SMALL_DIMENSION_HINT
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.offloading.taskloop import is_computation, sdfg_only_launches
from tests.corpus.velocity.velocity_hook import without_fallbacks
from tests.corpus.velocity.velocity_pipeline_test import FALLBACK, config, velocity_sdfg

pytestmark = [pytest.mark.long, pytest.mark.llvm22]

#: Every map of the canonical form, by the containers it writes and its dimension count, measured 2026-12-03. The
#: five one-dimensional maps over the arrays of a whole phase are the block maps; the rest are the column kernels
#: over ``nproma`` x ``nlev`` (or one of them).
#: A change here is a change in what canonicalization does.
CANONICAL_MAPS = Counter(
    {
        (("cfl_clipping", "clip_count"), 1): 1,
        (("cfl_clipping", "levmask", "vcflmax", "z_w_con_c"), 1): 1,
        (("levelmask",), 1): 1,
        (("levmask",), 1): 1,
        (("levmask", "nnr_priv_maxvcfl", "z_w_con_c"), 1): 1,
        (("levmask", "p_diag_ddt_w_adv_pc", "p_diag_w_concorr_c", "vcflmax", "z_ekinh", "z_w_con_c_full"), 1): 1,
        # One per arm of the hoisted is_associated guard: apc with cor, else apc alone
        (("p_diag_ddt_vn_apc_pc",), 2): 2,
        (("p_diag_ddt_vn_apc_pc", "p_diag_ddt_vn_cor_pc"), 1): 1,
        (("p_diag_ddt_vn_apc_pc", "p_diag_ddt_vn_cor_pc"), 2): 1,
        (("p_diag_ddt_w_adv_pc",), 2): 2,
        (("p_diag_vn_ie", "p_diag_vt", "z_kin_hor_e", "z_vt_ie", "z_w_concorr_me"), 1): 1,
        (("p_diag_vn_ie", "z_kin_hor_e", "z_vt_ie"), 1): 2,
        (("p_diag_vn_ie", "z_kin_hor_e", "z_vt_ie"), 2): 1,
        (("p_diag_vt",), 2): 1,
        (("p_diag_w_concorr_c",), 2): 1,
        (("z_ekinh", "z_w_con_c"), 2): 1,
        (("z_v_grad_w",), 1): 1,
        (("z_v_grad_w",), 2): 1,
        (("z_w_con_c",), 2): 1,
        (("z_w_con_c_full",), 2): 1,
        (("z_w_concorr_mc",), 2): 1,
        (("z_w_concorr_me",), 2): 1,
        (("z_w_v",), 2): 1,
        (("z_w_v", "zeta"), 1): 1,
        (("zeta",), 2): 1,
    }
)
#: The fills canonicalization lifted to library nodes, by what they write: ``vcflmax``, from which the per-block CFL
#: maximum starts, and one level of ``z_w_con_c``.
FILLS = Counter({"vcflmax": 1, "z_w_con_c": 1})
#: The two reductions canonicalization lifted to library nodes: ``levelmask`` (any level masked over the blocks) and
#: ``max_vcfl_dyn`` (the maximum CFL number over the blocks).
REDUCTIONS = 2
#: The block maps the offload keeps on the host, each launching kernels: ``rot_vertex``, the edge phase, the
#: ``z_v_grad_w`` phase, the cell phase and the tendency phase.
HOST_BLOCK_MAPS = 5
#: Kernels after the offload, none of them a one-thread ``size1_wrap_region``: the per-block CFL maximum folds into
#: ``vcflmax[jb]`` from a fill over the blocks (one kernel), and the global maximum is a Reduce onto ``max_vcfl_dyn``.
#: The CFL clipping splits into four kernels: two over levels and cells (below) and two over levels, which hand on the
#: per-level counts and maxima and fold them into ``vcflmax[jb]``. No map runs sequentially inside a kernel.
KERNELS = 24
#: The CFL clipping over ``nlev``, split at the per-level count and maximum it hands on: one kernel over levels and
#: cells each for the clip mask and count, and the clipped levels, maximum and ``z_w_con_c``.
CFL_KERNELS = {("cfl_clipping", "clip_count"), ("levmask", "nnr_priv_maxvcfl", "z_w_con_c")}
#: The containers the host reads once at entry: the namelist bounds and refinement tables the block and column
#: ranges are computed from, and the flags their guards read. The arguments themselves stay on the device.
ENTRY_COPIES = {
    "lvert_nest",
    "nflatlev",
    "nrdmax",
    "p_diag_ddt_vn_adv_is_associated",
    "p_diag_ddt_vn_cor_is_associated",
    *(
        f"p_patch_{kind}_{side}_{what}"
        for kind in ("cells", "edges", "verts")
        for side in ("start", "end")
        for what in ("block", "index")
    ),
}


def declare_blocks_small(sdfg: dace.SDFG) -> set[str]:
    """Declare ``SMALL`` the extent of every dimension a block loop (over ``*startblk``) indexes at ``jb + c``."""
    small: set[str] = set()
    for loop in sdfg.all_control_flow_regions(recursive=True):
        if not (isinstance(loop, LoopRegion) and loop.init_statement.as_string.split("=")[-1].strip().endswith("blk")):
            continue
        for edge, graph in loop.all_edges_recursive():
            if not isinstance(graph, dace.SDFGState) or edge.data.is_empty() or edge.data.data not in graph.sdfg.arrays:
                continue
            shape = graph.sdfg.arrays[edge.data.data].shape
            for (begin, end, step), size in zip(edge.data.subset.ndrange(), shape):
                begin = symbolic.pystr_to_symbolic(str(begin))
                block = {str(free): free for free in begin.free_symbols}.get(loop.loop_variable)
                if block is not None and block not in (begin - block).free_symbols:
                    small |= {str(free) for free in symbolic.pystr_to_symbolic(str(size)).free_symbols}
    for name in small:
        sdfg.set_symbol_scale(name, symbolic.Scale.SMALL)
    return small


@functools.lru_cache(maxsize=1, typed=True)
def canonical_velocity() -> dace.SDFG:
    with tempfile.TemporaryDirectory() as out:
        sdfg = velocity_sdfg(Path(out))
    specialize_variant(sdfg, config(0, 1))
    assert {"p_patch_nblks_c", "p_patch_nblks_e", "p_patch_nblks_v", "p_prog_w_d2"} <= declare_blocks_small(sdfg)
    canonicalize(sdfg)
    return sdfg


def writes(state: dace.SDFGState, entry: nodes.MapEntry) -> tuple[str, ...]:
    exit_node = state.exit_node(entry)
    return tuple(sorted({edge.data.data.lstrip("_") for edge in state.in_edges(exit_node) if not edge.data.is_empty()}))


def all_maps(sdfg: dace.SDFG) -> list[tuple[nodes.MapEntry, dace.SDFGState]]:
    return [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]


def only_launches(state: dace.SDFGState, entry: nodes.MapEntry, scope_children: dict) -> bool:
    """``entry``'s scope launches work rather than doing any itself."""
    launches = False
    for node in scope_children.get(entry, ()):
        if is_computation(node):
            return False
        if isinstance(node, nodes.MapEntry):
            launches = True
        elif isinstance(node, nodes.NestedSDFG):
            if not sdfg_only_launches(node.sdfg):
                return False
            launches = True
    return launches


def holds_kernel(state: dace.SDFGState, entry: nodes.MapEntry) -> bool:
    for node in state.scope_subgraph(entry, include_entry=False).nodes():
        inner = node.sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG) else [(node, state)]
        if any(
            isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device for n, parent in inner
        ):
            return True
    return False


def host_device_copies(sdfg: dace.SDFG) -> list[tuple[dace.SDFGState, nodes.Node, nodes.Node]]:
    """Every copy between host and device storage: access node to access node, or through a copy library node."""
    found = []
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for edge in state.edges():
                src, dst = edge.src, edge.dst
                if isinstance(dst, library.CopyLibraryNode):
                    dst = state.out_edges(dst)[0].dst
                if not (isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode)):
                    continue
                on_device = {nested.arrays[n.data].storage == dtypes.StorageType.GPU_Global for n in (src, dst)}
                if len(on_device) == 2:
                    found.append((state, src, dst))
    return found


def test_canonicalize_maps_every_loop_of_velocity_tendencies():
    sdfg, fallbacks = without_fallbacks(canonical_velocity())
    assert fallbacks == [FALLBACK]
    loops = [region.label for region in sdfg.all_control_flow_regions(recursive=True) if isinstance(region, LoopRegion)]
    assert not loops, loops
    reductions = [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, library.Reduce)]
    assert len(reductions) == REDUCTIONS
    fills = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, library.FillLibraryNode)]
    assert Counter(state.out_edges(node)[0].data.data.lstrip("_") for node, state in fills) == FILLS
    assert not [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, library.CopyLibraryNode)]
    assert Counter((writes(state, entry), len(entry.map.params)) for entry, state in all_maps(sdfg)) == CANONICAL_MAPS


def test_offload_keeps_the_small_block_maps_on_the_host_and_copies_only_at_entry():
    sdfg = copy.deepcopy(canonical_velocity())
    offload_to_gpu(sdfg, validate=True)
    sdfg, fallbacks = without_fallbacks(sdfg)
    assert fallbacks == [FALLBACK]

    maps = all_maps(sdfg)
    hosts = [(entry, state) for entry, state in maps if entry.map.schedule != dtypes.ScheduleType.GPU_Device]
    blocks = [(entry, state) for entry, state in hosts if state.sdfg is sdfg and state.entry_node(entry) is None]
    assert len(blocks) == HOST_BLOCK_MAPS, [entry.map.label for entry, state in blocks]
    for entry, state in blocks:
        assert entry.map.schedule == dtypes.ScheduleType.Sequential, entry.map.label
        assert entry.specialization_hint.startswith(SMALL_DIMENSION_HINT.split("(")[0]), entry.map.label
        assert holds_kernel(state, entry), entry.map.label
        assert only_launches(state, entry, state.scope_children()), entry.map.label
    assert not [entry.map.label for entry, state in maps if entry.map.label.startswith("size1_wrap_region")]
    kernels = [(entry, state) for entry, state in maps if entry.map.schedule == dtypes.ScheduleType.GPU_Device]
    assert (len(kernels), len(hosts) - len(blocks)) == (KERNELS, 0)
    wide = {writes(state, entry) for entry, state in kernels if len(entry.map.params) == 2}
    assert CFL_KERNELS <= wide, wide

    copies = host_device_copies(sdfg)
    assert {state for state, src, dst in copies} == {sdfg.start_block}
    assert {src.data for state, src, dst in copies} == ENTRY_COPIES
    # Each reads an argument at entry, which nothing in the program writes
    written = {
        node.data
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.AccessNode) and state.in_degree(node) > 0
    }
    assert all(not sdfg.arrays[src.data].transient and src.data not in written for state, src, dst in copies)


if __name__ == "__main__":
    test_canonicalize_maps_every_loop_of_velocity_tendencies()
    test_offload_keeps_the_small_block_maps_on_the_host_and_copies_only_at_entry()
