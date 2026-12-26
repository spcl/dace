# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fix the two launch shapes canonicalization cannot pick between, and record the one not taken.

Canonicalization emits one map per parallel loop and says nothing about how that map is spread over
a device. The offload then gives every map the whole domain as its grid, and ``AddThreadBlockMaps``
cuts it into thread blocks. On MI300A (304 CUs, 64-lane wavefronts) that lands on two opposite
launch shapes, and this pass is what answers each.

**Too many blocks onto one address.** A reduction over ~2.6e8 elements lands on the device as ~2e6
blocks that each atomically update a SINGLE accumulator.
:class:`~dace.transformation.dataflow.gpu_grid_stride_tiling.GPUGridStridedTiling` replaces that with
a grid the device can hold resident and a strided loop inside it: still one atomic per block, but
far fewer blocks (836x fewer in that example), so far less contention on the one address they all want.

The gate is contention. Folding the grid of a plain streaming map (an elementwise kernel with ~400k
blocks) gains nothing and costs up to 1.2x on MI300A: such kernels are HBM-bound, block dispatch is
never what they wait for, and the strided loop only costs them the straight-line body the code
generator had. Kernels that end in a one-address WCR gain up to an order of magnitude (a sum over one
array went from 18.85 to 1.22 ms). Contention separates the two groups cleanly, so contention is the
gate.

**Too few blocks.** The other family is one ``GPU_Device`` map inside a sequential loop, where the
launch count is the loop's trip count (thousands of launches), each filling a few tens of blocks of a
304-CU device before a device-wide barrier. Grid-stride cannot help a grid that is already smaller
than the device, because there is nothing to fold, so this pass does not apply it there. What removes
that cost is a persistent kernel with a grid-wide barrier, which is a different transformation and is
NOT taken here. The pass records it as a ``specialization_hint``, so the reader of the canonical form
is told the shape, its price, and the rewrite that pays it.

Runs after ``AddThreadBlockMaps``, which is what creates the ``(GPU_Device, GPU_ThreadBlock)`` pair
the tiling matches, and which supplies the block extent this pass keeps rather than re-chooses.
"""

from typing import Any

from dace import SDFG, cpf_lowering, dtypes, properties, symbolic
from dace.codegen.tile_kernels import is_tile_kernel
from dace.cpf_lowering import LoopClass
from dace.libraries.standard.nodes.sync import has_grid_sync
from dace.sdfg import nodes, propagation
from dace.sdfg.state import LoopRegion, SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.gpu_grid_stride_tiling import GPUGridStridedTiling
from dace.transformation.helpers import get_parent_map_and_loop_scopes
from dace.transformation.passes.canonicalize.annotate_loop_kinds import parallel_hint
from dace.transformation.passes.gpu_specialization.resident_blocks import DeviceLimits, device_limits
from dace.transformation.passes.iteration_domain import loop_trip_count

# A grid-strided kernel keeps the blocks the device holds resident at once (:func:`resident_blocks` of its block
# width): one full device with no tail. Measured on ``tsvc_2_s311`` on MI300A, a shape this pass fires on: 608 -> 2.12 ms, 1216 -> 1.58, 2432 -> 1.28, 4864 -> 1.38, 9728 -> 1.31. One device is the minimum of
# that curve; under-filling costs 1.65x and over-filling gives the contention back. A grid known at compile time
# to fit within that many blocks is left alone: folding it would only add index arithmetic to a kernel that
# already fits the device once. Symbolic grids are decided at runtime instead, by the ``Min`` the tiling emits.

#: Launches below which the persistent-kernel note is noise. At ~4 us of launch latency a thousand
#: launches is ~4 ms, which is the point where the launches start to be visible next to the
#: 10-100 ms totals these kernels run in.
LAUNCH_HINT_FLOOR = 1000

#: The hint's opening words, matched to keep a re-run from recording the same finding twice.
PERSISTENT_KERNEL_LEAD = "launch per trip of a sequential loop"

PERSISTENT_KERNEL = (
    PERSISTENT_KERNEL_LEAD
    + ": {launches} launches per call, each of {blocks} blocks of {threads} threads; alt (not taken): one persistent "
    "kernel, grid-wide barrier"
)


def record(carrier: Any, hint: str) -> None:
    """Append ``hint`` to ``carrier``'s ``specialization_hint``, once.

    Appended rather than assigned because a carrier usually already says what KIND of scope it is
    (``AnnotateLoopKinds``), and that is a different fact from this one, not a stale version of it.
    """
    existing = carrier.specialization_hint or ""
    if hint in existing:
        return
    carrier.specialization_hint = f"{existing}\n{hint}" if existing else hint


def enclosing_loops(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> list[LoopRegion]:
    """The sequential loops that re-enter ``entry``, outermost last."""
    return [s for s in get_parent_map_and_loop_scopes(sdfg, entry, state) if isinstance(s, LoopRegion)]


def as_int(expr: Any) -> int | None:
    """``expr`` as a python int when it is a compile-time constant, else ``None``."""
    try:
        return int(symbolic.simplify(expr))
    except (TypeError, ValueError, AttributeError):
        return None


def thread_block_child(state: SDFGState, entry: nodes.MapEntry) -> nodes.MapEntry | None:
    """The single ``GPU_ThreadBlock`` map directly inside ``entry``, or ``None``.

    ``None`` for anything else on purpose: two inner scopes, or an inner scope that is not a thread
    block, is a kernel someone else already shaped, and re-tiling it would overrule that decision.
    """
    scope_children = state.scope_children()[entry]
    inner = [n for n in scope_children if isinstance(n, nodes.MapEntry)]
    if len(inner) != 1 or inner[0].map.schedule != dtypes.ScheduleType.GPU_ThreadBlock:
        return None
    return inner[0]


def strip_mined_pair(state: SDFGState, entry: nodes.MapEntry) -> nodes.MapEntry | None:
    """``entry``'s inner map iff the two are the 1-D pair ``AddThreadBlockMap`` strip-mines.

    That pair is recognised by the inner map STARTING at the outer parameter, which is what
    strip-mining produces and what makes the outer map's step the block width. A thread-block map
    that starts anywhere else came from a library expansion that chose its own block shape, and this
    pass does not overrule that choice.
    """
    if entry.map.schedule != dtypes.ScheduleType.GPU_Device or len(entry.map.params) != 1:
        return None
    inner = thread_block_child(state, entry)
    if inner is None or len(inner.map.params) != 1:
        return None
    return inner if str(inner.map.range[0][0]) == entry.map.params[0] else None


def block_threads(entry: nodes.MapEntry, inner: nodes.MapEntry) -> int | None:
    """Threads per block of the strip-mined pair ``(entry, inner)``, or ``None`` when it is not one.

    The outer step counts index units, the inner step says how many of them one thread covers, so
    the thread count is their quotient. A remainder means the two maps are not a strip-mining of one
    another and the pair is left alone.
    """
    outer_step, inner_step = as_int(entry.map.range[0][2]), as_int(inner.map.range[0][2])
    if outer_step is None or inner_step is None or inner_step <= 0:
        return None
    return outer_step // inner_step if outer_step % inner_step == 0 else None


def contended_accumulator(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """``True`` iff every block of this kernel updates ONE address with a conflict resolution.

    That is the whole gate. A ``wcr`` onto a subset of one element means the grid is not just wide,
    it is wide onto a single atomic target, and halving the grid halves the contention on it. A wcr
    that scatters over many addresses (``out[ix[i]] += ...``) contends with nothing in particular and
    is deliberately NOT matched: ``scatter_accum_dup`` has one and measured 1.01x, i.e. nothing.
    Only what the kernel writes out counts, at its own exit: an update each iteration owns
    (``phi[i] += acc``) leaves it as the whole range ``phi``, and a per-thread accumulator inside it
    (gem's ``acc_phi``) never leaves it; neither is an address the blocks share.
    """
    for edge in state.out_edges(state.exit_node(entry)):
        subset = edge.data.subset
        if edge.data.wcr and subset is not None and as_int(subset.num_elements()) == 1:
            return True
    return False


def grid_is_known_small(entry: nodes.MapEntry, resident: int) -> bool:
    """``True`` iff ``entry``'s grid is a compile-time constant of at most ``resident`` blocks."""
    blocks = as_int(entry.map.range.num_elements())
    return blocks is not None and blocks <= resident


def spread_note(hint: str | None, state: SDFGState, entry: nodes.MapEntry, how: str) -> str:
    """``entry``'s class line (``hint``'s, else the one its accesses give it) and notes, with how a grid-strided kernel
    shares its iterations out: the loop is run in parallel, so it takes no ``not parallelized`` note."""
    first, newline, notes = (hint or "").partition("\n")
    if not first.startswith(LoopClass.PARALLEL.prefix):
        first, newline, notes = parallel_hint(state, entry, []), "\n", "\n".join(filter(None, (first, notes)))
    return f"{first.split(cpf_lowering.NOT_PARALLELIZED)[0]}{cpf_lowering.SPREAD_OVER_THREADS}{how}{newline}{notes}"


def note_grid_stride(state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry, blocks: int, threads: int) -> None:
    """Say on the kernel :class:`GPUGridStridedTiling` made of ``(outer, inner)``, and on the two loops it left inside,
    how the grid shares the iterations out. How the blocks fold an accumulator is said at render time, from the code
    emitted (:func:`~dace.codegen.targets.experimental_cuda_helpers.scope_strategies.block_fold_note`): a later pass may
    have turned the accumulation the tiling's gate saw into an update each thread owns."""
    lanes = state.entry_node(outer)
    kernel = state.entry_node(lanes)
    block, thread, tile = kernel.map.params[0], lanes.map.params[0], outer.map.params[0]
    mapping = (
        f"grid-stride, at most {blocks} blocks of {threads} threads (the blocks the device holds at once); "
        f"block {block} takes tiles {block}, {block} + G, ... of {threads} iterations (G = the grid's blocks), thread "
        f"{thread} takes iteration {tile} + {thread} of each tile"
    )
    line = f"{parallel_hint(state, kernel, [])}{cpf_lowering.KERNEL_MAPPING}{mapping}"
    kernel.specialization_hint = "\n".join(filter(None, (line, kernel.specialization_hint)))
    outer.specialization_hint = spread_note(
        outer.specialization_hint, state, outer, f"grid-stride, block {block} takes every G-th tile from tile {block}"
    )
    inner.specialization_hint = spread_note(
        inner.specialization_hint, state, inner, f"thread {thread} takes iteration {tile} + {thread} of each tile"
    )


def grid_text(entry: nodes.MapEntry) -> str:
    """The number of blocks ``entry``'s grid launches, as a reader counts them: ``ceil((N - 2)/256)`` for a 1-D map
    stepping by the block width, rather than its simplified ``ceiling(N/256 - 1/128)``."""
    if len(entry.map.range) != 1:
        return str(symbolic.simplify(entry.map.range.num_elements()))
    begin, end, step = entry.map.range[0]
    span = symbolic.simplify(end - begin + 1)
    return str(span) if step == 1 else f"ceil(({span})/{step})"


def propagate_inside_scopes(scopes: dict[SDFGState, list[nodes.EntryNode]]) -> None:
    """Propagate memlets out of each given scope, inner first, once per state."""
    symbols = SymbolResolver()
    for state, entries in scopes.items():
        # A scope is inside a given entry when walking up its parents meets one
        def inside(entry: nodes.EntryNode | None) -> bool:
            while entry is not None:
                if any(entry is given for given in entries):
                    return True
                entry = state.entry_node(entry)
            return False

        leaves = [tree for tree in state.scope_tree().values() if not tree.children and inside(tree.entry)]
        propagation.propagate_memlets_scope(state.sdfg, state, leaves, symbols=symbols)


@properties.make_properties
class GridStrideKernels(ppl.Pass):
    """Grid-stride the oversized kernels; hint the launch-bound ones."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> tuple[int, int] | None:
        """Rewrite and annotate ``sdfg`` in place.

        :param sdfg: the offloaded, thread-block-tiled SDFG to specialize.
        :param pipeline_results: unused.
        :returns: ``(kernels grid-strided, kernels hinted)``, or ``None`` when neither happened.
        """
        # Collected first: the tiling rewires scopes, and iterating a graph being rewritten skips
        # nodes.

        # A CUDA Tile C++ kernel launches one tile block per iteration, with no threads to stride. A kernel with a grid
        # barrier is persistent already: it strides over the range its launch sized (MegaKernelOptimization).
        kernels = [
            (n, s)
            for n, s in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.MapEntry)
            and n.map.schedule == dtypes.ScheduleType.GPU_Device
            and not has_grid_sync(s, n)
            and not is_tile_kernel(s, n)
        ]
        strided = hinted = 0
        limits: list[DeviceLimits] = []  # asked for at the first kernel that gets that far, once
        tiled: dict[SDFGState, list[nodes.MapEntry]] = {}
        for entry, state in kernels:
            # Hint first: the tiling rewrites ``entry`` into a sequential map under a fresh device
            # map, and the launch shape being recorded is the one BEFORE that rewrite.
            hinted += self.hint_persistent(sdfg, state, entry)
            folded = self.grid_stride(sdfg, state, entry, limits)
            if folded:
                # ``entry`` is now the sequential walk under the new device map's thread-block map
                tiled.setdefault(state, []).append(state.entry_node(state.entry_node(entry)))
            strided += folded
        # Tiling keeps a kernel's footprint, so only the tiled kernels' scopes propagate, once, after the last
        propagate_inside_scopes(tiled)
        return (strided, hinted) if strided or hinted else None

    def grid_stride(self, sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry, limits: list[DeviceLimits]) -> int:
        """Fold ``entry``'s grid onto a device-sized one, or leave it alone. ``1`` iff folded."""
        inner = strip_mined_pair(state, entry)
        if inner is None:
            return 0
        # The measured gate: only a kernel whose blocks all contend for one accumulator. See the
        # module docstring for the two groups this separates and the numbers behind it.
        if not contended_accumulator(state, entry):
            return 0
        # A kernel re-launched by a sequential loop gets ONE front per launch, which fills a few
        # tens of blocks on a 304-CU device: there is no wide grid to fold. Folding it anyway is 1.02x to
        # 1.07x slower, so this family is hinted below instead.
        if enclosing_loops(sdfg, state, entry):
            return 0

        # The block width in THREADS, which is what the tiling means by ``block_dim``: it emits a
        # thread-block map of ``(0, block_dim - 1, 1)``. Strip-mining a map of step ``s`` by ``t``
        # threads leaves the outer stepping ``s * t``, so the outer step alone over-reports the
        # block by a factor of ``s`` -- 2048 threads for the step-4 ``s31111`` at 512, past the
        # 1024 every device allows. Handed straight back so the rewrite keeps the thread block it
        # was given: block size is ``select_gpu_device_block_size``'s decision, and this pass only
        # changes the grid.
        block_dim = block_threads(entry, inner)
        if block_dim is None:
            return 0
        limits[:] = limits or [device_limits()]
        resident = limits[0].resident_blocks(block_dim)
        if grid_is_known_small(entry, resident):
            return 0
        where = {"outer_map_entry": entry, "inner_map_entry": inner}
        options = {"max_grid_dim": resident, "block_dim": block_dim}
        # ``state.sdfg``, not the root: ``apply_to`` locates the state by scanning the SDFG it is
        # handed, and a kernel inside a nested SDFG (a lifted Reduce, say) is not in the root's
        # states -- ``apply_to`` raises StopIteration for it.
        owner = state.sdfg
        if not GPUGridStridedTiling.can_be_applied_to(owner, options=options, **where):
            return 0
        GPUGridStridedTiling.apply_to(owner, options=options, save=False, annotate=False, **where)
        note_grid_stride(state, entry, inner, resident, block_dim)
        return 1

    def hint_persistent(self, sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> int:
        """Record the persistent-kernel rewrite ``entry`` would want. ``1`` iff recorded."""
        loops = enclosing_loops(sdfg, state, entry)
        if not loops or PERSISTENT_KERNEL_LEAD in (entry.specialization_hint or ""):
            return 0
        launches: Any = 1
        for loop in loops:
            count = loop_trip_count(loop)
            if count is None:
                return 0  # nothing to say about a launch count that cannot be written down
            launches = symbolic.simplify(launches * count)
        known = as_int(launches)
        if known is not None and known < LAUNCH_HINT_FLOOR:
            return 0
        inner = thread_block_child(state, entry)
        hint = PERSISTENT_KERNEL.format(
            launches=launches,
            blocks=grid_text(entry),
            threads=symbolic.simplify(inner.map.range.num_elements()) if inner is not None else "block-sized",
        )
        record(entry, hint)
        # Also on the innermost enclosing loop, because that is where a reader meets it: the CUDA
        # target renders no map hints, so a hint left only on the kernel map is invisible in the
        # emitted form, while ``control_flow.py`` renders every loop's.
        record(loops[0], hint)
        return 1

    def report(self, pass_retval: tuple[int, int]) -> str:
        strided, hinted = pass_retval
        return f"Grid-strided {strided} kernel(s); hinted {hinted} launch-bound kernel(s)"
