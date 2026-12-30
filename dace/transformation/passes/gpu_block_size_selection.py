# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Domain-matched thread-block size selection for GPU device maps.

A ``GPU_Device`` map with no explicit ``gpu_block_size`` and no inner
``GPU_ThreadBlock`` map falls back at codegen to the single configured default
(``compiler.cuda.default_block_size``). That default is a 1-D block
(``128,1,1``), which is right for a 1-D kernel but wastes the second grid
dimension of a 2-D kernel: a 2-D iteration domain then launches one thread per
row of the block only, so consecutive threads stride across the outer domain
dimension instead of the contiguous one.

This pass picks a thread-block **shaped like the iteration domain**: the nicest cube, rectangle or
line of a fixed thread count that the domain can fill. ``threadIdx.x`` maps to the last
(contiguous) map dimension -- codegen reverses the map range into grid order -- so
``gpu_block_size`` is stored in CUDA ``(x, y, z)`` order, i.e. reversed map-parameter order.
:class:`~dace.transformation.passes.gpu_specialization.order_kernel_axes.OrderKernelAxes` runs before and puts the
axes of the smallest strides last, the contiguous one on ``x``.

    * 1-D domain              -> a line of 256          (``[256, 1, 1]``)
    * 2-D domain              -> a rectangle of 256     (``N x N`` -> ``[32, 8, 1]`` on AMD, ``[16, 16, 1]`` on NVIDIA)
    * 3-D domain              -> a box of 512           (``N x N x N`` -> ``[32, 4, 4]`` on AMD, ``[16, 8, 4]`` on NVIDIA)
    * a constant unit-stride axis from the coalesced floor to :data:`WHOLE_AXIS_LANES` -> that axis whole, padded with
      the other axes only up to one wavefront (``nblocks x 64`` -> ``[64, 1, 1]`` on AMD)
    * more than three axes    -> the box of the last three, the other axes in the grid
    * an atomic scatter       -> the contiguous axis and those its targets are indexed by (:func:`scatter_thread_params`)

The coalesced axis -- the one indexing the most accesses at unit stride, ``x`` on a tie -- starts
at half a warp (:func:`coalesced_lane_floor`: 16 on NVIDIA, 32 on a CDNA wavefront), so a warp's
load covers at most two contiguous runs; a square or cube would split it into 8-element pieces.

The block is grown one doubling at a time, always on the axis with the most domain left to cover
(``extent / block``), so a skewed domain gets a matching rectangle (``8 x 1024`` ->
``[32, 8, 1]``) and an axis never exceeds its extent rounded up to a power of two. Symbolic
extents are taken as large and equal, which keeps the cube. Where axes tie, the one that indexes
the most accesses at unit stride takes the extra threads first (``[16, 8, 4]`` or ``[32, 4, 4]``
rather than a cube that cannot be filled evenly), then ``x``.

The pass never overrides a user-set ``gpu_block_size`` and skips any device map
that already carries an inner ``GPU_ThreadBlock`` / ``GPU_ThreadBlock_Dynamic``
map -- those derive the block size from the thread-block map, and a preset
``gpu_block_size`` would conflict at codegen.
"""

import math
from typing import Any

from dace import SDFG, dtypes, symbolic
from dace.codegen.common import cuda_emits_tree_reductions, gpu_warp_size
from dace.config import Config
from dace.libraries.standard.block_reduce import has_literal_capacity
from dace.libraries.standard.nodes.reduce import Reduce
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis.block_private_scatter import indirect_write
from dace.transformation.passes.minimize_access_strides import access_begins

#: Schedules whose maps derive the block size themselves; a device map wrapping
#: one of these must not also carry a preset ``gpu_block_size``.
THREADBLOCK_SCHEDULES = (dtypes.ScheduleType.GPU_ThreadBlock, dtypes.ScheduleType.GPU_ThreadBlock_Dynamic)

#: Bytes of a first-level cache line of a CUDA GPU.
CUDA_CACHE_LINE_BYTES = 128


class PickedBlock(list):
    """A ``gpu_block_size`` that DaCe chose, which a later stage may adapt to its kernel. A block the caller assigns
    is a plain list, which stays."""


#: Threads per block by domain rank: a line of 256, a square of 256, a cube of 512.
BLOCK_THREADS_BY_RANK = {1: 256, 2: 256, 3: 512}
#: Widest constant thread axis that is the whole block's x: a domain whose unit-stride axis is a constant of at least
#: the coalesced floor and up to this many elements takes all of it in one block and only a wavefront of threads in
#: all. A narrower axis is no thread axis of its own and keeps the domain-matched block.
WHOLE_AXIS_LANES = 512


#: A device map whose reduction is lowered as a block tree-reduce (a WCR map output, where the active
#: CUDA codegen tree-reduces) wants a DEEP block: more lanes per block-reduce means more of the
#: reduction is folded inside the block (one shared-memory tree) and fewer partial results
#: race through the cross-block atomic. 512 (vs the 128/256 a plain elementwise map takes)
#: keeps well under the 1024 thread/block limit while roughly halving the atomic traffic.
TREE_REDUCTION_BLOCK_SIZE = [512, 1, 1]


#: The block of a map whose threads each own its body's arrays on their stack.
STACK_OWNING_BLOCK_SIZE = [256, 1, 1]


def constant_extent(extent) -> int | None:
    """Return ``extent`` as a positive Python ``int`` if it is a known constant, else ``None``.

    A symbolic (non-constant) extent -- the common case for size symbols -- returns
    ``None`` so callers treat the dimension as "large and unknown".
    """
    try:
        value = int(extent)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def next_power_of_two(value: int) -> int:
    """The smallest power of two at least ``value``."""
    return 1 << max(value - 1, 0).bit_length()


def coalesced_lane_floor() -> int:
    """Fewest threads on a multi-dimensional block's coalesced axis: half a warp of the backend."""
    return gpu_warp_size() // 2


def domain_matched_block(
    extents: list, unit_stride: list[int] | None = None, min_lanes: int | None = None
) -> list[int]:
    """A thread block (CUDA ``x, y, z`` order) shaped like ``extents`` (the same order).

    Starts from one thread per axis and doubles, :data:`BLOCK_THREADS_BY_RANK` threads in all, the axis
    with the most domain left per thread -- ``extent / block``, a symbolic extent counting as larger
    than any constant -- never past the axis' extent rounded up to a power of two. Ties go to the axis
    with the most unit-stride accesses (``unit_stride``, same order), then to the lower axis (``x``).
    The axis with the most unit-stride accesses (``x`` on a tie) starts at ``min_lanes`` threads, by default
    :func:`coalesced_lane_floor`.
    A domain smaller than the block keeps only the threads it can use.
    """
    rank = len(extents)
    threads = BLOCK_THREADS_BY_RANK[rank]
    unit_stride = unit_stride or [0] * rank
    constants = [constant_extent(extent) for extent in extents]
    caps = [next_power_of_two(c) if c is not None else threads for c in constants]
    if rank == 3:
        # The z axis holds fewer threads than x and y; past the limit the kernel cannot launch.
        caps[2] = min(caps[2], Config.get("compiler", "cuda", "block_size_lastdim_limit"))
    block = [1] * rank
    if rank > 1:
        lanes = max(range(rank), key=lambda axis: (unit_stride[axis], -axis))
        floor = coalesced_lane_floor() if min_lanes is None else next_power_of_two(min_lanes)
        block[lanes] = min(floor, caps[lanes], threads)
        if constants[lanes] is not None and block[lanes] == floor and constants[lanes] <= WHOLE_AXIS_LANES:
            # A constant thread axis that fits one block is the block (CloudSC's NPROMA of 64: one column block per
            # CTA): the other axes only fill a wavefront, the rest of the domain goes to the grid.
            block[lanes] = caps[lanes]
            threads = max(block[lanes], gpu_warp_size())

    grow_block(block, threads, constants, caps, unit_stride, range(rank))
    return block + [1] * (3 - rank)


def unit_stride_counts(sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry) -> list[int]:
    """Per map parameter, in CUDA ``x, y, z`` order, how many accesses in the map's scope it indexes at unit
    stride: alone, with coefficient one, on the array's stride-1 dimension. Accesses inside a nested SDFG in the
    scope count too (:func:`~dace.transformation.passes.minimize_access_strides.access_begins`)."""
    params = list(map_entry.map.params)[::-1]
    counts = [0] * len(params)
    scope = state.scope_subgraph(map_entry, include_entry=False, include_exit=False)
    nested = [node for node in scope.nodes() if isinstance(node, nodes.NestedSDFG)]
    for desc, memlet, begins in access_begins(scope.edges(), sdfg, nested):
        for begin, stride in zip(begins, desc.strides):
            if symbolic.simplify(stride) != 1:
                continue
            free = {str(symbol): symbol for symbol in begin.free_symbols}
            for axis, param in enumerate(params):
                if param in free and symbolic.simplify(begin.diff(free[param])) == 1:
                    counts[axis] += 1
    return counts


def grow_block(
    block: list[int], threads: int, constants: list, caps: list[int], unit_stride: list[int], axes: range
) -> None:
    """Double ``block`` on one of ``axes`` at a time, in place, until it holds ``threads`` or no axis may grow."""

    def priority(axis: int) -> tuple:
        # Most domain left per thread first (a symbolic extent above every constant, and equal to the others), then
        # the narrower axis, then the one with the most unit-stride accesses, then ``x``.
        left = float("inf") if constants[axis] is None else constants[axis] / block[axis]
        return (left, -block[axis], unit_stride[axis], -axis)

    while math.prod(block) < threads:
        growable = [axis for axis in axes if block[axis] * 2 <= caps[axis]]
        if not growable:
            break
        block[max(growable, key=priority)] *= 2


def widened_block(gpu_map: nodes.Map, width: int, word_bytes: int) -> list[int]:
    """The block of ``gpu_map`` once each thread takes ``width`` elements of its last parameter: ``x`` spans the
    elements it spanned before with ``1 / width`` of the threads, so a block is no wider than the unwidened one and
    leaves no more lanes idle at the end of a row. A block whose plain kernel spanned less than a cache line of a row
    is not narrowed: there is no line to keep, and a warp would cross more rows. ``y`` and ``z`` take the freed threads
    where their extents allow, else the block is smaller.

    :param gpu_map: A map with a ``gpu_block_size``, its last step already ``width``.
    :param word_bytes: The bytes of the ``width`` elements one thread takes.
    """
    block = [int(threads) for threads in gpu_map.gpu_block_size]
    block += [1] * (3 - len(block))
    threads = math.prod(block)
    constants = [constant_extent(extent) for extent in gpu_map.range.size()[::-1][:3]]
    rank = len(constants)
    caps = [next_power_of_two(c) if c is not None else threads for c in constants]
    if block[0] * word_bytes >= CUDA_CACHE_LINE_BYTES * width:
        block[0] //= width
    block[0] = min(block[0], caps[0])
    if rank == 3:
        caps[2] = min(caps[2], Config.get("compiler", "cuda", "block_size_lastdim_limit"))
    grow_block(block, threads, constants, caps, [0] * rank, range(1, rank))
    return block


def pick_gpu_block_size(
    gpu_map: nodes.Map, unit_stride: list[int] | None = None, min_lanes: int | None = None
) -> list[int]:
    """Domain-matched ``gpu_block_size`` for a ``GPU_Device`` ``map``, in CUDA ``(x, y, z)`` order
    (:func:`domain_matched_block` of its reversed range sizes, so the last, contiguous map dimension is
    ``threadIdx.x``). Past three dimensions, the block covers the three innermost map dimensions -- the ones
    ``AddThreadBlockMap`` maps to ``(x, y, z)`` -- while the outer dimensions stay in the grid."""
    # ``gpu_block_size`` is read in CUDA (x, y, z) order, which is reversed map order: codegen builds
    # ``grid_size = map.range.size()[::-1]`` and zips it with the block.
    extents = gpu_map.range.size()[::-1][:3]
    counts = unit_stride[:3] if unit_stride is not None else None
    return domain_matched_block(extents, counts, min_lanes)


def is_block_reduce(node) -> bool:
    """True iff ``node`` is a ``Reduce`` library node whose reduction folds ACROSS the thread
    block (``gpucub::BlockReduce``, sized by the block) rather than sequentially per thread. A
    ``Sequential`` Reduce is a per-thread loop -- its block size does not deepen any tree."""
    return isinstance(node, Reduce) and node.schedule != dtypes.ScheduleType.Sequential


def scope_contains_block_reduce(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """True iff ``map_entry``'s scope (incl. nested SDFGs) holds a block-level ``Reduce`` (see
    :func:`is_block_reduce`), which the CUDA-block expansion lowers to a ``gpucub::BlockReduce<T,
    N>`` whose ``N`` is this map's flattened block size (via :func:`devicelevel_block_size`) --
    so a bigger block deepens the block-reduce directly."""
    for node in state.all_nodes_between(map_entry, required(state.exit_node(map_entry))):
        if is_block_reduce(node):
            return True
        if isinstance(node, nodes.NestedSDFG):
            for inner, _ in node.sdfg.all_nodes_recursive():
                if is_block_reduce(inner):
                    return True
    return False


def row_block_fits(map_entry: nodes.MapEntry) -> bool:
    """Whether a one-row block can run ``map_entry``: at most three parameters, so each has an axis of its own, and a
    last one not of a constant extent smaller than a block's lanes."""
    if len(map_entry.map.params) > 3:
        return False
    extent = constant_extent(map_entry.map.range.size()[-1])
    return extent is None or extent >= TREE_REDUCTION_BLOCK_SIZE[0]


def map_is_tree_reduction(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """True iff this device map's reduction is lowered as an in-block tree-reduce whose depth
    is this map's thread-block size -- either a WCR accumulator write out of the map exit (where the
    active CUDA codegen tree-reduces, it emits the inline warp/block reduce) or a ``Reduce``
    library node in the map's scope (``gpucub::BlockReduce`` sized by the block, see
    :func:`scope_contains_block_reduce`). Such a map benefits from a larger thread block (see
    :data:`TREE_REDUCTION_BLOCK_SIZE`); a plain elementwise / scatter map does not."""
    if cuda_emits_tree_reductions():
        map_exit = state.exit_node(map_entry)
        params = set(map_entry.map.params)
        # The leading parameters a one-row block (``[512, 1, 1]``) holds fixed: with them, a row of a target
        # (``out[i] += A[i, j]``) is shared by every thread of the block, as the last parameter alone runs along it
        leading = set(map_entry.map.params[:-1]) if row_block_fits(map_entry) else set()
        # The block folds a target every thread shares; a scatter (data-indexed, or indexed by the map's own
        # varying parameters) has no block-wide fold and keeps the domain-matched block
        for edge in state.in_edges(map_exit):
            if edge.data is None or edge.data.wcr is None or edge.data.dynamic or edge.data.subset is None:
                continue
            if not ({str(sym) for sym in edge.data.subset.free_symbols} & params) - leading:
                return True
    return scope_contains_block_reduce(state, map_entry)


def scope_owns_capacities(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """True iff a nested SDFG in ``map_entry``'s scope holds an array of a literal capacity, sized per thread."""
    return any(
        has_literal_capacity(desc)
        for node in state.all_nodes_between(map_entry, required(state.exit_node(map_entry)))
        if isinstance(node, nodes.NestedSDFG)
        for desc in node.sdfg.arrays.values()
    )


def row_block(state: SDFGState, map_entry: nodes.MapEntry) -> list[int] | None:
    """The one-row block of a map whose block follows from its body rather than from its domain: a tree reduction's, or
    that of a map whose threads own arrays on their stack. ``None`` for a map with a domain-matched block."""
    # The block-reduce folds along the flattened block, so more threads = more reduction per block.
    if map_is_tree_reduction(state, map_entry):
        return list(TREE_REDUCTION_BLOCK_SIZE)
    if scope_owns_capacities(state, map_entry):
        return list(STACK_OWNING_BLOCK_SIZE)
    return None


def scatter_thread_params(state: SDFGState, map_entry: nodes.MapEntry) -> set[str]:
    """The parameters, besides the contiguous one, that the thread block of an atomic scatter spans: those its targets
    are indexed by directly. Empty unless every atomic of the map writes where data read at run time says
    (``out[table[b, p], jk] += v``), or when none of those parameters has the extent to fill a block.

    A parameter only the index tables' subscripts and the values use (``b``) then stays in the grid: with it the
    threads of a block meet at the same targets, and a block's iterations are spread over more memory.
    """
    atomics = [
        edge.data
        for edge in state.in_edges(required(state.exit_node(map_entry)))
        if edge.data.wcr is not None and not edge.data.wcr_nonatomic
    ]
    if not all(m.subset.num_elements() != 1 and (m.dynamic or indirect_write(m)) for m in atomics):
        return set()
    direct = {str(symbol) for memlet in atomics for symbol in memlet.subset.free_symbols}
    fill = BLOCK_THREADS_BY_RANK[2] // coalesced_lane_floor()
    return {
        param
        for param, size in zip(map_entry.map.params, map_entry.map.range.size())
        if param in direct and (constant_extent(size) is None or constant_extent(size) >= fill)
    }


def owns_the_thread_block(node) -> bool:
    """True iff ``node`` is a map that gives its enclosing kernel a thread-block level of its own.

    A map ``BlockTileKernels`` later spreads over the lanes is not one yet: that pass clears the block size it chose.
    """
    return isinstance(node, nodes.MapEntry) and node.map.schedule in THREADBLOCK_SCHEDULES


def scope_contains_threadblock_map(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """True iff ``map_entry``'s scope (including nested SDFGs) contains a map that owns the
    thread-block level (see :func:`owns_the_thread_block`)."""
    for node in state.all_nodes_between(map_entry, required(state.exit_node(map_entry))):
        if owns_the_thread_block(node):
            return True
        if isinstance(node, nodes.NestedSDFG):
            if any(owns_the_thread_block(inner) for inner, _ in node.sdfg.all_nodes_recursive()):
                return True
    return False


@transformation.explicit_cf_compatible
class SelectGPUDeviceBlockSize(ppl.Pass):
    """Assign a domain-matched ``gpu_block_size`` to every eligible ``GPU_Device`` map.

    Eligible = ``GPU_Device`` schedule, no user-set ``gpu_block_size``, and no inner map that owns
    the thread-block level. See :func:`pick_gpu_block_size` for the selection logic.
    """

    CATEGORY: str = "Optimization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # New/rescheduled scopes may introduce device maps that still need a block size.
        return bool(modified & ppl.Modifies.Scopes)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, list[int]] | None:
        """Set ``gpu_block_size`` on eligible device maps. Returns ``{map label: block size}``
        for the maps it assigned, or ``None`` if it assigned none."""
        del pipeline_results
        assigned: dict[str, list[int]] = {}
        for node, state in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.MapEntry):
                continue
            gpu_map = node.map
            if gpu_map.schedule != dtypes.ScheduleType.GPU_Device:
                continue
            if gpu_map.gpu_block_size is not None:
                continue
            if scope_contains_threadblock_map(state, node):
                continue
            block_size = row_block(state, node)
            if block_size is None:
                counts = unit_stride_counts(state.sdfg, state, node)
                # A scatter whose thread parameters are the last ones blocks only those, the others are the grid
                threaded = scatter_thread_params(state, node)
                rank = len(threaded | {gpu_map.params[-1]})
                if threaded and 1 < rank <= 3 and threaded <= set(gpu_map.params[-rank:]):
                    block_size = domain_matched_block(gpu_map.range.size()[::-1][:rank], counts[:rank])
                    block_size += [1] * (3 - len(block_size))
                else:
                    block_size = pick_gpu_block_size(gpu_map, counts)
            gpu_map.gpu_block_size = PickedBlock(block_size)
            assigned[gpu_map.label] = block_size
        return assigned or None


def select_gpu_device_block_size(sdfg: SDFG) -> dict[str, list[int]]:
    """Functional entry point: assign domain-matched block sizes in place.

    Returns the ``{map label: block size}`` map of assignments (empty if none)."""
    return SelectGPUDeviceBlockSize().apply_pass(sdfg, {}) or {}
