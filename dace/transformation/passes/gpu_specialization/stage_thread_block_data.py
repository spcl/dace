# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Stage the tile a thread block reads (and, on request, writes) through shared memory.

A kernel whose block computes on a tile reads, through the memlets between the ``GPU_Device`` map and its
``GPU_ThreadBlock`` map, exactly the region of each array that tile touches::

    GPU_Device map (b_i, b_j):                      # one block per tile
        GPU_ThreadBlock map (i, j) in tile:
            out[i, j] = f(A[i, 0:3], B[j])          # every thread of the block reads A[tile_i, 0:3]

This pass gives each such region a ``GPU_Shared`` buffer of its shape and fills it with one block-collective
``CopyLibraryNode`` (``SharedMemoryCollective``, rows moved in aligned 16-byte words), so the block reads global
memory once, coalesced, and every thread reads its operands from shared memory::

    GPU_Device map (b_i, b_j):
        copy A[tile] -> shm_A ; copy B[tile] -> shm_B    # chained, no barrier in between
        __syncthreads()                                  # one barrier for the whole stage
        GPU_ThreadBlock map (i, j) in tile:
            shm_out[i, j] = f(shm_A[i, 0:3], shm_B[j])
        __syncthreads()                                  # with stage_stores
        copy shm_out -> out[tile]

A kernel without a thread-block map gets one first (:class:`~dace.transformation.dataflow.add_threadblock_map.
AddThreadBlockMap`). The buffer of a region is sized by the region's static bound (a partial edge tile copies
only the cells inside the array); a region whose bound is not a constant -- a data-dependent gather, an axis the
tile does not cut -- is not staged, nor is one whose buffer would overflow ``shared_memory_bytes``. A region is
staged for reading only if the kernel does not also write the array, and for writing only if every thread writes
its cell (no dynamic or write-conflict-resolved memlet), so the copy back never overwrites a cell with stale data.

Staging pays a barrier and the copy instructions, and saves only the global traffic the cache would not have
absorbed. A block whose read regions together fit in ``cache_resident_bytes`` is therefore left as it is (reported
as ``cached:<name>``): on an A100, staging ICON's ``z_ekinh`` weight and index tables (about 1 KiB per block) left
the DRAM bytes unchanged and made the kernel 1.6-1.9x slower, the barrier its top stall.
"""

import copy
import numbers
from collections.abc import Collection
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import SDFG, Memlet, SDFGState, data, dtypes, properties, subsets, symbolic
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.sdfg import nodes, propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.add_threadblock_map import AddThreadBlockMap
from dace.transformation.dataflow.local_storage import InLocalStorage, OutLocalStorage
from dace.transformation.passes.gpu_specialization.block_tile_kernels import is_kernel
from dace.transformation.passes.shared_memory_synchronization import BARRIER

#: Prefix of the shared buffers the pass creates.
SHARED_PREFIX = "shm_"


def static_bound(extent: Any) -> int | None:
    """A constant upper bound of a region's ``extent``: the extent itself, or the smallest constant argument of a
    ``Min`` (a tile clipped at the array's end); None when there is none."""
    extent = sympy.sympify(extent)
    if extent.is_Integer:
        return int(extent)
    if isinstance(extent, sympy.Min):
        bounds = [b for b in (static_bound(arg) for arg in extent.args) if b is not None]
        return min(bounds) if bounds else None
    approx = sympy.sympify(symbolic.overapproximate(extent))
    return int(approx) if approx.is_Integer else None


def exact(subset: subsets.Range) -> subsets.Range:
    """``subset`` with every bound its exact expression: the memlets of a tiled kernel carry ``SymExpr`` bounds
    (``Min(N - 1, g + 63)`` over-approximated as ``g + 63``), and the copy moves exactly the cells read."""
    return subsets.Range(
        [tuple(b.expr if isinstance(b, symbolic.SymExpr) else b for b in bounds) for bounds in subset.ranges]
    )


def clipped(subset: subsets.Range, shape: list[Any]) -> subsets.Range:
    """``subset`` (exact) with every range ended at the array's last index, so a partial edge tile copies only the
    cells inside the array."""
    return subsets.Range(
        [(begin, sympy.Min(end, extent - 1), step) for (begin, end, step), extent in zip(exact(subset).ranges, shape)]
    )


def block_owned(region: subsets.Range, kernel: nodes.MapEntry) -> subsets.Range | None:
    """``region``, the cells a thread block writes, cut to the ones its grid tile owns; None if that is unknown.

    Propagation through a coarsened tile over-approximates the region (a strided loop's end bound stands in for its
    last iterate: ``c = t:t+23:6`` then ``i = c:c+5`` reaches ``t+28``), and copying it back would carry shared cells
    no thread wrote over the next block's output. Along a dimension indexed ``g + c`` by a grid parameter ``g`` of
    step ``s`` the block owns exactly ``s`` cells; an index scaling a grid parameter, or mixing two, is unknown.
    """
    steps = {name: step for name, (_, _, step) in zip(kernel.map.params, kernel.map.range.ranges)}
    owned = []
    for begin, end, step in region.ranges:
        begin = sympy.sympify(begin)
        grid = [sym for sym in begin.free_symbols if str(sym) in steps]
        if len(grid) > 1 or (grid and begin.diff(grid[0]) != 1):
            return None
        if grid:
            end = sympy.Min(end, begin + steps[str(grid[0])] - 1)
        owned.append((begin, end, step))
    return subsets.Range(owned)


def add_barrier(state: SDFGState, label: str) -> nodes.Tasklet:
    """A ``__syncthreads()`` tasklet in ``state``."""
    return state.add_tasklet(label, {}, {}, BARRIER, language=dtypes.Language.CPP, side_effects=True)


def thread_block_map(state: SDFGState, kernel: nodes.MapEntry) -> nodes.MapEntry | None:
    """The one ``GPU_ThreadBlock`` map directly inside ``kernel`` that every data edge into the kernel's body
    enters, or None."""
    children = [
        node
        for node in state.scope_children()[kernel]
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
    ]
    return children[0] if len(children) == 1 else None


def written_arrays(state: SDFGState, entry: nodes.MapEntry) -> set[str]:
    """The arrays the scope of ``entry`` writes."""
    exit_node = state.exit_node(entry)
    return {edge.data.data for edge in state.in_edges(exit_node) if not edge.data.is_empty()}


@properties.make_properties
class StageThreadBlockData(ppl.Pass):
    """Stage every bounded region a kernel's thread-block map reads -- and, with ``stage_stores``, writes --
    through shared memory with block-collective copies and one barrier per direction (see the module docstring).
    """

    CATEGORY: str = "Device Specialization"

    stage_loads = properties.Property(dtype=bool, default=True, desc="Stage the regions the thread blocks read.")
    stage_stores = properties.Property(dtype=bool, default=False, desc="Stage the regions the thread blocks write.")
    aligned_words = properties.Property(
        dtype=bool, default=True, desc="Move contiguous rows in aligned 16-byte words (CopyLibraryNode.aligned_words)."
    )
    shared_memory_bytes = properties.Property(
        dtype=int, default=48 * 1024, desc="Shared memory one block may use for the staged buffers."
    )
    # shortcut: one fixed size (half the 32 KiB L1 of an MI300A CU) stands for cache residency; upgrade to a per-target
    # L1/L2 reuse model when a kernel with a larger cache-resident footprint measures a loss.
    cache_resident_bytes = properties.Property(
        dtype=int,
        default=16 * 1024,
        desc="A block whose read regions fit together in this many bytes reads them through the cache, unstaged.",
    )

    def __init__(
        self,
        stage_loads: bool = True,
        stage_stores: bool = False,
        aligned_words: bool = True,
        shared_memory_bytes: int = 48 * 1024,
        cache_resident_bytes: int = 16 * 1024,
    ) -> None:
        super().__init__()
        self.cache_resident_bytes = cache_resident_bytes
        self.stage_loads = stage_loads
        self.stage_stores = stage_stores
        self.aligned_words = aligned_words
        self.shared_memory_bytes = shared_memory_bytes

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, list[str]] | None:
        """Stage the data of every kernel of ``sdfg`` and its nested SDFGs.

        :returns: per kernel label, the arrays staged (``load:<name>`` / ``store:<name>``) and the read regions left to the
            cache (``cached:<name>``); None if no kernel has either.
        """
        kernels = [
            (state, node)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.MapEntry) and is_kernel(state, node)
        ]
        staged: dict[str, list[str]] = {}
        for state, kernel in kernels:
            kernel, block = self.ensure_thread_block_map(state, kernel)
            if block is None:
                continue
            budget = [self.shared_memory_bytes]
            done = []
            if self.stage_loads:
                regions = self.read_regions(state, kernel, block)
                if sum(size for _, _, size in regions) <= self.cache_resident_bytes:
                    done += [f"cached:{name}" for name, _, _ in regions]
                else:
                    done += [f"load:{name}" for name in self.stage_reads(state, kernel, block, budget)]
            if self.stage_stores:
                done += [f"store:{name}" for name in self.stage_writes(state, kernel, block, budget)]
            if done:
                staged[kernel.map.label] = done
        return staged or None

    def ensure_thread_block_map(
        self, state: SDFGState, kernel: nodes.MapEntry
    ) -> tuple[nodes.MapEntry, nodes.MapEntry | None]:
        """``(kernel, its thread-block map)``, adding the thread-block map when the kernel has none."""
        block = thread_block_map(state, kernel)
        if block is not None:
            return kernel, block
        if xfh.gpu_map_has_explicit_threadblocks(state, kernel):
            return kernel, None
        # AddThreadBlockMap tiles the kernel: the original entry becomes the thread-block map, a new one the grid.
        AddThreadBlockMap.apply_to(state.sdfg, map_entry=kernel, verify=False, annotate=False)
        # Staging reads the tile's memlets: the tiled kernel propagates now, the rest of the SDFG did not change
        propagation.propagate_memlets_map_scope(state.sdfg, state, state.entry_node(kernel))
        if kernel.map.schedule != dtypes.ScheduleType.GPU_ThreadBlock:
            return kernel, None
        return state.entry_node(kernel), kernel

    def region(self, sdfg: SDFG, memlet: Memlet) -> tuple[list[int], int] | None:
        """``(buffer shape bound, bytes)`` of a stageable region of a global array, or None."""
        if memlet.is_empty() or memlet.dynamic or memlet.wcr is not None:
            return None
        desc = sdfg.arrays[memlet.data]
        if not isinstance(desc, data.Array) or isinstance(desc, data.View):
            return None
        if desc.storage != dtypes.StorageType.GPU_Global:
            return None
        # The buffer takes the shape LocalStorage gives it, which a nested SDFG inside the tile is rebased onto; it
        # must be a compile-time constant, a specialized symbol (``sdfg.specialize``) included.
        constants = {
            symbolic.symbol(name): int(value)
            for name, value in sdfg.constants.items()
            if isinstance(value, numbers.Integral)
        }
        extents = [symbolic.overapproximate(extent).simplify() for extent in memlet.bounding_box_size()]
        shape = [static_bound(sympy.sympify(extent).subs(constants)) for extent in extents]
        if any(extent is None or extent < 1 for extent in shape):
            return None
        size = 1
        for extent in shape:
            size *= extent
        return shape, size * desc.dtype.bytes

    def shared_buffer(self, sdfg: SDFG, name: str) -> None:
        """Make the transient ``name`` (of a compile-time constant shape) a static shared buffer."""
        desc = sdfg.arrays[name]
        desc.storage = dtypes.StorageType.GPU_Shared
        desc.lifetime = dtypes.AllocationLifetime.Scope

    def stage_reads(
        self,
        state: SDFGState,
        kernel: nodes.MapEntry,
        block: nodes.MapEntry,
        budget: list[int],
        names: Collection[str] | None = None,
    ) -> list:
        """Stage the regions ``block`` reads, of the arrays ``names`` only if given; returns the arrays staged."""
        sdfg = state.sdfg
        candidates = []
        for name, shape, size in self.read_regions(state, kernel, block, names):
            if size <= budget[0]:
                budget[0] -= size
                candidates.append((name, shape))
        buffers = []
        copies = []
        for name, _ in candidates:
            before = {e.dst for e in state.out_edges(kernel)}
            InLocalStorage.apply_to(
                sdfg, options={"array": name, "prefix": SHARED_PREFIX}, verify=False, node_a=kernel, node_b=block
            )
            buffer = next(e.dst for e in state.out_edges(kernel) if e.dst not in before)
            self.shared_buffer(sdfg, buffer.data)
            copies.append(self.copy_in(state, kernel, buffer))
            buffers.append(buffer)
        if not buffers:
            return []
        # The copies run one after the other with no barrier between them; one barrier closes the stage.
        for buffer, nxt in zip(buffers, copies[1:]):
            state.add_edge(buffer, None, nxt, None, Memlet())
        barrier = add_barrier(state, "stage_loads_barrier")
        for buffer in buffers:
            state.add_edge(buffer, None, barrier, None, Memlet())
        state.add_edge(barrier, None, block, None, Memlet())
        return [name for name, _ in candidates]

    def read_regions(
        self, state: SDFGState, kernel: nodes.MapEntry, block: nodes.MapEntry, names: Collection[str] | None = None
    ) -> list[tuple[str, list[int], int]]:
        """``(array, buffer shape, bytes)`` of every stageable region ``block`` reads, of the arrays ``names`` only if
        given; an array the kernel also writes is not stageable."""
        written = written_arrays(state, kernel)
        regions = []
        for edge in state.in_edges(block):
            if edge.src is not kernel or edge.data.is_empty() or edge.data.data in written:
                continue
            if names is not None and edge.data.data not in names:
                continue
            found = self.region(state.sdfg, edge.data)
            if found is not None:
                regions.append((edge.data.data, found[0], found[1]))
        return regions

    def collective_copy(
        self,
        state: SDFGState,
        edge: MultiConnectorEdge[Memlet],
        buffer: nodes.AccessNode,
        region: subsets.Range,
        loading: bool,
    ) -> CopyLibraryNode:
        """Replace ``edge`` between a kernel boundary and ``buffer`` with a block-collective copy of ``region``."""
        local = copy.deepcopy(region)
        local.offset(subsets.Range.from_indices([begin for begin, _, _ in region.ranges]), True)
        prefix = "stage" if loading else "unstage"
        node = CopyLibraryNode(f"{prefix}_{edge.data.data}", sync=False, aligned_words=self.aligned_words)
        node.implementation = "SharedMemoryCollective"
        state.add_node(node)
        if loading:
            state.add_edge(
                edge.src,
                edge.src_conn,
                node,
                CopyLibraryNode.INPUT_CONNECTOR_NAME,
                Memlet(data=edge.data.data, subset=region),
            )
            state.add_edge(
                node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, buffer, None, Memlet(data=buffer.data, subset=local)
            )
        else:
            state.add_edge(
                buffer, None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, Memlet(data=buffer.data, subset=local)
            )
            state.add_edge(
                node,
                CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
                edge.dst,
                edge.dst_conn,
                Memlet(data=edge.data.data, subset=region),
            )
        state.remove_edge(edge)
        return node

    def copy_in(self, state: SDFGState, kernel: nodes.MapEntry, buffer: nodes.AccessNode) -> CopyLibraryNode:
        """Replace the edge ``kernel -> buffer`` by a block-collective copy of the region, clipped to the array."""
        (edge,) = [e for e in state.out_edges(kernel) if e.dst is buffer]
        region = clipped(edge.data.subset, list(state.sdfg.arrays[edge.data.data].shape))
        return self.collective_copy(state, edge, buffer, region, loading=True)

    def stage_writes(self, state: SDFGState, kernel: nodes.MapEntry, block: nodes.MapEntry, budget: list[int]) -> list:
        """Stage the regions ``block`` writes; returns the arrays staged."""
        sdfg = state.sdfg
        block_exit, kernel_exit = state.exit_node(block), state.exit_node(kernel)
        read = {edge.data.data for edge in state.out_edges(kernel) if not edge.data.is_empty()}
        candidates = []
        for edge in state.out_edges(block_exit):
            if edge.dst is not kernel_exit or edge.data.data in read:
                continue
            # Every thread must write its cell: the copy back covers the whole region.
            if any(e.data.dynamic or e.data.wcr is not None for e in state.memlet_tree(edge)):
                continue
            if block_owned(clipped(edge.data.subset, list(sdfg.arrays[edge.data.data].shape)), kernel) is None:
                continue
            found = self.region(sdfg, edge.data)
            if found is not None and found[1] <= budget[0]:
                budget[0] -= found[1]
                candidates.append((edge.data.data, found[0]))
        if not candidates:
            return []
        barrier = add_barrier(state, "stage_stores_barrier")
        state.add_order(block_exit, barrier)
        for name, _ in candidates:
            before = {e.src for e in state.in_edges(kernel_exit)}
            OutLocalStorage.apply_to(
                sdfg,
                options={"array": name, "prefix": SHARED_PREFIX},
                verify=False,
                node_a=block_exit,
                node_b=kernel_exit,
            )
            buffer = next(e.src for e in state.in_edges(kernel_exit) if e.src not in before)
            self.shared_buffer(sdfg, buffer.data)
            node = self.copy_out(state, kernel, buffer)
            state.add_order(barrier, node)
        return [name for name, _ in candidates]

    def copy_out(self, state: SDFGState, kernel: nodes.MapEntry, buffer: nodes.AccessNode) -> CopyLibraryNode:
        """Replace the edge ``buffer -> kernel_exit`` by a block-collective copy of the cells the block owns
        (:func:`block_owned`), clipped to the array."""
        kernel_exit = state.exit_node(kernel)
        (edge,) = [e for e in state.out_edges(buffer) if e.dst is kernel_exit]
        region = block_owned(clipped(edge.data.subset, list(state.sdfg.arrays[edge.data.data].shape)), kernel)
        assert region is not None, "stage_writes stages only regions whose owned cells are known"
        return self.collective_copy(state, edge, buffer, region, loading=False)


#: The value every free symbol takes when deciding reuse: sizes are assumed large.
LARGE = 2**20


def has_reuse(memlet: Memlet) -> bool:
    """Whether the scope reads some element of ``memlet``'s region more than once: its access count (``volume``)
    exceeds the region's size, for large symbol values."""
    extra = sympy.sympify(memlet.volume - memlet.subset.num_elements())
    extra = extra.subs(dict.fromkeys(extra.free_symbols, LARGE))
    return bool(extra.is_number and extra > 0)


@properties.make_properties
class StageLoadsThroughSharedMemory(transformation.SingleStateTransformation):
    """Stage the global arrays a ``GPU_Device`` map reads with reuse across its threads through ``GPU_Shared``
    buffers, one per thread-block tile, halo included.

    The map is tiled into thread blocks first if it has no ``GPU_ThreadBlock`` map (``AddThreadBlockMap``, sized
    by ``block_size``). Each staged tile is loaded by a block-collective copy, the copies close with one
    ``__syncthreads()``, and the body reads the shared copy (``StageThreadBlockData.stage_reads``). An array is
    staged if the kernel does not write it, some element is read more than once, and every thread's footprint is
    a compile-time constant (so the tile's is).
    """

    map_entry = transformation.PatternNode(nodes.MapEntry)

    arrays = properties.ListProperty(element_type=str, default=[], desc="Arrays to stage; empty: every candidate.")
    block_size = properties.ListProperty(
        element_type=int, default=[], desc="Thread-block size when the map is tiled; empty: the map's or default."
    )
    shared_memory_bytes = properties.Property(
        dtype=int, default=48 * 1024, desc="Shared memory one block may use for the staged buffers."
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def staged_arrays(self, state: SDFGState, sdfg: SDFG) -> list[str]:
        """The arrays the transformation stages, in the order the kernel reads them."""
        entry = self.map_entry
        stager = StageThreadBlockData()
        written = written_arrays(state, entry)
        names = OrderedSet()
        for edge in state.in_edges(entry):
            name = edge.data.data
            if (
                edge.data.is_empty()
                or edge.data.dynamic
                or name in written
                or (self.arrays and name not in self.arrays)
            ):
                continue
            # Each thread's footprint: the memlets leaving the map through the edge's connector.
            inner = [e.data for e in state.out_edges_by_connector(entry, "OUT_" + edge.dst_conn[3:])]
            if inner and has_reuse(edge.data) and all(stager.region(sdfg, m) is not None for m in inner):
                names.add(name)
        return list(names)

    def can_be_applied(self, state: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        entry = self.map_entry
        if not is_kernel(state, entry):
            return False
        if thread_block_map(state, entry) is None and not AddThreadBlockMap.can_be_applied_to(sdfg, map_entry=entry):
            return False
        return bool(self.staged_arrays(state, sdfg))

    def apply(self, state: SDFGState, sdfg: SDFG) -> list[str]:
        names = self.staged_arrays(state, sdfg)
        entry = self.map_entry
        if self.block_size and thread_block_map(state, entry) is None:
            entry.map.gpu_block_size = list(self.block_size)
        stager = StageThreadBlockData(shared_memory_bytes=self.shared_memory_bytes)
        kernel, block = stager.ensure_thread_block_map(state, entry)
        return stager.stage_reads(state, kernel, block, [self.shared_memory_bytes], names)
