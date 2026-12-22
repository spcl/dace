# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Place the thread-block barriers between the block-level tile nodes of the GPU kernels.

A ``WARP`` or ``BLOCK`` tile node spreads its tiles over the threads of a block (:func:`block_layout`), so a tile one
node writes is read by other threads in the next one unless both give each thread the same elements. Every write of a
tile leaves a token for the subset it wrote and the layout that wrote it, so the slots of a circular buffer each carry
their own; an access waits only for the tokens whose subsets it may overlap. Walking a kernel in program order, the first node that reads the
tile with another layout -- an ``mma`` reading its operands, a ``sum``, a copy, any other code -- is the latest point the token
can be waited for, and a barrier goes right before it. One barrier settles every pending token. Reads leave tokens too:
a node that overwrites a tile other threads still read waits for them. A loop body is walked a second time from the
tokens its end leaves, the loop variable moved back by one step in their subsets, which places the barrier its next
iteration needs before it overwrites a subset the previous one still reads.

A load is a token like any other write: the barrier before its first use is where an asynchronous copy is waited for.
A block-level tile node runs the pass when it expands (:meth:`~dace.libraries.tileops.nodes.tile_op.TileOp.expand`),
so the first node of a kernel to expand places the barriers of all of them; a kernel holding an expanded tile node is
left alone, and a barrier already in a kernel settles the tokens like a new one.

Every thread of the block runs the code between the tile nodes, so a write-conflict resolution there into data the
threads share would land once per thread. Before the walk, the register tiles of the block-level nodes move to shared
memory, their storage from here on, and such a scope -- a tasklet, or the map over the lanes that
``S[...] += tile`` makes -- moves into a one-thread ``GPU_ThreadBlock`` map: its conflicts stay a loop of atomics.
"""

import copy
import dataclasses
from collections.abc import Iterator
from typing import NamedTuple

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, data, dtypes, properties, subsets, symbolic
from dace.libraries.standard.helper import EXPERIMENTAL_GPU_SCHEDULES
from dace.libraries.standard.nodes.sync import Sync, SyncScope, enclosing_kernel
from dace.libraries.tileops.dispatch import TileGroup
from dace.libraries.tileops.expansions import TILE_THREADS_MAP, BlockLayout, block_layout, share_tiles
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    SymbolResolver,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis.loop_analysis import get_loop_stride

#: The layout an access has: the tile layout of a block-level node, or ``None`` for an access by any thread.
Layout = BlockLayout | None

#: The name prefix of the one-thread map a write-conflict resolution between the tile nodes runs in.
WCR_THREAD_MAP = "tile_wcr_"

#: Where a barrier goes: before ``node`` in ``state``.
BarrierSite = tuple[SDFGState, nodes.Node]


class Token(NamedTuple):
    """An access no barrier has settled yet: ``subset`` of ``data`` (``None``: all of it) in ``layout``."""

    data: str
    subset: subsets.Subset | None
    layout: Layout

    def waits_for(self, other: "Token", facts: symbolic.Facts) -> bool:
        """Whether this access must wait for ``other``: another thread may touch an element both touch."""
        if self.data != other.data:
            return False
        if self.subset is None or other.subset is None:
            return True
        if subsets.intersects(self.subset, other.subset, facts) is symbolic.Truth.FALSE:
            return False
        # The same elements in the same layout stay on the same threads
        return self.subset != other.subset or differ(self.layout, other.layout)

    def shifted(self, symbol: str, step: symbolic.SymbolicType | None) -> "Token":
        """The token as the next iteration of a loop over ``symbol`` sees it: its subset one ``step`` back."""
        if self.subset is None or symbol not in map(str, self.subset.free_symbols):
            return self
        if step is None:
            return self._replace(subset=None)
        subset = copy.deepcopy(self.subset)
        subset.replace({symbolic.symbol(symbol): symbolic.symbol(symbol) - step})
        return self._replace(subset=subset)


@dataclasses.dataclass
class Tokens:
    """The tile accesses no barrier has settled yet."""

    writes: list[Token] = dataclasses.field(default_factory=list)
    reads: list[Token] = dataclasses.field(default_factory=list)

    def copy(self) -> "Tokens":
        return Tokens(list(self.writes), list(self.reads))

    def merge(self, other: "Tokens") -> "Tokens":
        """The tokens either control-flow path may leave."""
        return Tokens(unique(self.writes + other.writes), unique(self.reads + other.reads))

    def shifted(self, loop: LoopRegion) -> "Tokens":
        step = get_loop_stride(loop)
        return Tokens(
            [token.shifted(loop.loop_variable, step) for token in self.writes],
            [token.shifted(loop.loop_variable, step) for token in self.reads],
        )

    def conflicts(self, reads: list[Token], writes: list[Token], facts: symbolic.Facts) -> bool:
        """Whether the accesses wait for a token: another thread may have written an element read or written here,
        or may still read an element written here."""
        return any(access.waits_for(token, facts) for access in (*reads, *writes) for token in self.writes) or any(
            access.waits_for(token, facts) for access in writes for token in self.reads
        )

    def record(self, reads: list[Token], writes: list[Token]) -> None:
        self.reads = unique(self.reads + reads)
        self.writes = unique(self.writes + writes)


def unique(tokens: list[Token]) -> list[Token]:
    return list(OrderedSet(tokens))


def differ(first: Layout, second: Layout) -> bool:
    """Whether two accesses may touch an element on different threads."""
    return first is None or second is None or first != second


@properties.make_properties
@transformation.explicit_cf_compatible
class InsertTileSync(ppl.Pass):
    """Insert a :class:`~dace.libraries.standard.nodes.sync.Sync` before the first node that needs a tile another thread wrote, or overwrites a
    tile another thread still reads, in every GPU kernel holding ``WARP`` or ``BLOCK`` tile nodes."""

    CATEGORY: str = "GPU"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, _) -> int | None:
        walk = Walk()
        for state in (state for sd in sdfg.all_sdfgs_recursive() for state in sd.states()):
            for node in state.nodes():
                if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device:
                    inner = list(kernel_nodes(state, node))
                    block_nodes = [(tile_node, parent) for tile_node, parent in inner if is_block_tile_node(tile_node)]
                    groups = {tile_node.group for tile_node, parent in block_nodes}
                    # A kernel with an expanded tile node was synchronized before that node expanded
                    if groups and not any(is_tile_expansion(inner_node) for inner_node, parent in inner):
                        # The tiles get their final storage first: which writes conflict depends on it
                        for tile_node, parent in block_nodes:
                            share_tiles(tile_node, parent)
                        for wcr_state, scope in list(shared_wcr_scopes(state, node, shared_data(state.sdfg))):
                            run_on_one_thread(wcr_state, scope, block_threads(*block_nodes[0]))
                        # Tiles that only warps share need only their warp to wait
                        walk.scope_of_kernel = SyncScope.WARP if groups == {TileGroup.WARP} else SyncScope.BLOCK
                        walk.scope(state, node, Tokens())
        #: The barriers this run inserted, with their states
        self.inserted: list[tuple[SDFGState, Sync]] = []
        for (state, node), scope in walk.barriers.items():
            # Only the nodes of the kernel the barrier is in; a state may hold several kernels
            kernel = state.entry_node(node)
            order = [inner for inner in walk.order[state] if state.entry_node(inner) is kernel]
            position = order.index(node)
            self.inserted.append((state, insert_barrier(state, order[:position], order[position:], scope)))
        return len(self.inserted) or None


def shared_data(sdfg: SDFG) -> set[str]:
    """The containers of ``sdfg`` the threads of a kernel share: arguments and global or shared memory."""
    shared_storage = (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared)
    return {name for name, desc in sdfg.arrays.items() if not desc.transient or desc.storage in shared_storage}


def shared_wcr_scopes(
    state: SDFGState, scope: nodes.MapEntry | None, shared: set[str]
) -> Iterator[tuple[SDFGState, nodes.CodeNode | nodes.MapEntry]]:
    """The tasklets and maps right below ``scope`` (``None``: the top of a nested SDFG), and below in the nested SDFGs
    there, that every thread runs and that resolve a write conflict into the ``shared`` containers."""
    for node in state.scope_children()[scope]:
        if isinstance(node, nodes.NestedSDFG) and not is_tile_expansion(node):
            inner_shared = {edge.src_conn for edge in state.out_edges(node) if edge.data.data in shared}
            inner_shared |= {
                name
                for name, desc in node.sdfg.arrays.items()
                if desc.transient and desc.storage == dtypes.StorageType.GPU_Shared
            }
            for inner_state in node.sdfg.all_control_flow_blocks():
                if not isinstance(inner_state, SDFGState):
                    continue
                yield from shared_wcr_scopes(inner_state, None, inner_shared)
            continue
        if isinstance(node, nodes.Tasklet):
            leaving = state.out_edges(node)
        elif isinstance(node, nodes.MapEntry) and node.map.schedule not in (
            *dtypes.GPU_SCHEDULES,
            *EXPERIMENTAL_GPU_SCHEDULES,
        ):
            leaving = state.out_edges(state.exit_node(node))
        else:
            continue
        if any(edge.data.wcr is not None and edge.data.data in shared for edge in leaving):
            yield state, node


def run_on_one_thread(state: SDFGState, node: nodes.CodeNode | nodes.MapEntry, threads: int) -> None:
    """Move the tasklet or map ``node`` into a map over the ``threads`` threads of the block, where thread 0 runs it.

    The map spans the block so that every thread map of the kernel declares one block size. The sequential map inside
    has one iteration on thread 0 and none on the others, which skips the write conflict together with its body."""
    label = f"{WCR_THREAD_MAP}{node.label}"
    wrap_in_map(state, node, f"{label}_first", {"__wcr_first": "__wcr_t:1"}, dtypes.ScheduleType.Sequential)
    first = state.entry_node(node)
    wrap_in_map(state, first, label, {"__wcr_t": f"0:{threads}"}, dtypes.ScheduleType.GPU_ThreadBlock)


def wrap_in_map(
    state: SDFGState,
    node: nodes.CodeNode | nodes.MapEntry,
    label: str,
    ranges: dict[str, str],
    schedule: dtypes.ScheduleType,
) -> None:
    """Move the tasklet or map ``node`` into a new map."""
    last = state.exit_node(node) if isinstance(node, nodes.MapEntry) else node
    entry, exit_node = state.add_map(label, ranges, schedule=schedule)
    for edge in list(state.in_edges(node)):
        state.remove_edge(edge)
        if edge.data.is_empty():
            state.add_nedge(edge.src, entry, Memlet())
            state.add_edge(entry, None, node, edge.dst_conn, Memlet())
        else:
            state.add_memlet_path(
                edge.src, entry, node, src_conn=edge.src_conn, dst_conn=edge.dst_conn, memlet=edge.data
            )
    for edge in list(state.out_edges(last)):
        state.remove_edge(edge)
        if edge.data.is_empty():
            state.add_edge(last, edge.src_conn, exit_node, None, Memlet())
            state.add_nedge(exit_node, edge.dst, Memlet())
        else:
            state.add_memlet_path(
                last, exit_node, edge.dst, src_conn=edge.src_conn, dst_conn=edge.dst_conn, memlet=edge.data
            )
    if state.in_degree(node) == 0:
        state.add_nedge(entry, node, Memlet())
    if state.out_degree(last) == 0:
        state.add_nedge(last, exit_node, Memlet())


def is_tile_expansion(node: nodes.Node) -> bool:
    """A block-level tile node already expanded: the first one of a kernel to expand placed the barriers of all
    of them (:meth:`~dace.libraries.tileops.nodes.tile_op.TileOp.expand`)."""
    return isinstance(node, nodes.NestedSDFG) and node.sdfg.name.startswith(TILE_THREADS_MAP)


def is_block_tile_node(node: nodes.Node) -> bool:
    return isinstance(node, TileOp) and node.group is not TileGroup.THREAD


def kernel_nodes(state: SDFGState, kernel: nodes.MapEntry):
    """Every node in the kernel, nested SDFGs included."""
    for node in state.scope_subgraph(kernel, include_entry=False, include_exit=False).nodes():
        yield node, state
        if isinstance(node, nodes.NestedSDFG):
            yield from node.sdfg.all_nodes_recursive()


def threads_needed(node: TileOp, state: SDFGState) -> int:
    """The threads the ``block`` lowering of ``node`` gives work: the group for a collective, else those of its
    layout."""
    if node.block_collective(state, state.sdfg) is not None:
        return node.group_threads()
    return block_layout(node, state).threads


def block_threads(node: TileOp, state: SDFGState) -> int:
    """The threads every thread map of the kernel around the block-level ``node`` ranges over: the most any tile node
    of the kernel needs, since threads that only idle still take the place of other blocks. The first of these maps
    holds the number for the nodes that expand after it."""
    kernel = enclosing_kernel(state.sdfg, state, node)
    if kernel is None:
        return threads_needed(node, state)
    threads = 1
    for inner, inner_state in kernel_nodes(*kernel):
        if isinstance(inner, nodes.MapEntry) and inner.map.label.startswith((TILE_THREADS_MAP, WCR_THREAD_MAP)):
            if inner.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                return int(inner.map.range.num_elements())
        elif is_block_tile_node(inner):
            threads = max(threads, threads_needed(inner, inner_state))
    return threads


@dataclasses.dataclass
class Walk:
    """The program-order walk of the kernels, collecting the barriers they need and, per state, the kernel-level
    nodes that access tiles in the order the walk met them."""

    barriers: dict[BarrierSite, SyncScope] = dataclasses.field(default_factory=dict)
    order: dict[SDFGState, OrderedSet[nodes.Node]] = dataclasses.field(default_factory=dict)
    #: The threads the barriers of the kernel being walked wait for
    scope_of_kernel: SyncScope = SyncScope.BLOCK

    def scope(self, state: SDFGState, kernel: nodes.MapEntry, tokens: Tokens) -> Tokens:
        body = state.scope_subgraph(kernel, include_entry=False, include_exit=False)
        for node in sdutil.dfs_topological_sort(body):
            tokens = self.node(state, node, tokens)
        return tokens

    def region(self, region: AbstractControlFlowRegion, tokens: Tokens) -> Tokens:
        for block in sdutil.dfs_topological_sort(region):
            if isinstance(block, SDFGState):
                for node in sdutil.dfs_topological_sort(block):
                    tokens = self.node(block, node, tokens)
            elif isinstance(block, LoopRegion):
                # The second walk starts from what an iteration leaves for the next
                end = self.region(block, tokens.copy())
                tokens = tokens.merge(self.region(block, tokens.merge(end.shifted(block))))
            elif isinstance(block, ConditionalBlock):
                branches = [self.region(branch, tokens.copy()) for _, branch in block.branches]
                for branch in branches:
                    tokens = tokens.merge(branch)
            elif isinstance(block, ControlFlowRegion):
                tokens = self.region(block, tokens)
        return tokens

    def node(self, state: SDFGState, node: nodes.Node, tokens: Tokens) -> Tokens:
        if isinstance(node, Sync):
            # A barrier already placed settles every token, so walking again places none twice
            self.order.setdefault(state, OrderedSet()).add(kernel_level(state, node))
            return Tokens()
        if isinstance(node, nodes.CodeNode):
            reads, writes = accesses(state, node)
        elif isinstance(node, nodes.AccessNode):
            reads, writes = copies(state, node)
        else:
            return tokens
        if not (reads or writes or isinstance(node, nodes.NestedSDFG)):
            return tokens
        level = kernel_level(state, node)
        self.order.setdefault(state, OrderedSet()).add(level)
        if tokens.conflicts(reads, writes, SymbolResolver().facts_at(state, node)):
            self.barriers[(state, level)] = self.scope_of_kernel
            tokens = Tokens()
        if isinstance(node, nodes.NestedSDFG):
            # Inside, the connectors may hold tiles written by any thread; what it leaves is any thread's
            inner = Tokens(
                [Token(name, None, None) for name in node.in_connectors if is_tile(node.sdfg.arrays[name], True)]
            )
            self.region(node.sdfg, inner)
        tokens.record(reads, writes)
        return tokens


def is_tile(desc: data.Data, connector: bool = False) -> bool:
    """Whether ``desc`` may be a tile the threads of a block share."""
    return (
        isinstance(desc, data.Array)
        and not isinstance(desc, data.View)
        and (desc.transient or connector)
        and desc.storage in (dtypes.StorageType.Register, dtypes.StorageType.Default, dtypes.StorageType.GPU_Shared)
    )


def accesses(state: SDFGState, node: nodes.CodeNode) -> tuple[list[Token], list[Token]]:
    """The tile subsets ``node`` reads and writes, each with the layout it accesses them in. A block-level node
    touches a subset of its output's size in its own layout through a lane-wise connector, anything else any thread."""
    block = is_block_tile_node(node)
    layout = block_layout(node, state) if block else None

    def of(edges, connector) -> list[Token]:
        found = []
        for edge in edges:
            name = edge.data.data
            if name is None or not is_tile(state.sdfg.arrays[name]):
                continue
            lane_wise = (
                block and node.reads_lane_wise(connector(edge)) and edge.data.subset.num_elements() == layout.elements
            )
            found.append(Token(name, edge.data.subset, layout if lane_wise else None))
        return found

    return of(state.in_edges(node), lambda edge: edge.dst_conn), of(state.out_edges(node), lambda edge: edge.src_conn)


def copies(state: SDFGState, node: nodes.AccessNode) -> tuple[list[Token], list[Token]]:
    """The tile subsets the copies into ``node`` read, which any thread of the block may access. What they write
    needs no token: the barrier code generation puts after a copy into shared memory waits for it
    (:class:`~dace.transformation.passes.shared_memory_synchronization.DefaultSharedMemorySync`)."""
    reads = [
        Token(edge.src.data, edge.data.get_src_subset(edge, state), None)
        for edge in state.in_edges(node)
        if isinstance(edge.src, nodes.AccessNode) and not edge.data.is_empty() and is_tile(edge.src.desc(state.sdfg))
    ]
    return reads, []


def kernel_level(state: SDFGState, node: nodes.Node) -> nodes.Node:
    """``node``, or the outermost scope around it inside the kernel that some threads skip: a barrier inside a
    divergent scope deadlocks. Every thread runs every iteration of a sequential map, so a barrier stays inside one,
    unless a thread map (the one-thread map of a write conflict) around it makes only some threads run it."""
    scopes = []
    scope = state.entry_node(node)
    while scope is not None and scope.map.schedule != dtypes.ScheduleType.GPU_Device:
        scopes.append(scope)
        scope = state.entry_node(scope)
    return next((s for s in reversed(scopes) if s.map.schedule != dtypes.ScheduleType.Sequential), node)


def insert_barrier(state: SDFGState, before: list[nodes.Node], after: list[nodes.Node], scope: SyncScope) -> Sync:
    """A barrier of ``scope`` ordered after the nodes ``before`` and before the nodes ``after`` (kernel-level nodes of
    ``state`` in program order): a node merely independent of the one that waits must not slip past the barrier."""
    barrier = Sync("tile_sync", scope=scope)
    state.add_node(barrier)
    for node in OrderedSet(kernel_exit(state, node) for node in before):
        state.add_edge(node, None, barrier, None, Memlet())
    scope = state.entry_node(after[0])
    if scope is not None and state.in_degree(barrier) == 0:
        state.add_edge(scope, None, barrier, None, Memlet())
    for node in after:
        state.add_edge(barrier, None, node, None, Memlet())
    return barrier


def kernel_exit(state: SDFGState, node: nodes.Node) -> nodes.Node:
    """The exit of the outermost scope inside the kernel that ``node`` leaves through, or ``node`` itself."""
    level = kernel_level(state, node)
    return state.exit_node(level) if isinstance(level, nodes.EntryNode) else level
