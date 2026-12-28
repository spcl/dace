# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One reaching-write forwarder: analysis shared by the value-forwarding family.

A read of a transient (or a scalar) whose value comes from ONE reaching write that is a copy, a constant
fill or a same-iteration store reads that write's source instead. The copy and the transient go when nothing
else reads them.
"""

import ast
import copy as copy_module
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, Memlet, data, dtypes, properties, subsets, symbolic
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    block_writes,
    is_written,
)
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.redundant_array import same_extent
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.array_elimination import ArrayElimination
from dace.transformation.passes.canonicalize.guard_values import dominates


@dataclass(frozen=True)
class Copy:
    """The read sees ``src[subset]``: the source array at the mapped index."""

    src: str
    subset: subsets.Range


@dataclass(frozen=True)
class Fill:
    """The read sees a constant: the value a fill wrote."""

    value: str


@dataclass(frozen=True)
class Store:
    """The read sees a tasklet output in the same iteration."""

    tasklet: nodes.Tasklet
    connector: str


Source = Copy | Fill | Store


def wcr_writer(edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge`` carries a write-conflict resolution: a WCR reads its destination, never a plain write."""
    return edge.data is not None and edge.data.wcr is not None


def view_source(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` names a view: forwarding through it would rebind what the view sees."""
    return isinstance(sdfg.arrays.get(name), data.View)


def accesses_of(sdfg: SDFG) -> dict[str, list[tuple[SDFGState, nodes.AccessNode]]]:
    """The access nodes of each container in ``sdfg`` (not in its nested SDFGs), with their states."""
    accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            accesses.setdefault(node.data, []).append((state, node))
    return accesses


def source_written_between(
    source: str, writer_state: SDFGState, accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]]
) -> bool:
    """Whether ``source`` is written in any other state of the writer's SDFG, whose :func:`accesses_of` are given."""
    return any(state is not writer_state and is_written(state, node) for state, node in accesses.get(source, ()))


def nested_symbol_mapping_differs(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether the memlet tree of ``edge`` reaches a nested SDFG."""
    return any(isinstance(leaf.dst, nodes.NestedSDFG) for leaf in state.memlet_tree(edge).leaves())


def reachable_nodes(state: SDFGState, start: nodes.Node, forward: bool = True) -> OrderedSet[nodes.Node]:
    """Every node a path of edges leads to from ``start`` (or, backward, leads from), ``start`` excluded."""
    seen: OrderedSet[nodes.Node] = OrderedSet()
    stack: list[nodes.Node] = [start]
    while stack:
        node = stack.pop()
        neighbours = state.successors(node) if forward else state.predecessors(node)
        for neighbour in neighbours:
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return seen


def writers(state: SDFGState, name: str) -> list[nodes.Node]:
    """The nodes through which ``state`` writes container ``name``: the access nodes it flows into."""
    return [node for node in state.data_nodes() if node.data == name and is_written(state, node)]


def write_points(state: SDFGState, node: nodes.AccessNode) -> list[nodes.Node]:
    """The nodes after which the writes into ``node`` are done. A write that leaves a map is done inside it: reaching
    ``node`` through the map's exit says nothing about its order against the rest of the map body."""
    points: OrderedSet[nodes.Node] = OrderedSet()
    for edge in state.in_edges(node):
        if isinstance(edge.src, nodes.ExitNode) and not edge.data.is_empty():
            points.update(leaf.src for leaf in state.memlet_tree(edge).leaves())
        else:
            points.add(node)
    return list(points)


def block_in(region: ControlFlowRegion, state: SDFGState) -> ControlFlowBlock | None:
    """The block of ``region`` that is or encloses ``state``, or ``None`` when ``state`` lies outside ``region``."""
    block: ControlFlowBlock = state
    while block.parent_graph is not region:
        block = block.parent_graph
        if block is None or isinstance(block, SDFG):
            return None
    return block


def reachable_blocks(start: ControlFlowBlock, step: Any) -> OrderedSet[ControlFlowBlock]:
    """The blocks reachable from ``start`` along ``step``, ``start`` excluded unless cycled."""
    seen: OrderedSet[ControlFlowBlock] = OrderedSet()
    stack: list[ControlFlowBlock] = list(step(start))
    while stack:
        block = stack.pop()
        if block not in seen:
            seen.add(block)
            stack.extend(step(block))
    return seen


def writes_besides(state: SDFGState, name: str) -> bool:
    """Whether ``state`` writes ``name`` anywhere (the copy only reads it)."""
    return any(is_written(state, node) for node in state.data_nodes() if node.data == name)


def assigned_within(block: ControlFlowBlock) -> OrderedSet[str]:
    """The symbols an interstate edge or a loop inside ``block`` binds."""
    names: OrderedSet[str] = OrderedSet()
    if not isinstance(block, AbstractControlFlowRegion):
        return names
    for region in block.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            names.add(region.loop_variable)
        for edge in region.edges():
            names.update(edge.data.assignments)
    return names


def held_copies(state: SDFGState) -> dict[str, str]:
    """The symbol copies ``s = v`` that hold on entry to ``state``: made on its chain of single predecessors."""
    sdfg = state.sdfg
    held: dict[str, str] = {}
    rebound: OrderedSet[str] = OrderedSet()
    block: ControlFlowBlock = state
    while not isinstance(block, SDFG):
        region = block.parent_graph
        incoming = region.in_edges(block)
        if len(incoming) > 1:
            break
        if not incoming and isinstance(region, SDFG):
            break
        if not incoming:
            if isinstance(region, LoopRegion):
                rebound.update(assigned_within(region))
            block = region.parent_graph if isinstance(region.parent_graph, ConditionalBlock) else region
            continue
        assignments = incoming[0].data.assignments
        for name, value in assignments.items():
            text = value.strip()
            copies = text.isidentifier() and text not in sdfg.arrays and text not in assignments
            if copies and name not in rebound and name not in held and text not in rebound:
                held[name] = text
        rebound.update(assignments)
        block = incoming[0].src
        rebound.update(assigned_within(block))
    return held


def held_extent(state: SDFGState, whole: subsets.Range) -> subsets.Range:
    """``whole`` with every symbol that holds a copy of another on entry to ``state`` read as what it copies."""
    held = held_copies(state)
    named = whole.symbols
    repl = {named[name]: symbolic.pystr_to_symbolic(held[name]) for name in named if name in held}
    extent = subsets.Range(list(whole.ranges))
    extent.replace(repl)
    return extent


def fills(state: SDFGState, subset: subsets.Range, desc: data.Data) -> bool:
    """Whether ``subset`` is all of ``desc``, also when ``desc`` names a copy of a symbol on entry to ``state``."""
    whole = subsets.Range.from_array(desc)
    return same_extent(subset, whole) or same_extent(subset, held_extent(state, whole))


def offset_copy_subsets(
    sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet], named: OrderedSet[str]
) -> tuple[subsets.Range, subsets.Range] | None:
    """The source and destination ranges of ``edge`` when it copies an equally shaped range into a transient."""
    src, dst = edge.src, edge.dst
    if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode) or src.data == dst.data:
        return None
    if edge.data.is_empty() or wcr_writer(edge):
        return None
    first, second = sdfg.arrays[src.data], sdfg.arrays[dst.data]
    if not isinstance(second, data.Array) or isinstance(second, data.View) or isinstance(first, data.View):
        return None
    if not second.transient:
        return None
    if first.storage != second.storage or first.dtype != second.dtype:
        return None
    if len(first.shape) != len(second.shape) or dst.data in named:
        return None
    src_subset = edge.data.get_src_subset(edge, state)
    dst_subset = edge.data.get_dst_subset(edge, state)
    if not isinstance(src_subset, subsets.Range) or not isinstance(dst_subset, subsets.Range):
        return None
    if any(step != 1 for begin, end, step in src_subset.ranges) or not fills(state, dst_subset, second):
        return None
    if not same_extent(src_subset.size(), dst_subset.size()):
        return None
    return src_subset, dst_subset


def readers_take_the_source(sdfg: SDFG, uses: Any, laid_out: bool) -> bool:
    """Whether every leaf of the copy's memlet trees can read the source instead of the copy."""
    for state, node in uses:
        for out in state.out_edges(node):
            for leaf in state.memlet_tree(out).leaves():
                end = leaf.dst
                if isinstance(end, nodes.NestedSDFG):
                    return False
                addressed = (
                    (isinstance(end, nodes.LibraryNode) and not isinstance(end, (Gemm, MatMul)))
                    or (isinstance(end, nodes.AccessNode) and isinstance(sdfg.arrays[end.data], data.View))
                    or (isinstance(end, nodes.Tasklet) and symbolic.equal(leaf.data.num_elements(), 1) is not True)
                )
                if addressed and not laid_out:
                    return False
    return True


def source_unwritten_until(
    region: ControlFlowRegion, state: SDFGState, source: str, later: list[ControlFlowBlock]
) -> OrderedSet[ControlFlowBlock] | None:
    """The blocks after the copy's ``state`` when none of them on a path to a reader writes ``source``."""
    if writes_besides(state, source) or any(block_writes(block, source) for block in later):
        return None
    after = reachable_blocks(state, region.successors)
    if state in after:
        return None
    for reader in later:
        if reader not in after:
            return None
        between = OrderedSet(after)
        between.intersection_update(reachable_blocks(reader, region.predecessors))
        if any(block_writes(block, source) for block in between):
            return None
    return after


def offset_rebound(
    region: ControlFlowRegion,
    state: SDFGState,
    after: OrderedSet[ControlFlowBlock],
    readers: list[SDFGState],
    names: OrderedSet[str],
) -> bool:
    """Whether a block run after ``state`` rebinds one of ``names``, or a map in a reader shadows one."""
    if not names:
        return False
    if any(edge.src is state or edge.src in after for edge in region.edges() if names & edge.data.assignments.keys()):
        return True
    for block in after:
        if isinstance(block, SDFGState):
            continue
        if any(names & edge.data.assignments.keys() for edge in block.all_interstate_edges()):
            return True
        if any(
            isinstance(item, LoopRegion) and item.loop_variable in names for item in block.all_control_flow_regions()
        ):
            return True
    return any(
        names & OrderedSet(node.map.params)
        for reader_state in readers
        for node in reader_state.nodes()
        if isinstance(node, nodes.MapEntry)
    )


def offset_forwardable(
    sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet], accesses: dict, named: OrderedSet[str]
) -> list | None:
    """The per-dimension offset ``source - copy`` when ``edge`` is a copy the contract admits, else ``None``."""
    copied = offset_copy_subsets(sdfg, state, edge, named)
    if copied is None:
        return None
    src_subset, dst_subset = copied
    uses = accesses[edge.dst.data]
    if (
        any(node is not edge.dst and is_written(state, node) for st, node in uses for state in [st])
        or state.in_degree(edge.dst) != 1
    ):
        return None
    region: ControlFlowRegion = state.parent_graph
    readers = [st for st, node in uses if node is not edge.dst]
    blocks: OrderedSet[ControlFlowBlock] = OrderedSet()
    for reader in readers:
        found = block_in(region, reader)
        if found is None:
            return None
        blocks.add(found)
    first, second = sdfg.arrays[edge.src.data], sdfg.arrays[edge.dst.data]
    if not readers_take_the_source(
        sdfg, uses, all(symbolic.equal(x, y) is True for x, y in zip(first.strides, second.strides))
    ):
        return None
    after = source_unwritten_until(region, state, edge.src.data, [block for block in blocks if block is not state])
    if after is None:
        return None
    offset = [src[0] - got[0] for src, got in zip(src_subset.ranges, dst_subset.ranges)]
    if offset_rebound(
        region, state, after, readers, OrderedSet(str(sym) for off in offset for sym in off.free_symbols)
    ):
        return None
    return offset


@dataclass
class CopyMap:
    """The copy body and its index map: ``read`` and ``write`` are the copy edges, ``source`` what it copies."""

    read: MultiConnectorEdge[Memlet]
    write: MultiConnectorEdge[Memlet]
    source: nodes.AccessNode
    index: list[Any]
    dims: dict[str, int]
    entry: nodes.MapEntry
    extent: subsets.Range


def copy_identity(tasklet: nodes.Tasklet) -> bool:
    """Whether ``tasklet`` is ``out = in``."""
    if tasklet.language != dtypes.Language.Python or len(tasklet.in_connectors) != 1:
        return False
    stmt = tasklet_assignment(tasklet) if len(tasklet.out_connectors) == 1 else None
    if stmt is None:
        return False
    target, value = stmt.targets[0], stmt.value
    return (
        isinstance(target, ast.Name)
        and isinstance(value, ast.Name)
        and target.id in tasklet.out_connectors
        and value.id in tasklet.in_connectors
    )


def transient_dims(ranges: dict[str, Any], written: subsets.Range, desc: data.Data) -> dict[str, int] | None:
    """Each map parameter's dimension of the transient, when the maps write every element of it once."""
    params, dims = list(ranges), {}
    for dim, (begin, end, step) in enumerate(written.ranges):
        if begin != end:
            return None
        if str(begin) not in params:
            if symbolic.equal(desc.shape[dim], 1) is not True or symbolic.equal(begin, 0) is not True:
                return None
            continue
        low, high, stride = ranges[str(begin)]
        if symbolic.equal(low, 0) is not True or stride != 1 or symbolic.equal(high + 1, desc.shape[dim]) is not True:
            return None
        dims[str(begin)] = dim
    return dims if len(dims) == len(params) else None


def source_index(params: list[str], read: subsets.Range) -> list[Any] | None:
    """Per source dimension, the map parameter it is, or its index expression."""
    index = []
    for begin, end, step in read.ranges:
        if begin != end:
            return None
        index.append(str(begin) if str(begin) in params else symbolic.pystr_to_symbolic(begin))
    return index


def copy_write(sdfg: SDFG, state: SDFGState, node: nodes.AccessNode) -> MultiConnectorEdge[Memlet] | None:
    """The edge into the map exit writing ``node`` through one ``out = in`` tasklet or one-element transient copy."""
    incoming = state.in_edges(node)
    if len(incoming) != 1 or not isinstance(incoming[0].src, nodes.MapExit):
        return None
    leaves = list(state.memlet_tree(incoming[0]).leaves())
    if len(leaves) != 1 or state.in_degree(leaves[0].src) != 1 or state.out_degree(leaves[0].src) != 1:
        return None
    write, body = leaves[0], leaves[0].src
    if isinstance(body, nodes.Tasklet):
        copies = copy_identity(body) and write.data.other_subset is None
    elif isinstance(body, nodes.AccessNode):
        desc = sdfg.arrays[body.data]
        copies = desc.transient and type(desc) in (data.Scalar, data.Array) and desc.total_size == 1
        copies = copies and desc.dtype == sdfg.arrays[node.data].dtype
    else:
        copies = False
    if not copies or write.data.data != node.data or not isinstance(state.in_edges(body)[0].src, nodes.MapEntry):
        return None
    return write


def map_nest(state: SDFGState, inner: nodes.MapEntry) -> list[nodes.MapEntry]:
    """``inner`` and the maps around it, outermost first."""
    entries = [inner]
    while state.entry_node(entries[0]) is not None:
        entries.insert(0, state.entry_node(entries[0]))
    return entries


def copied_from(
    sdfg: SDFG, state: SDFGState, read: MultiConnectorEdge[Memlet], node: nodes.AccessNode
) -> nodes.AccessNode | None:
    """The access node, not a view nor ``node``, that ``read`` takes its element from."""
    source = state.memlet_path(read)[0].src
    if not isinstance(source, nodes.AccessNode) or source.data != read.data.data or source.data == node.data:
        return None
    return None if isinstance(sdfg.arrays[source.data], data.View) else source


def copy_map(sdfg: SDFG, state: SDFGState, node: nodes.AccessNode) -> CopyMap | None:
    """The top-level map nest writing all of ``node`` through one copy body, else ``None``."""
    write = copy_write(sdfg, state, node)
    if write is None:
        return None
    read = state.in_edges(write.src)[0]
    entries = map_nest(state, read.src)
    if [edge.src for edge in state.memlet_path(write)[1:]] != [state.exit_node(entry) for entry in reversed(entries)]:
        return None
    if any(not conn.startswith("IN_") for entry in entries for conn in entry.in_connectors):
        return None
    if any(mem.wcr is not None or mem.dynamic for mem in (read.data, write.data)):
        return None
    source = copied_from(sdfg, state, read, node)
    if source is None or sdfg.arrays[source.data].dtype != sdfg.arrays[node.data].dtype:
        return None
    ranges = {param: rng for entry in entries for param, rng in zip(entry.map.params, entry.map.range)}
    dims = transient_dims(ranges, write.data.get_dst_subset(write, state), sdfg.arrays[node.data])
    index = source_index(list(ranges), read.data.get_src_subset(read, state))
    if dims is None or index is None:
        return None
    extent = subsets.Range.from_array(sdfg.arrays[source.data])
    return CopyMap(read, write, source, index, dims, entries[0], extent)


def scope_end(state: SDFGState, root: MultiConnectorEdge[Memlet]) -> nodes.Node:
    """The node behind which the reads ``root`` leads to are done: the exit of the map it enters, or its reader."""
    return state.exit_node(root.dst) if isinstance(root.dst, nodes.MapEntry) else root.dst


def orders_nothing(state: SDFGState, node: nodes.AccessNode, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge``, an ordering edge out of ``node``, holds nothing back: nothing runs before ``node``."""
    return edge.data.is_empty() and state.in_degree(node) == 0


def element_readers(state: SDFGState, node: nodes.AccessNode, source: str) -> list[MultiConnectorEdge[Memlet]] | None:
    """The edges out of ``node``, when each roots a tree of one-element tasklet reads not writing ``source``. An edge that
    :func:`orders_nothing` is not among them."""
    roots = [edge for edge in state.out_edges(node) if not orders_nothing(state, node, edge)]
    for root in roots:
        if root.data.is_empty() or root.data.data != node.data or root.data.other_subset is not None:
            return None
        for edge in state.memlet_tree(root):
            if not isinstance(edge.dst, (nodes.MapEntry, nodes.Tasklet)) or not isinstance(
                edge.data.subset, subsets.Range
            ):
                return None
        if any(
            symbolic.equal(edge.data.subset.num_elements(), 1) is not True for edge in state.memlet_tree(root).leaves()
        ):
            return None
        if any(edge.data.data == source for edge in state.out_edges(scope_end(state, root))):
            return None
    return roots


def copy_ordered(state: SDFGState, found: CopyMap, roots: list[MultiConnectorEdge[Memlet]]) -> bool:
    """Whether every write of the source in ``state`` lands before the copy reads it or after every reader."""
    before = reachable_nodes(state, found.source, forward=False)
    ends = [scope_end(state, root) for root in roots]
    afters = [reachable_nodes(state, end) | OrderedSet([end]) for end in ends]
    for node in state.data_nodes():
        if node.data != found.source.data or not is_written(state, node) or node in before:
            continue
        if not all(point in after for after in afters for point in write_points(state, node)):
            return False
    return True


def access_nodes_by_state(sdfg: SDFG) -> dict[str, dict[SDFGState, list[nodes.AccessNode]]]:
    """Every access node of ``sdfg``'s own states, by data name and then by state (in state order)."""
    held: dict[str, dict[SDFGState, list[nodes.AccessNode]]] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            held.setdefault(node.data, {}).setdefault(state, []).append(node)
    return held


def state_local(sdfg: SDFG, name: str, by_state: dict[SDFGState, list[nodes.AccessNode]]) -> bool:
    """Whether every access node of ``name`` starts its value in its own state, so no value flows between states."""
    whole = subsets.Range.from_array(sdfg.arrays[name])
    for state, held in by_state.items():
        if len(held) != 1:
            return False
        if not any(
            not edge.data.is_empty()
            and not edge.data.dynamic
            and edge.data.wcr is None
            and same_extent(edge.data.get_dst_subset(edge, state), whole)
            for edge in state.in_edges(held[0])
        ):
            return False
    return True


def mapped(found: CopyMap, inner: subsets.Range, element: bool) -> subsets.Range:
    """``inner`` restated in the source's index space; a gathered dimension of a wider range spans the source."""
    ranges = []
    for dim, index in enumerate(found.index):
        if isinstance(index, str):
            ranges.append(inner.ranges[found.dims[index]])
            continue
        params = {sym: inner.ranges[found.dims[str(sym)]][0] for sym in index.free_symbols if str(sym) in found.dims}
        if params and not element:
            ranges.append(found.extent.ranges[dim])
        else:
            point = index.subs(params, simultaneous=True) if params else index
            ranges.append((point, point, 1))
    return subsets.Range(ranges)


def restated_read(
    cmap: CopyMap, inner: subsets.Range, element: bool, state: SDFGState, node: nodes.Node
) -> subsets.Range:
    """``inner`` restated in the source's index space; gathered dims clamp under facts."""
    restated = mapped(cmap, inner, element)
    if element and any(not isinstance(item, str) for item in cmap.index):
        facts = SymbolResolver().facts_at(state, node)
        restated = subsets.Range(
            [(symbolic.fold_extrema(begin, facts),) * 2 + (1,) for begin, end, step in restated.ranges]
        )
    return restated


def index_rebound(sdfg: SDFG, found: CopyMap) -> bool:
    """Whether an interstate edge or a loop in ``sdfg`` binds a symbol of the index the copy reads its source at."""
    rebound = loop_analysis.assigned_symbols(sdfg)
    used: OrderedSet[str] = OrderedSet(
        str(sym) for item in found.index if not isinstance(item, str) for sym in item.free_symbols
    )
    return bool((used - OrderedSet(found.dims)) & rebound)


def copy_holds(
    sdfg: SDFG,
    state: SDFGState,
    found: CopyMap,
    readers: list[tuple[SDFGState, list[MultiConnectorEdge[Memlet]]]],
) -> bool:
    """Whether each of ``readers``, reads of the copy in other states, still finds in the source what ``state`` copied:
    the copy runs before it on every path, and no write of the source lands in between. A write behind the readers does
    no harm (fv3_xppm updates ``q`` after the last read of its slices)."""
    source = found.source.data
    if not any(is_written(st, node) for st in sdfg.states() for node in st.data_nodes() if node.data == source):
        return True
    before = reachable_nodes(state, found.source, forward=False)
    if any(node.data == source and is_written(state, node) and node not in before for node in state.data_nodes()):
        return False
    region = state.parent_graph
    after = reachable_blocks(state, region.successors)
    if state in after:
        return False
    for reader, roots in readers:
        block = block_in(region, reader)
        if block is None or block not in after or not dominates(state, block):
            return False
        between = after & reachable_blocks(block, region.predecessors)
        if any(block_writes(other, source) for other in between):
            return False
        if block is not reader and block_writes(block, source):
            return False
        # In the state of the readers every write comes behind all of them
        followers = [reachable_nodes(reader, scope_end(reader, root)) for root in roots]
        written = [node for node in reader.data_nodes() if node.data == source and is_written(reader, node)]
        if not all(node in behind for node in written for behind in followers):
            return False
    return True


def constant_fill_of(state: SDFGState, access: nodes.AccessNode) -> tuple[FillLibraryNode, Memlet] | None:
    """The constant fill that is the only writer of ``access`` in ``state``, with the memlet it writes."""
    writes = data_in_edges(state, access)
    if len(writes) != 1 or not isinstance(writes[0].src, FillLibraryNode) or wcr_writer(writes[0]):
        return None
    fill = writes[0].src
    if fill.value_edge(state) is not None:
        return None
    return fill, writes[0].data


def fill_match(
    sdfg: SDFG, state: SDFGState, access: nodes.AccessNode
) -> list[tuple[MultiConnectorEdge[Memlet], FillLibraryNode]]:
    """Every copy out of the filled ``access`` that a fill of the destination could replace."""
    found = constant_fill_of(state, access)
    if found is None:
        return []
    fill, filled = found
    matches: list[tuple[MultiConnectorEdge[Memlet], FillLibraryNode]] = []
    for edge in state.out_edges(access):
        if wcr_writer(edge) or edge.data.is_empty():
            continue
        dst = edge.dst
        if not isinstance(dst, nodes.AccessNode) or dst.data == access.data:
            continue
        if view_source(sdfg, dst.data):
            continue
        if sdfg.arrays[dst.data].dtype != sdfg.arrays[access.data].dtype:
            continue
        src_subset = edge.data.get_src_subset(edge, state)
        dst_subset = edge.data.get_dst_subset(edge, state)
        src_subset = src_subset if src_subset is not None else dst_subset
        dst_subset = dst_subset if dst_subset is not None else src_subset
        if src_subset is None or dst_subset is None:
            continue
        if src_subset.num_elements() != dst_subset.num_elements():
            continue
        if not filled.subset.covers_precise(src_subset, sdfg.facts()):
            continue
        matches.append((edge, fill))
    return matches


def in_same_scope(state: SDFGState, node: nodes.Node, other: nodes.Node) -> bool:
    """Whether ``node`` and ``other`` sit under the same map entry (or both at the top)."""
    return state.entry_node(node) is state.entry_node(other)


def loop_body_states(sdfg: SDFG) -> dict[SDFGState, list[str]]:
    """Every state inside a loop, mapped to the iteration variables of the loops enclosing it."""
    found: dict[SDFGState, list[str]] = {}
    for region in sdfg.all_control_flow_regions(recursive=True):
        if not isinstance(region, LoopRegion) or not region.loop_variable:
            continue
        for state in region.states():
            found.setdefault(state, []).append(region.loop_variable)
    return found


def forwardable_store(
    state: SDFGState, node: nodes.AccessNode, loop_variables: list[str]
) -> tuple[Any, list[Any], subsets.Range] | None:
    """Match a store on ``node`` that the same state reads back at the same element."""
    sdfg = state.sdfg
    desc = sdfg.arrays.get(node.data)
    if desc is None or isinstance(desc, data.View) or not isinstance(desc, data.Array):
        return None
    if desc.may_alias:
        return None
    in_edges = state.in_edges(node)
    out_edges = state.out_edges(node)
    if len(in_edges) != 1 or not out_edges:
        return None
    if any(other is not node and other.data == node.data for other in state.data_nodes()):
        return None
    write = in_edges[0]
    if write.data is None or wcr_writer(write) or write.data.dynamic:
        return None
    if not isinstance(write.src, (nodes.Tasklet, nodes.AccessNode)) or not in_same_scope(state, node, write.src):
        return None
    write_subset = write.data.get_dst_subset(write, state)
    if not isinstance(write_subset, subsets.Range) or write_subset.num_elements() != 1:
        return None
    if not any(var in {str(sym) for sym in write_subset.free_symbols} for var in loop_variables):
        return None
    for read in out_edges:
        if read.data is None or wcr_writer(read) or read.data.dynamic:
            return None
        if not isinstance(read.dst, (nodes.Tasklet, nodes.AccessNode)) or not in_same_scope(state, node, read.dst):
            return None
        if read.data.get_src_subset(read, state) != write_subset:
            return None
    return write, out_edges, write_subset


@dataclass
class CopyBack:
    """``map_exit -> transient -> target``: the map's writes of ``transient`` placed in ``target[subset]``."""

    map_exit: nodes.MapExit
    transient: nodes.AccessNode
    copy_edge: MultiConnectorEdge[Memlet]
    kept: list[int]
    origin: list[symbolic.SymbolicType]


def same_index(first: subsets.Range, second: subsets.Range) -> bool:
    """Whether ``first`` and ``second`` are the same single element."""
    if first.dims() != second.dims():
        return False
    return all(
        symbolic.simplify(symbolic.pystr_to_symbolic(begin) - symbolic.pystr_to_symbolic(other)) == 0
        for (begin, end, step), (other, other_end, other_step) in zip(first.ranges, second.ranges)
        for begin, other in ((begin, other), (end, other_end), (begin, other))
    )


def placed(write: subsets.Range, subset: subsets.Range, found: CopyBack) -> subsets.Range:
    """The element of the target a write of the transient at ``write`` lands on."""
    begins = [begin for begin, end, step in subset.ranges]
    for dim, origin, (begin, end, step) in zip(found.kept, found.origin, write.ranges):
        begins[dim] = begins[dim] + begin - origin
    return subsets.Range([(begin, begin, 1) for begin in begins])


def write_and_copy(
    state: SDFGState, transient: nodes.AccessNode
) -> tuple[MultiConnectorEdge[Memlet], MultiConnectorEdge[Memlet]] | None:
    """The one write into ``transient`` and the one copy out of it; ordering edges carry no data."""
    writes = data_in_edges(state, transient)
    copies = data_out_edges(state, transient)
    return (writes[0], copies[0]) if len(writes) == 1 and len(copies) == 1 else None


def ordering_moves(state: SDFGState, found: CopyBack) -> bool:
    """Whether what ran before the transient can run before the map, and what waited for it can wait for the target."""
    entry = state.entry_node(found.map_exit)
    return sdutil.ordering_can_move(state, found.transient, entry, found.copy_edge.dst)


def copy_back_match(state: SDFGState, sdfg: SDFG, transient: nodes.AccessNode, uses: Counter[str]) -> CopyBack | None:
    """The copy-back ``transient`` closes, or ``None``."""
    desc = sdfg.arrays[transient.data]
    if not desc.transient or isinstance(desc, data.View):
        return None
    edges = write_and_copy(state, transient)
    if edges is None:
        return None
    write, copy_edge = edges
    map_exit, target = write.src, copy_edge.dst
    if not isinstance(map_exit, nodes.MapExit) or not isinstance(target, nodes.AccessNode):
        return None
    if desc.dtype != sdfg.arrays[target.data].dtype:
        return None  # the copy converts
    if write.src_conn is None or not write.src_conn.startswith("OUT_"):
        return None
    if target.data == transient.data or isinstance(sdfg.arrays[target.data], data.View) or wcr_writer(copy_edge):
        return None
    if uses[transient.data] != 1:
        return None
    whole = copy_edge.data.get_src_subset(copy_edge, state)
    subset = copy_edge.data.get_dst_subset(copy_edge, state)
    if not isinstance(whole, subsets.Range) or not isinstance(subset, subsets.Range):
        return None
    if any(step != 1 for begin, end, step in (*whole.ranges, *subset.ranges)):
        return None
    if not whole.covers(write.data.get_dst_subset(write, state), sdfg.facts()):
        return None
    kept = [dim for dim, (begin, end, step) in enumerate(subset.ranges) if symbolic.pystr_to_symbolic(end - begin) != 0]
    if len(kept) != len(desc.shape):
        return None
    return CopyBack(map_exit, transient, copy_edge, kept, [begin for begin, end, step in whole.ranges])


def copy_in_place(state: SDFGState, found: CopyBack) -> bool:
    """Whether every element the map writes is read, if at all, only by the iteration writing it."""
    target = found.copy_edge.dst
    subset = found.copy_edge.data.get_dst_subset(found.copy_edge, state)
    entry = state.entry_node(found.map_exit)
    (value,) = data_in_edges(state, found.transient)
    writes = [edge for edge in state.in_edges(found.map_exit) if edge.dst_conn == "IN_" + value.src_conn[4:]]
    if len(writes) != 1 or writes[0].data.is_empty() or wcr_writer(writes[0]):
        return False
    write = writes[0].data.get_dst_subset(writes[0], state)
    if not isinstance(write, subsets.Range) or write.num_elements() != 1:
        return False
    element = placed(write, subset, found)
    facts = state.sdfg.facts()
    ahead = reachable_nodes(state, writes[0].src, forward=False)
    ahead.add(writes[0].src)
    for edge in state.in_edges(entry):
        if not edge.data.is_empty() and isinstance(state.sdfg.arrays[edge.data.data], data.View):
            return False
        if edge.data.is_empty() or edge.data.data != target.data:
            continue
        for leaf in state.memlet_tree(edge).leaves():
            read = leaf.data.get_src_subset(leaf, state)
            if not isinstance(read, subsets.Range):
                return False
            if same_index(read, element):
                if leaf.dst not in ahead:
                    return False
            elif subsets.intersects(read, subset, facts) is not symbolic.Truth.FALSE:
                return False
    inner = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    return not any(isinstance(node, nodes.AccessNode) and node.data == target.data for node in inner.nodes())


def restatable(state: SDFGState, found: CopyBack) -> bool:
    """Whether a nested writer's connector can be restated as the target without breaking a deeper binding."""
    (value,) = data_in_edges(state, found.transient)
    for edge in state.in_edges(found.map_exit):
        if edge.dst_conn != "IN_" + value.src_conn[4:] or not isinstance(edge.src, nodes.NestedSDFG):
            continue
        for inner in edge.src.sdfg.states():
            for use in inner.edges():
                if use.data.data == edge.src_conn and nodes.NestedSDFG in (type(use.src), type(use.dst)):
                    return False
    return True


def view_keeps_a_data_binding(state: SDFGState, view: nodes.AccessNode, dropped: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``view`` binds data through some edge other than ``dropped``."""
    for edge in state.in_edges(view):
        if (
            edge is not dropped
            and not edge.data.is_empty()
            and isinstance(state.memlet_path(edge)[0].src, nodes.AccessNode)
        ):
            return True
    for edge in state.out_edges(view):
        if (
            edge is not dropped
            and not edge.data.is_empty()
            and isinstance(state.memlet_path(edge)[-1].dst, nodes.AccessNode)
        ):
            return True
    return False


def consumer_end(state: SDFGState, consumer: nodes.Node) -> nodes.Node:
    """The node after which ``consumer`` has read the scalar: a tasklet itself, a scope its exit."""
    return state.exit_node(consumer) if isinstance(consumer, nodes.EntryNode) else consumer


def read_by_tasklets(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether the element ``edge`` hands on reaches tasklets only (a nested SDFG needs the whole container)."""
    return all(isinstance(leaf.dst, nodes.Tasklet) for leaf in state.memlet_tree(edge).leaves())


def reads_in_place(sdfg: SDFG, state: SDFGState, consumer: nodes.Node, storage: dtypes.StorageType) -> bool:
    """Whether ``consumer`` runs where a container of ``storage`` is addressable (no host-device transfer)."""
    on_device = is_devicelevel_gpu(sdfg, state, consumer) or (
        isinstance(consumer, nodes.EntryNode) and consumer.schedule in dtypes.GPU_SCHEDULES
    )
    if storage in (dtypes.StorageType.Register, dtypes.StorageType.CPU_Pinned):
        return True
    return (storage in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES) == on_device


def writes_apart(
    state: SDFGState,
    node: nodes.Node,
    name: str,
    read: subsets.Subset,
    resolver: SymbolResolver,
    done: OrderedSet[nodes.Node],
) -> bool:
    """Whether everything ``node`` writes of ``name`` provably lies apart from ``read`` under the facts at ``state``."""
    if not isinstance(node, nodes.Tasklet):
        return False
    facts = resolver.facts_at(state)
    for writer in [node, *reachable_nodes(state, node)]:
        if writer in done or isinstance(writer, (nodes.AccessNode, nodes.EntryNode, nodes.ExitNode)):
            continue
        if not isinstance(writer, nodes.Tasklet):
            return False
        for edge in state.out_edges(writer):
            if edge.data.is_empty():
                continue
            written = state.memlet_path(edge)[-1].dst
            if not isinstance(written, nodes.AccessNode) or written.data != name:
                continue
            target = edge.data.dst_subset if edge.data.data != name else edge.data.subset
            if target is None or subsets.intersects(read, target, facts) != symbolic.Truth.FALSE:
                return False
    return True


def written_apart(state: SDFGState, writer: nodes.Node, read: subsets.Subset | None, resolver: SymbolResolver) -> bool:
    """Whether every write into ``writer`` lies provably apart from ``read`` under the facts at ``state``."""
    if read is None or resolver is None or not isinstance(writer, nodes.AccessNode):
        return False
    facts = resolver.facts_at(state)
    edges = [edge for edge in state.in_edges(writer) if not edge.data.is_empty()]
    return bool(edges) and all(
        (target := edge.data.get_dst_subset(edge, state)) is not None
        and subsets.intersects(read, target, facts) == symbolic.Truth.FALSE
        for edge in edges
    )


def written_apart_beside(
    state: SDFGState,
    writer: nodes.AccessNode,
    reader: nodes.AccessNode,
    read: subsets.Subset | None,
    resolver: SymbolResolver | None,
) -> bool:
    """Whether every write into ``writer`` is made in the map scope of ``reader``, provably apart from ``read`` in the
    same iteration. Other iterations are independent of this one, wherever in the body the read happens."""
    scope = state.entry_node(reader)
    if scope is None or read is None or resolver is None:
        return False
    facts = resolver.facts_in_scope(state, scope)
    return all(
        state.entry_node(leaf.src) is scope
        and (target := leaf.data.get_dst_subset(leaf, state)) is not None
        and subsets.intersects(read, target, facts) == symbolic.Truth.FALSE
        for edge in state.in_edges(writer)
        if not edge.data.is_empty()
        for leaf in state.memlet_tree(edge).leaves()
    )


def source_stable_for_consumers(
    state: SDFGState,
    copy_edge: MultiConnectorEdge[Memlet],
    root: nodes.AccessNode,
    source: data.Data,
    consumers: list[MultiConnectorEdge[Memlet]],
    subset: subsets.Subset | None = None,
    resolver: SymbolResolver | None = None,
) -> bool:
    """Whether every write of the copy's source lands before the copy or after all its consumers."""
    before = reachable_nodes(state, copy_edge.src, forward=False)
    before.add(copy_edge.src)
    after = None
    for consumer in consumers:
        end = consumer_end(state, consumer.dst)
        behind = reachable_nodes(state, end) | OrderedSet([end])
        after = behind if after is None else after & behind
    viewed = sdutil.get_last_view_node(state, root).data if isinstance(source, data.View) else root.data
    if any(
        writer not in before
        and not all(point in after for point in write_points(state, writer))
        and not written_apart(state, writer, subset, resolver)
        and not written_apart_beside(state, writer, copy_edge.dst, subset, resolver)
        for writer in writers(state, viewed)
    ):
        return False
    ends = [consumer_end(state, edge.dst) for edge in consumers if isinstance(edge.dst, nodes.EntryNode)]
    return not any(edge.data.data in (root.data, viewed) for end in ends for edge in state.out_edges(end))


def foldable_scalar_read(
    sdfg: SDFG,
    state: SDFGState,
    copy_edge: MultiConnectorEdge[Memlet],
    counts: dict[str, int],
    scopes: bool = False,
    resolver: SymbolResolver | None = None,
) -> Memlet | None:
    """The direct read of the source element if the scalar copy ``copy_edge`` may fold, else ``None``."""
    scalar = copy_edge.dst
    desc = sdfg.arrays[scalar.data]
    if not (isinstance(desc, data.Scalar) and desc.transient and counts.get(scalar.data) == 1):
        return None
    if state.in_degree(scalar) != 1 or wcr_writer(copy_edge) or copy_edge.data.is_empty():
        return None
    ordered = [edge for edge in state.out_edges(scalar) if edge.data.is_empty()]
    consumers = [edge for edge in state.out_edges(scalar) if not edge.data.is_empty()]
    kinds = (nodes.Tasklet, nodes.EntryNode) if scopes else nodes.Tasklet
    if not consumers or not all(isinstance(edge.dst, kinds) and read_by_tasklets(state, edge) for edge in consumers):
        return None
    root = state.memlet_path(copy_edge)[0].src
    if not isinstance(root, nodes.AccessNode) or root.data == scalar.data:
        return None
    source = sdfg.arrays[root.data]
    if isinstance(source, (data.Scalar, data.Stream)) or source.dtype != desc.dtype:
        return None
    if not all(reads_in_place(sdfg, state, edge.dst, source.storage) for edge in consumers):
        return None
    if isinstance(source, data.View) and not view_keeps_a_data_binding(state, root, copy_edge):
        return None
    subset = copy_edge.data.subset if copy_edge.data.data == root.data else copy_edge.data.other_subset
    if subset is None or symbolic.equal(subset.num_elements(), 1) is not True:
        return None
    local_resolver = resolver or SymbolResolver()
    done = reachable_nodes(state, consumer_end(state, consumers[0].dst))
    for consumer in consumers[1:]:
        done.intersection_update(reachable_nodes(state, consumer_end(state, consumer.dst)))
    done.update([edge.dst for edge in consumers])
    if not all(writes_apart(state, edge.dst, root.data, subset, local_resolver, done) for edge in ordered):
        return None
    if not source_stable_for_consumers(state, copy_edge, root, source, consumers, subset, local_resolver):
        return None
    return Memlet(data=root.data, subset=subset)


def scalar_write_subset(copy_edge: MultiConnectorEdge[Memlet]) -> Any | None:
    """The subset of the destination array a scalar-to-array copy edge writes."""
    if copy_edge.data.data == copy_edge.dst.data:
        return copy_edge.data.subset
    return copy_edge.data.other_subset


def element_copy_target(sdfg: SDFG, state: SDFGState, scalar: nodes.AccessNode) -> MultiConnectorEdge[Memlet] | None:
    """The one edge out of ``scalar``, if it copies the scalar into one element of an array of its type."""
    if state.out_degree(scalar) != 1:
        return None
    target = state.out_edges(scalar)[0]
    if not isinstance(target.dst, nodes.AccessNode) or wcr_writer(target) or target.data.is_empty():
        return None
    array = sdfg.arrays[target.dst.data]
    if isinstance(array, (data.Scalar, data.Stream)) or array.dtype != sdfg.arrays[scalar.data].dtype:
        return None
    if isinstance(array, data.View) and not view_keeps_a_data_binding(state, target.dst, target):
        return None
    subset = scalar_write_subset(target)
    if subset is None or symbolic.equal(subset.num_elements(), 1) is not True:
        return None
    return target


def touches_apart(
    state: SDFGState, node: nodes.AccessNode, other: subsets.Subset | None, resolver: SymbolResolver
) -> bool:
    """Whether every element ``node`` touches provably lies apart from ``other`` under the facts at ``state``."""
    if other is None:
        return False
    facts = resolver.facts_at(state)
    edges = [edge for edge in [*state.in_edges(node), *state.out_edges(node)] if not edge.data.is_empty()]
    for edge in edges:
        touched = edge.data.get_dst_subset(edge, state) if edge.dst is node else edge.data.get_src_subset(edge, state)
        if touched is None or subsets.intersects(other, touched, facts) != symbolic.Truth.FALSE:
            return False
    return True


def foldable_scalar_write(
    sdfg: SDFG,
    state: SDFGState,
    produce: MultiConnectorEdge[Memlet],
    counts: dict[str, int],
    resolver: SymbolResolver | None = None,
) -> MultiConnectorEdge[Memlet] | None:
    """The copy edge out of the result scalar ``produce`` fills, if the scalar may fold away."""
    scalar = produce.dst
    desc = sdfg.arrays[scalar.data]
    if not (isinstance(desc, data.Scalar) and desc.transient and counts.get(scalar.data) == 1):
        return None
    if not isinstance(produce.src, nodes.Tasklet) or state.in_degree(scalar) != 1 or wcr_writer(produce):
        return None
    target = element_copy_target(sdfg, state, scalar)
    if target is None:
        return None
    before = reachable_nodes(state, produce.src, forward=False)
    after = reachable_nodes(state, target.dst)
    accessors = [node for node in state.data_nodes() if node.data == target.dst.data and node is not target.dst]
    written = scalar_write_subset(target)
    local_resolver = resolver or SymbolResolver()
    if any(
        node not in before and node not in after and not touches_apart(state, node, written, local_resolver)
        for node in accessors
    ):
        return None
    return target


def reads_in_a_later_state(
    sdfg: SDFG, state: SDFGState, copy_edge: MultiConnectorEdge[Memlet], accesses: dict[str, list[Any]]
) -> tuple[Copy, list[MultiConnectorEdge[Memlet]]] | None:
    """``s = a[c]`` in ``state`` and the reads of ``s``, all by tasklets of one other state outside of loops, if that
    state alone writes ``a``, behind all of them: they read ``a[c]`` itself. ``c`` is constant."""
    root, scalar = copy_edge.src, copy_edge.dst
    if not isinstance(root, nodes.AccessNode) or state.in_degree(root) != 0 or state.degree(scalar) != 1:
        return None
    source, desc = sdfg.arrays[root.data], sdfg.arrays[scalar.data]
    subset = copy_edge.data.get_src_subset(copy_edge, state)
    if type(source) is not data.Array or source.dtype != desc.dtype or not desc.transient:
        return None
    if wcr_writer(copy_edge) or not isinstance(subset, subsets.Range) or subset.free_symbols:
        return None
    others = [(later, node) for later, node in accesses[scalar.data] if node is not scalar]
    if len(others) != 1 or subset.num_elements() != 1:
        return None
    later, node = others[0]
    if later is state or later.in_degree(node) != 0 or loop_analysis.enclosing_loops(later):
        return None
    reads = later.out_edges(node)
    if any(edge.data.is_empty() or not isinstance(edge.dst, nodes.Tasklet) for edge in reads):
        return None
    if not all(reads_in_place(sdfg, later, edge.dst, source.storage) for edge in reads):
        return None
    behind = None
    for edge in reads:
        after = reachable_nodes(later, edge.dst) | OrderedSet([edge.dst])
        behind = after if behind is None else behind & after
    for writer_state, writer in accesses[root.data]:
        if is_written(writer_state, writer) and (
            writer_state is not later or not all(point in behind for point in write_points(later, writer))
        ):
            return None
    return Copy(src=root.data, subset=subset), reads


def next_state(state: SDFGState) -> SDFGState | None:
    """The state ``state`` always passes to, with nothing assigned between, when it is that state's only entry."""
    graph = state.parent_graph
    leaving = graph.out_edges(state)
    if len(leaving) != 1 or not leaving[0].data.is_unconditional() or leaving[0].data.assignments:
        return None
    following = leaving[0].dst
    if not isinstance(following, SDFGState) or graph.in_degree(following) != 1:
        return None
    return following


def foldable_call_result(
    sdfg: SDFG, state: SDFGState, produce: MultiConnectorEdge[Memlet], counts: dict[str, int]
) -> tuple[SDFGState, MultiConnectorEdge[Memlet]] | None:
    """The next state and its copy of the result scalar a library node fills, if the node may write in place."""
    scalar = produce.dst
    desc = sdfg.arrays[scalar.data]
    if not (isinstance(desc, data.Scalar) and desc.transient and counts.get(scalar.data) == 2):
        return None
    call = produce.src
    if not isinstance(call, nodes.LibraryNode) or wcr_writer(produce):
        return None
    if state.in_degree(scalar) != 1 or state.out_degree(scalar) != 0:
        return None
    following = next_state(state)
    if following is None:
        return None
    copies = [node for node in following.data_nodes() if node.data == scalar.data]
    if len(copies) != 1 or following.in_degree(copies[0]) != 0:
        return None
    target = element_copy_target(sdfg, following, copies[0])
    if target is None:
        return None
    name = target.dst.data
    if call.operand_dims(produce.src_conn, scalar_write_subset(target), sdfg.arrays[name], desc, state=state) is None:
        return None
    after = reachable_nodes(following, target.dst)
    if any(node.data == name for node in state.data_nodes()):
        return None
    if any(node.data == name and node is not target.dst and node not in after for node in following.data_nodes()):
        return None
    return following, target


def scalar_counts(sdfg: SDFG) -> dict[str, int]:
    """Access-node uses per container, plus one for every name control flow reads (it hides a use)."""
    counts: dict[str, int] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            counts[node.data] = counts.get(node.data, 0) + 1
    for name in loop_analysis.control_reads(sdfg) & counts.keys():
        counts[name] += 1
    return counts


def range_read(state: SDFGState, read: MultiConnectorEdge[Memlet]) -> subsets.Range | None:
    """The range ``read`` takes from the container of its access node, or ``None`` if its memlet does not say: a memlet
    named after the container it writes has that one's range as its ``subset``."""
    if read.data.data == read.src.data:
        taken = read.data.subset
    elif isinstance(read.dst, nodes.AccessNode):
        taken = read.data.get_src_subset(read, state)
        written = read.data.subset
        if taken is None and written is not None and written.dims() == len(state.sdfg.arrays[read.src.data].shape):
            # Code generation starts a range that is not stated at the container's first element
            taken = written.offset_new(written, True)
    else:
        return None
    return taken if isinstance(taken, subsets.Range) else None


def reaching_writes(
    sdfg: SDFG, scopes: bool = True, fill_only: bool = False
) -> dict[MultiConnectorEdge[Memlet], Source]:
    """Return every read with ONE reaching write that is a copy, a constant fill or a same-iteration store.

    Reads without a unique source are absent. Reads only; never rewrites.

    :param scopes: also fold a read copy into the scopes it feeds.
    :param fill_only: forward copies of constant fills only.
    """
    found: dict[MultiConnectorEdge[Memlet], Source] = {}
    for owner in sdfg.all_sdfgs_recursive():
        named = loop_analysis.control_reads(owner)
        accesses = accesses_of(owner)
        # Offset copies: each read of the copy at the shifted index reads the source.
        if not fill_only:
            for state in owner.states():
                for edge in list(state.edges()):
                    offset = offset_forwardable(owner, state, edge, accesses, named)
                    if offset is None:
                        continue
                    if wcr_writer(edge) or view_source(owner, edge.src.data):
                        continue
                    if source_written_between(edge.src.data, state, accesses):
                        continue
                    uses = accesses.get(edge.dst.data, [])
                    for reader_state, reader_node in uses:
                        if reader_node is edge.dst:
                            continue
                        for out in reader_state.out_edges(reader_node):
                            if out.data.is_empty() or nested_symbol_mapping_differs(reader_state, out):
                                continue
                            base = range_read(reader_state, out)
                            if base is None:
                                continue
                            shifted = copy_module.deepcopy(base)
                            shifted.offset(offset, False)
                            found[out] = Copy(src=edge.src.data, subset=shifted)
                    # Readers in the copy's own state hang off the source node after the rewrite.
                    for out in state.out_edges(edge.dst):
                        if out.data.is_empty() or nested_symbol_mapping_differs(state, out):
                            continue
                        base = range_read(state, out)
                        if base is None:
                            continue
                        shifted = copy_module.deepcopy(base)
                        shifted.offset(offset, False)
                        found[out] = Copy(src=edge.src.data, subset=shifted)
        # Copy maps: each one-element reader of the transient reads the source at the mapped index.
        held = access_nodes_by_state(owner)
        candidates = [
            name
            for name, desc in owner.arrays.items()
            if desc.transient and type(desc) is data.Array and name not in named
        ]
        if fill_only:
            candidates = []
        for name in candidates:
            by_state = held.get(name, {})
            if state_local(owner, name, by_state):
                states = list(by_state)
                for state in states:
                    node = next((item for item in state.data_nodes() if item.data == name), None)
                    if node is None:
                        continue
                    cmap = copy_map(owner, state, node)
                    if cmap is None:
                        continue
                    if wcr_writer(cmap.read) or wcr_writer(cmap.write):
                        continue
                    if view_source(owner, cmap.source.data):
                        continue
                    roots = element_readers(state, node, cmap.source.data)
                    if roots is None or not copy_ordered(state, cmap, roots):
                        continue
                    if source_written_between(cmap.source.data, state, accesses):
                        continue
                    for root in roots:
                        if nested_symbol_mapping_differs(state, root):
                            continue
                        for tree_edge in state.memlet_tree(root):
                            element = isinstance(tree_edge.dst, nodes.Tasklet)
                            found[tree_edge] = Copy(
                                src=cmap.source.data,
                                subset=restated_read(cmap, tree_edge.data.subset, element, state, tree_edge.dst),
                            )
            else:
                writers = [
                    (st, node) for st, held_nodes in by_state.items() for node in held_nodes if is_written(st, node)
                ]
                if len(writers) != 1 or len(by_state[writers[0][0]]) != 1:
                    continue
                state, node = writers[0]
                if not owner.arrays[name].lifetime.is_automatic:
                    continue
                cmap = copy_map(owner, state, node)
                if cmap is None or index_rebound(owner, cmap):
                    continue
                if wcr_writer(cmap.read) or wcr_writer(cmap.write):
                    continue
                if view_source(owner, cmap.source.data):
                    continue
                roots = element_readers(state, node, cmap.source.data)
                others = [
                    (st, item, element_readers(st, item, cmap.source.data))
                    for st, items in by_state.items()
                    for item in items
                ]
                others = [other for other in others if other[0] is not state]
                if roots is None or any(entry[2] is None for entry in others) or not copy_ordered(state, cmap, roots):
                    continue
                if not copy_holds(owner, state, cmap, [(st, reads) for st, item, reads in others]):
                    continue
                for root in roots:
                    if nested_symbol_mapping_differs(state, root):
                        continue
                    for tree_edge in state.memlet_tree(root):
                        element = isinstance(tree_edge.dst, nodes.Tasklet)
                        found[tree_edge] = Copy(
                            src=cmap.source.data,
                            subset=restated_read(cmap, tree_edge.data.subset, element, state, tree_edge.dst),
                        )
                for other_state, other_node, other_roots in others:
                    for root in other_roots:
                        if nested_symbol_mapping_differs(other_state, root):
                            continue
                        for tree_edge in other_state.memlet_tree(root):
                            element = isinstance(tree_edge.dst, nodes.Tasklet)
                            found[tree_edge] = Copy(
                                src=cmap.source.data,
                                subset=restated_read(cmap, tree_edge.data.subset, element, other_state, tree_edge.dst),
                            )
        # Constant fills: each copy out of the filled array reads the constant.
        for state in owner.states():
            for access in state.data_nodes():
                for copy_edge, fill in fill_match(owner, state, access):
                    if wcr_writer(copy_edge) or nested_symbol_mapping_differs(state, copy_edge):
                        continue
                    found[copy_edge] = Fill(value=str(fill.value))
        resolver = SymbolResolver()
        # Same-iteration stores: each read of the stored element reads the tasklet output.
        for state, loop_variables in ({} if fill_only else loop_body_states(owner)).items():
            for node in list(state.data_nodes()):
                match = forwardable_store(state, node, loop_variables)
                if match is None:
                    continue
                write, reads, write_subset = match
                if isinstance(write.src, nodes.Tasklet):
                    for read in reads:
                        if nested_symbol_mapping_differs(state, read):
                            continue
                        found[read] = Store(tasklet=write.src, connector=write.src_conn)
                    continue
                if source_written_between(node.data, state, accesses):
                    continue
                if owner.arrays[write.src.data].dtype != owner.arrays[node.data].dtype:
                    continue  # the store converts
                # The read sees the element the store took from its source, not where the store put it
                source_subset = write.data.get_src_subset(write, state)
                if not isinstance(source_subset, subsets.Range):
                    continue
                source = owner.arrays[write.src.data]
                if not source_stable_for_consumers(state, write, write.src, source, reads, source_subset, resolver):
                    continue
                for read in reads:
                    if nested_symbol_mapping_differs(state, read):
                        continue
                    found[read] = Copy(src=write.src.data, subset=copy_module.deepcopy(source_subset))
        # Copy-backs: the copy into the original array reads the transient the map filled.
        back_uses = Counter() if fill_only else uses_of(owner)
        for state in [] if fill_only else owner.states():
            for transient in list(state.data_nodes()):
                if transient not in state.nodes():
                    continue
                back = copy_back_match(state, owner, transient, back_uses)
                if back is None:
                    continue
                if wcr_writer(back.copy_edge) or nested_symbol_mapping_differs(state, back.copy_edge):
                    continue
                if view_source(owner, back.copy_edge.dst.data):
                    continue
                if not copy_in_place(state, back) or not restatable(state, back) or not ordering_moves(state, back):
                    continue
                subset = back.copy_edge.data.get_dst_subset(back.copy_edge, state)
                if not isinstance(subset, subsets.Range):
                    continue
                found[back.copy_edge] = Copy(src=back.copy_edge.dst.data, subset=copy_module.deepcopy(subset))
        # Scalar copies: reads fold to the source element, results to the producing tasklet.
        counts = scalar_counts(owner)
        for state in [] if fill_only else owner.states():
            for copy_edge in [edge for edge in state.edges() if isinstance(edge.dst, nodes.AccessNode)]:
                if not isinstance(owner.arrays.get(copy_edge.dst.data), data.Scalar):
                    continue
                read = foldable_scalar_read(owner, state, copy_edge, counts, scopes, resolver)
                if read is not None:
                    root = state.memlet_path(copy_edge)[0].src
                    if isinstance(root, nodes.AccessNode) and not view_source(owner, root.data):
                        for consumer in [edge for edge in state.out_edges(copy_edge.dst) if not edge.data.is_empty()]:
                            if nested_symbol_mapping_differs(state, consumer):
                                continue
                            found[consumer] = Copy(src=read.data, subset=copy_module.deepcopy(read.subset))
                    continue
                if copy_edge.dst.data not in named:
                    across = reads_in_a_later_state(owner, state, copy_edge, accesses)
                    if across is not None:
                        found |= dict.fromkeys(across[1], across[0])
                        continue
                target = foldable_scalar_write(owner, state, copy_edge, counts, resolver)
                if target is not None and isinstance(copy_edge.src, nodes.Tasklet):
                    found[target] = Store(tasklet=copy_edge.src, connector=copy_edge.src_conn)
                    continue
                call = foldable_call_result(owner, state, copy_edge, counts)
                if call is not None and isinstance(copy_edge.src, nodes.LibraryNode):
                    call_target = call[1]
                    found[call_target] = Store(tasklet=copy_edge.src, connector=copy_edge.src_conn)
    return found


def point() -> subsets.Range:
    """A fresh one-element subset for the forwarding transient: subsets are never shared."""
    return subsets.Range([(0, 0, 1)])


def bridge_ordering(state: SDFGState, before: list[nodes.Node], after: list[nodes.Node]) -> None:
    """Order every node of ``before`` ahead of every node of ``after``; drop those left without edges."""
    for src in before:
        for dst in after:
            state.add_nedge(src, dst, Memlet())
    for node in before + after:
        if node in state.nodes() and state.degree(node) == 0:
            state.remove_node(node)


def drop_empty_map(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Remove ``entry``'s map when nothing is left inside it, keeping the order its edges imposed."""
    if entry not in state.nodes():
        return
    exit_node: nodes.MapExit | None = None
    for node in state.nodes():
        if isinstance(node, nodes.MapExit) and node.map is entry.map:
            exit_node = node
            break
    if exit_node is not None and state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
        return
    before = [edge.src for edge in state.in_edges(entry)]
    after: list[nodes.Node] = [] if exit_node is None else [edge.dst for edge in state.out_edges(exit_node)]
    if entry is not None:
        state.remove_node(entry)
    if exit_node is not None:
        state.remove_node(exit_node)
    bridge_ordering(state, before, after)


def lifted_subset(write: subsets.Range, subset: subsets.Range, found: CopyBack) -> subsets.Range:
    """``write`` of the transient, restated in the target's index space."""
    ranges = list(subset.ranges)
    for dim, origin, (begin, end, step) in zip(found.kept, found.origin, write.ranges):
        base = ranges[dim][0]
        ranges[dim] = (base + begin - origin, base + end - origin, step)
    return subsets.Range(ranges)


def declare_nested(node: nodes.NestedSDFG, parent: SDFG, names: Any) -> None:
    """Give the nested SDFG every symbol the restated connector uses, mapped to the parent's symbol."""
    for name in names:
        if name in node.sdfg.arrays:
            continue
        if name not in node.sdfg.symbols:
            node.sdfg.add_symbol(name, parent.symbols.get(name, dtypes.int64))
        if name not in node.symbol_mapping:
            node.symbol_mapping[name] = symbolic.pystr_to_symbolic(name)


def restate_connector(
    node: nodes.NestedSDFG,
    connector: str,
    target: data.Data,
    found: CopyBack,
    subset: subsets.Range,
    parent: SDFG,
) -> None:
    """The connector described the transient this fold replaced: restate it as the target."""
    described = copy_module.deepcopy(target)
    described.transient = False
    declare_nested(node, parent, [str(sym) for sym in described.free_symbols])
    node.sdfg.arrays[connector] = described
    for state in node.sdfg.states():
        for edge in state.edges():
            named = edge.data.data == connector
            touches = any(isinstance(end, nodes.AccessNode) and end.data == connector for end in (edge.src, edge.dst))
            if named and isinstance(edge.data.subset, subsets.Range):
                edge.data.subset = lifted_subset(edge.data.subset, subset, found)
                declare_nested(node, parent, edge.data.subset.free_symbols)
            if touches and not named and isinstance(edge.data.other_subset, subsets.Range):
                edge.data.other_subset = lifted_subset(edge.data.other_subset, subset, found)
                declare_nested(node, parent, edge.data.other_subset.free_symbols)


def rewrite_copy_back(state: SDFGState, owner: SDFG, found: CopyBack) -> None:
    """Write the map's transient output in place into the copy-back target."""
    target = found.copy_edge.dst
    subset = found.copy_edge.data.get_dst_subset(found.copy_edge, state)
    if not isinstance(subset, subsets.Range):
        return
    sdutil.move_ordering(state, found.transient, state.entry_node(found.map_exit), target)
    outer_edges = data_in_edges(state, found.transient)
    if not outer_edges:
        return
    outer = outer_edges[0]
    inner_list = [edge for edge in state.in_edges(found.map_exit) if edge.dst_conn == "IN_" + outer.src_conn[4:]]
    if not inner_list:
        return
    inner = inner_list[0]
    write = inner.data.get_dst_subset(inner, state)
    if not isinstance(write, subsets.Range):
        return
    origin = (
        copy_module.deepcopy(inner.data.get_src_subset(inner, state))
        if isinstance(inner.src, nodes.AccessNode)
        else copy_module.deepcopy(inner.data.other_subset)
    )
    inner.data = Memlet(data=target.data, subset=placed(write, subset, found), other_subset=origin)
    if isinstance(inner.src, nodes.NestedSDFG) and inner.src_conn in inner.src.sdfg.arrays:
        restate_connector(inner.src, inner.src_conn, owner.arrays[target.data], found, subset, owner)
    state.add_edge(
        found.map_exit, outer.src_conn, target, found.copy_edge.dst_conn, Memlet(data=target.data, subset=subset)
    )
    inner.data.try_initialize(owner, state, inner)
    if found.transient in state.nodes():
        state.remove_node(found.transient)


def uses_of(owner: SDFG) -> Counter[str]:
    """Access-node uses per container, plus one for every name control flow reads (it hides a use)."""
    counts: Counter[str] = Counter(node.data for inner in owner.states() for node in inner.data_nodes())
    for region in owner.all_control_flow_regions():
        counts.update(region.used_symbols(all_symbols=True, with_contents=False))
    for edge in owner.all_interstate_edges():
        counts.update(edge.data.free_symbols)
    return counts


def forward_fill(state: SDFGState, read: MultiConnectorEdge[Memlet]) -> bool:
    """Replace the copy ``read`` out of a filled array by a fill of its destination."""
    if not state.contains_edge(read):
        return False
    if not isinstance(read.src, nodes.AccessNode) or not isinstance(read.dst, nodes.AccessNode):
        return False
    owner = state.sdfg
    found = constant_fill_of(state, read.src)
    if found is None:
        return False
    fill, filled = found
    if owner.arrays[read.dst.data].dtype != owner.arrays[read.src.data].dtype:
        return False
    dst_subset = read.data.get_dst_subset(read, state)
    src_subset = read.data.get_src_subset(read, state)
    if dst_subset is None:
        dst_subset = src_subset
    if src_subset is None:
        src_subset = dst_subset
    if not isinstance(dst_subset, subsets.Range) or not isinstance(src_subset, subsets.Range):
        return False
    if src_subset.num_elements() != dst_subset.num_elements():
        return False
    if not filled.subset.covers_precise(src_subset, owner.facts()):
        return False
    fresh = FillLibraryNode(f"{fill.label}_{read.dst.data}", value=fill.value)
    state.add_node(fresh)
    for before in list(state.in_edges(fill)):
        if before.data.is_empty():
            state.add_nedge(before.src, fresh, Memlet())
    state.add_edge(
        fresh,
        FillLibraryNode.OUTPUT_CONNECTOR_NAME,
        read.dst,
        read.dst_conn,
        Memlet(data=read.dst.data, subset=copy_module.deepcopy(dst_subset)),
    )
    state.remove_edge(read)
    return True


def forward_scalar_write(state: SDFGState, read: MultiConnectorEdge[Memlet], source: Store) -> bool:
    """Let the producing tasklet write the array element itself; drop the result scalar."""
    if not state.contains_edge(read):
        return False
    if not isinstance(read.src, nodes.AccessNode) or not isinstance(read.dst, nodes.AccessNode):
        return False
    scalar = read.src
    owner = state.sdfg
    desc = owner.arrays.get(scalar.data)
    if not isinstance(desc, data.Scalar):
        return False
    incoming = [edge for edge in state.in_edges(scalar) if not edge.data.is_empty()]
    if len(incoming) != 1:
        return False
    produce = incoming[0]
    if produce.src is not source.tasklet or produce.src_conn != source.connector:
        return False
    if not isinstance(produce.src, nodes.Tasklet):
        return False
    written = scalar_write_subset(read)
    if written is None:
        return False
    forwarded: list[tuple[MultiConnectorEdge[Memlet], Memlet]] = []
    for consumer in state.out_edges(scalar):
        if consumer is read:
            continue
        memlet = copy_module.deepcopy(consumer.data)
        if not memlet.is_empty():
            if memlet.data == scalar.data:
                memlet.data = read.dst.data
                memlet.subset = copy_module.deepcopy(written)
            elif isinstance(consumer.dst, nodes.AccessNode) and memlet.data == consumer.dst.data:
                memlet.other_subset = copy_module.deepcopy(written)
            else:
                return False
        forwarded.append((consumer, memlet))
    # A second writer of that element could sit after those readers, and reading through it would close a cycle.
    if any(not memlet.is_empty() for consumer, memlet in forwarded) and state.in_degree(read.dst) > 1:
        return False
    state.add_edge(
        produce.src,
        produce.src_conn,
        read.dst,
        read.dst_conn,
        Memlet(data=read.dst.data, subset=copy_module.deepcopy(written)),
    )
    for consumer, memlet in forwarded:
        state.add_edge(read.dst, None, consumer.dst, consumer.dst_conn, memlet)
    for before in state.in_edges(scalar):
        if before.data.is_empty():
            state.add_nedge(before.src, read.dst, Memlet())
    state.remove_node(scalar)
    return True


def forward_call_result(owner: SDFG, state: SDFGState, read: MultiConnectorEdge[Memlet], source: Store) -> bool:
    """Let the library node write the array element itself; drop the result scalar and its copy."""
    if not state.contains_edge(read):
        return False
    if not isinstance(read.src, nodes.AccessNode) or not isinstance(read.dst, nodes.AccessNode):
        return False
    if not isinstance(source.tasklet, nodes.LibraryNode):
        return False
    scalar_name = read.src.data
    produce_state: SDFGState | None = None
    produce: MultiConnectorEdge[Memlet] | None = None
    for cand in owner.states():
        for edge in cand.edges():
            if (
                isinstance(edge.dst, nodes.AccessNode)
                and edge.dst.data == scalar_name
                and edge.src is source.tasklet
                and edge.src_conn == source.connector
            ):
                produce_state = cand
                produce = edge
                break
        if produce is not None:
            break
    if produce_state is None or produce is None:
        return False
    written = scalar_write_subset(read)
    if written is None:
        return False
    element = produce_state.add_access(read.dst.data)
    produce_state.add_edge(
        produce.src,
        produce.src_conn,
        element,
        None,
        Memlet(data=read.dst.data, subset=copy_module.deepcopy(written)),
    )
    if produce.dst in produce_state.nodes():
        produce_state.remove_node(produce.dst)
    if read.src in state.nodes() and state.in_degree(read.src) == 0 and state.out_degree(read.src) == 1:
        state.remove_node(read.src)
    else:
        state.remove_edge(read)
        if read.src in state.nodes() and state.degree(read.src) == 0:
            state.remove_node(read.src)
    if read.dst in state.nodes() and state.degree(read.dst) == 0:
        state.remove_node(read.dst)
    return True


def forward_tasklet_store(
    state: SDFGState,
    read: MultiConnectorEdge[Memlet],
    source: Store,
    store_scalars: dict[tuple[int, int, str], str],
) -> bool:
    """Route the stored value through a transient scalar that the same-iteration reads share."""
    if not state.contains_edge(read):
        return False
    if not isinstance(read.src, nodes.AccessNode):
        return False
    if not isinstance(source.tasklet, nodes.Tasklet):
        return False
    array_node = read.src
    owner = state.sdfg
    key = (id(state), id(array_node), str(source.connector))
    existing = store_scalars.get(key)
    if existing is None:
        incoming = [edge for edge in state.in_edges(array_node) if not edge.data.is_empty()]
        if len(incoming) != 1:
            return False
        write = incoming[0]
        if write.src is not source.tasklet or write.src_conn != source.connector:
            return False
        write_subset = write.data.get_dst_subset(write, state)
        if not isinstance(write_subset, subsets.Range):
            return False
        desc = owner.arrays.get(array_node.data)
        if desc is None:
            return False
        fresh_name = owner.add_scalar(f"{array_node.data}_fwd", desc.dtype, transient=True, find_new_name=True)[0]
        forwarded = state.add_access(fresh_name)
        origin = None
        if isinstance(write.src, nodes.AccessNode):
            origin = copy_module.deepcopy(write.data.get_src_subset(write, state))
        state.remove_edge(write)
        state.add_edge(
            write.src, write.src_conn, forwarded, None, Memlet(data=fresh_name, subset=point(), other_subset=origin)
        )
        state.add_edge(
            forwarded,
            None,
            array_node,
            None,
            Memlet(data=array_node.data, subset=copy_module.deepcopy(write_subset), other_subset=point()),
        )
        store_scalars[key] = fresh_name
        existing = fresh_name
    forwarded_nodes = [node for node in state.data_nodes() if node.data == existing]
    if not forwarded_nodes:
        return False
    forwarded_node = forwarded_nodes[0]
    landing = None
    if isinstance(read.dst, nodes.AccessNode):
        landing = copy_module.deepcopy(read.data.get_dst_subset(read, state))
    state.remove_edge(read)
    state.add_edge(
        forwarded_node, None, read.dst, read.dst_conn, Memlet(data=existing, subset=point(), other_subset=landing)
    )
    return True


def forward_copy(
    state: SDFGState,
    read: MultiConnectorEdge[Memlet],
    source: Copy,
    all_found: dict[MultiConnectorEdge[Memlet], Source],
) -> bool:
    """Reconnect the read to the source at the composed subset; copy-back writes its target in place."""
    if not state.contains_edge(read):
        return False
    owner = state.sdfg
    if isinstance(read.dst, nodes.AccessNode) and source.src == read.dst.data:
        transient = read.src
        if not isinstance(transient, nodes.AccessNode):
            return False
        back = copy_back_match(state, owner, transient, uses_of(owner))
        if back is None:
            return False
        if wcr_writer(back.copy_edge) or nested_symbol_mapping_differs(state, back.copy_edge):
            return False
        if view_source(owner, back.copy_edge.dst.data):
            return False
        if not copy_in_place(state, back) or not restatable(state, back) or not ordering_moves(state, back):
            return False
        subset = back.copy_edge.data.get_dst_subset(back.copy_edge, state)
        if not isinstance(subset, subsets.Range):
            return False
        rewrite_copy_back(state, owner, back)
        if back.transient.data in owner.arrays:
            still = any(node.data == back.transient.data for inner in owner.states() for node in inner.data_nodes())
            if not still:
                owner.remove_data(back.transient.data, validate=False)
        return True
    if isinstance(read.src, nodes.AccessNode) and read.src.data != source.src:
        fills = [edge for edge in state.in_edges(read.src) if not edge.data.is_empty()]
        if len(fills) == 1:
            root = state.memlet_path(fills[0])[0].src
            if isinstance(root, nodes.AccessNode) and root.data != source.src:
                # A copy-map transient is filled through its copy body: the path root is the
                # intermediate, not the source. The copy map itself proves the value.
                found_map = copy_map(owner, state, read.src)
                if found_map is None or found_map.source.data != source.src:
                    return False
    copy_name = read.data.data
    if isinstance(read.src, nodes.AccessNode) and read.src.data != source.src:
        copy_name = read.src.data
    new_subset = copy_module.deepcopy(source.subset)
    if isinstance(read.src, nodes.AccessNode):
        copy_node = read.src
        if copy_node not in state.nodes():
            return False
        # A scalar whose one fill an earlier forward this round moved to another source: the match is stale, the
        # next round matches the new fill
        fills = [edge for edge in state.in_edges(copy_node) if not edge.data.is_empty()]
        if (
            isinstance(owner.arrays.get(copy_node.data), data.Scalar)
            and len(fills) == 1
            and isinstance(fills[0].src, nodes.AccessNode)
            and fills[0].src.data != source.src
        ):
            return False
        if read.data.data != copy_node.data and isinstance(read.dst, nodes.AccessNode):
            # Named after the container it writes: the renamed memlet keeps that range as its other one
            written = read.data.get_dst_subset(read, state)
            read.data = Memlet(
                data=copy_node.data,
                subset=range_read(state, read),
                other_subset=written,
                wcr=read.data.wcr,
                dynamic=read.data.dynamic,
            )
        old_subset = copy_module.deepcopy(read.data.subset)
        read.data.data = source.src
        read.data.subset = new_subset
        downstream = [edge for edge in state.memlet_tree(read) if edge is not read]
        downstream_covered = any(edge in all_found for edge in downstream)
        if not downstream_covered:
            shifts: list[Any] | None = None
            if (
                isinstance(old_subset, subsets.Range)
                and isinstance(new_subset, subsets.Range)
                and len(old_subset.ranges) == len(new_subset.ranges)
            ):
                shifts = [
                    symbolic.pystr_to_symbolic(str(nbegin)) - symbolic.pystr_to_symbolic(str(obegin))
                    for (nbegin, nend, nstep), (obegin, oend, ostep) in zip(new_subset.ranges, old_subset.ranges)
                ]
            for tree_edge in downstream:
                if tree_edge.data.data == copy_name:
                    tree_edge.data.data = source.src
                    if (
                        shifts is not None
                        and isinstance(tree_edge.data.subset, subsets.Range)
                        and len(tree_edge.data.subset.ranges) == len(shifts)
                    ):
                        tree_edge.data.subset.offset(shifts, False)
        src_nodes = [node for node in state.data_nodes() if node.data == source.src]
        fills = [edge for edge in state.in_edges(copy_node) if not edge.data.is_empty()]
        if isinstance(owner.arrays.get(copy_node.data), data.Scalar) and len(fills) == 1:
            for tree_edge in [read, *downstream]:
                tree_edge.data.data = source.src
                tree_edge.data.subset = copy_module.deepcopy(new_subset)
            fill = fills[0]
            state.add_edge(fill.src, fill.src_conn, read.dst, read.dst_conn, read.data)
            state.remove_edge(read)
            return True
        if src_nodes:
            # The source node that stores into the copied node holds this value: a scalar written again later in
            # the state has other nodes, which hold other values. A copy through a map reads its own source node.
            stores = [edge.src for edge in state.in_edges(copy_node) if not edge.data.is_empty()]
            through_map = copy_map(owner, state, copy_node)
            if through_map is not None:
                stores.append(through_map.source)
            src_node = next((cand for cand in src_nodes if cand is copy_node or cand in stores), None)
            if src_node is None:
                # Filled in another state: any node of the unchanged source that does not follow the reader
                later = reachable_nodes(state, read.dst)
                src_node = next((cand for cand in src_nodes if cand not in later), None) or state.add_read(source.src)
            if copy_node is not src_node:
                state.add_edge(src_node, None, read.dst, read.dst_conn, read.data)
                state.remove_edge(read)
                if all(orders_nothing(state, copy_node, edge) for edge in state.all_edges(copy_node)):
                    state.remove_node(copy_node)
            return True
        copy_node.data = source.src
        return True
    read.data.data = source.src
    read.data.subset = new_subset
    return True


def forward(
    state: SDFGState,
    read: MultiConnectorEdge[Memlet],
    source: Source,
    all_found: dict[MultiConnectorEdge[Memlet], Source],
    store_scalars: dict[tuple[int, int, str], str],
) -> bool:
    """Forward one read to its reaching-write source; one entry of :func:`reaching_writes`."""
    owner = state.sdfg
    if isinstance(source, Fill):
        return forward_fill(state, read)
    if isinstance(source, Store):
        if isinstance(source.tasklet, nodes.LibraryNode):
            return forward_call_result(owner, state, read, source)
        if isinstance(read.src, nodes.AccessNode) and isinstance(owner.arrays.get(read.src.data), data.Scalar):
            if isinstance(read.dst, nodes.AccessNode):
                return forward_scalar_write(state, read, source)
        return forward_tasklet_store(state, read, source, store_scalars)
    if isinstance(source, Copy):
        return forward_copy(state, read, source, all_found)
    return False


def cleanup_copy_transient(owner: SDFG, transient_name: str, states: list[SDFGState]) -> None:
    """Drop the dead copy that filled ``transient_name``: the copy-map body or the plain copy edge. No state but
    ``states`` accesses it."""
    desc = owner.arrays.get(transient_name)
    if desc is None or not desc.transient:
        return
    for state in states:
        nodes_here = [node for node in list(state.data_nodes()) if node.data == transient_name]
        if not nodes_here:
            continue
        transient = nodes_here[0]
        if transient not in state.nodes():
            continue
        cmap = copy_map(owner, state, transient)
        if cmap is not None:
            sdutil.remove_edge_and_dangling_path(state, cmap.write)
            sdutil.remove_edge_and_dangling_path(state, cmap.read)
            body = cmap.read.dst
            for node in (body, transient):
                if node in state.nodes() and state.degree(node) == 0:
                    state.remove_node(node)
            drop_empty_map(state, cmap.entry)
        else:
            outgoing = [edge for edge in list(state.out_edges(transient)) if not edge.data.is_empty()]
            if outgoing:
                continue
            # A transient another node or the control flow reads still needs this fill: only the forwarded read is
            # gone (CloudSC's local ``zfoeewmt``, read again in later states)
            if transient_name in loop_analysis.control_reads(owner) or any(
                node is not transient and any(not edge.data.is_empty() for edge in inner.out_edges(node))
                for inner in states
                for node in inner.data_nodes()
                if node.data == transient_name
            ):
                continue
            # Cutting the edge behind a map exit would leave the map a write without a target.
            # DeadDataflowElimination drops such a write with its map.
            if any(isinstance(edge.src, nodes.ExitNode) for edge in state.in_edges(transient)):
                continue
            entry = state.entry_node(transient)
            for edge in list(state.out_edges(transient)):
                if edge.data.is_empty():
                    state.remove_edge(edge)
                    if entry is not None and state.in_degree(edge.dst) == 0:
                        state.add_nedge(entry, edge.dst, Memlet())
            for edge in list(state.in_edges(transient)):
                if edge.src in state.nodes() and edge.dst in state.nodes():
                    state.remove_edge(edge)
            if transient in state.nodes() and state.degree(transient) == 0:
                state.remove_node(transient)
        for node in list(state.nodes()):
            if state.degree(node) == 0:
                state.remove_node(node)
    still = any(node.data == transient_name for inner in states for node in inner.data_nodes())
    if not still and transient_name in owner.arrays:
        owner.remove_data(transient_name, validate=False)


@properties.make_properties
@transformation.explicit_cf_compatible
class ForwardValues(ppl.Pass):
    """Forward every read with one reaching write to that write's source; drop dead copies and transients."""

    CATEGORY: str = "Canonicalization"

    scopes = properties.Property(dtype=bool, default=False, desc="Also fold a read copy into the scopes it feeds")
    fill_only = properties.Property(
        dtype=bool, default=False, desc="Forward copies of constant fills only (the recompose stage)"
    )

    def __init__(self, scopes: bool = False, fill_only: bool = False) -> None:
        """Create the forwarder; ``scopes`` also folds into scopes, ``fill_only`` fills only."""
        super().__init__()
        self.scopes = scopes
        self.fill_only = fill_only

    def modifies(self) -> ppl.Modifies:
        """Nodes, edges, memlets and descriptors change when copies forward and dead transients go."""
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        """Reapply when nodes or edges changed: a fold can expose the next copy."""
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.Edges))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: How many reads forwarded, or ``None`` when nothing forwarded."""
        matches = reaching_writes(sdfg, scopes=self.scopes, fill_only=self.fill_only)
        if self.fill_only:
            matches = {read: source for read, source in matches.items() if isinstance(source, Fill)}
        if not matches:
            return None
        entries = list(matches.items())
        state_of: dict[int, tuple[SDFG, SDFGState]] = {}
        for owner in sdfg.all_sdfgs_recursive():
            for state in owner.states():
                for edge in state.edges():
                    state_of[id(edge)] = (owner, state)
        forwarded = 0
        # Per owning SDFG: two nests can each hold a transient of one name, and cleaning one must not drop the other
        touched: dict[int, tuple[SDFG, OrderedSet[str]]] = {}
        store_scalars: dict[tuple[int, int, str], str] = {}
        for read, source in entries:
            found_state = state_of.get(id(read))
            if found_state is None:
                continue
            owner, state = found_state
            if not state.contains_edge(read):
                continue
            # A copy out of a transient this round already forwarded away names a source that is gone (cleanup drops
            # only transients, so a global array stays a valid source)
            if (
                isinstance(source, Copy)
                and source.src in touched.get(id(owner), (owner, OrderedSet()))[1]
                and owner.arrays[source.src].transient
            ):
                continue
            if isinstance(source, (Copy, Fill)) and isinstance(read.src, nodes.AccessNode):
                touched.setdefault(id(owner), (owner, OrderedSet()))[1].add(read.src.data)
            if forward(state, read, source, matches, store_scalars):
                forwarded += 1
        for owner, names in touched.values():
            # The cleanup only removes nodes
            holding = {
                name: list(dict.fromkeys(state for state, node in held)) for name, held in accesses_of(owner).items()
            }
            for name in list(names):
                if name in owner.arrays:
                    cleanup_copy_transient(owner, name, holding.get(name, []))
            for state in owner.states():
                for node in list(state.data_nodes()):
                    if node.data in names and node in state.nodes() and state.degree(node) == 0:
                        state.remove_node(node)
            for name in list(names):
                if name in owner.arrays:
                    still = any(node.data == name for inner in holding.get(name, ()) for node in inner.data_nodes())
                    if not still:
                        owner.remove_data(name, validate=False)
        ppl.Pipeline([ArrayElimination(fold_ordered_copies=True, nested=True, write_through=True)]).apply_pass(sdfg, {})
        return forwarded or None
