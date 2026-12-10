# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Read a copy's source instead of the copy: the copy and its transient go. Two cases, one pass:

1. **Offset copy.** Read a shifted copy's source at the shifted index instead of keeping the copy (index-remap forwarding).

2. **Copy map.** A transient that a map fills element by element from another array (``t[0, i] = pos[i, 2]``), and that the same
state then reads one element at a time, is read from that array at the mapped index.

The source index may be any function of the map parameters, such as the clamped gather of a halo pad
(``padded[i, j] = T[min(max(i - 1, 0), N - 1), ...]``): each read then recomputes that index, which costs a few integer
operations and saves the transient's store and reload. Readers in other states are forwarded too, when the transient
has one writer and nothing in the SDFG writes the source or rebinds the index's symbols.
"""

import ast
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from dace import SDFG, Memlet, data, dtypes, properties, subsets, symbolic
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    is_written,
)
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.redundant_array import same_extent
from dace.transformation.passes.canonicalize.value_forwarding import control_flow_reads


def block_writes(block: ControlFlowBlock, name: str) -> bool:
    """Whether ``block`` (any state inside it) writes ``name``."""
    states = (
        [block]
        if isinstance(block, SDFGState)
        else [b for b in block.all_control_flow_blocks() if isinstance(b, SDFGState)]
    )
    return any(is_written(st, n) for st in states for n in st.data_nodes() if n.data == name)


class OffsetCopies:
    """Case 1: forward every offset copy the module contract admits to its readers."""

    def apply_to_sdfg(self, sdfg: SDFG) -> int:
        named = control_flow_reads(sdfg)
        accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = defaultdict(list)
        for st in sdfg.states():
            for an in st.data_nodes():
                accesses[an.data].append((st, an))
        forwarded = 0
        for st in sdfg.states():
            # A forward rewires this state only around the copy: rescan it, the table follows the renamed readers
            progress = True
            while progress:
                progress = False
                for edge in st.edges():
                    offset = self.forwardable(sdfg, st, edge, accesses, named)
                    if offset is None:
                        continue
                    source, uses = edge.src, accesses.pop(edge.dst.data)
                    self.forward(sdfg, st, edge, offset, uses)
                    kept = accesses[source.data]
                    if source not in st.nodes():
                        kept[:] = [(s, n) for s, n in kept if n is not source]
                    kept.extend((s, n) for s, n in uses if n is not edge.dst)
                    forwarded += 1
                    progress = True
                    break
        return forwarded

    @staticmethod
    def forwardable(sdfg: SDFG, state: SDFGState, edge, accesses, named: OrderedSet[str] | set[str]) -> list | None:
        """The per-dimension offset ``source - copy`` when ``edge`` is a copy the contract admits, else ``None``."""
        src, dst = edge.src, edge.dst
        copied = offset_copy_subsets(sdfg, state, edge, named)
        if copied is None:
            return None
        src_subset, dst_subset = copied
        uses = accesses[dst.data]
        if any(n is not dst and is_written(st, n) for st, n in uses) or state.in_degree(dst) != 1:
            return None
        region: ControlFlowRegion = state.parent_graph
        readers = [st for st, n in uses if n is not dst]
        # A reader in a loop or branch after the copy is judged by that whole block: no iteration of it writes ``A``
        blocks: dict[ControlFlowBlock, None] = {}
        for st in readers:
            block = block_in(region, st)
            if block is None:
                return None
            blocks[block] = None
        a, b = sdfg.arrays[src.data], sdfg.arrays[dst.data]
        if not readers_take_the_source(
            sdfg, uses, all(symbolic.equal(x, y) is True for x, y in zip(a.strides, b.strides))
        ):
            return None
        after = source_unwritten_until(region, state, src.data, [block for block in blocks if block is not state])
        if after is None:
            return None
        offset = [source[0] - copied[0] for source, copied in zip(src_subset.ranges, dst_subset.ranges)]
        if offset_rebound(region, state, after, readers, {str(s) for o in offset for s in o.free_symbols}):
            return None
        return offset

    @staticmethod
    def forward(sdfg: SDFG, state: SDFGState, edge, offset: list, uses) -> None:
        """Retarget every read of the copy to the source at ``offset`` and remove the copy."""
        source, copy = edge.src.data, edge.dst.data

        def retarget(st: SDFGState, node: nodes.AccessNode) -> None:
            for out in st.out_edges(node):
                for tree_edge in st.memlet_tree(out):
                    memlet = tree_edge.data
                    if memlet.data == copy:
                        memlet.data = source
                        memlet.subset.offset(offset, False)
                    elif tree_edge is out and memlet.other_subset is not None:
                        memlet.other_subset.offset(offset, False)
                    elif tree_edge is out and isinstance(out.dst, nodes.AccessNode) and not memlet.is_empty():
                        # A copy naming its destination reads the whole of the array it copies.
                        memlet.other_subset = subsets.Range.from_array(sdfg.arrays[copy])
                        memlet.other_subset.offset(offset, False)

        for st, node in uses:
            if node is edge.dst:
                continue
            retarget(st, node)
            node.data = source
        # In the copy's own state the readers hang off the source node itself
        retarget(state, edge.dst)
        for out in list(state.out_edges(edge.dst)):
            state.add_edge(edge.src, None, out.dst, out.dst_conn, out.data)
            state.remove_edge(out)
        state.remove_node(edge.dst)
        if state.degree(edge.src) == 0:
            state.remove_node(edge.src)
        if not any(n.data == copy for st in sdfg.states() for n in st.data_nodes()):
            sdfg.remove_data(copy, validate=False)


def offset_copy_subsets(
    sdfg: SDFG, state: SDFGState, edge, named: OrderedSet[str] | set[str]
) -> tuple[subsets.Range, subsets.Range] | None:
    """The source and destination ranges of ``edge`` when it copies an equally shaped range of an array into the
    whole of a transient array of the same storage that no control flow names."""
    src, dst = edge.src, edge.dst
    if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode) or src.data == dst.data:
        return None
    if edge.data.is_empty() or edge.data.wcr is not None:
        return None
    a, b = sdfg.arrays[src.data], sdfg.arrays[dst.data]
    if not isinstance(b, data.Array) or isinstance(b, data.View) or isinstance(a, data.View) or not b.transient:
        return None
    if a.storage != b.storage:
        return None
    if len(a.shape) != len(b.shape) or dst.data in named:
        return None
    src_subset, dst_subset = edge.data.get_src_subset(edge, state), edge.data.get_dst_subset(edge, state)
    if not isinstance(src_subset, subsets.Range) or not isinstance(dst_subset, subsets.Range):
        return None
    if any(step != 1 for begin, end, step in src_subset.ranges) or not fills(state, dst_subset, b):
        return None
    if not same_extent(src_subset.size(), dst_subset.size()):
        return None
    return src_subset, dst_subset


def readers_take_the_source(sdfg: SDFG, uses, laid_out: bool) -> bool:
    """Whether every leaf of the copy's memlet trees can read the source instead: no nested SDFG, and code that
    addresses the buffer through its strides (a view, a library node, a tasklet taking more than one element) only
    when the source is ``laid_out`` like the copy."""
    for st, n in uses:
        for out in st.out_edges(n):
            for leaf in st.memlet_tree(out).leaves():
                end = leaf.dst
                if isinstance(end, nodes.NestedSDFG):
                    return False
                # A GEMM operand is read through the strides of the array feeding it, whatever they are
                addressed = (
                    (isinstance(end, nodes.LibraryNode) and not isinstance(end, (Gemm, MatMul)))
                    or (isinstance(end, nodes.AccessNode) and isinstance(sdfg.arrays[end.data], data.View))
                    or (isinstance(end, nodes.Tasklet) and symbolic.equal(leaf.data.num_elements(), 1) is not True)
                )
                if addressed and not laid_out:
                    return False
    return True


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
    """The symbol copies ``s = v`` that hold on entry to ``state``: made on its chain of single predecessors, up
    through enclosing loops and branches, with neither ``s`` nor ``v`` bound again after."""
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
            # Leaving a loop body: an earlier iteration may have bound any name the loop binds
            if isinstance(region, LoopRegion):
                rebound.update(assigned_within(region))
            block = region.parent_graph if isinstance(region.parent_graph, ConditionalBlock) else region
            continue
        assignments = incoming[0].data.assignments
        for name, value in assignments.items():
            value = value.strip()
            copies = value.isidentifier() and value not in sdfg.arrays and value not in assignments
            if copies and name not in rebound and name not in held and value not in rebound:
                held[name] = value
        rebound.update(assignments)
        block = incoming[0].src
        rebound.update(assigned_within(block))
    return held


def fills(state: SDFGState, subset: subsets.Range, desc: data.Data) -> bool:
    """Whether ``subset`` is all of ``desc``, also when ``desc``'s shape names a copy of a symbol (``__sym_n = n``)
    that ``subset`` spells by the symbol itself."""
    whole = subsets.Range.from_array(desc)
    return same_extent(subset, whole) or same_extent(subset, held_extent(state, whole))


def held_extent(state: SDFGState, whole: subsets.Range) -> subsets.Range:
    """``whole`` with every symbol that holds a copy of another on entry to ``state`` read as what it copies."""
    held = held_copies(state)
    named = whole.symbols
    repl = {named[name]: symbolic.pystr_to_symbolic(held[name]) for name in named if name in held}
    extent = subsets.Range(list(whole.ranges))
    extent.replace(repl)
    return extent


def source_unwritten_until(
    region: ControlFlowRegion, state: SDFGState, source: str, later: list[ControlFlowBlock]
) -> set[ControlFlowBlock] | None:
    """The blocks after the copy's ``state``, when none of them on a path to a reader in ``later`` writes
    ``source``, nor the copy's state, nor a reader, and every reader follows the copy acyclically; else ``None``."""
    if writes_besides(state, source) or any(block_writes(block, source) for block in later):
        return None
    after = reachable_blocks(region, state, region.successors)
    if state in after:  # a cycle through the copy
        return None
    for reader in later:
        if reader not in after:
            return None
        between = after & reachable_blocks(region, reader, region.predecessors)
        if any(block_writes(block, source) for block in between):
            return None
    return after


def block_in(region: ControlFlowRegion, state: SDFGState) -> ControlFlowBlock | None:
    """The block of ``region`` that is or encloses ``state``, or ``None`` when ``state`` lies outside ``region``."""
    block: ControlFlowBlock = state
    while block.parent_graph is not region:
        block = block.parent_graph
        if block is None or isinstance(block, SDFG):
            return None
    return block


def reachable_blocks(region: ControlFlowRegion, start: ControlFlowBlock, step) -> set[ControlFlowBlock]:
    """The blocks of ``region`` reachable from ``start`` along ``step`` (successors or predecessors), ``start``
    excluded unless a cycle returns to it."""
    seen: set[ControlFlowBlock] = set()
    stack = list(step(start))
    while stack:
        block = stack.pop()
        if block not in seen:
            seen.add(block)
            stack.extend(step(block))
    return seen


def offset_rebound(
    region: ControlFlowRegion,
    state: SDFGState,
    after: set[ControlFlowBlock],
    readers: list[SDFGState],
    names: set[str],
) -> bool:
    """Whether a block run after ``state`` rebinds one of ``names``, or a map in a reader state shadows one."""
    if not names:
        return False
    if any(e.src is state or e.src in after for e in region.edges() if names & e.data.assignments.keys()):
        return True
    for block in after:
        if isinstance(block, SDFGState):
            continue
        if any(names & e.data.assignments.keys() for e in block.all_interstate_edges()):
            return True
        if any(isinstance(r, LoopRegion) and r.loop_variable in names for r in block.all_control_flow_regions()):
            return True
    return any(names & set(n.map.params) for st in readers for n in st.nodes() if isinstance(n, nodes.MapEntry))


def writes_besides(state: SDFGState, name: str) -> bool:
    """Whether ``state`` writes ``name`` anywhere (the copy only reads it)."""
    return any(is_written(state, n) for n in state.data_nodes() if n.data == name)


@dataclass
class CopyMap:
    """``read`` and ``write``: the copy body's edges; ``source``: the access node the map reads; ``index``: per source
    dimension, the map parameter or an expression of the parameters; ``dims``: each parameter's dimension of the
    transient; ``entry``: the outermost map; ``extent``: the source's whole range."""

    read: MultiConnectorEdge[Memlet]
    write: MultiConnectorEdge[Memlet]
    source: nodes.AccessNode
    index: list[Any]
    dims: dict[str, int]
    entry: nodes.MapEntry
    extent: subsets.Range


def identity(tasklet: nodes.Tasklet) -> bool:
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
    """Each map parameter's dimension of the transient, when the maps (``ranges``, by parameter) write every element
    of it once."""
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
    """The edge into the map exit that writes ``node`` from one ``out = in`` tasklet or one-element transient copy,
    else ``None``."""
    incoming = state.in_edges(node)
    if len(incoming) != 1 or not isinstance(incoming[0].src, nodes.MapExit):
        return None
    leaves = list(state.memlet_tree(incoming[0]).leaves())
    if len(leaves) != 1 or state.in_degree(leaves[0].src) != 1 or state.out_degree(leaves[0].src) != 1:
        return None
    write, body = leaves[0], leaves[0].src
    if isinstance(body, nodes.Tasklet):
        copies = identity(body) and write.data.other_subset is None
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
    """The top-level map nest writing all of ``node`` through one copy body (``copy_write``), else ``None``."""
    write = copy_write(sdfg, state, node)
    if write is None:
        return None
    read = state.in_edges(write.src)[0]
    entries = map_nest(state, read.src)
    if [e.src for e in state.memlet_path(write)[1:]] != [state.exit_node(e) for e in reversed(entries)]:
        return None
    # A dynamic map input binds a symbol only the map sees
    if any(not c.startswith("IN_") for e in entries for c in e.in_connectors):
        return None
    if any(m.wcr is not None or m.dynamic for m in (read.data, write.data)):
        return None
    source = copied_from(sdfg, state, read, node)
    if source is None or sdfg.arrays[source.data].dtype != sdfg.arrays[node.data].dtype:
        return None
    ranges = {p: r for e in entries for p, r in zip(e.map.params, e.map.range)}
    dims = transient_dims(ranges, write.data.get_dst_subset(write, state), sdfg.arrays[node.data])
    index = source_index(list(ranges), read.data.get_src_subset(read, state))
    if dims is None or index is None:
        return None
    extent = subsets.Range.from_array(sdfg.arrays[source.data])
    return CopyMap(read, write, source, index, dims, entries[0], extent)


def element_readers(state: SDFGState, node: nodes.AccessNode, source: str) -> list[MultiConnectorEdge] | None:
    """The edges out of ``node``, when each roots a tree of one-element tasklet reads whose scope does not write
    ``source``."""
    roots = state.out_edges(node)
    for root in roots:
        if root.data.is_empty() or root.data.data != node.data or root.data.other_subset is not None:
            return None
        for edge in state.memlet_tree(root):
            if not isinstance(edge.dst, (nodes.MapEntry, nodes.Tasklet)) or not isinstance(
                edge.data.subset, subsets.Range
            ):
                return None
        if any(symbolic.equal(e.data.subset.num_elements(), 1) is not True for e in state.memlet_tree(root).leaves()):
            return None
        last = state.exit_node(root.dst) if isinstance(root.dst, nodes.MapEntry) else root.dst
        if any(e.data.data == source for e in state.out_edges(last)):
            return None
    return roots


def reach(state: SDFGState, start: nodes.Node, forward: bool) -> set[nodes.Node]:
    """The nodes after (``forward``) or before ``start`` in ``state``, ``start`` included."""
    seen, stack = {start}, [start]
    while stack:
        current = stack.pop()
        nexts = state.successors(current) if forward else state.predecessors(current)
        for n in nexts:
            if n not in seen:
                seen.add(n)
                stack.append(n)
    return seen


def ordered(state: SDFGState, found: CopyMap, roots: list[MultiConnectorEdge]) -> bool:
    """Whether every write of the source in ``state`` lands before the copy reads it or after every reader."""
    before = reach(state, found.source, forward=False)
    afters = [
        reach(state, state.exit_node(r.dst) if isinstance(r.dst, nodes.MapEntry) else r.dst, forward=True)
        for r in roots
    ]
    for n in state.data_nodes():
        if n.data != found.source.data or state.in_degree(n) == 0 or n in before:
            continue
        if not all(n in after for after in afters):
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
    """Whether every access node of ``name`` (``by_state``, from ``access_nodes_by_state``) is the only one of its
    state and is written whole there, so no value of it flows from one state to another."""
    whole = subsets.Range.from_array(sdfg.arrays[name])
    for state, held in by_state.items():
        if len(held) != 1:
            return False
        # A write-conflict-resolved edge folds into the value an earlier state left, so it does not start the value
        if not any(
            not e.data.is_empty()
            and not e.data.dynamic
            and e.data.wcr is None
            and same_extent(e.data.get_dst_subset(e, state), whole)
            for e in state.in_edges(held[0])
        ):
            return False
    return True


def mapped(found: CopyMap, inner: subsets.Range, element: bool) -> subsets.Range:
    """``inner``, a range of the transient (one ``element`` of it at a tasklet), restated in the source's index
    space; a gathered dimension of a wider range spans the whole source."""
    ranges = []
    for dim, index in enumerate(found.index):
        if isinstance(index, str):
            ranges.append(inner.ranges[found.dims[index]])
            continue
        # The expression's own symbols, not ones minted from the names: identity is per dtype
        params = {s: inner.ranges[found.dims[str(s)]][0] for s in index.free_symbols if str(s) in found.dims}
        if params and not element:
            ranges.append(found.extent.ranges[dim])
        else:
            point = index.subs(params, simultaneous=True) if params else index
            ranges.append((point, point, 1))
    return subsets.Range(ranges)


def bridge(state: SDFGState, before: list[nodes.Node], after: list[nodes.Node]) -> None:
    """Order every node of ``before`` ahead of every node of ``after``; drop those left without edges."""
    for src in before:
        for dst in after:
            state.add_nedge(src, dst, Memlet())
    for n in before + after:
        if n in state.nodes() and state.degree(n) == 0:
            state.remove_node(n)


def drop_empty_map(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Remove ``entry``'s map when nothing is left inside it, keeping the order its ordering edges imposed."""
    # Removing the tasklet's paths drops an isolated map with them
    if entry not in state.nodes():
        return
    exit_ = next((n for n in state.nodes() if isinstance(n, nodes.MapExit) and n.map is entry.map), None)
    if exit_ is not None and state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
        return
    before = [e.src for e in state.in_edges(entry)]
    after = [] if exit_ is None else [e.dst for e in state.out_edges(exit_)]
    state.remove_nodes_from([n for n in (entry, exit_) if n is not None])
    bridge(state, before, after)


def forward_reads(state: SDFGState, source: nodes.AccessNode, found: CopyMap, roots: list[MultiConnectorEdge]) -> None:
    """Read ``source`` where the trees of ``roots`` read the transient."""
    resolver = SymbolResolver()
    for root in roots:
        for edge in state.memlet_tree(root):
            element = isinstance(edge.dst, nodes.Tasklet)
            edge.data.subset = mapped(found, edge.data.subset, element)
            edge.data.data = found.source.data
            if element and any(not isinstance(i, str) for i in found.index):
                # A clamp the reader's map ranges keep inside the bounds drops (``min(max(i, 0), N - 1)`` is ``i``)
                facts = resolver.facts_at(state, edge.dst)
                edge.data.subset = subsets.Range(
                    [(symbolic.fold_extrema(b, facts),) * 2 + (1,) for b, _, _ in edge.data.subset.ranges]
                )
        state.add_edge(source, None, root.dst, root.dst_conn, root.data)
        state.remove_edge(root)


def forward_map_copy(state: SDFGState, node: nodes.AccessNode, found: CopyMap, roots: list[MultiConnectorEdge]) -> None:
    """Read the source where the readers read ``node``, then drop the copy that filled it."""
    forward_reads(state, found.source, found, roots)
    body = found.read.dst
    sdutil.remove_edge_and_dangling_path(state, found.write)
    sdutil.remove_edge_and_dangling_path(state, found.read)
    for n in (body, node):
        if n in state.nodes() and state.degree(n) == 0:
            state.remove_node(n)
    drop_empty_map(state, found.entry)


def forward_in(sdfg: SDFG, state: SDFGState, name: str) -> bool:
    """Forward the copy map of ``name`` in ``state`` when its readers allow it."""
    node = next((n for n in state.data_nodes() if n.data == name), None)
    found = None if node is None else copy_map(sdfg, state, node)
    roots = None if found is None else element_readers(state, node, found.source.data)
    if roots is None or not ordered(state, found, roots):
        return False
    forward_map_copy(state, node, found, roots)
    return True


def unchanged(sdfg: SDFG, found: CopyMap) -> bool:
    """Whether nothing in ``sdfg`` writes the source or rebinds a symbol of its index, so every state reads the
    values the copy read."""
    if any(n.data == found.source.data and st.in_degree(n) > 0 for st in sdfg.states() for n in st.data_nodes()):
        return False
    rebound: set[str] = set()
    for edge in sdfg.all_interstate_edges():
        rebound |= set(edge.data.assignments)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            rebound.add(region.loop_variable)
    used = {str(s) for i in found.index if not isinstance(i, str) for s in i.free_symbols}
    return not (used - set(found.dims)) & rebound


def forward_across(sdfg: SDFG, name: str, by_state: dict[SDFGState, list[nodes.AccessNode]]) -> bool:
    """Forward the copy map of ``name`` to its readers in every state, when one map writes it and the source stays
    unchanged (``unchanged``)."""
    writers = [(st, n) for st, held in by_state.items() for n in held if st.in_degree(n) > 0]
    if len(writers) != 1 or len(by_state[writers[0][0]]) != 1:
        return False
    state, node = writers[0]
    # A persistent buffer carries the values of an earlier call into states before the copy
    if sdfg.arrays[name].lifetime != dtypes.AllocationLifetime.Scope:
        return False
    found = copy_map(sdfg, state, node)
    if found is None or not unchanged(sdfg, found):
        return False
    roots = element_readers(state, node, found.source.data)
    others = [(st, n, element_readers(st, n, found.source.data)) for st, held in by_state.items() for n in held]
    others = [other for other in others if other[0] is not state]
    if roots is None or any(r is None for _, _, r in others) or not ordered(state, found, roots):
        return False
    forward_map_copy(state, node, found, roots)
    for st, n, readers in others:
        forward_reads(st, st.add_read(found.source.data), found, readers)
        st.remove_node(n)
    return True


def forward_copy_maps(sdfg: SDFG) -> int:
    """Case 2: a transient a top-level map nest fills whole by copying, ``T[.., i, ..] = S[.., f(i), ..]``, is read
    from ``S`` by its one-element readers (module docstring)."""
    named = control_flow_reads(sdfg)
    held = access_nodes_by_state(sdfg)
    candidates = [
        name for name, desc in sdfg.arrays.items() if desc.transient and type(desc) is data.Array and name not in named
    ]
    forwarded = 0
    for name in candidates:
        # Forwarding removes nodes only, so the states that held ``name`` are the only ones left to check
        states = list(held.get(name, {}))
        if state_local(sdfg, name, held.get(name, {})):
            forwarded += sum(forward_in(sdfg, state, name) for state in states)
        else:
            forwarded += forward_across(sdfg, name, held.get(name, {}))
        if not any(n.data == name for st in states for n in st.data_nodes()):
            sdfg.remove_data(name, validate=False)
    return forwarded


@properties.make_properties
@transformation.explicit_cf_compatible
class ForwardCopies(ppl.Pass):
    """Forward every copy the module contract admits to its readers: offset copies, then copy maps."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.AccessNodes)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        forwarded = 0
        for sd in sdfg.all_sdfgs_recursive():
            forwarded += OffsetCopies().apply_to_sdfg(sd) + forward_copy_maps(sd)
        return forwarded or None
