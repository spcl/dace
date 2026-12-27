# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""No write to a transient survives that no read observes.

:func:`element_liveness` computes the observable part of every write; :class:`EliminateDeadStores`
rewrites it, then runs DeadDataflowElimination once. Only transients, outermost-SDFG argument fills,
peel-killed argument stores and covered writes are reported. WCR writes read their destination and
stay live; empty memlets are ordering edges; an unrepresentable difference stays live.
"""

import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import sympy
from ordered_set import OrderedSet

from dace import SDFG, data, graphlib, properties, subsets, symbolic
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.node_order import orders_a_removal_loses
from dace.sdfg.propagation import propagate_memlets_nested_sdfg, propagate_memlets_scope
from dace.sdfg.sdfg import InterstateEdge, interstate_bound_names, memoize_facts
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    SymbolResolver,
    is_read,
    is_written,
)
from dace.sdfg.tasklet_utils import copy_input_connector
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.subsets import Range, Subset
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.loop_peeling import LoopPeeling
from dace.transformation.interstate.loop_to_map import (
    carried_local_transients,
    control_flow_reads_outside,
    stored_in_edge,
)
from dace.transformation.passes.analysis import analysis, loop_analysis
from dace.transformation.passes.canonicalize.value_forwarding import reachable_nodes
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.scalar_fission import subsets_cover


@dataclass(frozen=True, slots=True)
class Liveness:
    """The part of one write to a transient (or an argument fill) that some later read can observe.

    ``live`` holds the observed part as boxes: ``[]`` means no read observes the write (delete it),
    ``[whole]`` means the write stays as it is, anything in between means the rewrite shrinks the write to it.
    ``guard`` holds the condition the write is live only under (the row guard case).
    """

    container: str
    write: MultiConnectorEdge[Memlet]
    live: list[subsets.Range]
    guard: str | None


#: Axes a write must fix to one index instead of covering: ``{axis: index}`` for the loop around it.
Fixed = dict[int, symbolic.SymbolicType]

#: What a copy leaves of an array: ``(axis, (begin, end, 1))`` for a prefix/suffix, ``(-1, ())`` for nothing.
Kept = tuple[int, tuple[symbolic.SymbolicType, ...]]


@dataclass(slots=True)
class Reads:
    """Every subset of each array of ``sdfg`` that something reads, gathered in one walk on first use: out edges of its
    access nodes, WCR writes and writes out of a nested SDFG (which may read first). ``None`` marks an array read where
    no range says what: in control flow, through a written View, or at an index naming a ``bound`` symbol (one an
    interstate edge, a loop or a scope rebinds)."""

    sdfg: SDFG
    boxes: dict[str, list[Range] | None] | None = None
    bound: set[str] = field(default_factory=set)

    def gather(self) -> dict[str, list[Range] | None]:
        self.bound = interstate_bound_names(self.sdfg)
        states = list(self.sdfg.states())
        for state in states:
            for entry in (n for n in state.nodes() if isinstance(n, nodes.MapEntry)):
                self.bound.update(entry.map.params)
                self.bound.update(c for c in entry.in_connectors if not c.startswith("IN_"))
        boxes: dict[str, list[Range] | None] = {}
        boxes.update(dict.fromkeys(loop_analysis.control_reads(self.sdfg)))
        for state in states:
            for node in state.data_nodes():
                for edge in state.all_edges(node):
                    if boxes.get(node.data, []) is None or edge.data.is_empty():
                        continue
                    if edge.src is node:
                        subset = edge.data.get_src_subset(edge, state)
                    elif isinstance(edge.src, nodes.AccessNode) and isinstance(edge.src.desc(self.sdfg), data.View):
                        subset = None
                    elif edge.data.wcr is not None or isinstance(edge.src, nodes.NestedSDFG):
                        subset = edge.data.get_dst_subset(edge, state)
                    else:
                        continue
                    if isinstance(subset, Range) and not subset.free_symbols & self.bound:
                        boxes.setdefault(node.data, []).append(subset)
                    else:
                        boxes[node.data] = None
        return boxes

    def covered_by(self, name: str, box: Range) -> bool:
        """Whether ``box``, over symbols nothing rebinds, holds every subset of ``name`` that is read."""
        if self.boxes is None:
            self.boxes = self.gather()
        reads = self.boxes.get(name, [])
        if reads is None or box.free_symbols & self.bound:
            return False
        facts = self.sdfg.facts(self.bound)
        return all(box.covers(read, facts) for read in reads)


def certain_boxes(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> list[Range]:
    """Boxes that every run of the scope around ``edge`` stores through it. The memlet of a map or a nested SDFG only
    bounds what the stores inside write."""
    return stored_in_edge(state, edge, state.sdfg.facts(), lambda condition: False)


def nested_store_covers(state: SDFGState, leaf: MultiConnectorEdge[Memlet]) -> bool:
    """Whether every run of the nested SDFG at the source of ``leaf``, one without loops and branches, stores all of the
    subset of ``leaf``."""
    child = leaf.src.sdfg
    if child is None or any(
        isinstance(block, (LoopRegion, ConditionalBlock)) for block in child.all_control_flow_regions(recursive=True)
    ):
        return False
    return subsets_cover(certain_boxes(state, leaf), leaf.data.get_dst_subset(leaf, state), state.sdfg.facts())


def store_guard_exprs(state: SDFGState) -> list[symbolic.SymbolicType] | None:
    """Expressions that must be ``>= 0`` for ``state`` to execute: its single incoming edge's ``>=`` condition.

    ``None`` for several predecessors, a conditional ancestor or an unparsable condition; a start block has none.
    """
    region = state.parent_graph
    while region is not None and not isinstance(region, SDFG):
        if isinstance(region, ConditionalBlock):
            return None
        region = region.parent_graph
    graph = state.parent_graph
    incoming = list(graph.in_edges(state)) if graph is not None else []
    if not incoming:
        return []
    if len(incoming) != 1:
        return None
    edge = incoming[0]
    if edge.data.is_unconditional():
        return []
    condition = edge.data.condition
    if condition is None:
        return []
    parsed = symbolic.pystr_to_symbolic(condition.as_string)
    if not isinstance(parsed, sympy.Ge):
        return None
    return [symbolic.simplify(parsed.lhs - parsed.rhs)]


def nested_covers_reads(leaf: MultiConnectorEdge[Memlet], desc: data.Array, reads: Reads, container: str) -> bool:
    """Whether the nest behind ``leaf`` stores every read of ``container`` under read-implied guards."""
    nested = leaf.src
    child = nested.sdfg
    if child is None or leaf.src_conn is None:
        return False
    child_desc = child.arrays.get(leaf.src_conn)
    if not isinstance(child_desc, data.Array) or isinstance(child_desc, data.View):
        return False
    if len(child_desc.shape) != len(desc.shape) or any(
        symbolic.equal(inner, outer, is_length=False) is not True for inner, outer in zip(child_desc.shape, desc.shape)
    ):
        return False
    if reads.boxes is None:
        reads.boxes = reads.gather()
    read_subsets = reads.boxes.get(container)
    if not read_subsets:
        return False
    named = {
        str(s)
        for read in read_subsets
        for bound in read.ranges
        for expr in bound[:2]
        for s in symbolic.pystr_to_symbolic(str(expr)).free_symbols
    }
    if any(str(nested.symbol_mapping.get(part, part)) != part for part in named):
        return False
    facts = child.facts()
    mapped = set(nested.symbol_mapping)
    stores: list[tuple[subsets.Range, list[symbolic.SymbolicType], set[int]]] = []
    for state in child.states():
        region = state.parent_graph
        in_loop = False
        while region is not None and not isinstance(region, SDFG):
            if isinstance(region, (LoopRegion, ConditionalBlock)):
                in_loop = True
                break
            region = region.parent_graph
        if in_loop:
            continue
        guards = store_guard_exprs(state)
        if guards is None:
            continue
        for node in state.data_nodes():
            if node.data != leaf.src_conn:
                continue
            for edge in state.in_edges(node):
                if edge.data.is_empty() or edge.data.dynamic or edge.data.wcr is not None:
                    continue
                for box in certain_boxes(state, edge):
                    if len(box.ranges) != len(child_desc.shape):
                        continue
                    external = {
                        axis
                        for axis, (begin, end, _step) in enumerate(box.ranges)
                        if begin == end and {str(s) for s in symbolic.pystr_to_symbolic(begin).free_symbols} <= mapped
                    }
                    stores.append((box, guards, external))
    if not stores:
        return False
    for read in read_subsets:
        if not any(
            all(
                any(
                    at_least(guard, low, facts) or at_least(guard, extent - 1 - high, facts)
                    for (low, high, _step), extent in zip(read.ranges, child_desc.shape)
                )
                for guard in guards
            )
            and all(
                axis in external
                or (
                    at_least(read.ranges[axis][0], subset.ranges[axis][0], facts)
                    and at_least(subset.ranges[axis][1], read.ranges[axis][1], facts)
                )
                for axis in range(len(child_desc.shape))
            )
            for subset, guards, external in stores
        ):
            return False
    return True


def nested_leaf_covers(
    state: SDFGState, leaf: MultiConnectorEdge[Memlet], desc: data.Array, reads: Reads | None, container: str
) -> bool:
    """Whether the writer ending in ``leaf`` stores what it routes, or, for a nested SDFG, every read of ``container``
    under read-implied guards."""
    if not analysis.stores_whole_subset(leaf):
        return False
    if not isinstance(leaf.src, nodes.NestedSDFG):
        return True
    if nested_store_covers(state, leaf):
        return True
    return reads is not None and nested_covers_reads(leaf, desc, reads, container)


def from_a_view(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge`` binds a View to the array it views: the writes into the View land in the array, and one of
    them may fold onto what the array holds (a WCR into the View), so the binding is no copy that overwrites it."""
    return isinstance(edge.src, nodes.AccessNode) and isinstance(edge.src.desc(state.sdfg), data.View)


def reads_into_scope(state: SDFGState, entry: nodes.MapEntry, name: str) -> bool:
    """Whether the scope of ``entry`` reads ``name``."""
    return any(not edge.data.is_empty() and edge.data.data == name for edge in state.in_edges(entry))


def covers_every_element(
    state: SDFGState,
    written: nodes.AccessNode,
    desc: data.Array,
    fixed: Fixed | None = None,
    reads: Reads | None = None,
    reading_other_rows: bool = False,
) -> bool:
    """Whether ``written``'s only writer is a map storing each element of ``desc`` exactly once, unread."""
    cross_state = fixed is not None
    fixed = fixed or {}
    reads = None if fixed else reads
    in_edges = state.in_edges(written)
    if len(in_edges) == 1 and isinstance(in_edges[0].src, nodes.AccessNode):
        return copy_covers(state, in_edges[0], desc, fixed, reads)
    if len(in_edges) != 1 or not isinstance(in_edges[0].src, nodes.MapExit):
        return False
    outer = in_edges[0]
    # A write that adds to what the array holds reads it, at whatever depth the adding node is
    if outer.data.dynamic or outer.src_conn is None or analysis.has_wcr_in_edge(state, written):
        return False
    exit_node = outer.src
    entry = state.entry_node(exit_node)
    inner = list(state.in_edges_by_connector(exit_node, "IN_" + outer.src_conn[len("OUT_") :]))
    if len(inner) != 1 or inner[0].data.dynamic or inner[0].data.subset is None:
        return False
    # A dynamic or nested write covers only when the nest stores on every execution.
    # In the fill's own state only a nest that does not read the container: one that does may read the fill.
    nest_reads = reads if cross_state or not reads_into_scope(state, entry, written.data) else None
    if any(
        not nested_leaf_covers(state, e, desc, nest_reads, written.data) for e in state.memlet_tree(inner[0]).leaves()
    ):
        return False
    ranges = dict(zip(entry.map.params, entry.map.range.ranges))
    seen = set()
    independent_axes = 0
    box = []
    for axis, (begin, end, step) in enumerate(inner[0].data.subset.ranges):
        if axis in fixed:
            if begin != end or symbolic.simplify(begin - fixed[axis]) != 0:
                return False
            continue
        # ``p + c``: one parameter with unit coefficient, the offset free of every parameter.
        params = [s for s in symbolic.pystr_to_symbolic(begin).free_symbols if str(s) in ranges]
        end_params = [s for s in symbolic.pystr_to_symbolic(end).free_symbols if str(s) in ranges]
        if not params and not end_params and (begin == end or step == 1):
            box.append((begin, end, 1))
            independent_axes += 1
            continue
        if begin != end or len(params) != 1 or str(params[0]) in seen:
            return False
        offset = symbolic.simplify(begin - params[0])
        if any(str(s) in ranges for s in offset.free_symbols):
            return False
        seen.add(str(params[0]))
        low, high, stride = ranges[str(params[0])]
        if stride != 1:
            return False
        box.append((low + offset, high + offset, 1))
    # A leftover parameter repeats stores: kept, not reasoned about.
    if len(seen) + independent_axes != len(desc.shape) - len(fixed) or len(entry.map.params) != len(seen):
        return False
    if not reading_other_rows and any(e.data.data == written.data for e in state.in_edges(entry)):
        return False
    extents = [extent for axis, extent in enumerate(desc.shape) if axis not in fixed]
    if all(symbolic.simplify(b) == 0 and symbolic.simplify(e + 1 - n) == 0 for (b, e, step), n in zip(box, extents)):
        return True
    return reads is not None and reads.covered_by(written.data, Range(box))


def fixed_index(axis: tuple) -> symbolic.SymbolicType | None:
    """The one index the range ``axis`` names, or ``None`` when it may name several."""
    begin, end = symbolic.pystr_to_symbolic(axis[0]), symbolic.pystr_to_symbolic(axis[1])
    return begin if symbolic.simplify(end - begin) == 0 else None


@dataclass(slots=True)
class BodyStores:
    """What the stores of one iteration of a map write together: ``moving`` holds the one index all of them share on an
    axis, ``corners`` their integer indices on the other axes (``lhs[0, 1, jk, jl]`` and ``lhs[1, 0, jk, jl]``)."""

    moving: dict[int, symbolic.SymbolicType]
    corners: set[tuple[int, ...]]

    @staticmethod
    def of(stores: list[Subset | None]) -> "BodyStores | None":
        """The stores as such a set, or ``None`` when an axis has neither one shared index nor integers alone."""
        if not stores or any(not isinstance(store, Range) for store in stores):
            return None
        rows = [[fixed_index(axis) for axis in store.ranges] for store in stores]
        if any(index is None for row in rows for index in row):
            return None
        moving, fixed = {}, []
        for axis, column in enumerate(zip(*rows)):
            if all(index.is_Integer for index in column):
                fixed.append([int(index) for index in column])
            elif all(symbolic.simplify(index - column[0]) == 0 for index in column):
                moving[axis] = column[0]
            else:
                return None
        return BodyStores(moving, set(zip(*fixed)) if fixed else {()})

    def cover(self, read: Subset | None, box: dict[int, tuple], facts: symbolic.Facts) -> bool:
        """Whether every element of ``read`` is stored, where the shared indices run over ``box``."""
        if not isinstance(read, Range):
            return False
        spans = []
        for axis, (begin, end, step) in enumerate(read.ranges):
            if axis in self.moving:
                if not Range([box[axis]]).covers(Range([(begin, end, step)]), facts):
                    return False
                continue
            low, high = symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(end)
            if not (low.is_Integer and high.is_Integer) or int(high) - int(low) >= len(self.corners):
                return False
            spans.append(range(int(low), int(high) + 1))
        return all(corner in self.corners for corner in itertools.product(*spans))


def swept_by(entry: nodes.MapEntry, moving: dict[int, symbolic.SymbolicType]) -> dict[int, tuple] | None:
    """The range each index of ``moving`` runs over in the map ``entry``, or ``None`` unless each is a parameter plus an
    offset, no two the same one, and no parameter is left over (over an empty range nothing would be stored)."""
    if any(not conn.startswith("IN_") for conn in entry.in_connectors):
        return None
    ranges = dict(zip(entry.map.params, entry.map.range.ranges))
    box, used = {}, set()
    for axis, index in moving.items():
        params = [sym for sym in index.free_symbols if str(sym) in ranges]
        if len(params) != 1 or str(params[0]) in used:
            return None
        offset = symbolic.simplify(index - params[0])
        low, high, step = ranges[str(params[0])]
        if step != 1 or any(str(sym) in ranges for sym in offset.free_symbols):
            return None
        used.add(str(params[0]))
        box[axis] = (low + offset, high + offset, 1)
    return box if len(used) == len(ranges) else None


def values_taken(state: SDFGState, node: nodes.AccessNode, handed_on: nodes.Node | None = None) -> list[Subset | None]:
    """The subsets of ``node``'s data that something takes from it or adds to; an edge to the map exit ``handed_on``
    passes the stored values out and takes none."""
    taken = [
        edge.data.get_src_subset(edge, state)
        for edge in state.out_edges(node)
        if not edge.data.is_empty() and edge.dst is not handed_on
    ]
    return taken + [
        edge.data.get_dst_subset(edge, state)
        for edge in state.in_edges(node)
        if not edge.data.is_empty() and (edge.data.wcr is not None or isinstance(edge.src, nodes.NestedSDFG))
    ]


def body_stores_every_read(state: SDFGState, zeroed: nodes.AccessNode, written: nodes.AccessNode) -> bool:
    """Whether nothing reads the fill of ``zeroed`` because the map writing ``written`` stores, in several stores of its
    body, every element that is read afterwards, in that body or after the map (the 25 elements of a 5 by 5 matrix per
    grid point). :func:`covers_every_element` answers for a map with a single store."""
    sdfg, name = state.sdfg, zeroed.data
    writers = OrderedSet(edge.src for edge in state.in_edges(written) if not edge.data.is_empty())
    if not sdfg.arrays[name].transient or len(writers) != 1 or not isinstance(writers[0], nodes.MapExit):
        return False
    exit_node = writers[0]
    entry = state.entry_node(exit_node)
    if state.entry_node(entry) is not None or reads_into_scope(state, entry, name):
        return False
    if name in loop_analysis.control_reads(sdfg) or any(
        node.data == name for other in sdfg.states() if other is not state for node in other.data_nodes()
    ):
        return False
    scope = set(state.scope_subgraph(entry).nodes())
    accesses = [node for node in state.data_nodes() if node.data == name and node is not zeroed]
    inside = [node for node in accesses if node in scope]
    after = [node for node in accesses if node not in scope]
    downstream = set(state.bfs_nodes(written))
    if any(node is not written and node not in downstream for node in after):
        return False
    facts = sdfg.facts()
    for first in inside:
        edges = [edge for edge in state.in_edges(first) if not edge.data.is_empty()]
        if state.entry_node(first) is not entry or any(
            not isinstance(edge.src, nodes.Tasklet) or not analysis.stores_whole_subset(edge) for edge in edges
        ):
            continue
        later = set(state.bfs_nodes(first))
        stores = BodyStores.of([edge.data.get_dst_subset(edge, state) for edge in edges])
        if stores is None or any(node is not first and node not in later for node in inside):
            continue
        box = swept_by(entry, stores.moving)
        if box is None:
            continue
        here = {axis: (index, index, 1) for axis, index in stores.moving.items()}
        in_body = [subset for node in inside for subset in values_taken(state, node, exit_node)]
        behind = [subset for node in after for subset in values_taken(state, node)]
        if all(stores.cover(read, here, facts) for read in in_body) and all(
            stores.cover(read, box, facts) for read in behind
        ):
            return True
    return False


def copy_covers(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], desc: data.Array, fixed: Fixed, reads: Reads | None = None
) -> bool:
    """Whether the copy ``edge`` writes every element of ``desc`` (``fixed`` axes at that one index) or read."""
    if edge.data.dynamic or edge.data.wcr is not None or edge.src.data == edge.dst.data or from_a_view(state, edge):
        return False
    subset = edge.data.get_dst_subset(edge, state)
    if subset is None or len(subset.ranges) != len(desc.shape):
        return False
    if reads is not None and isinstance(subset, Range) and reads.covered_by(edge.dst.data, subset):
        return True
    for axis, ((begin, end, step), extent) in enumerate(zip(subset.ranges, desc.shape)):
        if axis in fixed:
            if begin != end or symbolic.simplify(begin - fixed[axis]) != 0:
                return False
        elif symbolic.simplify(begin) != 0 or step != 1 or symbolic.simplify(end + 1 - extent) != 0:
            return False
    return True


def overwritten_in_state(
    state: SDFGState, name: str, desc: data.Array, fixed: Fixed | None = None, reads: Reads | None = None
) -> bool:
    """Whether a map in ``state`` overwrites ``name`` (``fixed`` axes at one index) before the state reads it."""
    accesses = [n for n in state.data_nodes() if n.data == name]
    for written in accesses:
        if not covers_every_element(state, written, desc, fixed, reads):
            continue
        downstream = set(state.bfs_nodes(written))
        if all(n is written or n in downstream for n in accesses):
            return True
    return False


def dead_fill(
    state: SDFGState, fill: FillLibraryNode, reads: Reads | None = None
) -> tuple[nodes.AccessNode, Kept] | None:
    """The access node ``fill`` writes and what of it is dead, or ``None``."""
    if any(not e.data.is_empty() for e in state.in_edges(fill)):
        return None
    out_edges = state.out_edges(fill)
    if len(out_edges) != 1 or not isinstance(out_edges[0].dst, nodes.AccessNode):
        return None
    zeroed = out_edges[0].dst
    sdfg = state.sdfg
    desc = sdfg.arrays[zeroed.data]
    if not isinstance(desc, data.Array) or isinstance(desc, data.View):
        return None
    if not desc.transient:
        if sdfg.parent is not None:
            return None
        reads = None
    subset = out_edges[0].data.subset
    if subset is None or symbolic.simplify(subset.num_elements() - desc.total_size) != 0:
        return None
    if any(not e.data.is_empty() for e in state.out_edges(zeroed)) or len(state.in_edges(zeroed)) != 1:
        return None
    others = [n for n in state.data_nodes() if n.data == zeroed.data and n is not zeroed]
    reachable = set(state.bfs_nodes(zeroed))
    for written in others:
        if written not in reachable:
            continue
        if body_stores_every_read(state, zeroed, written):
            return zeroed, (-1, ())
        whole = covers_every_element(state, written, desc, reads=reads)
        left = (-1, ()) if whole else copy_leaves(state, written, desc)
        if left is None:
            continue
        downstream = set(state.bfs_nodes(written))
        if all(n is written or n in downstream for n in others):
            return zeroed, left
    if not others and overwritten_after(state, zeroed.data, desc, reads):
        return zeroed, (-1, ())
    return None


def copy_leaves(state: SDFGState, written: nodes.AccessNode, desc: data.Array) -> Kept | None:
    """What a copy into ``written`` leaves of ``desc``: ``(axis, (begin, end, 1))`` when it writes the whole array but a
    prefix or suffix of one axis, ``(-1, ())`` when it writes all of it; ``None`` for anything else."""
    in_edges = state.in_edges(written)
    if len(in_edges) != 1 or not isinstance(in_edges[0].src, nodes.AccessNode):
        return None
    edge = in_edges[0]
    if edge.data.dynamic or edge.data.wcr is not None or edge.src.data == edge.dst.data or from_a_view(state, edge):
        return None
    subset = edge.data.get_dst_subset(edge, state)
    if subset is None or len(subset.ranges) != len(desc.shape):
        return None
    left: Kept = (-1, ())
    for axis, ((begin, end, step), extent) in enumerate(zip(subset.ranges, desc.shape)):
        low, high = symbolic.simplify(begin) == 0, symbolic.simplify(end + 1 - extent) == 0
        if low and high and step == 1:
            continue
        if left[0] != -1 or step != 1 or low == high:
            return None
        left = (axis, (end + 1, extent - 1, 1)) if low else (axis, (0, begin - 1, 1))
    return left


def dead_part_of_fill_map(
    state: SDFGState, entry: nodes.MapEntry, reads: Reads | None = None
) -> tuple[nodes.AccessNode, Kept] | None:
    """The array a top-level map writes and what of it is dead, or ``None``."""
    exit_node = state.exit_node(entry)
    out_edges = state.out_edges(exit_node)
    if not out_edges or any(not isinstance(edge.dst, nodes.AccessNode) for edge in out_edges):
        return None
    result = None
    for out_edge in out_edges:
        zeroed = out_edge.dst
        desc = state.sdfg.arrays[zeroed.data]
        if not desc.transient or not isinstance(desc, data.Array) or isinstance(desc, data.View):
            return None
        if any(not e.data.is_empty() for e in state.out_edges(zeroed)) or len(state.in_edges(zeroed)) != 1:
            return None
        if not covers_every_element(state, zeroed, desc):
            return None
        scope = state.scope_subgraph(entry).nodes()
        if any(isinstance(n, nodes.CodeNode) and n.has_side_effects(state.sdfg) for n in scope):
            return None
        others = [n for n in state.data_nodes() if n.data == zeroed.data and n is not zeroed]
        reachable = set(state.bfs_nodes(zeroed))
        dead = None
        for written in others:
            if written not in reachable:
                continue
            if body_stores_every_read(state, zeroed, written):
                dead = (zeroed, (-1, ()))
                break
            left = copy_leaves(state, written, desc)
            if left is None and covers_every_element(state, written, desc, reads=reads):
                left = (-1, ())
            if left is None:
                continue
            downstream = set(state.bfs_nodes(written))
            if all(n is written or n in downstream for n in others):
                dead = (zeroed, left)
                break
        if dead is None and not others and overwritten_after(state, zeroed.data, desc, reads):
            dead = (zeroed, (-1, ()))
        if dead is None and not others:
            left = recurrence_leaves(state, zeroed.data, desc)
            dead = None if left is None else (zeroed, left)
        if dead is None:
            return None
        if dead[1][0] != -1 and (len(out_edges) > 1 or not narrows(state, entry, dead[1][0])):
            return None
        result = dead
    return result


def fill_index(state: SDFGState, entry: nodes.MapEntry, axis: int) -> tuple[str, symbolic.SymbolicType] | None:
    """The parameter of ``entry`` whose value plus an offset is the one row the fill writes along ``axis``, with that
    offset; ``None`` when the map's body writes the axis some other way, as a nested body writing it whole does."""
    begin, end, _ = data_in_edges(state, state.exit_node(entry))[0].data.subset.ranges[axis]
    index = symbolic.pystr_to_symbolic(begin)
    params = [sym for sym in index.free_symbols if str(sym) in entry.map.params]
    if begin != end or len(params) != 1:
        return None
    offset = symbolic.simplify(index - params[0])
    return None if params[0] in offset.free_symbols else (str(params[0]), offset)


def narrows(state: SDFGState, entry: nodes.MapEntry, axis: int) -> bool:
    """Whether :func:`narrow_fill_map` can restrict ``axis``: a parameter indexes it, or a fill node writes it. Any
    other body goes on writing the axis whole, whatever its memlet is narrowed to."""
    writers = [edge.src for edge in state.in_edges(state.exit_node(entry))]
    return fill_index(state, entry, axis) is not None or all(isinstance(n, FillLibraryNode) for n in writers)


def narrow_fill_map(state: SDFGState, entry: nodes.MapEntry, left: Kept) -> None:
    """Restrict the map writing ``zeroed`` to the ``left`` part of one axis, or drop the map when nothing is left."""
    axis, kept = left
    if axis == -1:
        scope = state.scope_subgraph(entry).nodes()
        sources = {e.src for e in state.in_edges(entry)}
        outputs = [
            edge.dst for edge in state.out_edges(state.exit_node(entry)) if isinstance(edge.dst, nodes.AccessNode)
        ]
        state.keep_order_through([*scope, *outputs])
        state.remove_nodes_from([*scope, *outputs])
        state.remove_nodes_from([n for n in sources if isinstance(n, nodes.AccessNode) and state.degree(n) == 0])
        return
    exit_node = state.exit_node(entry)
    outer = state.out_edges(exit_node)[0]
    indexed = fill_index(state, entry, axis)
    if indexed is not None:
        param, offset = indexed
        entry.map.range[entry.map.params.index(param)] = (kept[0] - offset, kept[1] - offset, 1)
    else:
        # A fill node writes what its memlet names
        inner = data_in_edges(state, exit_node)[0]
        inner.data.subset[axis] = kept
        inner.data.volume = inner.data.subset.num_elements()
    outer.data.subset[axis] = kept
    outer.data.volume = outer.data.subset.num_elements()


def drop_fill(state: SDFGState, fill: FillLibraryNode, zeroed: nodes.AccessNode) -> None:
    """Remove ``fill`` and the access node it writes, keeping any order that ran through them."""
    state.keep_order_through([fill, zeroed])
    state.remove_node(fill)
    state.remove_node(zeroed)


def fill_map_entry(state: SDFGState, zeroed: nodes.AccessNode) -> nodes.MapEntry | None:
    """The entry of the top-level map that alone writes ``zeroed`` and reads nothing (``np.zeros`` lowered as a map),
    or ``None``."""
    producers = state.in_edges(zeroed)
    if len(producers) != 1 or not isinstance(producers[0].src, nodes.MapExit):
        return None
    exit_node = producers[0].src
    entry = state.entry_node(exit_node)
    if state.entry_node(entry) is not None or len(state.out_edges(exit_node)) != 1:
        return None
    if any(not edge.data.is_empty() for edge in state.in_edges(entry)):
        return None
    if any(
        isinstance(n, nodes.CodeNode) and n.has_side_effects(state.sdfg) for n in state.scope_subgraph(entry).nodes()
    ):
        return None
    return entry


def blocks_within(block: ControlFlowBlock) -> Iterator[ControlFlowBlock]:
    """``block`` and every block nested in it, through regions, loops and branches."""
    yield block
    if isinstance(block, ConditionalBlock):
        for cond, branch in block.branches:
            yield from blocks_within(branch)
    elif isinstance(block, AbstractControlFlowRegion):
        for inner in block.nodes():
            yield from blocks_within(inner)


def touches(block: ControlFlowBlock, name: str, reads_only: bool = False) -> bool:
    """Whether anything in ``block`` reads ``name`` -- or, unless ``reads_only``, accesses it at all."""
    for inner in blocks_within(block):
        if name in loop_analysis.control_reads(inner, nested=False):
            return True
        if not isinstance(inner, SDFGState):
            continue
        for node in inner.data_nodes():
            if node.data != name:
                continue
            if not reads_only:
                return True
            if any(not e.data.is_empty() for e in inner.out_edges(node)):
                return True
            if analysis.has_wcr_in_edge(inner, node):
                return True
    return False


def unconditional_successor(graph: ControlFlowRegion, block: ControlFlowBlock, name: str) -> ControlFlowBlock | None:
    """The one block ``block`` always passes to in ``graph``, if its only out edge does not read ``name``."""
    out_edges = graph.out_edges(block)
    if len(out_edges) != 1 or not out_edges[0].data.is_unconditional() or name in out_edges[0].data.read_symbols():
        return None
    return out_edges[0].dst


def overwritten_by(
    block: ControlFlowBlock, name: str, desc: data.Array, fixed: Fixed | None = None, reads: Reads | None = None
) -> bool:
    """Whether executing ``block`` overwrites ``name`` whole (``fixed`` axes at one index) before it reads it."""
    if isinstance(block, SDFGState):
        return overwritten_in_state(block, name, desc, fixed, reads)
    if isinstance(block, ConditionalBlock):
        if name in loop_analysis.control_reads(block, nested=False) or not any(
            condition is None for condition, branch in block.branches
        ):
            return False
        return all(
            overwritten_from(branch, branch.start_block, name, desc, fixed, reads) is True
            for cond, branch in block.branches
        )
    if isinstance(block, LoopRegion):
        return not fixed and overwritten_by_loop(block, name, desc)
    if isinstance(block, ControlFlowRegion) and block.nodes():
        return overwritten_from(block, block.start_block, name, desc, fixed, reads) is True
    return False


def overwritten_by_loop(loop: LoopRegion, name: str, desc: data.Array) -> bool:
    """Whether ``loop`` sweeps one axis of ``name`` from 0 to its extent, each iteration overwriting that slice unread."""
    variable = loop.loop_variable
    if not variable or loop_analysis.loop_jumps(loop) or touches(loop, name, reads_only=True):
        return False
    if any(isinstance(b, ReturnBlock) for b in blocks_within(loop)):
        return False
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if start is None or end is None or loop_analysis.get_loop_stride(loop) != 1 or symbolic.simplify(start) != 0:
        return False
    axes = [axis for axis, extent in enumerate(desc.shape) if symbolic.simplify(end + 1 - extent) == 0]
    if not axes or not loop.nodes():
        return False
    # The body's chain from its start: a block on it runs every iteration, since nothing jumps out.
    block = loop.start_block
    index = symbolic.pystr_to_symbolic(variable)
    while block is not None:
        if any(overwritten_by(block, name, desc, {axis: index}) for axis in axes):
            return True
        block = unconditional_successor(loop, block, name)
    return False


def recurrence_leaves(state: SDFGState, name: str, desc: data.Array) -> Kept | None:
    """What of ``name`` a recurrence loop right after ``state`` leaves visible, or ``None``."""
    graph = state.parent_graph
    loop = unconditional_successor(graph, state, name)
    while loop is not None and not touches(loop, name):
        loop = unconditional_successor(graph, loop, name)
    if not isinstance(loop, LoopRegion) or not loop.loop_variable or loop_analysis.loop_jumps(loop):
        return None
    if any(
        isinstance(b, ReturnBlock) or name in loop_analysis.control_reads(b, nested=False) for b in blocks_within(loop)
    ):
        return None
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if start is None or end is None or loop_analysis.get_loop_stride(loop) != 1:
        return None
    index = symbolic.pystr_to_symbolic(loop.loop_variable)
    states = [b for b in blocks_within(loop) if isinstance(b, SDFGState)]
    reads: list[Range] = []
    for inner in states:
        for node in inner.data_nodes():
            if node.data != name:
                continue
            if analysis.has_wcr_in_edge(inner, node):
                return None
            for edge in inner.out_edges(node):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_src_subset(edge, inner)
                if not isinstance(subset, Range) or edge.data.dynamic:
                    return None
                reads.append(subset)
    # The body's chain from its start runs every iteration: one of its blocks must write row ``v + c`` whole
    block = loop.start_block
    while block is not None:
        if isinstance(block, SDFGState):
            for written in [n for n in block.data_nodes() if n.data == name and is_written(block, n)]:
                for axis in range(len(desc.shape)):
                    subset = block.in_edges(written)[0].data.get_dst_subset(block.in_edges(written)[0], block)
                    if subset is None or len(subset.ranges) != len(desc.shape):
                        continue
                    offset = symbolic.simplify(subset.ranges[axis][0] - index)
                    if not offset.is_Integer or not covers_every_element(
                        block, written, desc, {axis: index + offset}, reading_other_rows=True
                    ):
                        continue
                    if symbolic.simplify(end + offset + 1 - desc.shape[axis]) != 0:
                        continue
                    if all(read_before(subset_read, axis, index, offset) for subset_read in reads):
                        kept_end = symbolic.simplify(start + offset - 1)
                        return (-1, ()) if kept_end == -1 else (axis, (0, kept_end, 1))
        block = unconditional_successor(loop, block, name)
    return None


def read_before(subset: Range, axis: int, index: symbolic.SymbolicType, offset: symbolic.SymbolicType) -> bool:
    """Whether ``subset`` reads ``axis`` at one row ``index + d`` with ``d`` a number below ``offset``."""
    begin, end = subset.ranges[axis][0], subset.ranges[axis][1]
    if begin != end:
        return False
    distance = symbolic.simplify(begin - index)
    return bool(distance.is_Integer and distance < offset)


def overwritten_from(
    graph: ControlFlowRegion,
    block: ControlFlowBlock | None,
    name: str,
    desc: data.Array,
    fixed: Fixed,
    reads: Reads | None = None,
) -> bool | None:
    """Follow ``graph``'s unconditional chain from ``block`` to the first block touching ``name``.

    :returns: whether that block overwrites ``name`` before reading it; ``None`` if the chain ends or
              branches before any block touches it.
    """
    while block is not None:
        if touches(block, name):
            return overwritten_by(block, name, desc, fixed, reads)
        block = unconditional_successor(graph, block, name)
    return None


def overwritten_after(state: SDFGState, name: str, desc: data.Array, reads: Reads | None = None) -> bool:
    """Whether the control flow after ``state`` overwrites ``name`` whole before anything reads it."""
    block: ControlFlowBlock = state
    while True:
        graph = block.parent_graph
        following = unconditional_successor(graph, block, name)
        while following is not None:
            if touches(following, name):
                return overwritten_by(following, name, desc, {}, reads)
            block, following = following, unconditional_successor(graph, following, name)
        # The chain ran out untouched: at the end of a plain region or a branch, control passes on after it.
        if (
            graph.out_degree(block) != 0
            or isinstance(graph, (LoopRegion, SDFG))
            or isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock))
        ):
            return False
        block = graph.parent_graph if isinstance(graph.parent_graph, ConditionalBlock) else graph


def overwriter(state: SDFGState, written: nodes.AccessNode) -> nodes.AccessNode | None:
    """The access node whose writes overwrite all ``written`` takes before anything reads it, or ``None``."""
    name = written.data
    if any(not edge.data.is_empty() for edge in state.out_edges(written)):
        return None
    incoming = [edge for edge in state.in_edges(written) if not edge.data.is_empty()]
    if any(isinstance(state.memlet_path(edge)[0].src, nodes.NestedSDFG) for edge in incoming):
        return None
    writes = [edge.data.get_dst_subset(edge, state) for edge in incoming]
    if not writes or any(subset is None for subset in writes):
        return None
    after = reachable_nodes(state, written)
    before = reachable_nodes(state, written, forward=False)
    others = [n for n in state.data_nodes() if n.data == name and n is not written]
    for node in others:
        if node not in after:
            continue
        edges = [edge for edge in state.in_edges(node) if not edge.data.is_empty()]
        if any(edge.data.wcr is not None or edge.data.dynamic for edge in edges):
            continue
        # A library node may read its output with no edge saying so.
        if any(isinstance(state.memlet_path(edge)[0].src, nodes.LibraryNode) for edge in edges):
            continue
        # A map counts by its leaf memlets: a propagated memlet only bounds the stores.
        cover: list[subsets.Range] = []
        for edge in edges:
            if isinstance(edge.src, nodes.MapExit):
                boxes = exact_writes(state, edge.src, name)
                cover += boxes or []
            elif isinstance(edge.src, nodes.Tasklet):
                cover += exact_writes(state, edge.src, name) or []
            elif isinstance(edge.src, nodes.AccessNode) and not from_a_view(state, edge):
                subset = edge.data.get_dst_subset(edge, state)
                if isinstance(subset, subsets.Range):
                    cover.append(subset)
        if not cover or not all(subsets_cover(cover, subset, symbolic.Facts.none()) for subset in writes):
            continue
        later = reachable_nodes(state, node)
        if all(other is node or other in before or other in later for other in others):
            return node
    return None


def exact_writes(state: SDFGState, writer: nodes.Node, name: str) -> list[subsets.Range] | None:
    """The elements of ``name`` ``writer`` (a tasklet, or the exit of a one-level map of tasklets) writes for sure,
    as boxes, or ``None`` when its memlets do not say exactly."""
    if isinstance(writer, nodes.Tasklet):
        leaves = [edge for edge in state.out_edges(writer) if edge.data.data == name]
        params: dict[str, Any] = {}
    else:
        entry = state.entry_node(writer)
        leaves = [edge for edge in state.in_edges(writer) if edge.data.data == name]
        if any(not isinstance(edge.src, nodes.Tasklet) for edge in leaves):
            return None
        params = {p: r for p, r in zip(entry.map.params, entry.map.range) if r[2] == 1}
        if len(params) != len(entry.map.params):
            return None
    boxes = []
    for edge in leaves:
        if not isinstance(edge.data.subset, subsets.Range) or not analysis.stores_whole_subset(edge):
            return None
        ranges = []
        used: list[str] = []
        for begin, end, step in edge.data.subset.ranges:
            named = [
                str(s) for s in symbolic.free_symbols_and_functions(begin) | symbolic.free_symbols_and_functions(end)
            ]
            inner = [p for p in named if p in params]
            if not inner:
                ranges.append((begin, end, step))
                continue
            if len(inner) != 1 or begin != end or inner[0] in used:
                return None
            param = inner[0]
            offset = symbolic.simplify(begin - symbolic.pystr_to_symbolic(param))
            if param in {str(s) for s in symbolic.free_symbols_and_functions(offset)}:
                return None
            low, high, stride = params[param]
            used.append(param)
            ranges.append((low + offset, high + offset, 1))
        boxes.append(subsets.Range(ranges))
    return boxes or None


def computes_only(state: SDFGState, writer: nodes.Node) -> list[nodes.Node] | None:
    """The nodes of ``writer``'s computation (the tasklet, or its map scope) when they are side-effect free
    tasklets and maps only, else ``None``."""
    if isinstance(writer, nodes.Tasklet):
        found: list[nodes.Node] = [writer]
    else:
        found = list(state.scope_subgraph(state.entry_node(writer)).nodes())
    for node in found:
        if isinstance(node, nodes.Tasklet):
            if node.has_side_effects(state.sdfg):
                return None
        elif not isinstance(node, (nodes.MapEntry, nodes.MapExit)):
            return None
    return found


def overwritten_in_scope(state: SDFGState, entry: nodes.MapEntry, writer: nodes.Node) -> bool:
    """Whether a direct child of ``entry``'s body reachable from ``writer`` covers what ``writer`` writes through the
    body's exit (module docstring)."""
    exit_node = state.exit_node(entry)
    outs = [edge for edge in state.out_edges(writer) if not edge.data.is_empty()]
    if not outs or any(edge.dst is not exit_node for edge in outs):
        return False
    names = {edge.data.data for edge in outs}
    if len(names) != 1:
        return False
    (name,) = names
    if any(edge.data.data == name for edge in state.in_edges(entry)):
        return False
    body = state.scope_subgraph(entry).nodes()
    if any(isinstance(node, nodes.AccessNode) and node.data == name for node in body):
        return False
    if computes_only(state, writer) is None:
        return False
    written = [edge.data.subset for edge in outs]
    scope = state.scope_dict()
    after = reachable_nodes(state, writer)
    for other in state.in_edges(exit_node):
        later = other.src
        if (
            later is writer
            or later not in after
            or scope.get(later) is not entry
            and not (isinstance(later, nodes.MapExit) and scope.get(state.entry_node(later)) is entry)
        ):
            continue
        boxes = exact_writes(state, later, name)
        if boxes is not None and all(subsets_cover(boxes, subset, symbolic.Facts.none()) for subset in written):
            return True
    return False


def drop_writer(state: SDFGState, writer: nodes.Node) -> None:
    """Remove ``writer``'s computation, keeping every order it gave and pruning the connectors it alone used."""
    found = computes_only(state, writer)
    head = writer if isinstance(writer, nodes.Tasklet) else state.entry_node(writer)
    state.keep_order_through(found)
    edges: list[MultiConnectorEdge[Memlet]] = data_in_edges(state, head)
    edges += data_out_edges(state, writer)
    for edge in edges:
        sdutil.remove_edge_and_dangling_path(state, edge)
    state.remove_nodes_from([node for node in found if node in state.nodes()])


def same(a: symbolic.SymbolicType, b: symbolic.SymbolicType) -> bool:
    """Whether two index expressions are provably one value (no sign assumptions: an index may be 0)."""
    return symbolic.equal(a, b, is_length=False) is True


def enclosing_loops(state: SDFGState, loop: LoopRegion) -> list[LoopRegion] | None:
    """The loops between ``state`` and ``loop`` (innermost first), or ``None`` when a conditional is in between."""
    loops = []
    region = state.parent_graph
    while region is not loop:
        if isinstance(region, ConditionalBlock) or region is None or isinstance(region, SDFG):
            return None
        if isinstance(region, LoopRegion):
            loops.append(region)
        region = region.parent_graph
    return loops


def swept_interval(
    begin: symbolic.SymbolicType, end: symbolic.SymbolicType, loops: list[LoopRegion]
) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType] | None:
    """The interval ``[begin, end]`` of one axis covers over the unit-stride ``loops``: a ``c + v`` index sweeps
    ``[c + start, c + last]``, a ``c - v`` one ``[c - last, c - start]``; an axis naming no loop variable is itself.
    Anything else is ``None``."""
    names = {loop.loop_variable: loop for loop in loops}
    used = {str(s) for s in symbolic.pystr_to_symbolic(begin).free_symbols} & names.keys()
    if not used:
        return begin, end
    if len(used) != 1 or not same(begin, end):
        return None
    loop = names[used.pop()]
    start, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if start is None or last is None or not same(loop_analysis.get_loop_stride(loop), 1):
        return None
    index = symbolic.pystr_to_symbolic(begin)
    var = next(s for s in index.free_symbols if str(s) == loop.loop_variable)
    for sign in (1, -1):
        offset = index - sign * var
        if loop.loop_variable not in {str(s) for s in offset.free_symbols}:
            return (start + offset, last + offset) if sign == 1 else (offset - last, offset - start)
    return None


def tiles_every_iteration(loop: LoopRegion, name: str, desc: data.Data) -> bool:
    """Whether the unconditional writes of ``name`` in one iteration of ``loop`` cover all of it: every axis whole but
    one, along which some of the swept intervals chain from 0 to its extent."""
    intervals: dict[int, list[tuple[symbolic.SymbolicType, symbolic.SymbolicType]]] = {}
    for state in [block for block in loop.all_control_flow_blocks() if isinstance(block, SDFGState)]:
        accesses = [n for n in state.data_nodes() if n.data == name]
        if not accesses:
            continue
        loops = enclosing_loops(state, loop)
        scopes = state.scope_dict()
        for node in accesses:
            if analysis.has_wcr_in_edge(state, node):
                return False
            for edge in state.in_edges(node):
                if edge.data.is_empty():
                    continue
                if loops is None or scopes[node] is not None:
                    return False
                # A dynamic or nested write may store nothing.
                if any(e.data.dynamic or isinstance(e.src, nodes.NestedSDFG) for e in state.memlet_tree(edge).leaves()):
                    return False
                subset = edge.data.get_dst_subset(edge, state)
                if not isinstance(subset, Range) or len(subset.ranges) != len(desc.shape):
                    return False
                partial = [
                    axis
                    for axis, ((b, e, step), extent) in enumerate(zip(subset.ranges, desc.shape))
                    if not (same(b, 0) and same(e, extent - 1) and same(step, 1))
                ]
                if len(partial) > 1:
                    return False
                # A nested loop may not run: only the tiles, which shrink with its trips, cover anyway.
                if not partial and not loops:
                    return True
                if not partial:
                    return False
                (axis,) = partial
                begin, end, step = subset.ranges[axis]
                swept = swept_interval(begin, end, loops) if same(step, 1) else None
                if swept is None:
                    return False
                intervals.setdefault(axis, []).append(swept)
    if len(intervals) != 1:
        return False
    ((axis, spans),) = intervals.items()
    reach, pending = 0, list(spans)
    while not same(reach, desc.shape[axis]):
        following = next((span for span in pending if same(span[0], reach)), None)
        if following is None:
            return False
        pending.remove(following)
        reach = following[1] + 1
    return True


def dead_loop_fills(
    sdfg: SDFG, loop: LoopRegion, candidates: set[str]
) -> list[tuple[SDFGState, nodes.AccessNode, FillLibraryNode | nodes.MapExit]]:
    """The fills and fill maps outside ``loop`` of the ``candidates`` (filled transients ``loop`` accesses) whose values no
    iteration and nothing after the loop observes."""
    inside = set(loop.all_control_flow_blocks())
    outside: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
    for state in sdfg.states():
        if state in inside:
            continue
        for node in state.data_nodes():
            if node.data in candidates:
                outside.setdefault(node.data, []).append((state, node))
    # Every access outside the loop must be a lone constant fill: checked first, before the loop-wide analyses.
    filled: dict[str, list[tuple[SDFGState, nodes.AccessNode, FillLibraryNode | nodes.MapExit]]] = {}
    for name in sorted(outside):
        if isinstance(sdfg.arrays[name], data.View):
            continue
        fills = []
        for state, node in outside[name]:
            producers = state.in_edges(node)
            if state.out_degree(node) != 0 or len(producers) != 1:
                break
            producer = producers[0].src
            if isinstance(producer, FillLibraryNode):
                if state.in_degree(producer) != 0 or state.out_degree(producer) != 1:
                    break
            elif fill_map_entry(state, node) is None:
                break
            fills.append((state, node, producer))
        else:
            if fills:
                filled[name] = fills
    if not filled:
        return []
    written = loop.read_and_write_sets()[1]
    flow_reads = control_flow_reads_outside(sdfg, loop)
    found = []
    for name, fills in filled.items():
        if name not in written or name in flow_reads:
            continue
        if tiles_every_iteration(loop, name, sdfg.arrays[name]) and not carried_local_transients(loop, {name}):
            found.extend(fills)
    return found


def is_transient_array(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` is a plain transient array of ``sdfg`` (never a view, a scalar or an argument)."""
    desc = sdfg.arrays.get(name)
    return type(desc) is data.Array and desc.transient


def is_coverable_array(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` is a plain array the covered-write row covers: transient or program argument, never a view."""
    desc = sdfg.arrays.get(name)
    return type(desc) is data.Array and not isinstance(desc, data.View)


def is_fill_array(sd: SDFG, name: str) -> bool:
    """Whether ``name`` may lose its fill: a transient, or an argument of the outermost SDFG."""
    desc = sd.arrays.get(name)
    if not isinstance(desc, data.Array) or isinstance(desc, data.View):
        return False
    return desc.transient or sd.parent is None


def max_peel_distance() -> int:
    """The largest kill distance the peel acts on."""
    return 4


class CarriedStore(NamedTuple):
    """A store whose value a later iteration overwrites unread."""

    name: str
    dead_edge: MultiConnectorEdge[Memlet]
    distance: int


def symbol_named(expr: sympy.Basic, name: str) -> sympy.Symbol | None:
    """The symbol OBJECT called ``name`` inside ``expr``, or ``None``."""
    return next((s for s in expr.free_symbols if str(s) == name), None)


def constant_offset_on_axis(subset: Subset, loop_var: str) -> tuple[int, int] | None:
    """``(axis, offset)`` for a subset that is the single point ``i + offset`` on exactly one axis and loop-invariant
    everywhere else, else ``None``."""
    found: tuple[int, int] | None = None
    for axis, (begin, end, step) in enumerate(subset.ndrange()):
        begin, end = symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(end)
        if (
            symbolic.simplify(as_expr(end) - as_expr(begin)) != 0
            or symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(step)) - 1) != 0
        ):
            return None
        ivar = symbol_named(begin, loop_var)
        if ivar is None:
            continue  # loop-invariant index: fine on any axis, and not the carried one
        if found is not None:
            return None  # the loop variable steers two axes; the overlap is not a shift
        offset = symbolic.simplify(begin - ivar)
        if not as_basic(offset).is_Integer:
            return None
        found = (axis, int(as_expr(offset)))
    return found


def body_is_analyzable(loop: LoopRegion) -> list[SDFGState] | None:
    """The body as a straight-line chain of states, or ``None`` for anything this pass will not read."""
    blocks = list(loop.nodes())
    if not blocks or any(not isinstance(b, SDFGState) for b in blocks):
        return None
    for edge in loop.edges():
        if edge.data.assignments or not edge.data.is_unconditional():
            return None
    if any(loop.out_degree(b) > 1 or loop.in_degree(b) > 1 for b in blocks):
        return None
    order: list[SDFGState] = []
    node = loop.start_block
    seen = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        order.append(node)
        succ = list(loop.successors(node))
        node = succ[0] if succ else None
    if len(order) != len(blocks):
        return None  # not one chain
    if any(isinstance(n, nodes.NestedSDFG) for st in order for n in st.nodes()):
        return None
    return order


def find_killed_store(loop: LoopRegion, body: list[SDFGState], stride: int) -> tuple[SDFGState, CarriedStore] | None:
    """The one store the loop provably overwrites unread, with the state owning it, or ``None``."""
    ambiguous: set = set()
    stores: dict[str, list[tuple[SDFGState, Any, subsets.Subset, int, int]]] = {}
    for state in body:
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode):
                continue
            if state.sdfg.arrays[node.data].transient:
                ambiguous.add(node.data)
            for edge in state.in_edges(node):
                written = edge.data.get_dst_subset(edge, state)
                # Another output of the tasklet still needs it, which the drop could not keep valid.
                shared = isinstance(edge.src, nodes.Tasklet) and len(edge.src.out_connectors) > 1
                # A dynamic store may not happen, so it kills nothing.
                if edge.data.wcr is not None or edge.data.dynamic or written is None or shared:
                    ambiguous.add(node.data)
                    continue
                spot = constant_offset_on_axis(written, loop.loop_variable)
                if spot is None:
                    ambiguous.add(node.data)
                    continue
                stores.setdefault(node.data, []).append((state, edge, written, spot[0], spot[1]))

    for name, found in stores.items():
        if name in ambiguous or len(found) < 2:
            continue
        for dead_state, dead_edge, dead_written, dead_axis, dead_off in found:
            for *unused, kill_edge, kill_written, kill_axis, kill_off in found:
                if kill_edge is dead_edge or kill_axis != dead_axis or kill_off >= dead_off:
                    continue
                # The other axes name one element only if they are the same.
                dead_at, kill_at = dead_written.ranges, kill_written.ranges
                if any(a != b for d, (a, b) in enumerate(zip(dead_at, kill_at)) if d != dead_axis):
                    continue
                if (dead_off - kill_off) % stride != 0:
                    continue
                if not reads_are_clear(
                    body, dead_state, name, loop.loop_variable, dead_axis, kill_off, dead_off, dead_edge
                ):
                    continue
                return dead_state, CarriedStore(
                    name=name,
                    dead_edge=dead_edge,
                    distance=(dead_off - kill_off) // stride,
                )
    return None


def reads_are_clear(
    body: list[SDFGState],
    dead_state: SDFGState,
    name: str,
    loop_var: str,
    axis: int,
    kill_off: int,
    dead_off: int,
    dead_edge: MultiConnectorEdge[Memlet],
) -> bool:
    """No read of ``name`` observes the dead store -- in a later iteration, or in this one."""
    reads = read_offsets(body, name, loop_var)
    # A read at ``kill_off``: the kill READS the location it writes (``a[i] += ...``, lowered to an explicit
    # read/write rather than a WCR).
    if reads is None or any(
        spot[0] != axis or kill_off < spot[1] < dead_off or spot[1] == kill_off for *unused, spot in reads
    ):
        return False
    # A read at the dead store's OWN offset is only safe when it is that store's read-modify-write input
    for state, edge, spot in reads:
        if spot[1] != dead_off:
            continue
        order = body.index(state) - body.index(dead_state)
        # Strictly BEFORE the store, it reads what was there on entry.
        if order > 0 or order == 0 and not graphlib.has_path(state.nx, edge.dst, dead_edge.src):
            return False
    # Any later state reading the array at all is a read-after-write within the iteration.
    for state in body[body.index(dead_state) + 1 :]:
        if any(isinstance(n, nodes.AccessNode) and n.data == name and is_read(state, n) for n in state.nodes()):
            return False
    return not any(
        isinstance(n, nodes.AccessNode) and n.data == name
        for n in dead_state.bfs_nodes(dead_edge.dst)
        if n is not dead_edge.dst
    )


def read_offsets(
    body: list[SDFGState], name: str, loop_var: str
) -> list[tuple[SDFGState, MultiConnectorEdge[Memlet], tuple[int, int]]] | None:
    """Every read of ``name`` in ``body`` with its ``(axis, offset)`` along ``loop_var``, or ``None`` if one has no
    constant offset."""
    reads = []
    for state in body:
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode) or node.data != name:
                continue
            for edge in state.out_edges(node):
                read = edge.data.get_src_subset(edge, state)
                spot = None if read is None else constant_offset_on_axis(read, loop_var)
                if spot is None:
                    return None
                reads.append((state, edge, spot))
    return reads


def drop_store(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> None:
    """Remove a write edge and everything that existed only to feed it."""
    producer = edge.src
    state.remove_edge(edge)
    frontier = [producer, edge.dst]
    while frontier:
        node = frontier.pop()
        if node not in state.nodes():
            continue
        if state.out_degree(node) > 0:
            continue
        if isinstance(node, nodes.AccessNode) and not state.sdfg.arrays[node.data].transient:
            if state.in_degree(node) > 0:
                continue  # a real store into a program argument -- not ours to remove
        elif not isinstance(node, (nodes.Tasklet, nodes.AccessNode)):
            continue
        for in_edge in list(state.in_edges(node)):
            state.remove_edge(in_edge)
            frontier.append(in_edge.src)
        state.remove_node(node)


#: Why the pass pins a loop: the recomputation of elementwise reads looks for it
PINNED_BY = "the last-only scan case of EliminateDeadStores, which moved its store into a scan read only at the last element to after the loop"


def control_flow_reads(sdfg: SDFG) -> tuple[OrderedSet[str], dict[str, list[tuple[Any, Range]]]]:
    """Names in loop/branch code of ``sdfg`` (not nested SDFGs), and the array reads on its interstate edges with
    the region owning each edge."""
    reads: dict[str, list[tuple[Any, Range]]] = {}
    for region in sdfg.all_control_flow_regions():
        for edge in region.edges():
            for memlet in edge.data.get_read_memlets(sdfg.arrays):
                reads.setdefault(memlet.data, []).append((region, memlet.subset))
    return loop_analysis.control_reads(sdfg, edges=False), reads


def same_subset(a: Range, b: Range) -> bool:
    """Whether two ranges spell the same box."""
    if a == b:
        return True
    if len(a) != len(b):
        return False
    return all(
        all(symbolic.equal(x, y, is_length=False) is True for x, y in zip(ra, rb)) for ra, rb in zip(a.ranges, b.ranges)
    )


def store_source(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> nodes.AccessNode | None:
    """The one-element access node the store ``edge`` copies, directly or through a copy tasklet."""
    src = edge.src
    if isinstance(src, nodes.Tasklet):
        if src.has_side_effects(state.sdfg):
            return None
        conn = copy_input_connector(src)
        if conn is None or state.in_degree(src) != 1 or state.out_degree(src) != 1:
            return None
        src_edge = state.in_edges(src)[0]
        if src_edge.dst_conn != conn:
            return None
        src = src_edge.src
    if not isinstance(src, nodes.AccessNode):
        return None
    desc = state.sdfg.arrays[src.data]
    if not isinstance(desc, (data.Scalar, data.Array)) or isinstance(desc, data.View) or desc.total_size != 1:
        return None
    return src


def last_subset(subset: Range | None, loop_var: str, end: Any, allow_independent: bool = False) -> Range | None:
    """``subset`` with ``loop_var := end`` if it is a point indexed by ``loop_var + c`` (``c`` a number) in exactly one
    dimension."""
    # A memlet that names its source carries no destination subset
    if subset is None or subset.num_elements() != 1:
        return None
    axis = None
    offset = 0
    for k, (b, e, s) in enumerate(subset.ranges):
        free = set(symbolic.symlist(b))
        shift = symbolic.simplify(symbolic.pystr_to_symbolic(b) - symbolic.pystr_to_symbolic(loop_var))
        if free == {loop_var} and not shift.free_symbols:
            if axis is not None:
                return None
            axis, offset = k, shift
        elif free and not (allow_independent and loop_var not in free):
            return None
    if axis is None:
        return None
    ranges = list(subset.ranges)
    last = symbolic.simplify(symbolic.pystr_to_symbolic(end) + offset)
    ranges[axis] = (last, last, 1)
    return Range(ranges)


def perfect_nest(loop: LoopRegion) -> list[LoopRegion]:
    """``loop`` and every loop it holds alone, outermost first: a body of one block that is a loop nests deeper."""
    nest = [loop]
    while len(nest[-1].nodes()) == 1 and isinstance(nest[-1].nodes()[0], LoopRegion):
        nest.append(nest[-1].nodes()[0])
    return nest


def nest_last_subset(subset: Range | None, ends: dict[str, Any], assigned: OrderedSet[str]) -> Range | None:
    """``subset`` at the nest's final iteration (every iterator at its end) if it is a point the iterators index and
    no symbol the program assigns moves."""
    if subset is None or subset.num_elements() != 1:
        return None
    free = {str(s) for bounds in subset.ranges for s in symbolic.symlist(bounds[0])}
    if not free & ends.keys() or (free - ends.keys()) & assigned:
        return None
    points = []
    for bounds in subset.ranges:
        index = symbolic.pystr_to_symbolic(bounds[0])
        # The iterators as the index holds them: a symbol's identity carries its dtype
        last = {s: symbolic.pystr_to_symbolic(ends[str(s)]) for s in index.free_symbols if str(s) in ends}
        point = symbolic.simplify(index.subs(last))
        points.append((point, point, 1))
    return Range(points)


def flow_of(sdfg: SDFG, flow: dict[int, tuple[Any, ...]]) -> tuple[Any, ...]:
    """The accesses of ``sdfg`` by container, the names and array reads of its control flow (:func:`control_flow_reads`)
    and the symbols it assigns; collected once per SDFG in ``flow``, which holds while no graph changes."""
    if id(sdfg) not in flow:
        accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
        for state in sdfg.states():
            for node in state.data_nodes():
                accesses.setdefault(node.data, []).append((state, node))
        flow[id(sdfg)] = (accesses, *control_flow_reads(sdfg), loop_analysis.assigned_symbols(sdfg))
    return flow[id(sdfg)]


def nested_parent(sdfg: SDFG, child_name: str, flow: dict[int, tuple[Any, ...]]) -> dict[str, Any] | None:
    """The parent scope writing the nested ``child_name`` whole through one output connector, or ``None``. ``flow``
    is that of :func:`flow_of`, so a sweep over many outputs analyses each parent once."""
    parent_state = sdfg.parent
    nested = sdfg.parent_nsdfg_node
    if parent_state is None or nested is None or child_name not in nested.out_connectors:
        return None
    parent_sdfg = sdfg.parent_sdfg
    outputs = [
        edge for edge in parent_state.out_edges(nested) if edge.src_conn == child_name and not edge.data.is_empty()
    ]
    if len(outputs) != 1:
        return None
    path = parent_state.memlet_path(outputs[0])
    outer = path[-1].dst
    if not isinstance(outer, nodes.AccessNode):
        return None
    parent_name = outer.data
    if any(
        edge.data.data != parent_name or edge.data.other_subset is not None for edge in path if not edge.data.is_empty()
    ):
        return None
    child_desc = sdfg.arrays[child_name]
    parent_desc = parent_sdfg.arrays[parent_name]
    if not parent_desc.transient or type(parent_desc) is not data.Array:
        return None
    replacements = symbolic.symbol_replacements(nested.symbol_mapping)
    child_shape = [symbolic.replace_symbols(extent, replacements) for extent in child_desc.shape]
    if len(child_shape) != len(parent_desc.shape) or any(
        symbolic.equal(a, b) is not True for a, b in zip(child_shape, parent_desc.shape)
    ):
        return None
    parent_accesses, named, edge_reads, assigned = flow_of(parent_sdfg, flow)
    return {
        "sdfg": parent_sdfg,
        "state": parent_state,
        "node": nested,
        "name": parent_name,
        "accesses": parent_accesses.get(parent_name, []),
        "named": named,
        "edge_reads": edge_reads,
        "assigned": assigned,
    }


def stored_accesses(
    sdfg: SDFG, flow: dict[int, tuple[Any, ...]]
) -> tuple[dict[str, list[tuple[SDFGState, nodes.AccessNode]]], dict[str, dict[str, Any]]]:
    """Accesses of every transient array and of every output of ``sdfg`` that a parent transient receives, with the
    parent facts of each such output. The parent analysis runs once per array and once per parent SDFG (``flow``)."""
    accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
    nested_parents: dict[str, dict[str, Any]] = {}
    rejected: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if type(desc) is not data.Array:
                continue
            if not desc.transient and node.data not in nested_parents:
                if node.data in rejected:
                    continue
                parent = nested_parent(sdfg, node.data, flow)
                if parent is None:
                    rejected.add(node.data)
                    continue
                nested_parents[node.data] = parent
            accesses.setdefault(node.data, []).append((state, node))
    return accesses, nested_parents


def independent_last_subset(sdfg: SDFG, last: Range, scan_axis: int) -> Range | None:
    """``last`` with the map parameters around the nested ``sdfg`` expanded: the parent-side box of a scan whose other
    axes the maps around it cover whole, or ``None``."""
    parent_state = sdfg.parent
    entry = parent_state.entry_node(sdfg.parent_nsdfg_node)
    map_ranges = {}
    while entry is not None:
        if not isinstance(entry, nodes.MapEntry):
            return None
        for param, bounds in zip(entry.map.params, entry.map.range):
            if param in map_ranges:
                return None
            map_ranges[param] = bounds
        entry = parent_state.entry_node(entry)
    if not map_ranges:
        return None
    parameters = set(map_ranges)
    ranges = list(last.ranges)
    used = False
    for axis, bounds in enumerate(ranges):
        if axis == scan_axis:
            continue
        free = set(symbolic.symlist(bounds))
        independent = free & parameters
        if not independent:
            continue
        begin, end, stride = bounds
        if len(free) != 1 or len(independent) != 1:
            return None
        if symbolic.equal(begin, end, is_length=False) is not True or symbolic.equal(stride, 1) is not True:
            return None
        param = next(iter(independent))
        replacement = map_ranges[param]
        if set(symbolic.symlist(replacement)) & parameters:
            return None
        ranges[axis] = replacement
        used = True
    return Range(ranges) if used else None


def sink_apply_sdfg(sdfg: SDFG, loops: list[LoopRegion]) -> int:
    """Move every last-only scan store of ``loops`` after its loop; how many stores moved."""
    flow: dict[int, tuple[Any, ...]] = {}
    accesses, nested_parents = stored_accesses(sdfg, flow)
    if not accesses:
        return 0
    named, edge_reads, assigned = flow_of(sdfg, flow)[1:]
    count = 0
    for loop in loops:
        count += sink_apply_loop(sdfg, loop, accesses, named, edge_reads, assigned, nested_parents)
    return count


def sink_apply_loop(
    sdfg: SDFG,
    loop: LoopRegion,
    accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]],
    named: OrderedSet[str],
    edge_reads: dict[str, list[tuple[Any, Range]]],
    assigned: OrderedSet[str],
    nested_parents: dict[str, dict[str, Any]],
) -> int:
    """Move the last-only scan stores of ``loop`` after it; how many stores moved."""
    # A perfect nest is one scan: its final iteration (every iterator at its end) writes the last element
    nest = perfect_nest(loop)
    ends: dict[str, Any] = {}
    for level in nest:
        if not level.loop_variable or loop_analysis.loop_jumps(level):
            return 0
        init, stride, end = (
            loop_analysis.get_init_assignment(level),
            loop_analysis.get_loop_stride(level),
            loop_analysis.get_loop_end(level),
        )
        if init is None or stride is None or end is None:
            return 0
        if (
            symbolic.equal(init, 0, is_length=False) is not True
            or symbolic.equal(stride, 1, is_length=False) is not True
        ):
            return 0
        if set(symbolic.symlist(end)) & (assigned | ends.keys()):
            return 0
        ends[level.loop_variable] = end
    loop_var, end = loop.loop_variable, ends[loop.loop_variable]
    loop_states = set(loop.states())
    loop_regions = set(loop.all_control_flow_regions())
    parents = {}
    stores = []  # (state, store edge, acc node, last subset)
    for state in nest[-1].nodes():
        if not isinstance(state, SDFGState):
            continue
        for node in state.data_nodes():
            if node.data not in accesses or node.data in named or state.in_degree(node) != 1:
                continue
            edge = state.in_edges(node)[0]
            if edge.data.wcr is not None or edge.data.data is None:
                continue
            parent = nested_parents.get(node.data)
            if parent is not None and len(nest) > 1:
                continue
            subset = edge.data.get_dst_subset(edge, state)
            if len(nest) > 1:
                last = nest_last_subset(subset, ends, assigned)
            else:
                last = last_subset(subset, loop_var, end, allow_independent=parent is not None)
            if last is None:
                continue
            acc = store_source(state, edge)
            if acc is None or not scan_ok(sdfg, node, last, loop_states, accesses[node.data]):
                continue
            # A store nobody reads is dead, not a scan: sinking it would pin the loop sequential for nothing
            if parent is None and node.data not in edge_reads and not read_anywhere(accesses[node.data]):
                continue
            if any(r in loop_regions or not same_subset(sub, last) for r, sub in edge_reads.get(node.data, ())):
                continue
            if parent is not None:
                scan_axis = next(
                    axis for axis, bounds in enumerate(subset.ranges) if loop_var in symbolic.symlist(bounds)
                )
                replacements = symbolic.symbol_replacements(parent["node"].symbol_mapping)
                parent_end = symbolic.replace_symbols(symbolic.pystr_to_symbolic(end), replacements)
                mapped_last = Range(
                    [tuple(symbolic.replace_symbols(bound, replacements) for bound in bounds) for bounds in last.ranges]
                )
                outer_last = independent_last_subset(sdfg, mapped_last, scan_axis)
                if (
                    outer_last is None
                    or parent["name"] in parent["named"]
                    or set(symbolic.symlist(parent_end)) & parent["assigned"]
                    or not scan_ok(
                        parent["sdfg"],
                        node,
                        outer_last,
                        set(),
                        parent["accesses"],
                        data_name=parent["name"],
                    )
                    or any(
                        not same_subset(subset, outer_last)
                        for region, subset in parent["edge_reads"].get(parent["name"], ())
                    )
                ):
                    continue
            if not acc_final(state, acc, loop_states):
                continue
            if parent is not None:
                parents[parent["state"]] = (parent["sdfg"], parent["node"])
            stores.append((state, edge, acc, last))
    if not stores:
        return 0
    # Every level runs at least once, or no iteration stored and the scan keeps what it held
    empty = [symbolic.symstr(e) for e in ends.values() if symbolic.simplify(e).is_nonnegative is not True]
    exit_edge = None
    if empty:
        exits = list(loop.parent_graph.out_edges(loop))
        if exits:
            if len(exits) != 1 or not exits[0].data.is_unconditional():
                return 0
            exit_edge = exits[0]
    for level in nest:
        level.pinned_by = PINNED_BY
    runs = " and ".join(f"(({e}) >= 0)" for e in empty)
    condition = CodeBlock(runs) if empty else None
    after = loop.parent_graph.add_state_after(loop, label=f"{loop.label}_last", condition=condition)
    if exit_edge is not None:
        bypass = CodeBlock(f"not ({runs})")
        # Both paths meet before the exit edge, so its assignments (cp2k trs4 reads its traces there) run once
        join = loop.parent_graph.add_state_after(after, label=f"{loop.label}_join")
        loop.parent_graph.add_edge(loop, join, InterstateEdge(condition=bypass))
    after.executions = 1
    after.dynamic_executions = False
    for state, edge, acc, last in stores:
        scan = edge.dst
        if isinstance(edge.src, nodes.Tasklet):
            tasklet = edge.src
            state.remove_node(tasklet)
        else:
            state.remove_edge(edge)
        for node in (scan, acc):
            if state.degree(node) == 0:
                state.remove_node(node)
        src = after.add_read(acc.data)
        dst = after.add_write(scan.data)
        after.add_nedge(
            src, dst, Memlet(data=scan.data, subset=last, other_subset=Range.from_array(sdfg.arrays[acc.data]))
        )
        accesses[scan.data] = [(s, n) for s, n in accesses[scan.data] if n is not scan] + [(after, dst)]
    for parent_state, (parent_sdfg, nested) in parents.items():
        symbols = SymbolResolver()
        propagate_memlets_nested_sdfg(parent_sdfg, parent_state, nested, symbols)
        propagate_memlets_scope(parent_sdfg, parent_state, parent_state.scope_leaves(), symbols=symbols)
    return len(stores)


def read_anywhere(scan_accesses: list[tuple[SDFGState, nodes.AccessNode]]) -> bool:
    """Whether any access node of the container has a non-empty out edge (a read)."""
    return any(not out.data.is_empty() for state, node in scan_accesses for out in state.out_edges(node))


def scan_ok(
    sdfg: SDFG,
    store_node: nodes.AccessNode,
    last: Range,
    loop_states: set[SDFGState] | dict[SDFGState, bool],
    scan_accesses: list[tuple[SDFGState, nodes.AccessNode]],
    data_name: str | None = None,
) -> bool:
    """``scan`` is written in the loop only by the store and read only outside it, at ``last``."""
    desc = sdfg.arrays[data_name or store_node.data]
    if any(symbolic.equal(o, 0, is_length=False) is not True for o in desc.offset):
        return False
    for state, node in scan_accesses:
        in_loop = state in loop_states
        if in_loop and node is not store_node and is_written(state, node):
            return False
        for out in state.out_edges(node):
            if out.data.is_empty():
                continue
            if in_loop:
                return False
            read = out.data.get_src_subset(out, state)
            if read is None or not same_subset(read, last):
                return False
    return True


def acc_final(
    store_state: SDFGState, acc: nodes.AccessNode, loop_states: set[SDFGState] | dict[SDFGState, bool]
) -> bool:
    """``acc`` is written in the loop only in ``store_state``, and not downstream of the store's read."""
    downstream = set(store_state.bfs_nodes(acc)) - {acc}
    for state in loop_states:
        for node in state.data_nodes():
            if node.data != acc.data or not is_written(state, node):
                continue
            if state is not store_state or node in downstream:
                return False
    return True


def whole_of(desc: data.Array) -> subsets.Range:
    """The full range of ``desc``: a write nothing narrows keeps all of it."""
    return subsets.Range.from_array(desc)


#: Live rows ``(lo, hi)`` along one axis, inclusive.
Rows = tuple[Any, Any]


def lower_bound(expr: Any, facts: symbolic.Facts) -> sympy.Expr | None:
    """A bound ``expr`` never falls below: each ``floor(x / c)`` and ``ceiling(x / c)`` (``c`` a positive integer)
    becomes the bound on the side that lowers ``expr``, and each symbol carries the sign and integrality ``facts``
    prove (an array extent is nonnegative by the canonical contract); ``None`` when a rounding is not of that form."""
    expr = sympy.expand(symbolic.relax_int_floor(sympy.sympify(expr)))
    for term in expr.atoms(sympy.floor, sympy.ceiling):
        numerator, denominator = term.args[0].as_numer_denom()
        scale = expr.coeff(term)
        if not denominator.is_Integer or denominator <= 0 or not scale.is_Number or term.args[0].has(sympy.floor):
            return None
        rounding_up = isinstance(term, sympy.ceiling)
        low = (numerator + (0 if rounding_up else 1 - denominator)) / denominator
        high = (numerator + (denominator - 1 if rounding_up else 0)) / denominator
        expr = sympy.expand(expr.subs(term, low if scale > 0 else high))
    return expr.xreplace({s: sympy.Symbol(s.name, **facts.assumptions(s.name)) for s in expr.free_symbols})


def positive(expr: Any, facts: symbolic.Facts | None = None) -> bool:
    """Whether ``expr`` is provably positive: a positive constant, or positive under ``facts``."""
    value = symbolic.simplify(expr)
    if not symbolic.issymbolic(value):
        return value > 0
    bound = None if facts is None else lower_bound(value, facts)
    return bound is not None and bound.is_positive is True


def at_least(expr: Any, other: Any, facts: symbolic.Facts | None = None) -> bool:
    """Whether ``expr >= other`` provably: their difference is a non-negative constant, or non-negative under
    ``facts``."""
    expr = sympy.sympify(expr)
    # A Min is at least ``other`` when every argument is, a Max when one is: sympy cannot decide it through the sum
    if isinstance(expr, sympy.Min):
        return all(at_least(arg, other, facts) for arg in expr.args)
    if isinstance(expr, sympy.Max):
        return any(at_least(arg, other, facts) for arg in expr.args)
    value = symbolic.simplify(expr - other)
    if not symbolic.issymbolic(value):
        return value >= 0
    bound = None if facts is None else lower_bound(value, facts)
    return bound is not None and bound.is_nonnegative is True


def hull(rows: Rows, begin: Any, end: Any, facts: symbolic.Facts) -> Rows | None:
    """The smallest range holding ``rows`` and ``[begin, end]``, or ``None`` when the bounds do not compare."""
    lo = rows[0] if at_least(begin, rows[0], facts) else begin if at_least(rows[0], begin, facts) else None
    hi = rows[1] if at_least(rows[1], end, facts) else end if at_least(end, rows[1], facts) else None
    return None if lo is None or hi is None else (lo, hi)


def self_feeds(state: SDFGState, edge: Any, name: str) -> list[subsets.Range] | None:
    """The subsets of ``name`` a read ``edge`` feeds when its reader is a tasklet that writes ``name`` alone, directly
    and without WCR (``t[i + 1, 1] = t[i, 1] * a[i]``); ``None`` when the read feeds anything else."""
    reader = edge.dst
    if not isinstance(reader, nodes.Tasklet) or reader.has_side_effects(state.sdfg):
        return None
    fed = []
    for out in state.out_edges(reader):
        if out.data.is_empty():
            continue
        if out.data.wcr is not None or not isinstance(out.dst, nodes.AccessNode) or out.dst.data != name:
            return None
        subset = out.data.get_dst_subset(out, state)
        if not isinstance(subset, subsets.Range):
            return None
        fed.append(subset)
    return fed or None


ReadRows = list[tuple[subsets.Range, list[subsets.Range] | None]]


def read_subsets(sdfg: SDFG) -> dict[str, ReadRows | None]:
    """Every subset of each array read in ``sdfg``'s dataflow, each with the subsets of that array alone it feeds
    (:func:`self_feeds`), gathered in one walk; ``None`` for an array whose read is not a range, that control flow
    reads or that a view binds. Arrays nothing reads are absent."""
    blocked: OrderedSet[str] = OrderedSet(loop_analysis.control_reads(sdfg))
    found: dict[str, ReadRows | None] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            if isinstance(node.desc(sdfg), data.View):
                blocked.update(e.data.data for e in state.all_edges(node))
            if found.get(node.data, []) is None:
                continue
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_src_subset(edge, state)
                if not isinstance(subset, subsets.Range):
                    found[node.data] = None
                    break
                found.setdefault(node.data, []).append((subset, self_feeds(state, edge, node.data)))
    for name in blocked:
        found[name] = None
    return found


def axis_rows(reads: ReadRows, axis: int, bound: set[str], facts: symbolic.Facts) -> Rows | None:
    """The live rows of one axis: the hull of the reads that feed anything but the array itself, grown by each read
    that feeds the array at rows that may be live, to a fixed point; ``None`` when a needed read's rows are not
    decidable (a symbol some scope rebinds) or nothing outside the array reads it."""

    def rows_of(subset: subsets.Range) -> Rows | None:
        begin, end = subset[axis][0], subset[axis][1]
        names = {str(s) for b in (begin, end) for s in symbolic.pystr_to_symbolic(str(b)).free_symbols}
        return None if names & bound else (begin, end)

    rows: Rows | None = None
    pending = []
    for subset, fed in reads:
        if fed is not None:
            pending.append((subset, fed))
            continue
        here = rows_of(subset)
        if here is None:
            return None
        rows = here if rows is None else hull(rows, here[0], here[1], facts)
        if rows is None:
            return None
    if rows is None:
        return None
    grown = True
    while grown and pending:
        grown = False
        for item in list(pending):
            subset, fed = item
            if all(outside(f[axis][0], f[axis][1], rows, facts) for f in fed):
                continue
            here = rows_of(subset)
            if here is None:
                return None
            rows = hull(rows, here[0], here[1], facts)
            if rows is None:
                return None
            pending.remove(item)
            grown = True
    return rows


def live_rows(
    sdfg: SDFG, name: str, bound: set[str], reads: dict[str, ReadRows | None], facts: symbolic.Facts
) -> tuple[int, Rows] | None:
    """The first axis of ``name`` whose live rows (:func:`axis_rows`) lie strictly inside its extent, with them; else
    ``None``. ``reads`` is :func:`read_subsets` of ``sdfg``, ``facts`` its facts."""
    read = reads.get(name)
    if not read:
        return None
    for axis, extent in enumerate(sdfg.arrays[name].shape):
        rows = axis_rows(read, axis, bound, facts)
        if rows is not None and inside(rows, extent, facts):
            return axis, rows
    return None


def inside(rows: Rows, extent: Any, facts: symbolic.Facts) -> bool:
    """Whether ``rows`` lie strictly inside ``[0, extent - 1]``."""
    if positive(rows[0], facts) or positive(extent - 1 - rows[1], facts):
        return True
    return not (at_least(0, rows[0], facts) and at_least(rows[1], extent - 1, facts))


def outside(begin: Any, end: Any, rows: Rows, facts: symbolic.Facts) -> bool:
    """Whether ``[begin, end]`` provably misses ``rows``: a positive gap on either side."""
    return positive(begin - rows[1], facts) or positive(rows[0] - end, facts)


def single_row_store_state(state: SDFGState, name: str, axis: int) -> Any | None:
    """The row ``r`` along ``axis`` at which ``state`` stores into ``name``, when that is all it writes; else
    ``None``."""
    row = None
    for node in state.data_nodes():
        written = data_in_edges(state, node)
        if not written:
            continue
        if node.data != name or is_read(state, node):
            return None
        for edge in written:
            subset = edge.data.get_dst_subset(edge, state)
            if not isinstance(subset, subsets.Range) or subset[axis][0] != subset[axis][1]:
                return None
            if row is not None and symbolic.equal(row, subset[axis][0], is_length=False) is not True:
                return None
            row = subset[axis][0]
    return row


def guard(state: SDFGState, condition: str) -> None:
    """Run ``state`` only where ``condition`` holds: move it into the one branch of a new conditional block."""
    parent = state.parent_graph
    block = ConditionalBlock(f"{state.label}_rows", sdfg=state.sdfg, parent=parent)
    branch = ControlFlowRegion(f"{state.label}_rows_branch", sdfg=state.sdfg, parent=block)
    incoming, outgoing = parent.in_edges(state), parent.out_edges(state)
    start = parent.start_block is state
    parent.add_node(block, ensure_unique_name=True, is_start_block=start)
    for edge in incoming:
        parent.add_edge(edge.src, block, edge.data)
    for edge in outgoing:
        parent.add_edge(block, edge.dst, edge.data)
    parent.remove_node(state)
    state.parent_graph = branch
    branch.add_node(state, is_start_block=True)
    block.add_branch(CodeBlock(condition), branch)


def guarded(state: SDFGState, condition: str) -> bool:
    """Whether ``state`` already runs under ``condition`` alone."""
    branch = state.parent_graph
    block = branch.parent_graph if isinstance(branch, ControlFlowRegion) else None
    return (
        isinstance(block, ConditionalBlock)
        and len(block.branches) == 1
        and block.branches[0][1] is branch
        and block.branches[0][0] is not None
        and block.branches[0][0].as_string == CodeBlock(condition).as_string
    )


def feeds_only(state: SDFGState, source: nodes.Node, scope: nodes.MapEntry) -> list[nodes.Node]:
    """``source`` and the nodes of ``scope``'s body whose values only it takes, consumers first: side-effect free
    tasklets, and the single access node of a transient."""
    found = [source]
    for node in found:  # grows while it is walked
        for producer in [edge.src for edge in state.in_edges(node) if not edge.data.is_empty()]:
            if producer in found or producer is scope or state.entry_node(producer) is not scope:
                continue
            if any(e.dst not in found for e in state.out_edges(producer) if not e.data.is_empty()):
                continue
            if isinstance(producer, nodes.AccessNode):
                desc = producer.desc(state.sdfg)
                private = desc.transient and not isinstance(desc, (data.View, data.Reference, data.Stream))
                if not private or sum(n.data == producer.data for s in state.sdfg.states() for n in s.data_nodes()) > 1:
                    continue
            elif not isinstance(producer, nodes.Tasklet) or producer.has_side_effects(state.sdfg):
                continue
            found.append(producer)
    return found


def remove_write(state: SDFGState, edge: Any) -> None:
    """Remove the write ``edge`` ends, and the tasklet and map that only produced it, keeping the order they gave."""
    source, last, written = state.memlet_path(edge)[0].src, edge.src, edge.dst
    dead = isinstance(source, nodes.Tasklet) and len([e for e in state.out_edges(source) if not e.data.is_empty()]) == 1
    scope = state.entry_node(source) if dead else None
    scope_exit = state.exit_node(scope) if scope is not None else None
    # In a map body, what only fed the tasklet goes with it: left behind, it has no path to the exit
    body = feeds_only(state, source, scope) if scope is not None else [source]
    # A map with nothing else in it goes too
    whole = scope is None or (
        all(e.dst is scope_exit or e.dst in body for e in state.out_edges(scope))
        and all(e.src is scope or e.src in body for e in state.in_edges(scope_exit))
    )
    gone = [node for node in (scope, *body, scope_exit) if node is not None] if dead and whole else []
    # A library node counts its edges and takes no ordering edge: what comes before it is ordered instead
    unordered = isinstance(last, nodes.LibraryNode)
    state.keep_order_through([last] if unordered else gone)
    state.remove_memlet_path(edge, remove_orphans=True)
    if not gone and not unordered and last in state.nodes() and written in state.nodes():
        # The writer stays for its other outputs: an edge only where a conflict lost its order with the write
        between = state.add_tasklet("removed_write", {}, {}, "")
        state.add_order(last, between)
        state.add_order(between, written)
        lost = orders_a_removal_loses(state, {between}, [(last, written)])
        state.detach_node(between)
        for src, dst in lost:
            state.add_order(src, dst)
    if not dead:
        return
    for incoming in state.in_edges(source):
        if incoming.data.is_empty():
            state.remove_edge(incoming)
        else:
            state.remove_memlet_path(incoming, remove_orphans=True)
    for node in body[1:]:
        for incoming in [e for e in state.in_edges(node) if not e.data.is_empty()]:
            state.remove_memlet_path(incoming, remove_orphans=True)
    # a tasklet with the empty edge that kept the scope connected
    state.remove_nodes_from([node for node in gone or body if node in state.nodes()])
    state.remove_nodes_from([n for n in state.data_nodes() if state.degree(n) == 0])


def stores_into(sdfg: SDFG, name: str) -> bool:
    return any(node.data == name and is_written(state, node) for state in sdfg.states() for node in state.data_nodes())


def nested_outputs(sdfg: SDFG) -> list[tuple[SDFGState, nodes.NestedSDFG, str]]:
    """The output connectors of nested SDFGs whose body stores into them, enclosing ones first."""
    return [
        (state, node, conn)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.NestedSDFG)
        for conn in node.out_connectors
        if stores_into(node.sdfg, conn)
    ]


def drop_vanished_outputs(outputs: list[tuple[SDFGState, nodes.NestedSDFG, str]]) -> int:
    """Remove the outer write of every connector of ``outputs`` whose body no longer stores into it, inner ones first:
    that can leave the enclosing body without a store."""
    count = 0
    for state, node, conn in reversed(outputs):
        if node not in state.nodes() or conn not in node.out_connectors or stores_into(node.sdfg, conn):
            continue
        for edge in list(state.out_edges_by_connector(node, conn)):
            remove_write(state, edge)
        if conn not in node.in_connectors:
            node.sdfg.arrays[conn].transient = True
        count += 1
    return count


def affine_row_bounds(
    sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet], axis: int, rows: Rows, bound: set[str]
) -> (
    tuple[
        nodes.MapEntry,
        int,
        symbolic.SymbolicType,
        symbolic.SymbolicType,
        symbolic.SymbolicType,
        symbolic.SymbolicType,
        subsets.Range,
    ]
    | None
):
    """Validate an affine single-write map on ``axis`` and compute its narrowed range."""
    exit_node = edge.src
    if not isinstance(exit_node, nodes.MapExit) or state.out_degree(exit_node) != 1 or state.in_degree(exit_node) != 1:
        return None
    entry = state.entry_node(exit_node)
    inner = state.in_edges(exit_node)[0]
    if inner.data.wcr is not None or inner.data.dynamic or not isinstance(inner.src, nodes.Tasklet):
        return None
    scope = state.scope_subgraph(entry)
    if any(isinstance(n, nodes.Tasklet) and n.has_side_effects(sdfg) for n in scope.nodes()):
        return None
    if any(
        not isinstance(n, (nodes.Tasklet, nodes.MapEntry, nodes.MapExit))
        and not (isinstance(n, nodes.AccessNode) and n.desc(sdfg).transient)
        for n in scope.nodes()
    ):
        return None
    subset = inner.data.get_dst_subset(inner, state)
    if not isinstance(subset, subsets.Range) or subset[axis][0] != subset[axis][1]:
        return None
    index = subset[axis][0]
    params = entry.map.params
    used = [p for p in params if symbolic.symbol(p) in index.free_symbols] if symbolic.issymbolic(index) else []
    if len(used) != 1:
        return None
    param = symbolic.symbol(used[0])
    scale = symbolic.simplify(sympy.diff(index, param))
    offset = symbolic.simplify(index - scale * param)
    if symbolic.issymbolic(scale) or scale <= 0 or {str(s) for s in offset.free_symbols} & (bound | set(params)):
        return None
    if any(symbolic.symbol(used[0]) in subset[d][0].free_symbols for d in range(len(subset)) if d != axis):
        return None
    position = params.index(used[0])
    begin, end, step = entry.map.range[position]
    if step != 1:
        return None
    first = rows[0] - offset if scale == 1 else symbolic.int_ceil(rows[0] - offset, scale)
    last = rows[1] - offset if scale == 1 else symbolic.py_floor(rows[1] - offset, scale)
    facts = sdfg.facts()
    new_begin = begin if at_least(begin, first, facts) else first if at_least(first, begin, facts) else None
    new_end = end if at_least(last, end, facts) else last if at_least(end, last, facts) else None
    # A map writing the whole axis holds the live rows by the reads' in-bounds contract: they are its new range
    extent = sdfg.arrays[edge.dst.data].shape[axis]
    if new_begin is None and symbolic.equal(scale * begin + offset, 0, is_length=False) is True:
        new_begin = first
    if new_end is None and symbolic.equal(scale * end + offset, extent - 1, is_length=False) is True:
        new_end = last
    if new_begin is None or new_end is None:
        return None
    if (
        symbolic.equal(new_begin, begin, is_length=False) is True
        and symbolic.equal(new_end, end, is_length=False) is True
    ):
        return None
    return entry, position, scale, offset, new_begin, new_end, subset


def shrink_map(sdfg: SDFG, state: SDFGState, edge: Any, axis: int, rows: Rows, bound: set[str]) -> bool:
    """Run the map whose only write is ``edge`` over the live ``rows`` of its affine row index alone."""
    matched = affine_row_bounds(sdfg, state, edge, axis, rows, bound)
    if matched is None:
        return False
    entry, position, scale, offset, new_begin, new_end, _ = matched
    ranges = list(entry.map.range.ranges)
    ranges[position] = (new_begin, new_end, 1)
    entry.map.range = subsets.Range(ranges)
    outer = edge.data.get_dst_subset(edge, state)
    if isinstance(outer, subsets.Range):
        dims = list(outer.ranges)
        dims[axis] = (scale * new_begin + offset, scale * new_end + offset, 1)
        if edge.data.dst_subset is not None or edge.data.data == edge.dst.data:
            outer_dims = subsets.Range(dims)
            if edge.data.dst_subset is not None:
                edge.data.dst_subset = outer_dims
            else:
                edge.data.subset = outer_dims
    return True


def shrink_fill(state: SDFGState, edge: Any, axis: int, rows: Rows, facts: symbolic.Facts) -> bool:
    """Fill the live ``rows`` alone of the fill library node ``edge`` comes from; whether the fill changed."""
    subset = edge.data.get_dst_subset(edge, state)
    if not isinstance(subset, subsets.Range) or subset[axis][2] != 1:
        return False
    narrowed = intersect_rows(axis, subset, rows, facts)
    if narrowed is None:
        return False
    begin, end, step = subset[axis]
    new_begin, new_end, new_step = narrowed[axis]
    if (
        symbolic.equal(new_begin, begin, is_length=False) is True
        and symbolic.equal(new_end, end, is_length=False) is True
    ):
        return False
    if edge.data.dst_subset is not None:
        edge.data.dst_subset = narrowed
    else:
        edge.data.subset = narrowed
    return True


def intersect_rows(axis: int, subset: subsets.Range, rows: Rows, facts: symbolic.Facts) -> subsets.Range | None:
    """``subset`` narrowed to the live ``rows`` along ``axis``; ``None`` when a narrowed bound is not decidable."""
    begin, end, step = subset.ranges[axis]
    low, high = rows
    new_begin = begin if at_least(begin, low, facts) else low if at_least(low, begin, facts) else None
    new_end = end if at_least(high, end, facts) else high if at_least(end, high, facts) else None
    if new_begin is None or new_end is None:
        return None
    dims = list(subset.ranges)
    dims[axis] = (new_begin, new_end, step)
    return subsets.Range(dims)


def computes_map(state: SDFGState, edge: Any) -> bool:
    """Whether ``edge`` leaves a map whose one tasklet reads data, as opposed to a fill of constants."""
    if not isinstance(edge.src, nodes.MapExit) or state.in_degree(edge.src) != 1:
        return False
    source = state.in_edges(edge.src)[0].src
    return isinstance(source, nodes.Tasklet) and any(
        not incoming.data.is_empty() for incoming in state.in_edges(source)
    )


def affine_row_live(
    sdfg: SDFG, state: SDFGState, edge: Any, axis: int, rows: Rows, bound: set[str]
) -> subsets.Range | None:
    """The observed part of the map write ``edge`` inside the live ``rows``, or ``None``."""
    matched = affine_row_bounds(sdfg, state, edge, axis, rows, bound)
    if matched is None:
        return None
    entry, position, scale, offset, new_begin, new_end, subset = matched
    dims = list(subset.ranges)
    dims[axis] = (scale * new_begin + offset, scale * new_end + offset, 1)
    return subsets.Range(dims)


def nested_store_liveness(
    state: SDFGState, outer: MultiConnectorEdge[Memlet], container: str, axis: int, rows: Rows
) -> list[Liveness]:
    """The liveness of the nested SDFG stores behind the outer write ``outer`` into ``container``."""
    source = state.memlet_path(outer)[0]
    nested = source.src
    if not isinstance(nested, nodes.NestedSDFG) or nested.sdfg is None:
        return []
    inner = source.src_conn
    inner_sdfg = nested.sdfg
    inner_desc = inner_sdfg.arrays.get(inner)
    outer_desc = state.sdfg.arrays.get(container)
    if inner_desc is None or outer_desc is None:
        return []
    # ``rows`` index the container; the nest indexes it from the origin of its own descriptor (``offset``)
    if len(inner_desc.shape) == len(outer_desc.shape):
        shift = outer_desc.offset[axis] - inner_desc.offset[axis]
        rows = (rows[0] + shift, rows[1] + shift)
    elif any(offset != 0 for offset in (*inner_desc.offset, *outer_desc.offset)):
        return []
    names = [str(s) for bound in rows for s in symbolic.pystr_to_symbolic(str(bound)).free_symbols]
    if any(str(nested.symbol_mapping.get(part)) != part for part in names):
        return []
    if any(edge.dst_conn == inner for edge in state.in_edges(nested)):
        return []
    for inner_state in inner_sdfg.states():
        for node in inner_state.data_nodes():
            if node.data == inner and is_read(inner_state, node):
                return []
    found: list[Liveness] = []
    inner_facts = inner_sdfg.facts()
    outer_subset = source.data.subset
    whole_pass = (
        isinstance(outer_subset, subsets.Range)
        and isinstance(inner_desc, data.Array)
        and len(outer_subset.ranges) == len(inner_desc.shape)
        and len(outer_subset.ranges) == len(outer_desc.shape)
        and symbolic.equal(outer_subset[axis][0], 0, is_length=False) is True
        and symbolic.equal(inner_desc.shape[axis], outer_desc.shape[axis]) is True
    )
    if whole_pass and isinstance(inner_desc, data.Array):
        for inner_state in inner_sdfg.states():
            for node in inner_state.data_nodes():
                if node.data != inner:
                    continue
                for edge in inner_state.in_edges(node):
                    if edge.data.is_empty() or edge.data.wcr is not None:
                        continue
                    subset = edge.data.get_dst_subset(edge, inner_state)
                    if isinstance(subset, subsets.Range) and outside(
                        subset[axis][0], subset[axis][1], rows, inner_facts
                    ):
                        found.append(Liveness(inner, edge, [], None))
    #: Per storing state the condition its stores are live under, ``None`` where no run of them is read
    guarded: dict[int, str | None] = {}
    # The parameters of the maps around the nest: a write at one of them shrinks with its map instead
    # (shrink_map), so no guard restricts it. Guarding it first would lock the map's shape in and keep
    # fusion from joining it with its producers.
    enclosing: set[str] = set()
    scope = state.scope_dict()
    entry = scope.get(nested)
    while isinstance(entry, nodes.MapEntry):
        enclosing.update(entry.map.params)
        entry = scope.get(entry)
    for inner_state in inner_sdfg.states():
        writes = any(node.data == inner and data_in_edges(inner_state, node) for node in inner_state.data_nodes())
        if not writes:
            continue
        row = single_row_store_state(inner_state, inner, axis)
        if row is None:
            return found
        if outside(row, row, rows, inner_facts):
            guarded[id(inner_state)] = None
            continue
        if {str(s) for s in symbolic.pystr_to_symbolic(str(row)).free_symbols} & enclosing:
            continue
        if at_least(row, rows[0], inner_facts) and at_least(rows[1], row, inner_facts):
            continue
        guarded[id(inner_state)] = f"(({rows[0]}) <= ({row})) and (({row}) <= ({rows[1]}))"
    for inner_state in inner_sdfg.states():
        if id(inner_state) not in guarded:
            continue
        condition = guarded[id(inner_state)]
        for node in inner_state.data_nodes():
            if node.data != inner:
                continue
            for edge in inner_state.in_edges(node):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_dst_subset(edge, inner_state)
                if condition is None:
                    found.append(Liveness(inner, edge, [], None))
                elif isinstance(subset, subsets.Range):
                    found.append(Liveness(inner, edge, [subset], condition))
                elif isinstance(inner_desc, data.Array):
                    found.append(Liveness(inner, edge, [whole_of(inner_desc)], condition))
    return found


def scan_sink_stores(sdfg: SDFG, flow: dict[int, tuple[Any, ...]] | None = None) -> dict[int, subsets.Range]:
    """The loop stores only the last iteration's value of which a later read observes, by write edge id. ``flow`` is
    shared by the calls for the SDFGs of one unchanged tree (:func:`flow_of`)."""
    flow = {} if flow is None else flow
    accesses, nested_parents = stored_accesses(sdfg, flow)
    if not accesses:
        return {}
    named, edge_reads, assigned = flow_of(sdfg, flow)[1:]
    found: dict[int, subsets.Range] = {}
    for loop in [region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]:
        nest = perfect_nest(loop)
        ends: dict[str, Any] = {}
        valid = True
        for level in nest:
            if not level.loop_variable or loop_analysis.loop_jumps(level):
                valid = False
                break
            init = loop_analysis.get_init_assignment(level)
            stride = loop_analysis.get_loop_stride(level)
            end = loop_analysis.get_loop_end(level)
            if init is None or stride is None or end is None:
                valid = False
                break
            if (
                symbolic.equal(init, 0, is_length=False) is not True
                or symbolic.equal(stride, 1, is_length=False) is not True
            ):
                valid = False
                break
            if any(part in assigned or part in ends for part in symbolic.symlist(end)):
                valid = False
                break
            ends[level.loop_variable] = end
        if not valid:
            continue
        loop_var = loop.loop_variable
        end = ends.get(loop_var if loop_var is not None else "")
        if loop_var is None or end is None:
            continue
        loop_states: dict[SDFGState, bool] = dict.fromkeys(loop.states(), True)
        loop_regions: dict[Any, bool] = dict.fromkeys(loop.all_control_flow_regions(), True)
        for state in nest[-1].nodes():
            if not isinstance(state, SDFGState):
                continue
            for node in state.data_nodes():
                if node.data not in accesses or node.data in named or state.in_degree(node) != 1:
                    continue
                edge = state.in_edges(node)[0]
                if edge.data.wcr is not None or edge.data.data is None:
                    continue
                parent = nested_parents.get(node.data)
                if parent is not None and len(nest) > 1:
                    continue
                subset = edge.data.get_dst_subset(edge, state)
                if len(nest) > 1:
                    last = nest_last_subset(subset, ends, assigned)
                else:
                    last = last_subset(subset, loop_var, end, allow_independent=parent is not None)
                if last is None:
                    continue
                acc = store_source(state, edge)
                if acc is None or not scan_ok(sdfg, node, last, loop_states, accesses[node.data]):
                    continue
                # A store nobody reads is dead, not a scan: sinking it would pin the loop sequential for nothing
                if parent is None and node.data not in edge_reads and not read_anywhere(accesses[node.data]):
                    continue
                if any(
                    region in loop_regions or not same_subset(read, last)
                    for region, read in edge_reads.get(node.data, ())
                ):
                    continue
                if parent is not None:
                    subset_axes = next(
                        axis for axis, bounds in enumerate(subset.ranges) if loop_var in symbolic.symlist(bounds)
                    )
                    replacements = symbolic.symbol_replacements(parent["node"].symbol_mapping)
                    parent_end = symbolic.replace_symbols(symbolic.pystr_to_symbolic(end), replacements)
                    mapped = subsets.Range(
                        [
                            tuple(symbolic.replace_symbols(bound, replacements) for bound in bounds)
                            for bounds in last.ranges
                        ]
                    )
                    outer_last = independent_last_subset(sdfg, mapped, subset_axes)
                    if (
                        outer_last is None
                        or parent["name"] in parent["named"]
                        or any(part in parent["assigned"] for part in symbolic.symlist(parent_end))
                        or not scan_ok(
                            parent["sdfg"], node, outer_last, set(), parent["accesses"], data_name=parent["name"]
                        )
                        or any(
                            not same_subset(read, outer_last)
                            for region, read in parent["edge_reads"].get(parent["name"], ())
                        )
                    ):
                        continue
                if not acc_final(state, acc, loop_states):
                    continue
                found[id(edge)] = last
    return found


def element_liveness(
    sdfg: SDFG, peel: bool = True, loop_stores: dict[int, tuple[dict[int, bool], dict[int, Range]]] | None = None
) -> list[Liveness]:
    """Return every write with the part some later read can observe.

    Reads only; never rewrites. Empty memlets get no entry; WCR, dynamic and
    non-range writes are reported whole.

    :param loop_stores: Filled with the :func:`peeled_edges` and :func:`scan_sink_stores` of every SDFG, by its id.
    """
    found: list[Liveness] = []
    flow: dict[int, tuple[Any, ...]] = {}
    handled: dict[int, bool] = {}
    for sd in sdfg.all_sdfgs_recursive():
        reads = Reads(sd)
        reads.boxes = reads.gather()
        facts = sd.facts()
        loops = [region for region in sd.all_control_flow_regions() if isinstance(region, LoopRegion)]

        row_of: dict[str, tuple[int, Rows]] = {}
        rows_read = read_subsets(sd)
        for name, desc in sd.arrays.items():
            if type(desc) is data.Array and desc.transient and desc.shape:
                rows = live_rows(sd, name, reads.bound, rows_read, facts)
                if rows is not None:
                    row_of[name] = rows

        victim: dict[int, bool] = {}
        for state in sd.states():
            for node in state.data_nodes():
                if is_coverable_array(sd, node.data) and overwriter(state, node) is not None:
                    victim[id(node)] = True

        scoped: dict[int, bool] = {}
        scope_edges: dict[int, Any] = {}
        for state in sd.states():
            for entry in [node for node in state.nodes() if isinstance(node, nodes.MapEntry)]:
                exit_node = state.exit_node(entry)
                for edge in list(state.in_edges(exit_node)):
                    writer = edge.src
                    if not isinstance(writer, (nodes.Tasklet, nodes.MapExit)) or writer is exit_node:
                        continue
                    if overwritten_in_scope(state, entry, writer):
                        scoped[id(edge)] = True
                        scope_edges[id(edge)] = edge

        peeled: dict[int, bool] = peeled_edges(sd) if peel else {}

        sunk = scan_sink_stores(sd, flow)
        if loop_stores is not None:
            loop_stores[id(sd)] = (peeled, sunk)

        fill_left: dict[int, tuple[int, tuple]] = {}
        for state in sd.states():
            for fill in [node for node in state.nodes() if isinstance(node, FillLibraryNode)]:
                dead = dead_fill(state, fill, reads)
                if dead is not None and is_fill_array(sd, dead[0].data):
                    fill_left[id(dead[0])] = dead[1]
            for entry in [
                node for node, scope in state.scope_dict().items() if isinstance(node, nodes.MapEntry) and scope is None
            ]:
                dead = dead_part_of_fill_map(state, entry, reads)
                if dead is not None and is_transient_array(sd, dead[0].data):
                    fill_left[id(dead[0])] = dead[1]

        loop_filled: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
        for state in sd.states():
            for node in state.data_nodes():
                if not is_transient_array(sd, node.data):
                    continue
                if any(isinstance(edge.src, FillLibraryNode) for edge in state.in_edges(node)):
                    loop_filled.setdefault(node.data, []).append((state, node))
                elif fill_map_entry(state, node) is not None:
                    loop_filled.setdefault(node.data, []).append((state, node))
        loop_dead: dict[int, bool] = {}
        if loop_filled:
            for loop in loops:
                candidates = {
                    node.data: True
                    for block in loop.all_control_flow_blocks()
                    if isinstance(block, SDFGState)
                    for node in block.data_nodes()
                    if node.data in loop_filled
                }
                if not candidates:
                    continue
                for loop_fill in dead_loop_fills(sd, loop, candidates):
                    loop_dead[id(loop_fill[1])] = True

        for state in sd.states():
            for node in state.data_nodes():
                if not is_transient_array(sd, node.data) and id(node) not in fill_left:
                    # Only transients are tracked, except a covered write into a program argument, the one
                    # loop-carried store into a program argument the peel case kills, and a last-only scan
                    # store the sink search found on a nested interface array.
                    if id(node) in victim:
                        found.extend(
                            Liveness(node.data, edge, [], None)
                            for edge in state.in_edges(node)
                            if not edge.data.is_empty()
                        )
                    if peel:
                        found.extend(
                            Liveness(node.data, edge, [], None)
                            for edge in state.in_edges(node)
                            if not edge.data.is_empty() and id(edge) in peeled
                        )
                    found.extend(
                        Liveness(node.data, edge, [sunk[id(edge)]], None)
                        for edge in state.in_edges(node)
                        if not edge.data.is_empty() and id(edge) in sunk
                    )
                    continue
                for edge in state.in_edges(node):
                    if edge.data.is_empty() or id(edge) in handled:
                        continue
                    desc = sd.arrays[node.data]
                    whole = whole_of(desc)
                    if node.data in row_of and isinstance(state.memlet_path(edge)[0].src, nodes.NestedSDFG):
                        # The member rewrites the nest's stores when it processes this outer edge; the
                        # outer write itself stays.
                        axis, rows = row_of[node.data]
                        for inner_found in nested_store_liveness(state, edge, node.data, axis, rows):
                            handled[id(inner_found.write)] = True
                            found.append(inner_found)
                        found.append(Liveness(node.data, edge, [whole], None))
                        continue
                    subset = edge.data.get_dst_subset(edge, state)
                    if edge.data.dynamic or not isinstance(subset, subsets.Range):
                        # Not representable as boxes: sound is live.
                        found.append(Liveness(node.data, edge, [whole], None))
                        continue
                    if edge.data.wcr is not None:
                        # A WCR write reads its destination: live while the destination is live, and it makes
                        # the destination live before it, so it is never dead here.
                        found.append(Liveness(node.data, edge, [whole], None))
                        continue
                    if id(node) in victim or id(node) in loop_dead or id(edge) in peeled:
                        found.append(Liveness(node.data, edge, [], None))
                        continue
                    if id(node) in fill_left:
                        axis, kept = fill_left[id(node)]
                        if axis == -1:
                            found.append(Liveness(node.data, edge, [], None))
                        else:
                            dims = [(0, extent - 1, 1) for extent in desc.shape]
                            dims[axis] = kept
                            found.append(Liveness(node.data, edge, [subsets.Range(dims)], None))
                        continue
                    if id(edge) in sunk:
                        found.append(Liveness(node.data, edge, [sunk[id(edge)]], None))
                        continue
                    if node.data in row_of:
                        axis, rows = row_of[node.data]
                        if outside(subset[axis][0], subset[axis][1], rows, facts):
                            found.append(Liveness(node.data, edge, [], None))
                            continue
                        if subset.covers(whole, facts) and not computes_map(state, edge):
                            # A fill of the whole container defines it (fusion keeps it whole); only maps
                            # computing the whole container from inputs shrink like any other write.
                            found.append(Liveness(node.data, edge, [whole], None))
                            continue
                        narrowed: subsets.Range | None = None
                        if isinstance(edge.src, FillLibraryNode):
                            narrowed = intersect_rows(axis, subset, rows, facts)
                        else:
                            narrowed = affine_row_live(sd, state, edge, axis, rows, reads.bound)
                        if narrowed is not None:
                            found.append(Liveness(node.data, edge, [narrowed], None))
                        else:
                            found.append(Liveness(node.data, edge, [whole], None))
                        continue
                    found.append(Liveness(node.data, edge, [whole], None))

        found.extend(
            Liveness(edge.data.data, edge, [], None)
            for edge in scope_edges.values()
            if not edge.data.is_empty() and is_coverable_array(sd, edge.data.data)
        )
    return found


def edge_owners(sdfg: SDFG) -> dict[int, tuple[SDFG, SDFGState]]:
    """The SDFG and state owning each edge, by the edge's id."""
    return {
        id(edge): (sd, state) for sd in sdfg.all_sdfgs_recursive() for state in sd.states() for edge in state.edges()
    }


def peeled_edges(sd: SDFG) -> dict[int, bool]:
    """The write edges the peel case drops, by id: a loop-carried store into a program argument a later iteration
    overwrites unread."""
    found: dict[int, bool] = {}
    for loop in [region for region in sd.all_control_flow_regions() if isinstance(region, LoopRegion)]:
        stride = loop_analysis.get_loop_stride(loop)
        if stride is None or not symbolic.pystr_to_symbolic(stride).is_Integer:
            continue
        if int(as_expr(symbolic.pystr_to_symbolic(stride))) != 1 or loop.inverted:
            continue
        body = body_is_analyzable(loop)
        if body is None:
            continue
        match = find_killed_store(loop, body, 1)
        if match is not None and 1 <= match[1].distance <= max_peel_distance():
            found[id(match[1].dead_edge)] = True
    return found


def fill_kept(sd: SDFG, state: SDFGState, node: nodes.AccessNode) -> Kept | None:
    """What of ``node``'s fill survives: the ``(axis, kept)`` a copy leaves, ``(-1, ())`` when nothing does, or
    ``None`` when no fill rule fires (the same two checks the analysis runs, for this node alone)."""
    reads = Reads(sd)
    reads.boxes = reads.gather()
    for fill in [item for item in state.nodes() if isinstance(item, FillLibraryNode)]:
        dead = dead_fill(state, fill, reads)
        if dead is not None and dead[0] is node:
            return dead[1]
    for entry in [
        item for item, scope in state.scope_dict().items() if isinstance(item, nodes.MapEntry) and scope is None
    ]:
        dead = dead_part_of_fill_map(state, entry, reads)
        if dead is not None and dead[0] is node:
            return dead[1]
    return None


def narrow_to_kept(state: SDFGState, edge: Any, kept: Kept) -> bool:
    """Narrow the fill or fill map writing ``edge`` to the ``kept`` part a copy leaves; whether it changed."""
    axis, bounds = kept
    if isinstance(edge.src, FillLibraryNode):
        current = edge.data.get_dst_subset(edge, state)
        if not isinstance(current, subsets.Range):
            return False
        dims = list(current.ranges)
        dims[axis] = bounds
        narrowed = subsets.Range(dims)
        if same_subset(current, narrowed):
            return False
        if edge.data.dst_subset is not None:
            edge.data.dst_subset = narrowed
        else:
            edge.data.subset = narrowed
        return True
    if isinstance(edge.src, nodes.MapExit):
        entry = state.entry_node(edge.src)
        if entry is None:
            return False
        narrow_fill_map(state, entry, kept)
        return True
    return False


def delete_write(state: SDFGState, edge: Any) -> bool:
    """Remove the dead write ``edge`` ends, keeping every order it gave; whether the graph changed."""
    if isinstance(edge.dst, nodes.MapExit):
        drop_writer(state, edge.src)
        return True
    if not isinstance(edge.dst, nodes.AccessNode):
        return False
    if isinstance(edge.src, FillLibraryNode) and all(
        incoming.data.is_empty() for incoming in state.out_edges(edge.dst)
    ):
        drop_fill(state, edge.src, edge.dst)
        return True
    if isinstance(edge.src, nodes.MapExit) and fill_map_entry(state, edge.dst) is not None:
        narrow_fill_map(state, state.entry_node(edge.src), (-1, ()))
        return True
    remove_write(state, edge)
    return True


def shrink_write(sd: SDFG, state: SDFGState, edge: Any, live: subsets.Range) -> bool:
    """Narrow the partly live write ``edge`` to ``live``; whether the graph changed."""
    if not isinstance(edge.dst, nodes.AccessNode):
        return False
    kept = fill_kept(sd, state, edge.dst)
    if kept is not None and kept[0] != -1:
        return narrow_to_kept(state, edge, kept)
    reads = Reads(sd)
    reads.boxes = reads.gather()
    found = live_rows(sd, edge.dst.data, reads.bound, read_subsets(sd), sd.facts())
    if found is None:
        current = edge.data.get_dst_subset(edge, state)
        if isinstance(current, subsets.Range) and same_subset(current, live):
            return False
        if edge.data.dst_subset is not None:
            edge.data.dst_subset = live
        else:
            edge.data.subset = live
        return True
    axis, rows = found
    if isinstance(edge.src, FillLibraryNode):
        return bool(shrink_fill(state, edge, axis, rows, sd.facts()))
    return bool(shrink_map(sd, state, edge, axis, rows, reads.bound))


def peel_and_drop(sd: SDFG, state: SDFGState, edge: Any) -> bool:
    """Peel the tail iterations keeping the loop-carried store ``edge``, then drop it from the rest."""
    for loop in [region for region in sd.all_control_flow_regions() if isinstance(region, LoopRegion)]:
        if state not in loop.states():
            continue
        body = body_is_analyzable(loop)
        if body is None or state not in body:
            continue
        match = find_killed_store(loop, body, 1)
        if match is None or match[1].dead_edge is not edge or not 1 <= match[1].distance <= max_peel_distance():
            continue
        try:
            LoopPeeling().apply_to(
                sdfg=loop.sdfg,
                loop=loop,
                verify=False,
                options={"count": match[1].distance, "begin": False, "guarded": True},
            )
        except ValueError:  # peeling cannot shift this loop condition
            return False
        again_body = body_is_analyzable(loop)
        if again_body is None:
            return False
        again = find_killed_store(loop, again_body, 1)
        if again is None:
            return False
        drop_store(again[0], again[1].dead_edge)
        return True
    return False


@properties.make_properties
class EliminateDeadStores(ppl.Pass):
    """Delete, shrink or guard the writes no read observes, then drop the dataflow only they fed.

    :param peel: peel tail iterations keeping a loop-carried store before dropping it.
    """

    CATEGORY: str = "Canonicalization"

    peel = properties.Property(dtype=bool, default=True, desc="Run the peel case.")

    def __init__(self, peel: bool = True) -> None:
        """Create the pass; ``peel`` peels tail iterations keeping a loop-carried store."""
        super().__init__()
        self.peel = peel

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(
            modified
            & (ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.States | ppl.Modifies.CFG | ppl.Modifies.Edges)
        )

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Rewrite every dead, shrinkable or guardable write, then drop the dataflow only they fed."""
        count = 0
        outputs = nested_outputs(sdfg)
        while True:
            while True:
                loop_stores: dict[int, tuple[dict[int, bool], dict[int, Range]]] = {}
                with memoize_facts(sdfg):
                    rows = element_liveness(sdfg, peel=self.peel, loop_stores=loop_stores)
                made = self.apply_one(sdfg, rows, loop_stores)
                if not made:
                    break
                count += made
            vanished = drop_vanished_outputs(outputs)
            count += vanished
            result = ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
            dropped = (result or {}).get("DeadDataflowElimination") or 0
            count += sum(len(names) for names in dropped.values()) if isinstance(dropped, dict) else dropped
            if not dropped and not vanished:
                return count or None

    def apply_one(
        self,
        sdfg: SDFG,
        rows: list[Liveness],
        loop_stores: dict[int, tuple[dict[int, bool], dict[int, Range]]],
    ) -> int:
        """Rewrite the first actionable row of one cached liveness, which filled ``loop_stores``."""
        owners: dict[int, tuple[SDFG, SDFGState]] | None = None
        for row in rows:
            if owners is None:
                owners = edge_owners(sdfg)
            located = owners.get(id(row.write))
            if located is None:
                continue
            sd, state = located
            peeled, sunk = loop_stores[id(sd)]
            if row.guard is not None:
                if guarded(state, row.guard):
                    continue
                guard(state, row.guard)
                return 1
            if not row.live:
                if id(row.write) in peeled:
                    if peel_and_drop(sd, state, row.write):
                        return 1
                    owners = None  # it may have peeled before it gave up
                    continue
                if delete_write(state, row.write):
                    return 1
                continue
            if len(row.live) != 1:
                continue
            desc = sd.arrays.get(row.container)
            if not isinstance(desc, data.Array):
                continue
            if same_subset(row.live[0], whole_of(desc)):
                continue
            if id(row.write) in sunk:
                loops = [region for region in sd.all_control_flow_regions() if isinstance(region, LoopRegion)]
                moved = sink_apply_sdfg(sd, loops)
                if moved:
                    return moved
                owners = None
                continue
            if shrink_write(sd, state, row.write, row.live[0]):
                return 1
        return 0
