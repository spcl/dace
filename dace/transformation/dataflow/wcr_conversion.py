# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Transformations to convert subgraphs to write-conflict resolutions."""

import ast
import copy
from collections.abc import Sequence
from typing import Any

import numpy as np
import sympy
from ordered_set import OrderedSet

from dace import SDFG, Memlet, SDFGState, data, dtypes, nodes, subsets, symbolic
from dace import graphlib as nx
from dace.frontend.operations import NAN_PROPAGATING_NAMES, NAN_PROPAGATING_WCR, nan_propagating_fold
from dace.frontend.python import astutils
from dace.optionals import required
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis.injectivity import guarded_nonzero_symbols, write_subset_is_injective
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.state import LoopRegion, SymbolResolver, is_written
from dace.sdfg.type_inference import infer_expr_type
from dace.transformation import transformation
from dace.transformation.helpers import get_parent_map_and_loop_scopes


def connect_through_scalar(
    state: SDFGState,
    sdfg: SDFG,
    src: nodes.Node,
    src_conn: str,
    dst: nodes.Node,
    dst_conn: str,
    dtype: dtypes.typeclass,
) -> None:
    """Route a value between two tasklets through a transient scalar AccessNode.

    A direct tasklet-to-tasklet memlet names a container no AccessNode carries, so use-counting scans can
    treat it as dead and remove it.
    """
    name, desc = sdfg.add_scalar(sdutil.find_new_name_avoiding_connectors(sdfg, "tmp"), dtype, transient=True)
    node = state.add_access(name)
    state.add_edge(src, src_conn, node, None, Memlet.from_array(name, desc))
    state.add_edge(node, None, dst, dst_conn, Memlet.from_array(name, desc))


def read_back_access(state: SDFGState, written: nodes.AccessNode) -> nodes.AccessNode:
    """New read of ``written``'s data in ``state``, following views to their bound source or to nothing."""
    node = state.add_access(written.data)
    if isinstance(written.desc(state.sdfg), data.View):
        edge = sdutil.get_view_edge(state, written)
        if edge is not None:
            viewed = edge.dst if edge.src is written else edge.src
            state.add_edge(read_back_access(state, viewed), None, node, "views", copy.deepcopy(edge.data))
    return node


def read_back_after(
    state: SDFGState, written: nodes.AccessNode, increment: nodes.Node, entries: list[nodes.MapEntry]
) -> tuple[nodes.AccessNode, list[nodes.MapEntry]]:
    """The access node to read ``written``'s data back from once ``increment`` has run, and the maps of ``entries`` the
    read passes. ``increment`` is the node whose value is added.

    A body that stored the container before ``increment``, or that holds ``written`` itself, reads behind
    ``increment`` in its own scope. Through the map entry the read would have no order with that store."""
    read = read_back_access(state, written)
    scope = state.scope_dict()
    here = scope[increment]
    stored = any(
        isinstance(node, nodes.AccessNode)
        and node.data == written.data
        and scope[node] is here
        and any(not edge.data.is_empty() for edge in state.in_edges(node))
        for node in nx.ancestors(state.nx, increment)
    )
    if not stored and (here is None or scope[written] is not here):
        return read, entries
    first = read
    while state.in_edges(first):  # A view reads through the access node of what it views
        first = state.in_edges(first)[0].src
    state.add_nedge(increment, first, Memlet())
    return read, []


def _enclosing_map_params(state: SDFGState, node: nodes.Node) -> list[str]:
    """Iteration parameters of every Map enclosing ``node`` (innermost outward)."""
    params: list[str] = []
    scope = state.scope_dict()
    cur = scope.get(node)
    while cur is not None:
        if isinstance(cur, nodes.MapEntry):
            params.extend(cur.map.params)
        cur = scope.get(cur)
    return params


def other_write_hits(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge) -> bool:
    """Whether another iteration of a map around the WCR write ``edge`` may write, through a different subset, an
    element ``edge`` writes: without its WCR, ``edge`` would race with that write. All writes of the container inside
    the outermost such map count, in every state and branch and through nested SDFGs; unproved means yes."""
    top = outermost_map(sdfg, state, edge.src)
    if top is None:
        return False
    top_state, top_entry = top
    end = state.memlet_path(edge)[-1].dst
    name = written_container(state, end) if isinstance(end, nodes.AccessNode) else edge.data.data
    level = sdfg
    # Parameters the names at ``level`` cannot say: no dimension pins them, so only one element or two apart pass
    outside = set()
    # The name of the container where the outermost map is; a transient a body allocates on each run is its own
    while level is not top_state.sdfg and not private_to_a_run(level.arrays[name]):
        graph = level.parent
        outer = next(iter(graph.out_edges_by_connector(level.parent_nsdfg_node, name)), None)
        if outer is None:
            outside = {"outer_iteration"} if level.arrays[name].transient else set()
            break
        name, level = written_container(graph, graph.memlet_path(outer)[-1].dst), level.parent_sdfg
    scope = ContainerWrites(level)
    if outside:
        # What the body is handed may differ from one run to the next
        scope.varying.update(level.parent_nsdfg_node.symbol_mapping)
    whole = [0] * len(level.arrays[name].shape)
    if level is top_state.sdfg:
        writes = scope.in_state(top_state, name, {}, whole, set(), set(top_state.scope_subgraph(top_entry).nodes()))
    else:
        writes = [w for st in level.states() for w in scope.in_state(st, name, {}, whole, outside)]
    if len(writes) <= 1:
        return False
    mine = {id(leaf) for leaf in written_leaves(state, edge)}
    matched = [write for write in writes if id(write[0]) in mine]
    if not matched:
        return True
    # A write under no map of the private body it is in runs once per run: no other iteration to race with
    matched = [write for write in matched if write[2]]
    return any(
        first is None
        or second is None
        or not (scope.same_element(first, second) or scope.meet_in_one_iteration_only(first, second, params))
        for _, first, params in matched
        for _, second, _ in writes
    )


def outermost_map(sdfg: SDFG, state: SDFGState, node: nodes.Node) -> tuple[SDFGState, nodes.MapEntry] | None:
    """The outermost map around ``node``, through the nested SDFGs around ``sdfg``, and its state."""
    found = None
    while True:
        entry = state.entry_node(node)
        while entry is not None:
            if isinstance(entry, nodes.MapEntry):
                found = (state, entry)
            entry = state.entry_node(entry)
        if sdfg.parent_nsdfg_node is None:
            return found
        node, state, sdfg = sdfg.parent_nsdfg_node, sdfg.parent, sdfg.parent_sdfg


def private_to_a_run(desc: data.Data) -> bool:
    """Whether every run of its nested SDFG allocates a ``desc`` of its own: ``SDFG`` lifetime means the innermost
    SDFG, only ``Global``, ``Persistent`` and ``External`` outlive the run."""
    lifetimes = (dtypes.AllocationLifetime.Automatic, dtypes.AllocationLifetime.State, dtypes.AllocationLifetime.SDFG)
    return desc.transient and desc.lifetime in lifetimes


def written_container(state: SDFGState, node: nodes.AccessNode) -> str:
    """The container a write into ``node`` lands in: the viewed one for a View."""
    if isinstance(node.desc(state.sdfg), data.View):
        viewed = sdutil.get_last_view_node(state, node)
        if viewed is not None:
            return viewed.data
    return node.data


def links_a_view(state: SDFGState, path: list[MultiConnectorEdge]) -> bool:
    """Whether the memlet ``path`` binds a View to what it views, which writes nothing."""
    return any(
        isinstance(end, nodes.AccessNode)
        and isinstance(end.desc(state.sdfg), data.View)
        and sdutil.get_view_edge(state, end) in path
        for end in (path[0].src, path[-1].dst)
    )


def written_leaves(state: SDFGState, edge: MultiConnectorEdge) -> list[MultiConnectorEdge]:
    """The writes of the memlet tree of ``edge``, those of a nested SDFG taken from its body."""
    found = []
    for leaf in state.memlet_tree(edge).leaves():
        if not isinstance(leaf.src, nodes.NestedSDFG):
            found.append(leaf)
            continue
        for st in leaf.src.sdfg.states():
            for access in st.data_nodes():
                if access.data == leaf.src_conn:
                    for inner in st.in_edges(access):
                        found.extend(written_leaves(st, inner))
    return found


class ContainerWrites:
    """The writes of one container inside a scope, down through nested SDFGs, each as ``(edge, subset, params)`` in the
    scope's names; a ``None`` subset is one the scope's names cannot say."""

    def __init__(self, top: SDFG) -> None:
        #: Names an iteration binds, at any level, and those of them more than one edge assigns.
        self.varying: set[str] = set()
        self.reassigned: set[str] = set()
        self.bind(top, {})

    def bind(self, sdfg: SDFG, rename: dict) -> None:
        """Note the names ``sdfg`` itself binds, under their names in the scope."""
        names = [p for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.MapEntry) for p in n.map.params]
        names += [r.loop_variable for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
        assigned = [name for e in sdfg.all_interstate_edges() for name in e.data.assignments]
        self.varying.update(str(rename.get(name, name)) for name in names + assigned)
        self.reassigned.update(str(rename.get(name, name)) for name in assigned if assigned.count(name) > 1)

    def in_state(
        self,
        state: SDFGState,
        name: str,
        rename: dict,
        window: list | None,
        outer: set[str],
        inside: set | None = None,
    ) -> list:
        """The writes of ``state`` to the local array ``name``, from the nodes ``inside`` if given.

        :param rename: the scope's expression of every symbol of ``state``'s SDFG that is named otherwise there.
        :param window: what to add to a local index for the scope's, per dimension, or ``None`` if unknown.
        :param outer: the map parameters around ``state``'s SDFG, in the scope's names.
        """
        found = []
        for edge in state.edges():
            if edge.data.is_empty() or (inside is not None and edge.src not in inside):
                continue
            path = state.memlet_path(edge)
            end = path[-1].dst
            if path[0] is not edge or not isinstance(end, nodes.AccessNode) or links_a_view(state, path):
                continue
            if written_container(state, end) != name:
                continue
            if isinstance(edge.src, nodes.AccessNode) and edge.src.data == name:
                continue
            # A View's indices are not the container's: the subset is unknown in the scope's names
            seen = window if end.data == name else None
            params = set(outer)
            entry = state.entry_node(edge.src)
            while entry is not None:
                if isinstance(entry, nodes.MapEntry):
                    params.update(str(rename.get(p, p)) for p in entry.map.params)
                entry = state.entry_node(entry)
            if isinstance(edge.src, nodes.NestedSDFG):
                found.extend(self.in_body(state, edge, end.data, rename, seen, params))
                continue
            subset = edge.data.get_dst_subset(edge, state)
            if subset is not None and seen is not None and len(subset) == len(seen):
                ranges = zip(subset.ndrange(), seen)
                subset = subsets.Range(
                    [(renamed(b, rename) + o, renamed(e, rename) + o, renamed(t, rename)) for (b, e, t), o in ranges]
                )
            else:
                subset = None
            found.append((edge, subset, params))
        return found

    def in_body(
        self, state: SDFGState, edge: MultiConnectorEdge, name: str, rename: dict, window: list | None, params: set
    ) -> list:
        """The writes of the nested SDFG ``edge.src`` to the array behind ``edge``, which lands in ``name``."""
        node, conn = edge.src, edge.src_conn
        inner = node.sdfg
        outer_desc, inner_desc = state.sdfg.arrays[name], inner.arrays[conn]
        outer_window = edge.data.get_dst_subset(edge, state)
        if window is None or outer_window is None or len(inner_desc.shape) != len(outer_desc.shape):
            inner_window = None
        elif inner_desc.shape == outer_desc.shape and inner_desc.strides == outer_desc.strides:
            inner_window = window
        else:
            # A window of the outer array: local index 0 sits at its begin
            inner_window = [o + renamed(b, rename) for o, (b, _, _) in zip(window, outer_window.ndrange())]
        mapping = {key: renamed(value, rename) for key, value in node.symbol_mapping.items()}
        # A name the body binds is its own: two bodies naming one alike bind two values
        bound = {p for st in inner.states() for n in st.nodes() if isinstance(n, nodes.MapEntry) for p in n.map.params}
        bound |= {r.loop_variable for r in inner.all_control_flow_regions() if isinstance(r, LoopRegion)}
        bound |= {key for e in inner.all_interstate_edges() for key in e.data.assignments}
        mapping.update({key: symbolic.pystr_to_symbolic(f"{key}__in{inner.cfg_id}") for key in bound})
        self.bind(inner, mapping)
        return [w for st in inner.states() for w in self.in_state(st, conn, mapping, inner_window, params)]

    def same_element(self, first: subsets.Range, second: subsets.Range) -> bool:
        """Whether the two subsets are one expression of one value."""
        if len(first) != len(second):
            return False
        for a, b in zip(first.ndrange(), second.ndrange()):
            for x, y in (symbolic.equalize_symbols(a[0], b[0]), symbolic.equalize_symbols(a[1], b[1])):
                if sympy.simplify(x - y) != 0 or {s.name for s in x.free_symbols} & self.reassigned:
                    return False
        return True

    def meet_in_one_iteration_only(self, first: subsets.Range, second: subsets.Range, params: set[str]) -> bool:
        """Whether a write to ``first`` in one iteration of ``params`` and one to ``second`` in another never hit one
        element."""
        # Avoid an import loop: the canonicalization package imports this module.
        from dace.transformation.passes.canonicalize.dependences import indices_disjoint

        if len(first) != len(second):
            return False
        points = [
            symbolic.equalize_symbols(a[0], b[0])
            for a, b in zip(first.ndrange(), second.ndrange())
            if a[0] == a[1] and b[0] == b[1]
        ]
        if any(indices_disjoint(x, y, params, self.varying - params) for x, y in points):
            return True
        # Else each parameter needs a dimension both index alike with it as the only varying name
        pinned = set()
        for x, y in points:
            names = sorted({s.name for s in x.free_symbols} & (self.varying | params))
            if sympy.simplify(x - y) == 0 and len(names) == 1 and not set(names) & self.reassigned:
                if write_subset_is_injective(subsets.Range([(x, x, 1)]), names):
                    pinned.add(names[0])
        return bool(params) and params <= pinned


def renamed(expr: Any, rename: dict) -> Any:
    """``expr`` with every symbol of ``rename`` replaced, matched by name."""
    expr = symbolic.pystr_to_symbolic(str(expr))
    return expr.xreplace({s: rename[s.name] for s in expr.free_symbols if s.name in rename})


def index_syms_across_nesting(sdfg: SDFG, names: set) -> set:
    """Symbol names the write index ``names`` depends on, in ``sdfg`` and across parent symbol mappings.

    :param sdfg: the SDFG whose namespace ``write_subset`` uses.
    :param names: symbol names of the WCR write subset.
    :returns: names expanded outward through nested-SDFG ``symbol_mapping`` chains.
    """
    syms = set(names)
    cur = sdfg
    while cur.parent_nsdfg_node is not None:
        mapping = cur.parent_nsdfg_node.symbol_mapping
        outer = set()
        for name in syms:
            if name in mapping and mapping[name] is not None:
                outer |= {str(s) for s in symbolic.pystr_to_symbolic(mapping[name]).free_symbols}
        syms |= outer
        cur = cur.parent_sdfg
    return syms


def outer_maps_vary_index(
    sdfg: SDFG,
    write_subset,
    data_name: str,
    outer_params: set,
    inner_params: Sequence[str] = (),
    ranges: Sequence[tuple[str, Any, Any]] | None = None,
) -> bool:
    """Whether every outer map parameter varies the write index one to one, jointly with inner symbols.

    ``ranges``, when known, enables segment-injectivity proofs (:func:`owns_segment`).
    """
    names = {str(s) for s in write_subset.free_symbols}
    index_syms = index_syms_across_nesting(sdfg, names) | boundary_write_index_syms(sdfg, data_name)
    if any(str(it) not in index_syms for it in outer_params):
        return index_loaded_injectively(sdfg, write_subset, outer_params) or (
            ranges is not None and owns_segment(sdfg, write_subset, {str(p) for p in outer_params}, ranges)
        )
    params = {str(it) for it in outer_params}
    varying = [name for name in names if params & index_syms_across_nesting(sdfg, {name})]
    inside = OrderedSet(inner_params)
    inside.update(r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))
    inside.update(name for edge in sdfg.all_interstate_edges(recursive=True) for name in edge.data.assignments)
    inner = sorted(name for name in names if name in inside and name not in varying)
    # Avoid import loop: the vectorization package imports this module.

    return not varying or write_subset_is_injective(write_subset, varying + inner)


def index_loaded_injectively(sdfg: SDFG, write_subset, outer_params: set) -> bool:
    """Whether a write dimension is a symbol loaded once from a read-only injective ``X[e]``, injective in outer params."""
    # Avoid an import loop: the vectorization package imports this module.

    params = {str(it) for it in outer_params}
    bindings = [(e, k, v) for e in sdfg.all_interstate_edges() for k, v in e.data.assignments.items()]
    for begin, end, _ in write_subset.ndrange():
        name = str(begin)
        found = [(e, v) for e, k, v in bindings if k == name]
        if (
            begin != end
            or len(found) != 1
            or found[0][0] not in sdfg.edges()
            or not found[0][0].data.is_unconditional()
        ):
            continue
        edge, value = found[0]
        load = symbolic.pystr_to_symbolic(value)
        if (
            isinstance(load, symbolic.Subscript)
            and len(load.args) == 3
            and column_entry_injective(sdfg, edge, load, params)
        ):
            return True
        if not isinstance(load, symbolic.Subscript) or len(load.args) != 2:
            continue
        array, index = str(load.args[0]), load.args[1]
        if array not in sdfg.arrays or not read_only_outward(sdfg, array):
            continue
        varying = [n for n in (str(s) for s in index.free_symbols) if params & index_syms_across_nesting(sdfg, {n})]
        if not params <= index_syms_across_nesting(sdfg, set(varying)):
            continue
        if not write_subset_is_injective(subsets.Range([(index, index, 1)]), varying):
            continue
        if injective_entries(sdfg, edge.src, array) or loaded_from_injective_point(sdfg, array, params):
            return True
    return False


def owns_segment(sdfg: SDFG, write_subset, params: set[str], ranges: Sequence[tuple[str, Any, Any]]) -> bool:
    """Whether a write dimension is ``s + r`` loaded once from disjoint or ragged ``ORDER`` segments of a read-only array.

    ``s`` and ``r`` must jointly cover the parameters injectively and ``0 <= r < width`` over ``ranges``.
    """
    # Avoid an import loop: the vectorization package imports this module, and the facts reach the canonicalization.
    from dace.transformation.passes.analysis import array_facts

    for begin, end, unused in write_subset.ndrange():
        if begin != end:
            continue
        expr = symbolic.pystr_to_symbolic(str(begin))
        for start in sorted(expr.free_symbols, key=str):
            found = segment_start(sdfg, str(start))
            if found is None:
                continue
            owner, block, array, index = found
            desc = owner.arrays[array]
            rest = symbolic.simplify(expr - start)
            if start in rest.free_symbols:
                continue
            by_index = [str(n) for n in index.free_symbols if params & index_syms_across_nesting(sdfg, {str(n)})]
            others = params - index_syms_across_nesting(sdfg, set(by_index))
            by_rest = [str(n) for n in rest.free_symbols if others & index_syms_across_nesting(sdfg, {str(n)})]
            if not others <= index_syms_across_nesting(sdfg, set(by_rest)):
                continue
            if by_index and not write_subset_is_injective(subsets.Range([(index, index, 1)]), by_index):
                continue
            if by_rest and not write_subset_is_injective(subsets.Range([(rest, rest, 1)]), by_rest):
                continue
            low, high = array_facts.extreme(rest, ranges, False), array_facts.extreme(rest, ranges, True)
            if low is None or high is None:
                continue
            facts = SymbolResolver().facts_at(block)
            for fact in array_facts.facts_at(owner, block, [array]):
                if fact.kind is array_facts.FactKind.ORDER and fact.width != 0:
                    width = symbolic.replace_symbols(fact.width, {fact.element: index} if fact.element else None)
                elif fact.kind is array_facts.FactKind.ORDER:
                    # A ragged segment ``[T[e], T[e + 1])``: ``r`` stays below ``T[e + 1] - T[e]``
                    width = next_segment_start(sdfg, high, owner, array, index)
                    if width is None:
                        continue
                    width -= start
                else:
                    continue
                relations = [
                    (symbolic.RelationKind.EQ, fact.lo, 0),
                    (symbolic.RelationKind.EQ, fact.hi, desc.shape[0] - 1),
                    (symbolic.RelationKind.LE, 0, low),
                    (symbolic.RelationKind.LT, high, width),
                ]
                if all(
                    symbolic.holds(symbolic.Relation(kind, *map(symbolic.pystr_to_symbolic, (lhs, rhs))), facts)
                    for kind, lhs, rhs in relations
                ):
                    return True
    return False


def next_segment_start(sdfg: SDFG, bound: Any, owner: SDFG, array: str, index: Any) -> Any | None:
    """The symbol of ``bound`` loaded from ``array[index + 1]`` of ``owner``, or ``None``."""
    for name in sorted(bound.free_symbols, key=str):
        found = segment_start(sdfg, str(name))
        if (
            found is not None
            and found[0] is owner
            and found[2] == array
            and symbolic.simplify(found[3] - index - 1) == 0
        ):
            return name
    return None


def segment_start(sdfg: SDFG, name: str) -> tuple[SDFG, Any, str, Any] | None:
    """``(owner, block, T, e)`` for a symbol assigned once on an unconditional edge from a read-only one-dimensional ``T[e]``.

    Follows the symbol outward through parent mappings and single-element or same-space input connectors.
    """
    owner = sdfg
    while True:
        assigned = [(e, e.data.assignments[name]) for e in owner.all_interstate_edges() if name in e.data.assignments]
        if assigned:
            break
        node = owner.parent_nsdfg_node
        value = node.symbol_mapping.get(name) if node is not None else None
        outer = None if value is None else symbolic.provable_expression(value)
        if outer is None or not outer.is_Symbol:
            return None
        owner, name = owner.parent_sdfg, str(outer)
    if len(assigned) != 1 or assigned[0][0] not in owner.edges() or not assigned[0][0].data.is_unconditional():
        return None
    load = symbolic.pystr_to_symbolic(assigned[0][1])
    if not isinstance(load, symbolic.Subscript) or len(load.args) != 2:
        return None
    array, index = str(load.args[0]), load.args[1]
    desc = owner.arrays.get(array)
    if desc is None or len(desc.shape) != 1:
        return None
    node, state = owner.parent_nsdfg_node, owner.parent
    edges = [] if node is None or desc.transient else [e for e in state.in_edges(node) if e.dst_conn == array]
    if len(edges) == 1 and edges[0].data.data is not None and edges[0].data.subset.num_elements() == 1:
        # Connector binds one element; caller facts apply while its state does not write it.
        outer = edges[0].data.data
        if len(state.sdfg.arrays[outer].shape) != 1 or any(
            dn.data == outer and is_written(state, dn) for dn in state.data_nodes()
        ):
            return None
        return state.sdfg, state, outer, edges[0].data.subset[0][0]
    if len(edges) == 1 and edges[0].data.data is not None:
        # Connector is the caller's container in its own index space; translate the load when unwritten there.
        outer = edges[0].data.data
        mapping = {symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) for k, v in node.symbol_mapping.items()}
        outer_desc = state.sdfg.arrays[outer]
        same_space = (
            len(outer_desc.shape) == 1
            and symbolic.simplify(sympy.sympify(desc.shape[0]).subs(mapping) - outer_desc.shape[0]) == 0
            and list(desc.offset) == list(outer_desc.offset)
        )
        if not same_space or any(dn.data == outer and is_written(state, dn) for dn in state.data_nodes()):
            return None
        return state.sdfg, state, outer, sympy.sympify(index).subs(mapping)
    if not read_only_outward(owner, array):
        return None
    return owner, assigned[0][0].src, array, index


def enclosing_map_ranges(sdfg: SDFG, state: SDFGState, node: nodes.Node) -> list[tuple[str, Any, Any]]:
    """``(parameter, lo, hi)`` of every map around ``node``, innermost first: in ``state``, then around ``sdfg``."""
    scope = state.scope_dict()
    entries = []
    entry = scope.get(node)
    while entry is not None:
        entries.append(entry)
        entry = scope.get(entry)
    entries += [e for e in get_parent_map_and_loop_scopes(sdfg, node, state) if isinstance(e, nodes.MapEntry)]
    seen: set[int] = set()
    ranges = []
    for entry in entries:
        if id(entry) in seen:
            continue
        seen.add(id(entry))
        ranges += [(str(p), lo, hi) for p, (lo, hi, unused) in zip(entry.map.params, entry.map.range)]
    return ranges


def column_entry_injective(sdfg: SDFG, edge, load: symbolic.Subscript, params: set[str]) -> bool:
    """Whether ``load`` reads ``X[r, c]`` of a read-only column-distinct array, with ``r`` injective in ``params`` and ``c`` fixed."""
    array = str(load.args[0])
    if array not in sdfg.arrays or not read_only_outward(sdfg, array):
        return False
    inside = {r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
    inside |= {name for e in sdfg.all_interstate_edges(recursive=True) for name in e.data.assignments}
    if column_point(sdfg, load.args[1], load.args[2], params, inside) and column_injective(sdfg, edge.src, array):
        return True
    node, state = sdfg.parent_nsdfg_node, sdfg.parent
    if node is None or state is None:
        return False
    edges = [e for e in state.in_edges(node) if e.dst_conn == array and e.data.data is not None]
    if len(edges) != 1 or edges[0].data.subset is None or edges[0].data.subset.num_elements() != 1:
        return False
    source = state.memlet_path(edges[0])[0].src
    if (
        not isinstance(source, nodes.AccessNode)
        or source.data != edges[0].data.data
        or edges[0].data.subset.dims() != 2
    ):
        return False
    row, col = (first for first, last, step in edges[0].data.subset.ndrange())
    outer = sdfg.parent_sdfg
    return (
        column_point(outer, row, col, params, set())
        and read_only_outward(outer, source.data)
        and column_injective(outer, state, source.data)
    )


def column_point(sdfg: SDFG, row, col, params: set[str], inside: set[str]) -> bool:
    """Whether ``row`` is injective in ``params`` and ``col`` names none of ``params`` or ``inside`` symbols."""
    # Avoid an import loop: the vectorization package imports this module.

    fixed = {str(s) for s in symbolic.pystr_to_symbolic(col).free_symbols}
    if fixed & inside or params & index_syms_across_nesting(sdfg, fixed):
        return False
    names = [str(s) for s in symbolic.pystr_to_symbolic(row).free_symbols]
    varying = [n for n in names if params & index_syms_across_nesting(sdfg, {n})]
    if not varying or not params <= index_syms_across_nesting(sdfg, set(varying)):
        return False
    return write_subset_is_injective(subsets.Range([(row, row, 1)]), varying)


def column_injective(sdfg: SDFG, block, name: str) -> bool:
    """Whether the array facts on entry to ``block`` hold each column of ``name`` injective."""
    # Avoid an import loop: the facts reach the canonicalization.
    from dace.transformation.passes.analysis import array_facts

    return any(f.is_distinct(symbolic.DistinctGroup.COLUMN) for f in array_facts.facts_at(sdfg, block, [name]))


def injective_entries(sdfg: SDFG, block, name: str) -> bool:
    """Whether the array facts on entry to ``block`` hold ``name``'s entries pairwise distinct, with no sentinel."""
    # Avoid an import loop: the facts reach the canonicalization.
    from dace.transformation.passes.analysis import array_facts

    return any(
        f.is_distinct(symbolic.DistinctGroup.ALL) and f.sentinel is None
        for f in array_facts.facts_at(sdfg, block, [name])
    )


def loaded_from_injective_point(sdfg: SDFG, name: str, params: set) -> bool:
    """Whether connector ``name`` binds one element of a caller array injective in ``params`` without sentinel."""

    node, state = sdfg.parent_nsdfg_node, sdfg.parent
    if node is None or state is None:
        return False
    edges = [e for e in state.in_edges(node) if e.dst_conn == name and e.data.data is not None]
    if len(edges) != 1 or edges[0].data.subset is None or edges[0].data.subset.num_elements() != 1:
        return False
    source = state.memlet_path(edges[0])[0].src
    if not isinstance(source, nodes.AccessNode) or source.data != edges[0].data.data:
        return False
    if not write_subset_is_injective(edges[0].data.subset, sorted(params)):
        return False
    return read_only_outward(sdfg.parent_sdfg, source.data) and injective_entries(sdfg.parent_sdfg, state, source.data)


def read_only_outward(sdfg: SDFG, name: str) -> bool:
    """Whether nothing writes container ``name`` of ``sdfg`` or the containers it enters through, outward."""
    cur = sdfg
    while True:
        if any(dn.data == name and is_written(st, dn) for st in cur.states() for dn in st.data_nodes()):
            return False
        node, state = cur.parent_nsdfg_node, cur.parent
        if node is None or state is None:
            return True
        if name in node.out_connectors:
            return False
        edges = [e for e in state.in_edges_by_connector(node, name) if e.data.data is not None]
        source = state.memlet_path(edges[0])[0].src if len(edges) == 1 else None
        if not isinstance(source, nodes.AccessNode):
            return False
        name, cur = source.data, cur.parent_sdfg


def boundary_write_index_syms(sdfg: SDFG, data_name: str) -> set:
    """Parent-namespace symbols the write index depends on through output connector ``data_name``.

    Boundary descriptors are rebased onto the memlet, so inner subsets miss enclosing map parameters. Only the
    NestedSDFG's own out-edge is read; fan-out stops the walk because names are sound only per write path.

    :param sdfg: the nested SDFG the write lives in.
    :param data_name: the written container name inside ``sdfg``.
    :returns: parent symbol names, or empty if not a boundary.
    """
    syms = set()
    cur, conn = sdfg, data_name
    while cur.parent_nsdfg_node is not None and cur.parent is not None:
        node = cur.parent_nsdfg_node
        if conn not in node.out_connectors:
            break
        # Several writes leave as their union box, which may vary with an outer param this write does not.
        written = {
            str(e.data.get_dst_subset(e, st))
            for st in (b for b in cur.all_control_flow_blocks() if isinstance(b, SDFGState))
            for dn in st.data_nodes()
            if dn.data == conn
            for e in st.in_edges(dn)
            if not e.data.is_empty()
        }
        if len(written) > 1:
            break
        state = cur.parent
        edges = [e for e in state.out_edges_by_connector(node, conn) if e.data is not None and not e.data.is_empty()]
        if len(edges) != 1 or edges[0].data.data is None:
            break
        edge = edges[0]
        subset = edge.data.get_dst_subset(edge, state)
        if subset is None:
            subset = edge.data.subset
        if subset is None:
            break
        # Only dimension starts matter: ``C[0:M - i - 1, j]`` can overlap over an outer ``i``.
        syms |= {str(s) for dim in subset.ndrange() for s in symbolic.pystr_to_symbolic(dim[0]).free_symbols}
        cur, conn = cur.parent_sdfg, edge.data.data
    return syms


def wcr_augassign_body(wcr_str: str) -> str:
    """Render a binary WCR lambda as a tasklet expression, binding arguments by name to ``__in1`` / ``__in2``.

    Argument-name binding preserves non-commutative order (``a - b``). Supports binary, boolean and two-argument
    ``min``/``max`` bodies; raises :class:`NotImplementedError` for any other body.
    """
    lam = ast.parse(wcr_str).body[0].value
    if len(lam.args.args) != 2:
        raise NotImplementedError
    is_binop = isinstance(lam.body, ast.BinOp)
    is_minmax = (
        isinstance(lam.body, ast.Call)
        and isinstance(lam.body.func, ast.Name)
        and lam.body.func.id in ("min", "max")
        and len(lam.body.args) == 2
    )
    # Logical_And / Logical_Or reductions: ``lambda a, b: a and b``
    is_boolop = isinstance(lam.body, ast.BoolOp) and len(lam.body.values) == 2
    if not (is_binop or is_minmax or is_boolop or nan_propagating_fold(lam.body) is not None):
        raise NotImplementedError
    acc_name, new_name = (a.arg for a in lam.args.args)

    class _Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id == acc_name:
                node.id = "__in1"
            elif node.id == new_name:
                node.id = "__in2"
            return node

    return astutils.unparse(_Rename().visit(lam.body))


def _same_extent(shape_a, shape_b) -> bool:
    """Two symbolic shapes are provably the same extent, dim by dim."""
    if len(shape_a) != len(shape_b):
        return False
    return all(symbolic.provably_equal(a, b) for a, b in zip(shape_a, shape_b))


def nested_connector_subset(nsdfg_node: nodes.NestedSDFG, conn: str, writes: bool, boundary_subset=None):
    """Precise parent-namespace subset a NestedSDFG accesses through ``conn``.

    Unions the inner memlets with ``symbol_mapping`` applied, undoing boundary rebasing when ``boundary_subset``
    matches the inner extent. Returns ``None`` for unanalysable accesses or reshaped views.

    :param nsdfg_node: the NestedSDFG owning the connector.
    :param conn: connector and inner descriptor name.
    :param writes: ``True`` for the written subset, ``False`` for the read subset.
    :param boundary_subset: optional outer boundary memlet subset to undo rebasing.
    :returns: the union subset, or ``None``.
    """
    inner = nsdfg_node.sdfg
    idesc = inner.arrays.get(conn)
    if idesc is None:
        return None
    acc = None
    for st in inner.states():
        for node in st.data_nodes():
            if node.data != conn:
                continue
            for e in st.in_edges(node) if writes else st.out_edges(node):
                if e.data is None or e.data.data is None:
                    return None
                sub = e.data.subset if e.data.data == conn else e.data.other_subset
                if sub is None or len(sub.size()) != len(idesc.shape):
                    return None
                acc = copy.deepcopy(sub) if acc is None else subsets.union(acc, sub, nsdfg_node.sdfg.facts())
    if acc is None:
        return None
    acc.replace({k: symbolic.pystr_to_symbolic(v) for k, v in nsdfg_node.symbol_mapping.items()})
    if boundary_subset is not None and _same_extent(boundary_subset.size(), idesc.shape):
        acc.offset(boundary_subset, negative=False)
    return acc


def _multi_element_dims(subset):
    """``(dim_index, (lo, hi, step))`` for each multi-element ``Range`` dimension of ``subset``."""
    if not isinstance(subset, subsets.Range):
        return []
    return [(i, rng) for i, rng in enumerate(subset.ranges) if (rng[1] - rng[0]) != 0]


def _index_dims(subset, dims, params):
    """Copy of ``subset`` with multi-element dims addressed at ``lo + p*step`` for matching map params ``p``.

    Each side uses its own ``lo``/``step`` so shifted and strided slices read their own elements.
    """
    out = copy.deepcopy(subset)
    ranges = list(out.ranges)
    for (di, (lo, _hi, step)), p in zip(dims, params):
        idx = lo + p * step
        ranges[di] = (idx, idx, 1)
    out.ranges = ranges
    return out


def wcr_operator(wcr: str) -> str | None:
    """The update operator ``wcr_lambda`` encodes when the lambda applies it in parameter order; ``None`` otherwise."""
    try:
        tree = ast.parse(wcr.strip(), mode="eval").body
    except (SyntaxError, ValueError, TypeError):
        return None
    if not isinstance(tree, ast.Lambda) or len(tree.args.args) != 2:
        return None
    params = [a.arg for a in tree.args.args]
    body = tree.body
    if isinstance(body, ast.BinOp) and type(body.op) in AugAssignToWCR._BINOPS:
        op, operands = AugAssignToWCR._BINOPS[type(body.op)], [body.left, body.right]
    elif isinstance(body, ast.BoolOp) and type(body.op) in AugAssignToWCR._BOOLOPS:
        op, operands = AugAssignToWCR._BOOLOPS[type(body.op)], body.values
    elif isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id in AugAssignToWCR._FUNCTIONS:
        op, operands = body.func.id, body.args
        if body.keywords:
            return None
    elif (fold := nan_propagating_fold(body)) is not None:
        op, operands = NAN_PROPAGATING_NAMES[fold[0]], fold[1:]
    else:
        return None
    names = [o.id if isinstance(o, ast.Name) else None for o in operands]
    if names == params or (op != "-" and names == params[::-1]):
        return op
    return None


def wcr_lambda(op: str) -> str:
    """The WCR of the update operator ``op``: a binary or boolean operator, ``min``/``max``, or one of them that
    propagates NaN."""
    kind = next((kind for kind, name in NAN_PROPAGATING_NAMES.items() if name == op), None)
    if kind is not None:
        return NAN_PROPAGATING_WCR[kind]
    return f"lambda a,b: {op}(a, b)" if op in ("min", "max") else f"lambda a,b: a {op} b"


def reads_written_element(read, write) -> bool:
    """Whether the in-edge ``read`` reads the element the out-edge ``write`` writes: same container, same subset."""
    return read.data.data == write.data.data and read.data.subset == write.data.subset


def sole_access(sdfg: SDFG, node: nodes.AccessNode) -> bool:
    """Whether ``node`` is the only access node of its container in ``sdfg`` and no control flow names it."""
    name = node.data
    if any(other is not node and other.data == name for state in sdfg.states() for other in state.data_nodes()):
        return False
    for region in sdfg.all_control_flow_regions():
        if any(name in code.get_free_symbols() for code in region.get_meta_codeblocks()):
            return False
    return not any(name in edge.data.free_symbols for edge in sdfg.all_interstate_edges())


def reads_container(sdfg: SDFG, name: str) -> bool:
    """Whether ``sdfg`` reads ``name`` through a data node with a successor, edge, loop or branch condition."""
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data == name and any(not e.data.is_empty() for e in state.out_edges(node)):
                return True
    for region in sdfg.all_control_flow_regions():
        if any(name in code.get_free_symbols() for code in region.get_meta_codeblocks()):
            return True
    return any(name in edge.data.free_symbols for edge in sdfg.all_interstate_edges())


def stores_plainly(sdfg: SDFG, name: str) -> bool:
    """Whether a state writes ``name`` without a WCR, which no reduction of the container's writes stands for."""
    return any(
        node.data == name and any(not e.data.is_empty() and e.data.wcr is None for e in state.in_edges(node))
        for state in sdfg.states()
        for node in state.data_nodes()
    )


def one_edge_each(graph: SDFGState, *pairs: tuple[nodes.Node, nodes.Node]) -> list[MultiConnectorEdge[Memlet]] | None:
    """The one edge between each ``(src, dst)`` pair, or ``None`` when a pair has none or several."""
    found = [graph.edges_between(src, dst) for src, dst in pairs]
    return [edges[0] for edges in found] if all(len(edges) == 1 for edges in found) else None


def data_degree(graph: SDFGState, node: nodes.Node) -> tuple[int, int]:
    """The data edges into and out of ``node``, ordering (empty) edges left out."""
    return tuple(
        sum(1 for e in edges if e.data is not None and not e.data.is_empty())
        for edges in (graph.in_edges(node), graph.out_edges(node))
    )


def private_relay(graph: SDFGState, sdfg: SDFG, node: nodes.AccessNode) -> bool:
    """Whether ``node`` is a transient relaying one edge in to one edge out."""
    desc = sdfg.arrays.get(node.data)
    return desc is not None and desc.transient and graph.in_degree(node) == 1 and graph.out_degree(node) == 1


def fits_integer(
    name: str,
    dtype: dtypes.typeclass,
    symbols: dict[str, dtypes.typeclass],
    bounds: dict[str, tuple[symbolic.SymbolicType | None, ...]],
    sdfg: SDFG,
) -> bool:
    """Whether every value of the symbol or container ``name`` is one of the integer type ``dtype``: by its own type,
    or, for an iterator of ``bounds``, by those of its bounds (``k = 0; k < n`` is an int64 ``k``, for an int32 ``n``)."""
    own = sdfg.arrays[name].dtype if name in sdfg.arrays else symbols.get(name)
    if own in dtypes.INTEGER_TYPES and dtypes.result_type_of(dtype, own) == dtype:
        return True
    outer = {iterator: ends for iterator, ends in bounds.items() if iterator != name}
    limits = np.iinfo(dtype.type)
    return name in bounds and all(
        end is not None
        and all(limits.min <= int(number) <= limits.max for number in end.atoms(sympy.Integer))
        and all(
            fits_integer(read, dtype, symbols, outer, sdfg)
            for read in sorted(symbolic.free_symbols_and_functions(end) | symbolic.arrays(end))
        )
        for end in bounds[name]
    )


class AugAssignToWCR(transformation.SingleStateTransformation):
    """Convert augmented assignment (``a += b``, ``a = a + b``) into a tasklet + WCR.

    Also matches copy-wrapped RMW (``arr[S] -> copy_in -> tasklet -> copy_out -> arr[S]``) and
    combine-then-copyback (``arr[S] -> combine -> slice -> copyback -> arr[S]``) reductions.
    """

    input = transformation.PatternNode(nodes.AccessNode)
    tasklet = transformation.PatternNode(nodes.Tasklet)
    output = transformation.PatternNode(nodes.AccessNode)
    map_entry = transformation.PatternNode(nodes.MapEntry)
    map_exit = transformation.PatternNode(nodes.MapExit)
    copy_in = transformation.PatternNode(nodes.AccessNode)
    copy_out = transformation.PatternNode(nodes.AccessNode)
    combine_out = transformation.PatternNode(nodes.AccessNode)
    copyback = transformation.PatternNode(nodes.Tasklet)

    #: Order-independent update operators and their WCR operator; subtraction takes the accumulator on its left only
    _BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.BitXor: "^", ast.BitAnd: "&", ast.BitOr: "|"}
    _BOOLOPS = {ast.Or: "or", ast.And: "and"}
    _FUNCTIONS = ("min", "max")

    @staticmethod
    def assignment(tasklet: nodes.Tasklet, target: str) -> ast.Assign | None:
        """The tasklet's single assignment ``target = <expr>``, C++ parsed as Python; ``None`` otherwise."""
        if tasklet.language is dtypes.Language.Python:
            code = tasklet.code.code
        elif tasklet.language is dtypes.Language.CPP:
            cstr = tasklet.code.as_string.strip()
            if not cstr.endswith(";"):
                return None
            try:
                code = ast.parse(cstr[:-1]).body
            except SyntaxError:
                return None
        else:
            return None
        if len(code) != 1 or not isinstance(code[0], ast.Assign) or len(code[0].targets) != 1:
            return None
        lhs = code[0].targets[0]
        return code[0] if isinstance(lhs, ast.Name) and lhs.id == target else None

    @staticmethod
    def increment(
        rhs: ast.expr, acc: str, dtype: dtypes.typeclass | None = None, any_order: bool = False
    ) -> tuple[str, ast.expr] | None:
        """``(op, inc)`` for ``acc <op> inc`` with order-independent ``op`` and ``inc`` free of ``acc``; ``None``
        otherwise. ``dtype`` is ``acc``'s; an unknown one counts as a float. With ``any_order`` (a map, C++), either
        operand order of a call is an update."""
        if isinstance(rhs, ast.BinOp) and type(rhs.op) in AugAssignToWCR._BINOPS:
            op, operands = AugAssignToWCR._BINOPS[type(rhs.op)], (rhs.left, rhs.right)
        elif isinstance(rhs, ast.BoolOp) and type(rhs.op) in AugAssignToWCR._BOOLOPS and len(rhs.values) == 2:
            op, operands = AugAssignToWCR._BOOLOPS[type(rhs.op)], tuple(rhs.values)
        elif (
            isinstance(rhs, ast.Call)
            and isinstance(rhs.func, ast.Name)
            and rhs.func.id in AugAssignToWCR._FUNCTIONS
            and len(rhs.args) == 2
            and not rhs.keywords
        ):
            op, operands = rhs.func.id, tuple(rhs.args)
        elif (fold := nan_propagating_fold(rhs)) is not None:
            op, operands = NAN_PROPAGATING_NAMES[fold[0]], fold[1:]
        else:
            return None
        # ``max(x, m)`` of floats keeps a NaN ``x`` where ``max(m, x)`` keeps ``m``, so only the latter is an update of ``m``
        ordered = op == "-" or (
            isinstance(rhs, ast.Call) and not any_order and (dtype is None or dtype.base_type in dtypes.FLOAT_TYPES)
        )
        orders = (operands,) if ordered else (operands, operands[::-1])
        for mine, other in orders:
            if (
                isinstance(mine, ast.Name)
                and mine.id == acc
                and all(not (isinstance(n, ast.Name) and n.id == acc) for n in ast.walk(other))
            ):
                return op, other
        return None

    @staticmethod
    def update(
        tasklet: nodes.Tasklet,
        inedges: Sequence[MultiConnectorEdge[Memlet]],
        outedge: MultiConnectorEdge[Memlet],
        sdfg: SDFG | None = None,
        any_order: bool = False,
    ) -> tuple[str, MultiConnectorEdge[Memlet], ast.expr] | None:
        """``(op, inedge, inc)`` for ``out = in <op> inc`` where ``in`` reads ``out``'s element; ``None`` otherwise.
        The element's type is ``sdfg``'s, else the type of ``in``. Without either, ``max(inc, in)`` is no update."""
        assign = AugAssignToWCR.assignment(tasklet, outedge.src_conn)
        if assign is None:
            return None
        # A C++ tasklet keeps main's reading of its ``min``/``max``: either order updates
        any_order = any_order or tasklet.language is not dtypes.Language.Python
        for edge in inedges:
            if sdfg is not None:
                dtype = sdfg.arrays[outedge.data.data].dtype
            else:
                dtype = tasklet.in_connectors[edge.dst_conn]
                dtype = None if dtype.type is None else dtype
            # The accumulator reads the element written: ``A[i,j] = A[i,k] * A[k,j]`` is no update of ``A[i,j]``
            found = AugAssignToWCR.increment(assign.value, edge.dst_conn, dtype, any_order)
            if found is not None and reads_written_element(edge, outedge):
                return found[0], edge, found[1]
        return None

    @staticmethod
    def python_update(
        tasklet: nodes.Tasklet,
        inedges: Sequence[MultiConnectorEdge[Memlet]],
        outedge: MultiConnectorEdge[Memlet],
        sdfg: SDFG | None = None,
    ) -> tuple[str, MultiConnectorEdge[Memlet], ast.expr] | None:
        """``update`` for a Python tasklet, or ``None`` for another language."""
        if tasklet.language is not dtypes.Language.Python:
            return None
        return AugAssignToWCR.update(tasklet, inedges, outedge, sdfg)

    @staticmethod
    def another_writer(graph: SDFGState, out: nodes.AccessNode) -> bool:
        """Whether a node other than ``out`` writes its container in this state.

        ``apply`` drops the load edge that orders this RMW behind that other write, so such updates must be refused.
        """
        return any(
            other is not out
            and isinstance(other, nodes.AccessNode)
            and other.data == out.data
            and graph.in_degree(other) > 0
            for other in graph.nodes()
        )

    @staticmethod
    def write_increment(tasklet: nodes.Tasklet, target: str, op: str, inc: ast.expr) -> str:
        """Rewrite the update to write ``inc`` alone and return the WCR; ``acc - inc`` becomes ``acc + (-inc)``."""
        assign = required(AugAssignToWCR.assignment(tasklet, target))
        if tasklet.language is dtypes.Language.Python:
            value = ast.UnaryOp(op=ast.USub(), operand=inc) if op == "-" else inc
            tasklet.code.code = [ast.copy_location(ast.Assign(targets=assign.targets, value=value), assign)]
        else:
            # The increment's own C++ text, so C++ precedence reads it as written
            text = ast.get_source_segment(tasklet.code.as_string.strip(), inc)
            tasklet.code.code = f"{target} = {f'-({text})' if op == '-' else text};"
        return wcr_lambda("+" if op == "-" else op)

    @staticmethod
    def name_increment(
        tasklet: nodes.Tasklet, target: str, acc: str, dtype: dtypes.typeclass | None = None
    ) -> tuple[str, ast.Name] | None:
        """``(op, inc)`` of the update ``target = acc <op> inc`` whose increment is another input connector."""
        assign = AugAssignToWCR.assignment(tasklet, target)
        found = None if assign is None else AugAssignToWCR.increment(assign.value, acc, dtype)
        if found is None or not isinstance(found[1], ast.Name) or found[1].id not in tasklet.in_connectors:
            return None
        return found

    @staticmethod
    def is_copy(tasklet: nodes.Tasklet, target: str, source: str) -> bool:
        """Whether the tasklet is the copy ``target = source``."""
        assign = AugAssignToWCR.assignment(tasklet, target)
        return assign is not None and isinstance(assign.value, ast.Name) and assign.value.id == source

    @classmethod
    def expressions(cls):
        return [
            sdutil.node_path_graph(cls.input, cls.tasklet, cls.output),
            sdutil.node_path_graph(cls.input, cls.map_entry, cls.tasklet, cls.map_exit, cls.output),
            sdutil.node_path_graph(cls.input, cls.copy_in, cls.tasklet, cls.copy_out, cls.output),
            sdutil.node_path_graph(cls.input, cls.tasklet, cls.combine_out, cls.copyback, cls.output),
            sdutil.node_path_graph(
                cls.input, cls.map_entry, cls.tasklet, cls.combine_out, cls.copyback, cls.map_exit, cls.output
            ),
        ]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        # The tasklet then computes the increment alone, stored in the accumulator's type before the WCR applies it
        acc = sdfg.arrays[self.input.data].dtype
        reads = [sdfg.arrays[e.data.data].dtype for e in graph.in_edges(self.tasklet) if not e.data.is_empty()]
        wider = any(dtypes.result_type_of(acc, read) != acc for read in reads)
        integers = all(dtype in dtypes.INTEGER_TYPES and dtype != dtypes.bool_ for dtype in [acc, *reads])
        if wider and not (integers and expr_index in (0, 1)):
            return False
        if expr_index == 2:
            return self._can_be_applied_rmw_copy(graph, sdfg)
        if expr_index == 3:
            return self._can_be_applied_combine_copyback(graph, sdfg)
        if expr_index == 4:
            return self._can_be_applied_combine_copyback_map(graph, sdfg, permissive)

        inarr = self.input
        tasklet = self.tasklet
        outarr = self.output
        if inarr.data != outarr.data:
            return False

        # Free tasklet
        if expr_index == 0:
            if graph.entry_node(tasklet) is not None:
                return False

            inedges = graph.edges_between(inarr, tasklet)
            if len(graph.edges_between(tasklet, outarr)) > 1:
                return False

            # When the accumulator is also written here, ``isolate_tasklet`` cannot relocate a non-AccessNode
            # producer; refuse so indirect scatter-accumulates still become WCRs rather than plain writes.
            if graph.in_degree(inarr) > 0 and any(
                not isinstance(e.src, nodes.AccessNode) for e in graph.in_edges(tasklet)
            ):
                return False

            outedge = graph.edges_between(tasklet, outarr)[0]
        else:  # Free map
            me = self.map_entry
            mx = self.map_exit

            # Only free maps are supported.
            if graph.entry_node(me) is not None:
                return False

            inedges = graph.edges_between(me, tasklet)
            if len(graph.edges_between(tasklet, mx)) > 1:
                return False

            # Fissionable only when the map entry or an AccessNode feeds the tasklet.
            if any(
                e.src is not me and not isinstance(e.src, nodes.AccessNode)
                for e in graph.in_edges(me) + graph.in_edges(tasklet)
            ):
                return False

            outedge = graph.edges_between(tasklet, mx)[0]

            # In a map, only match a write subset independent of map indices (otherwise no conflict).
            if not permissive and len(outedge.data.subset.free_symbols & set(me.map.params)) == len(me.map.params):
                return False

        found = AugAssignToWCR.update(tasklet, inedges, outedge, sdfg, any_order=expr_index == 1)
        if found is None or not integers:
            return found is not None
        # Integers wrap: a sum, difference or product has the same low bits whether its integer increment is cut to the
        # accumulator's type before or after. One that is not an integer (``y * 0.5``) would lose its fraction first
        symbols = graph.symbols_defined_at(tasklet)
        inputs = {e.dst_conn: sdfg.arrays[e.data.data].dtype for e in graph.in_edges(tasklet) if not e.data.is_empty()}
        increment = infer_expr_type(ast.unparse(found[2]), {**symbols, **inputs})
        if increment not in dtypes.INTEGER_TYPES:
            return False
        if found[0] in ("+", "-", "*"):
            return True
        if wider:
            return False
        called = {node.func for node in ast.walk(found[2]) if isinstance(node, ast.Call)}
        names = {node.id for node in ast.walk(found[2]) if isinstance(node, ast.Name) and node not in called}
        bounds = self.iterator_bounds(graph)
        return all(fits_integer(name, acc, symbols, bounds, sdfg) for name in sorted(names - inputs.keys()))

    def iterator_bounds(self, state: SDFGState) -> dict[str, tuple[symbolic.SymbolicType | None, ...]]:
        """The first and last value of every iterator around the update; ``None`` for one that cannot be read."""
        from dace.transformation.passes.analysis import loop_analysis  # Avoid import cycle

        bounds = {}
        if self.expr_index == 1:
            bounds |= {p: (r[0], r[1]) for p, r in zip(self.map_entry.map.params, self.map_entry.map.range.ranges)}
        region = state.parent_graph
        while region is not None and region is not state.sdfg:
            if isinstance(region, LoopRegion) and region.loop_variable:
                ends = (loop_analysis.get_init_assignment(region), loop_analysis.get_loop_end(region))
                bounds.setdefault(region.loop_variable, ends)
            region = region.parent_graph
        return bounds

    def apply(self, state: SDFGState, sdfg: SDFG):
        if self.expr_index == 2:
            return self._apply_rmw_copy(state, sdfg)
        if self.expr_index == 3:
            return self._apply_combine_copyback(state, sdfg)
        if self.expr_index == 4:
            return self._apply_combine_copyback_map(state, sdfg)

        input: nodes.AccessNode = self.input
        tasklet: nodes.Tasklet = self.tasklet
        output: nodes.AccessNode = self.output
        if self.expr_index == 1:
            me = self.map_entry
            mx = self.map_exit

        # Fission state first when the accumulator is also written here.
        if state.in_degree(input) > 0:
            new_state = self.isolate_tasklet(state)
        else:
            new_state = state

        if self.expr_index == 0:
            inedges = new_state.edges_between(input, tasklet)
            outedge = new_state.edges_between(tasklet, output)[0]
        else:
            inedges = new_state.edges_between(me, tasklet)
            outedge = new_state.edges_between(tasklet, mx)[0]

        op, inedge, inc = required(
            AugAssignToWCR.update(tasklet, inedges, outedge, sdfg, any_order=self.expr_index == 1)
        )
        wcr = AugAssignToWCR.write_increment(tasklet, outedge.src_conn, op, inc)
        outedge.data.wcr = wcr

        new_state.remove_memlet_path(inedge)
        propagate_memlets_state(sdfg, new_state)

        # Propagate the WCR outward while the written container is non-transient.
        sd = sdfg
        while not sd.arrays[outedge.data.data].transient and sd.parent_nsdfg_node is not None:
            nsdfg = sd.parent_nsdfg_node
            nstate = sd.parent
            name = outedge.data.data
            # An overwrite before the update hands the parent its final value, not an increment; only a parent
            # transient (no old value to add back) keeps the reduction boundary.
            parent_data = nstate.memlet_path(next(iter(nstate.out_edges_by_connector(nsdfg, name))))[-1].dst.data
            if stores_plainly(sd, name) and not sd.parent_sdfg.arrays[parent_data].transient:
                break
            # Drop a now-unused accumulator read connector, but keep reads of nodes written in that state
            # because they order the nest behind the write.
            reads = list(nstate.in_edges_by_connector(nsdfg, name))
            if (
                name in nsdfg.in_connectors
                and not reads_container(sd, name)
                and not any(nstate.in_degree(nstate.memlet_path(read)[0].src) for read in reads)
            ):
                for read in reads:
                    nstate.remove_memlet_path(read)
                nsdfg.remove_in_connector(name)
            sd = sd.parent_sdfg
            outedge = next(iter(nstate.out_edges_by_connector(nsdfg, outedge.data.data)))
            for outedge in nstate.memlet_path(outedge):
                outedge.data.wcr = wcr

    def rmw_operator(
        self,
        graph: SDFGState,
        sdfg: SDFG,
        load: MultiConnectorEdge[Memlet],
        acc_conn: str,
        store: MultiConnectorEdge[Memlet],
        acc_subset: subsets.Subset | None,
        out_conn: str,
        relays: Sequence[nodes.AccessNode],
    ) -> str | None:
        """Operator of a copy-relayed read-modify-write through ``self.tasklet`` sharing one accumulator slice; ``None`` if unmatched."""
        if self.input.data != self.output.data or load.data.wcr is not None or store.data.wcr is not None:
            return None
        load_subset = load.data.get_src_subset(load, graph)
        if acc_subset is None or load_subset is None or acc_subset != load_subset:
            return None
        if not all(private_relay(graph, sdfg, node) and sole_access(sdfg, node) for node in relays):
            return None
        if data_degree(graph, self.tasklet) != (2, 1):
            return None
        found = self.name_increment(self.tasklet, out_conn, acc_conn, sdfg.arrays[self.input.data].dtype)
        return None if found is None else found[0]

    def write_through(
        self,
        state: SDFGState,
        acc_conn: str,
        out_conn: str,
        dst: nodes.Node,
        dst_conn: str | None,
        acc_subset: subsets.Subset,
        dropped_edges: Sequence[MultiConnectorEdge[Memlet]],
        dropped_nodes: Sequence[nodes.Node],
    ) -> None:
        """Make ``self.tasklet`` write only the increment to ``dst`` with the update's WCR, dropping old edges and unconnected nodes."""
        tasklet = self.tasklet
        op, inc = required(self.name_increment(tasklet, out_conn, acc_conn, state.sdfg.arrays[self.input.data].dtype))
        wcr = self.write_increment(tasklet, out_conn, op, inc)
        for edge in dropped_edges:
            state.remove_edge(edge)
        state.add_edge(tasklet, out_conn, dst, dst_conn, Memlet(data=self.output.data, subset=acc_subset, wcr=wcr))
        if acc_conn in tasklet.in_connectors:
            tasklet.remove_in_connector(acc_conn)
        for node in dropped_nodes:
            if state.degree(node) == 0:
                state.remove_node(node)

    def _rmw_copy_edges(self, graph):
        """The ``(load, ine, oute, store)`` spine for the copy-wrapped RMW pattern."""
        return one_edge_each(
            graph,
            (self.input, self.copy_in),
            (self.copy_in, self.tasklet),
            (self.tasklet, self.copy_out),
            (self.copy_out, self.output),
        )

    def _can_be_applied_rmw_copy(self, graph, sdfg):
        """Match a private copy-wrapped RMW of one accumulator slice with an order-independent reduction.

        Only free tasklets are accepted; an enclosing map would make writes disjoint rather than a reduction.
        """
        # Only free RMWs: an enclosing map would make writes disjoint (no reduction to resolve).
        edges = self._rmw_copy_edges(graph)
        if graph.entry_node(self.tasklet) is not None or edges is None:
            return False
        load, ine, oute, store = edges
        acc_subset = store.data.get_dst_subset(store, graph)
        relays = (self.copy_in, self.copy_out)
        found = self.rmw_operator(graph, sdfg, load, ine.dst_conn, store, acc_subset, oute.src_conn, relays)
        return found is not None and not self.another_writer(graph, self.output)

    def _apply_rmw_copy(self, state: SDFGState, sdfg: SDFG):
        """Rewrite a copy-wrapped RMW into a direct WCR write into the accumulator slice."""
        load, ine, oute, store = self._rmw_copy_edges(state)
        self.write_through(
            state,
            ine.dst_conn,
            oute.src_conn,
            self.output,
            store.dst_conn,
            store.data.get_dst_subset(store, state),
            (oute, store, ine, load),
            (self.copy_out, self.copy_in, self.input),
        )
        propagate_memlets_state(sdfg, state)

    def _combine_copyback_edges(self, graph):
        """The ``(acc_read, combine_store, copy_load, store)`` spine for the combine-then-copyback pattern."""
        return one_edge_each(
            graph,
            (self.input, self.tasklet),
            (self.tasklet, self.combine_out),
            (self.combine_out, self.copyback),
            (self.copyback, self.output),
        )

    def _can_be_applied_combine_copyback(self, graph, sdfg):
        """Match a free combine-then-copyback reduction with a private transient and trivial copyback tasklet."""
        # Only free RMWs, as for the copy-wrapped pattern.
        edges = self._combine_copyback_edges(graph)
        if graph.entry_node(self.tasklet) is not None or edges is None:
            return False
        acc_read, combine_store, copy_load, store = edges
        # Copyback must be a trivial single-in/single-out copy tasklet.
        cpy = self.copyback
        if not self.is_copy(cpy, store.src_conn, copy_load.dst_conn) or data_degree(graph, cpy) != (1, 1):
            return False
        acc_subset = store.data.get_dst_subset(store, graph)
        found = self.rmw_operator(
            graph, sdfg, acc_read, acc_read.dst_conn, store, acc_subset, combine_store.src_conn, (self.combine_out,)
        )
        return found is not None and not self.another_writer(graph, self.output)

    def _apply_combine_copyback(self, state: SDFGState, sdfg: SDFG):
        """Rewrite a combine-then-copyback RMW into a direct WCR write into the accumulator slice."""
        acc_read, combine_store, copy_load, store = self._combine_copyback_edges(state)
        self.write_through(
            state,
            acc_read.dst_conn,
            combine_store.src_conn,
            self.output,
            store.dst_conn,
            store.data.get_dst_subset(store, state),
            (combine_store, copy_load, store, acc_read),
            (self.combine_out, self.copyback, self.input),
        )
        propagate_memlets_state(sdfg, state)

    def _combine_copyback_map_edges(self, graph):
        """The ``(acc_read, combine_store, copy_load, store, map_out)`` spine for the in-map reduction."""
        me = self.map_entry
        acc_reads = [
            e for e in graph.edges_between(me, self.tasklet) if e.data is not None and e.data.data == self.input.data
        ]
        rest = one_edge_each(
            graph,
            (self.tasklet, self.combine_out),
            (self.combine_out, self.copyback),
            (self.copyback, self.map_exit),
            (self.map_exit, self.output),
        )
        if len(acc_reads) != 1 or rest is None:
            return None
        return acc_reads[0], *rest

    def _can_be_applied_combine_copyback_map(self, graph, sdfg, permissive=False):
        """Match an in-map loop-invariant combine-then-copyback reduction.

        The accumulator must be independent of map params; only ``min``/``max`` call reductions qualify unless
        ``permissive`` marks a loop-owned accumulator.
        """
        me = self.map_entry
        # Free map only; the combine + copyback must live in THIS map.
        if graph.entry_node(me) is not None:
            return False
        if graph.entry_node(self.tasklet) is not me or graph.entry_node(self.copyback) is not me:
            return False
        edges = self._combine_copyback_map_edges(graph)
        if edges is None:
            return False
        acc_read, combine_store, copy_load, store, map_out = edges
        if map_out.data.wcr is not None:
            return False
        # Reduction, not scatter: the output slot must be loop-invariant so every lane writes it.
        acc_subset = store.data.subset
        if not permissive and acc_subset is not None and len(acc_subset.free_symbols & set(me.map.params)) != 0:
            return False
        # Copyback must be a trivial single-in/single-out copy.
        if not self.is_copy(self.copyback, store.src_conn, copy_load.dst_conn):
            return False
        op = self.rmw_operator(
            graph, sdfg, acc_read, acc_read.dst_conn, store, acc_subset, combine_store.src_conn, (self.combine_out,)
        )
        # Only ``min``/``max`` call reductions: a map-scoped ``+``/``*`` combine-copyback is a vectorizer
        # intermediate whose copyback WidenAccesses folds; sum/prod reductions use expr_index 1 instead.
        return op is not None and (permissive or op in self._FUNCTIONS)

    def _apply_combine_copyback_map(self, state: SDFGState, sdfg: SDFG):
        """Rewrite an in-map combine-then-copyback into a map-exit WCR write, pruning the unread entry connector."""
        me, inp = self.map_entry, self.input
        acc_read, combine_store, copy_load, store, map_out = self._combine_copyback_map_edges(state)
        me_out_conn = acc_read.src_conn
        self.write_through(
            state,
            acc_read.dst_conn,
            combine_store.src_conn,
            self.map_exit,
            store.dst_conn,
            store.data.subset,
            (combine_store, copy_load, store, acc_read),
            (self.combine_out, self.copyback),
        )
        # Drop the map-entry connector pair and edge when the accumulator is no longer read in the map.
        if me_out_conn is not None and not any(e.src_conn == me_out_conn for e in state.out_edges(me)):
            in_conn = "IN_" + me_out_conn[len("OUT_") :] if me_out_conn.startswith("OUT_") else None
            if me_out_conn in me.out_connectors:
                me.remove_out_connector(me_out_conn)
            if in_conn is not None and in_conn in me.in_connectors:
                for e in list(state.in_edges_by_connector(me, in_conn)):
                    state.remove_edge(e)
                me.remove_in_connector(in_conn)
                # The dropped read ordered the map behind a write of the accumulator
                if state.in_degree(inp) > 0:
                    state.add_nedge(inp, me, Memlet())
        if state.degree(inp) == 0:
            state.remove_node(inp)

        propagate_memlets_state(sdfg, state)

    def isolate_tasklet(
        self,
        state: SDFGState,
    ) -> SDFGState:
        tlet: nodes.Tasklet = self.tasklet
        newstate = state.parent_graph.add_state_after(state)

        # Ordered: a plain set of nodes iterates by object id, not deterministically.
        nodes_to_move = OrderedSet([tlet])
        boundary_nodes = OrderedSet()
        orig_edges = OrderedSet()

        # A tasklet inside a map moves with its outermost map scope.
        anchor, last = tlet, tlet
        scope = state.entry_node(tlet)
        while scope is not None:
            anchor, scope = scope, state.entry_node(scope)
        if anchor is not tlet:
            last = state.exit_node(anchor)
            subgraph = state.scope_subgraph(anchor)
            nodes_to_move = OrderedSet(subgraph.nodes())
            orig_edges = OrderedSet(subgraph.edges())

        for edge in state.in_edges(anchor):
            for e in state.memlet_path(edge):
                nodes_to_move.add(e.src)
                orig_edges.add(e)
            if isinstance(e.src, nodes.AccessNode) and isinstance(e.src.desc(state.sdfg), data.View):
                assert state.in_degree(e.src) > 0
                view_edges = sdutil.get_all_view_edges(state, e.src)
                for edge in view_edges:
                    nodes_to_move.add(edge.src)
                    orig_edges.add(edge)

        for edge in state.edge_bfs(last):
            nodes_to_move.add(edge.dst)
            orig_edges.add(edge)

            # Relocate dependencies of non-AccessNode consumers.
            if not isinstance(edge.dst, nodes.AccessNode):
                for iedge in state.in_edges(edge.dst):
                    if iedge == edge:
                        continue
                    for e in state.memlet_path(iedge):
                        nodes_to_move.add(e.src)
                        orig_edges.add(e)

        for node in nodes_to_move:
            if isinstance(node, nodes.AccessNode):
                for iedge in state.in_edges(node):
                    if iedge.src not in nodes_to_move:
                        boundary_nodes.add(node)
                        break
                if node in boundary_nodes:
                    continue
                for oedge in state.out_edges(node):
                    if oedge.dst not in nodes_to_move:
                        boundary_nodes.add(node)
                        break
        # Keep the view chain binding a boundary view to its data.
        for node in list(boundary_nodes):
            if isinstance(node.desc(state.sdfg), data.View):
                chain = sdutil.get_all_view_edges(state, node)
                boundary_nodes.update(n for e in chain for n in (e.src, e.dst) if n in nodes_to_move)

        # Duplicate the viewed chain with a boundary view or the copy views nothing.
        for node in list(boundary_nodes):
            if isinstance(node.desc(state.sdfg), data.View):
                for edge in sdutil.get_all_view_edges(state, node):
                    boundary_nodes.update(n for n in (edge.src, edge.dst) if n in nodes_to_move)

        # Edges between moved nodes travel with them; the traversals above miss an edge whose
        # endpoints are both dependencies (a copy feeding a moved consumer from a moved source).
        # A data edge between two boundary nodes is already duplicated into the old state and must
        # not run twice (a WCR would apply twice); ordering and view-binding edges belong to both.
        for edge in state.edges():
            if edge.src in nodes_to_move and edge.dst in nodes_to_move:
                if (
                    edge.src in boundary_nodes
                    and edge.dst in boundary_nodes
                    and edge.data is not None
                    and not edge.data.is_empty()
                    and edge.src_conn != "views"
                    and edge.dst_conn != "views"
                ):
                    continue
                orig_edges.add(edge)

        new_nodes = {}
        for node in boundary_nodes:
            node_ = copy.deepcopy(node)
            state.add_node(node_)
            new_nodes[node] = node_

        for edge in state.edges():
            if edge.src in boundary_nodes and edge.dst in boundary_nodes:
                state.add_edge(
                    new_nodes[edge.src], edge.src_conn, new_nodes[edge.dst], edge.dst_conn, copy.deepcopy(edge.data)
                )
            elif edge.src in boundary_nodes:
                state.add_edge(new_nodes[edge.src], edge.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
            elif edge.dst in boundary_nodes:
                state.add_edge(edge.src, edge.src_conn, new_nodes[edge.dst], edge.dst_conn, copy.deepcopy(edge.data))

        state.remove_nodes_from(nodes_to_move)

        for node in nodes_to_move:
            if isinstance(node, nodes.NestedSDFG):
                node.sdfg.parent = newstate

        newstate.add_nodes_from(nodes_to_move)
        for e in orig_edges:
            newstate.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, e.data)

        return newstate


class WCRToAugAssign(transformation.SingleStateTransformation):
    """Convert a tasklet with a write-conflict resolution to an explicit read-modify-write subgraph."""

    tasklet = transformation.PatternNode(nodes.Tasklet)
    output = transformation.PatternNode(nodes.AccessNode)
    map_exit = transformation.PatternNode(nodes.MapExit)
    outer_map_exit = transformation.PatternNode(nodes.MapExit)
    inp = transformation.PatternNode(nodes.AccessNode)
    nested = transformation.PatternNode(nodes.NestedSDFG)

    @classmethod
    def expressions(cls):
        return [
            sdutil.node_path_graph(cls.tasklet, cls.output),
            sdutil.node_path_graph(cls.tasklet, cls.map_exit, cls.output),
            # AccessNode copy carrying WCR: materialize the RMW so no stray WCR survives.
            sdutil.node_path_graph(cls.inp, cls.output),
            # Same copy, resolved at the map boundary (MapExit sits between input and output).
            sdutil.node_path_graph(cls.inp, cls.map_exit, cls.output),
            # WCR stranded on the outer map-exit->output edge; an injective inner write whose tasklet
            # already reads back the destination is a conflict-free store and may drop the WCR.
            sdutil.node_path_graph(cls.tasklet, cls.map_exit, cls.output),
            # Expr 4 with the RMW inside a body NestedSDFG; injectivity uses the precise inner subset.
            sdutil.node_path_graph(cls.nested, cls.map_exit, cls.output),
            # Expr 3 with the output one map further out.
            sdutil.node_path_graph(cls.inp, cls.map_exit, cls.outer_map_exit, cls.output),
        ]

    def _matched_wcr_edge(self, graph, expr_index):
        """The single matched WCR edge for ``expr_index``, or ``None``."""
        if expr_index == 0:
            edges = graph.edges_between(self.tasklet, self.output)
        elif expr_index == 1:
            edges = graph.edges_between(self.tasklet, self.map_exit)
        elif expr_index == 2:
            edges = graph.edges_between(self.inp, self.output)
        elif expr_index in (3, 6):
            edges = graph.edges_between(self.inp, self.map_exit)
        elif expr_index == 4:
            # expr 4: WCR on outer map_exit->output; inner edge must be WCR-free.
            inner = graph.edges_between(self.tasklet, self.map_exit)
            if len(inner) != 1 or inner[0].data.wcr is not None:
                return None
            edges = graph.edges_between(self.map_exit, self.output)
        else:
            # expr 5: WCR on the NestedSDFG -> MapExit edge (the whole boundary chain carries it).
            edges = [e for e in graph.edges_between(self.nested, self.map_exit) if e.data.wcr is not None]
        if len(edges) != 1 or edges[0].data.wcr is None:
            return None
        return edges[0]

    def _can_revert_mapexit_wcr(self, graph, sdfg):
        """Whether a WCR stranded on ``map_exit -> output`` is a spurious reduction.

        Requires a precise single-element injective write and a tasklet that already reads back the destination.
        """
        outer = self._matched_wcr_edge(graph, 4)
        if outer is None:
            return False
        inner = graph.edges_between(self.tasklet, self.map_exit)[0]
        sub = inner.data.subset
        if sub is None or inner.data.dynamic is True or outer.data.dynamic is True:
            return False
        if sub.num_elements() != 1 or other_write_hits(sdfg, graph, outer):
            return False
        # Injective over enclosing maps: distinct lane -> distinct element, not a reduction.
        params = _enclosing_map_params(graph, self.tasklet)
        # Avoid import loop: the vectorization package imports this module.

        if not write_subset_is_injective(sub, params, guarded_nonzero_symbols(graph)):
            return False
        # Parent-map guard: outer map params must vary the write index, or parallel iterations race.
        dst_desc = sdfg.arrays.get(self.output.data)
        dst_scope_private = dst_desc is not None and private_to_a_run(dst_desc)
        if sdfg.parent is not None and not dst_scope_private:
            outer_map_params = set()
            for scope in get_parent_map_and_loop_scopes(sdfg, self.tasklet, graph):
                if isinstance(scope, nodes.MapEntry):
                    outer_map_params |= set(scope.map.params)
            outer_map_params -= set(params)
            ranges = enclosing_map_ranges(sdfg, graph, self.tasklet)
            if not outer_maps_vary_index(sdfg, sub, self.output.data, outer_map_params, params, ranges):
                return False
        # Tasklet must already read back the destination element so dropping the WCR keeps the accumulate.
        for ie in graph.in_edges(self.tasklet):
            if ie.data.data != self.output.data or ie.data.subset is None:
                continue
            try:
                same = ie.data.subset == sub
            except Exception:
                same = str(ie.data.subset) == str(sub)
            if same:
                return True
        return False

    def _can_revert_nested_boundary_wcr(self, graph, sdfg):
        """Whether a WCR on a body NestedSDFG's ``MapExit`` boundary is a spurious reduction.

        Decided on precise inner subsets: the write is injective over the enclosing map and the body reads back
        exactly what it writes.
        """
        edge = self._matched_wcr_edge(graph, 5)
        if edge is None or edge.data.dynamic is True:
            return False
        conn = edge.src_conn
        if conn is None or conn not in self.nested.out_connectors or conn not in self.nested.in_connectors:
            return False
        if edge.data.data != self.output.data:
            return False
        write = nested_connector_subset(self.nested, conn, writes=True, boundary_subset=edge.data.subset)
        if write is None or other_write_hits(sdfg, graph, edge):
            return False
        # Injective over enclosing maps: distinct iteration -> distinct element, no reduction.
        # Avoid import loop: the vectorization package imports this module.

        if not write_subset_is_injective(
            write, _enclosing_map_params(graph, self.nested), guarded_nonzero_symbols(graph)
        ):
            return False
        # Body reads back exactly what it writes, so a plain store equals the accumulation.
        read = nested_connector_subset(self.nested, conn, writes=False, boundary_subset=edge.data.subset)
        return read is not None and str(read) == str(write)

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        if expr_index == 4:
            return self._can_revert_mapexit_wcr(graph, sdfg)
        if expr_index == 5:
            return self._can_revert_nested_boundary_wcr(graph, sdfg)
        edge = self._matched_wcr_edge(graph, expr_index)
        if edge is None:
            return False
        # Keep WCR when its body cannot be rendered as a tasklet expression.
        try:
            wcr_augassign_body(edge.data.wcr)
        except NotImplementedError:
            return False

        # ``output`` is only some successor of the map exit; a mismatch with the matched WCR container
        # would pair this memlet with another array's access node.
        if expr_index in (1, 3, 6) and self.output.data != edge.data.data:
            return False
        # expr 6: output must be where this connector's path leads.
        if expr_index == 6 and graph.memlet_path(edge)[-1].dst is not self.output:
            return False

        # Overapproximated WCR subsets may be dynamic. Compare ``written <= volume`` symbolically and refuse
        # when unproven or dynamic; ``volume`` is a separately parsed property, so equalize symbols first.
        written, volume = symbolic.equalize_symbols_across(edge.data.subset.num_elements(), edge.data.volume)
        diff = symbolic.simplify(written - volume)
        if diff.is_number:
            within_volume = bool(diff <= 0)
        else:
            within = symbolic.Relation(symbolic.RelationKind.LE, written, volume)
            within_volume = symbolic.ask(within, SymbolResolver().facts_at(graph, edge.src)) is symbolic.Truth.TRUE
        if not within_volume or edge.data.dynamic is True:
            return False

        # Multi-element writes are elementwise RMWs. Only expr 2 expands slices into a map; scalar tasklet
        # patterns would emit invalid pointer arithmetic, so refuse non-scalar writes there.
        if expr_index != 2 and edge.data.subset.num_elements() != 1:
            return False
        # Expr 2 pairs write and source slice dims in lockstep: require equal multi-element dim counts
        # and matching extents in order; a scalar/broadcast source has no multi dims and stays allowed.
        if expr_index == 2:
            out_sub = edge.data.get_dst_subset(edge, graph)
            in_sub = edge.data.get_src_subset(edge, graph)
            if out_sub is not None and in_sub is not None:
                in_dims = _multi_element_dims(in_sub)
                out_dims = _multi_element_dims(out_sub)
                if in_dims:
                    if len(in_dims) != len(out_dims):
                        return False
                    if any(
                        sympy.simplify((i[1][1] - i[1][0]) - (o[1][1] - o[1][0])) != 0
                        for i, o in zip(in_dims, out_dims)
                    ):
                        return False

        # Soundness: dropping WCR is safe only for conflict-free writes. Sequential is always safe;
        # parallel maps require an injective write subset (reductions keep their WCR).
        params = _enclosing_map_params(graph, edge.src)
        # Avoid import loop: the vectorization package imports this module.

        if params and not write_subset_is_injective(edge.data.subset, params, guarded_nonzero_symbols(graph)):
            return False

        # Nested-SDFG guard: parent maps are invisible to local ``_enclosing_map_params``. Every
        # enclosing map param must vary the write index, or parallel lanes race. Treat unresolved
        # schedules as parallel (only LoopRegions are ordered). A Scope-lifetime transient local to
        # this nested SDFG is per-invocation private, so it may revert regardless of outer params.
        dst_desc = sdfg.arrays.get(edge.dst.data) if isinstance(edge.dst, nodes.AccessNode) else None
        dst_scope_private = dst_desc is not None and private_to_a_run(dst_desc)
        if sdfg.parent is not None and not dst_scope_private:
            outer_map_params = set()
            for scope in get_parent_map_and_loop_scopes(sdfg, edge.src, graph):
                if isinstance(scope, nodes.MapEntry):
                    outer_map_params |= set(scope.map.params)
            outer_map_params -= set(params)
            # Expand write-index symbols across nested symbol_mapping so a renamed outer iterator
            # still counts as varying the write instead of looking like an invariant reduction.
            ranges = enclosing_map_ranges(sdfg, graph, edge.src)
            if not outer_maps_vary_index(sdfg, edge.data.subset, edge.data.data, outer_map_params, params, ranges):
                return False

        # The write alone is conflict-free; another write of the container must be so against it too
        return not other_write_hits(sdfg, graph, edge)

    def clear_boundary_wcr(self, sdfg: SDFG, data: str) -> None:
        """Drop the reduction ``AugAssignToWCR`` stamped on enclosing nested-SDFG boundaries.

        Stops at a transient or at a level that still has another WCR writer for the array.
        """
        sd = sdfg
        while sd.parent_nsdfg_node is not None:
            desc = sd.arrays.get(data)
            # A transient is invisible to the parent, so no boundary was stamped for it.
            if desc is None or desc.transient:
                return
            if any(
                e.data is not None and e.data.wcr is not None and e.data.data == data
                for st in sd.states()
                for e in st.edges()
            ):
                return
            nsdfg = sd.parent_nsdfg_node
            nstate = sd.parent
            sd = sd.parent_sdfg
            outer = list(nstate.out_edges_by_connector(nsdfg, data))
            if not outer:
                return
            for oe in outer:
                path = nstate.memlet_path(oe)
                for pe in path:
                    pe.data.wcr = None
                data = path[-1].data.data

    def apply(self, state: SDFGState, sdfg: SDFG):
        # WCR convention ``lambda acc, new``: __in1 is existing dest, __in2 is incoming; argument-name
        # binding preserves non-commutative order.
        if self.expr_index in (4, 5):
            # Spurious outer-boundary WCR: RMW already materialized and write injective; drop WCR on path.
            edge = self._matched_wcr_edge(state, self.expr_index)
            for pe in state.memlet_path(edge):
                pe.data.wcr = None
            self.clear_boundary_wcr(sdfg, self.output.data)
            return
        if self.expr_index == 0:
            edge = state.edges_between(self.tasklet, self.output)[0]
            code = wcr_augassign_body(edge.data.wcr)
            edge.data.wcr = None
            in_access, entries = read_back_after(state, self.output, self.tasklet, [])
            new_tasklet = state.add_tasklet("augassign", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {code}")
            state.add_edge(in_access, None, new_tasklet, "__in1", copy.deepcopy(edge.data))
            connect_through_scalar(
                state, sdfg, self.tasklet, edge.src_conn, new_tasklet, "__in2", sdfg.arrays[self.output.data].dtype
            )
            state.add_edge(new_tasklet, "__out", self.output, edge.dst_conn, edge.data)
            state.remove_edge(edge)
        elif self.expr_index == 1:
            edge = state.edges_between(self.tasklet, self.map_exit)[0]
            # Outermost first: the read-back enters through every map the write leaves through.
            entries = [
                state.entry_node(e.dst) for e in reversed(state.memlet_path(edge)) if isinstance(e.dst, nodes.MapExit)
            ]
            code = wcr_augassign_body(edge.data.wcr)
            for e in state.memlet_path(edge):
                e.data.wcr = None
            in_access, entries = read_back_after(state, self.output, self.tasklet, entries)
            new_tasklet = state.add_tasklet("augassign", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {code}")
            state.add_memlet_path(in_access, *entries, new_tasklet, memlet=copy.deepcopy(edge.data), dst_conn="__in1")
            connect_through_scalar(
                state, sdfg, self.tasklet, edge.src_conn, new_tasklet, "__in2", sdfg.arrays[self.output.data].dtype
            )
            state.add_edge(new_tasklet, "__out", self.map_exit, edge.dst_conn, edge.data)
            state.remove_edge(edge)
        elif self.expr_index == 2:
            # Materialize the inp -> output copy RMW explicitly and drop the WCR.
            edge = state.edges_between(self.inp, self.output)[0]
            code = wcr_augassign_body(edge.data.wcr)
            m = edge.data
            # Resolve dest and source sides independently so a scalar WCR source uses its own element
            # rather than inheriting dest's slice; ``None`` means whole array.
            out_subset = m.get_dst_subset(edge, state)
            in_subset = m.get_src_subset(edge, state)
            dims = _multi_element_dims(out_subset) if out_subset is not None else []
            new_tasklet = state.add_tasklet("augassign", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {code}")

            if not dims:
                # Scalar RMW: each side resolved independently; ``None`` means whole array.
                def _dst_memlet() -> Memlet:  # a fresh copy per use (no shared subset refs)
                    if out_subset is not None:
                        return Memlet(data=self.output.data, subset=copy.deepcopy(out_subset))
                    return Memlet.from_array(self.output.data, sdfg.arrays[self.output.data])

                if in_subset is not None:
                    in_memlet = Memlet(data=self.inp.data, subset=copy.deepcopy(in_subset))
                else:
                    in_memlet = Memlet.from_array(self.inp.data, sdfg.arrays[self.inp.data])
                # Add read-back through every map entry enclosing ``inp`` so it crosses into scope correctly.
                entries = []
                scope = state.entry_node(self.inp)
                while scope is not None:
                    entries.insert(0, scope)
                    scope = state.entry_node(scope)
                read_back, entries = read_back_after(state, self.output, self.inp, entries)
                state.add_memlet_path(read_back, *entries, new_tasklet, memlet=_dst_memlet(), dst_conn="__in1")
                state.add_edge(self.inp, edge.src_conn, new_tasklet, "__in2", in_memlet)
                state.add_edge(new_tasklet, "__out", self.output, edge.dst_conn, _dst_memlet())
            else:
                # Slice WCR: wrap in a fresh map, one 0-based iterator per multi-element write dim, so
                # codegen loops elementwise. Every side uses its own ``lo + q*step``; a scalar source broadcasts.
                params = [f"__wcr_i{k}" for k in range(len(dims))]
                psyms = [symbolic.pystr_to_symbolic(p) for p in params]
                me, mx = state.add_map(
                    "augassign_map",
                    {
                        p: subsets.Range([(0, symbolic.py_floor(rng[1] - rng[0], rng[2]), 1)])
                        for p, (_, rng) in zip(params, dims)
                    },
                )
                dst_pe = _index_dims(out_subset, dims, psyms)
                in_dims = _multi_element_dims(in_subset) if in_subset is not None else []
                if in_subset is not None and in_dims:
                    src_pe = _index_dims(in_subset, in_dims, psyms[: len(in_dims)])
                    in_memlet = Memlet(data=self.inp.data, subset=src_pe)
                elif in_subset is not None:
                    in_memlet = Memlet(data=self.inp.data, subset=copy.deepcopy(in_subset))  # scalar/broadcast
                else:
                    in_memlet = Memlet.from_array(self.inp.data, sdfg.arrays[self.inp.data])
                read_back, entries = read_back_after(state, self.output, self.inp, [])
                state.add_memlet_path(
                    read_back,
                    me,
                    new_tasklet,
                    dst_conn="__in1",
                    memlet=Memlet(data=self.output.data, subset=copy.deepcopy(dst_pe)),
                )
                state.add_memlet_path(
                    self.inp, me, new_tasklet, src_conn=edge.src_conn, dst_conn="__in2", memlet=in_memlet
                )
                state.add_memlet_path(
                    new_tasklet,
                    mx,
                    self.output,
                    src_conn="__out",
                    dst_conn=edge.dst_conn,
                    memlet=Memlet(data=self.output.data, subset=copy.deepcopy(dst_pe)),
                )
            state.remove_edge(edge)
        else:
            # Privatized source resolved at map boundary: mirror expr 1 with incoming operand from ``inp``.
            edge = state.edges_between(self.inp, self.map_exit)[0]
            # Outermost first: read-back must pass through every map enclosing ``inp``, not only those the write leaves.
            entries = []
            scope = state.entry_node(self.inp)
            while scope is not None:
                entries.insert(0, scope)
                scope = state.entry_node(scope)
            code = wcr_augassign_body(edge.data.wcr)
            for e in state.memlet_path(edge):
                e.data.wcr = None
            in_access, entries = read_back_after(state, self.output, self.inp, entries)
            new_tasklet = state.add_tasklet("augassign", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {code}")
            state.add_memlet_path(in_access, *entries, new_tasklet, memlet=copy.deepcopy(edge.data), dst_conn="__in1")
            state.add_edge(
                self.inp,
                edge.src_conn,
                new_tasklet,
                "__in2",
                Memlet.from_array(self.inp.data, sdfg.arrays[self.inp.data]),
            )
            state.add_edge(new_tasklet, "__out", self.map_exit, edge.dst_conn, edge.data)
            state.remove_edge(edge)

        self.clear_boundary_wcr(sdfg, self.output.data)
