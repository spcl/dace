# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import dataclasses
import itertools
from collections.abc import Iterable, Iterator
from typing import Any

import sympy
from ordered_set import OrderedSet

import dace
from dace import dtypes, subsets, symbolic
from dace.cpf_lowering import LoopClass
from dace.frontend.operations import detect_reduction_type
from dace.sdfg import graph, propagation, validation
from dace.sdfg import nodes as nodes
from dace.sdfg import utils as sdutils
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.state import SymbolResolver
from dace.transformation import helpers
from dace.transformation.dataflow.redundant_array import same_extent


def find_parameter_remapping(
    first_map: nodes.Map,
    second_map: nodes.Map,
    preferred: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Computes the parameter remapping for the parameters of the _second_ map.

    The returned `dict` maps the parameters of the second map (keys) to parameter
    names of the first map (values). Because of how the replace function works
    the `dict` describes how to replace the parameters of the second map
    with parameters of the first map.
    Parameters that already have the correct name and compatible range, are not
    included in the return value, thus the keys and values are always different.
    If no renaming at is _needed_, i.e. all parameter have the same name and range,
    then the function returns an empty `dict`.
    If no remapping exists, then the function will return `None`.

    :param first_map: The first map (these parameters will be replaced).
    :param second_map: The second map, these parameters acts as source.
    :param preferred: Pairs (second parameter -> first parameter) taken before any other where their ranges agree,
        e.g. the ones :func:`intermediate_index_pairs` reads off the data both Maps access.

    :note: Without ``preferred`` this function currently fails if the renaming is not unique. Consider the
        case were the first map has the structure `for i, j in map[0:20, 0:20]` and it
        writes `T[i, j]`, while the second map is equivalent to
        `for l, k in map[0:20, 0:20]` which reads `T[l, k]`. For this case we have
        the following valid remappings `{l: i, k: j}` and `{l: j, k: i}` but
        only the first one allows to fuse the map. This is because if the second
        one is used the second map will read `T[j, i]` which leads to a data
        dependency that can not be satisfied.
        To avoid this issue the renaming algorithm will process them in order, i.e.
        assuming that the order of the parameters in the map matches. But this is
        not perfect, the only way to really solve this is by trying possible
        remappings. At least the algorithm used here is deterministic.
    """

    # The parameter names
    first_params: list[str] = first_map.params
    second_params: list[str] = second_map.params

    if len(first_params) != len(second_params):
        return None

    # A duplicated parameter collapses the `param -> range` dicts below, so the second pass
    #  would map the same name twice; a `params`/`range` length mismatch makes the `zip()`
    #  drop entries, so a name in the intersection is missing from the dict.
    if len(set(first_params)) != len(first_params) or len(set(second_params)) != len(second_params):
        return None
    if len(first_params) != first_map.range.dims() or len(second_params) != second_map.range.dims():
        return None

    first_rngs: dict[str, tuple[Any, Any, Any]] = {
        param: tuple(rng) for param, rng in zip(first_params, first_map.range)
    }
    second_rngs: dict[str, tuple[Any, Any, Any]] = {
        param: tuple(rng) for param, rng in zip(second_params, second_map.range)
    }

    # Parameters of the second map that have not yet been matched to a parameter
    #  of the first map and the parameters of the first map that are still free.
    #  That we use a `list` instead of a `set` is intentional, because it counter
    #  acts the issue that is described in the doc string. Using a list ensures
    #  that they indexes are matched in order. This assume that in real world
    #  code the order of the loop is not arbitrary but kind of matches.
    unmapped_second_params: list[str] = list(second_params)
    unused_first_params: list[str] = list(first_params)

    # This is the result (`second_param -> first_param`), note that if no renaming
    #  is needed then the parameter is not present in the mapping.
    final_mapping: dict[str, str] = {}

    # Renaming between equal ranges never changes the iteration space, so a pair the caller knows is just as valid.
    preferred_mapping: dict[str, str] = {}
    for second_param, first_param in (preferred or {}).items():
        if (
            second_param in unmapped_second_params
            and first_param in unused_first_params
            and same_range(first_rngs[first_param], second_rngs[second_param])
        ):
            unmapped_second_params.remove(second_param)
            unused_first_params.remove(first_param)
            if second_param != first_param:
                preferred_mapping[second_param] = first_param

    # First we identify the parameters that already have the correct name.
    for param in set(first_params).intersection(second_params):
        first_rng = first_rngs[param]
        second_rng = second_rngs[param]

        if same_range(first_rng, second_rng) and param in unmapped_second_params and param in unused_first_params:
            # They have the same name and the same range, this is already a match.
            #  Because the names are already the same, we do not have to enter them
            #  in the `final_mapping`
            unmapped_second_params.remove(param)
            unused_first_params.remove(param)

    # Check if no remapping is needed.
    if len(unmapped_second_params) == 0:
        return preferred_mapping

    # Now we go through all the parameters that we have not mapped yet.
    #  All of them will result in a remapping.
    for unmapped_second_param in unmapped_second_params:
        second_rng = second_rngs[unmapped_second_param]
        assert unmapped_second_param not in final_mapping

        # Now look in all not yet used parameters of the first map which to use.
        for candidate_param in list(unused_first_params):
            candidate_rng = first_rngs[candidate_param]
            if same_range(candidate_rng, second_rng):
                final_mapping[unmapped_second_param] = candidate_param
                unused_first_params.remove(candidate_param)
                break
        else:
            # We did not find a candidate, so the remapping does not exist
            return None

    assert len(unused_first_params) == 0
    assert len(final_mapping) == len(unmapped_second_params)
    return {**preferred_mapping, **final_mapping}


def same_range(first: tuple, second: tuple) -> bool:
    """Whether two ``(begin, end, step)`` triples bound the same values: ``int_floor(x, 2)`` from a parsed string and
    ``floor(x/2)`` from Python's ``//`` in a shape are one extent. The fused Map keeps the first Map's range."""
    return same_extent(tuple(first), tuple(second))


def replace_in_scope(state: dace.SDFGState, entry_node: nodes.MapEntry, mapping: dict[str, str]) -> None:
    """Rename ``mapping`` in the scope of ``entry_node`` and in the descriptors of the data it accesses that read one
    of the names: a map parameter sizes a transient local to its scope (a per-iteration buffer of ``M - i``), and
    ``replace_dict`` of a subgraph leaves the SDFG's descriptors alone. Safe for swaps (``{'i': 'j', 'j': 'i'}``)."""
    scope = state.scope_subgraph(entry_node=entry_node)
    accessed = OrderedSet(node.data for node in scope.data_nodes())
    # Over the data the scope accesses: those whose shape, strides or size read a renamed name
    descs = [
        state.sdfg.arrays[name]
        for name in accessed
        if not mapping.keys().isdisjoint(str(sym) for sym in state.sdfg.arrays[name].free_symbols)
    ]

    def rename(step: dict[str, str]) -> None:
        scope.replace_dict(step)
        # Over the descriptors that read a renamed name
        for desc in descs:
            replace_properties_dict(desc, step)

    symbolic.safe_replace(mapping=mapping, replace_callback=rename)


def rename_map_parameters(
    first_map: nodes.Map,
    second_map: nodes.Map,
    second_map_entry: nodes.MapEntry,
    state: dace.SDFGState,
    preferred: dict[str, str] | None = None,
) -> None:
    """Replaces the map parameters of the second map with names from the first.

    The replacement is done in a safe way, thus `{'i': 'j', 'j': 'i'}` is
    handled correct. The function assumes that a proper replacement exists.
    The replacement is computed by calling `find_parameter_remapping()`.

    :param first_map:  The first map (these are the final parameter).
    :param second_map: The second map, this map will be replaced.
    :param second_map_entry: The entry node of the second map.
    :param state: The SDFGState on which we operate.
    :param preferred: Passed on to `find_parameter_remapping()`, as the caller's `can_be_applied()` did.
    """
    # Compute the replacement dict.
    repl_dict: dict[str, str] = find_parameter_remapping(  # type: ignore[assignment]  # Guaranteed to be not `None`.
        first_map=first_map,
        second_map=second_map,
        preferred=preferred,
    )

    if repl_dict is None:
        raise RuntimeError("The replacement does not exist")
    if len(repl_dict) == 0:
        return

    rename_capturing_inner_params(state, second_map_entry, set(repl_dict.values()))
    # Why is this thing in symbolic and not in replace?
    # The rename parses the new names from strings; type them as the second map declares the old ones.
    declared = second_map_entry.new_symbols(state.sdfg, state, state.symbols_defined_at(second_map_entry))
    renamed_dtypes = {repl_dict[p]: dtype for p, dtype in declared.items() if p in repl_dict}
    with symbolic.serialization_symbol_dtypes(renamed_dtypes, inherit=True):
        replace_in_scope(state, second_map_entry, repl_dict)

    # For some odd reason the replace function does not modify the range and
    #  parameter of the map, so we will do it the hard way.
    second_map.params = copy.deepcopy(first_map.params)
    second_map.range = copy.deepcopy(first_map.range)


def bare_indices(edges: list, name: str, params: list[str]) -> dict[int, str]:
    """Dimension -> parameter, for each dimension of ``name`` every one of ``edges`` indexes by that parameter alone."""
    agreed: dict[int, str] | None = None
    for edge in edges:
        if edge.data.data != name or not isinstance(edge.data.subset, subsets.Range):
            return {}
        found = {
            dim: str(begin)
            for dim, (begin, end, _) in enumerate(edge.data.subset.ranges)
            if begin == end and str(begin) in params
        }
        agreed = found if agreed is None else {d: p for d, p in agreed.items() if found.get(d) == p}
    return agreed or {}


def index_pairs(
    state: dace.SDFGState, write: graph.MultiConnectorEdge[dace.Memlet], read: graph.MultiConnectorEdge[dace.Memlet]
) -> dict[str, str]:
    """Producer parameter -> consumer parameter, per dimension of the intermediate a Map writes through ``write`` (its
    exit -> the node) and another Map reads through ``read`` (the node -> its entry) by one parameter alone."""
    if write.src_conn is None or not write.src_conn.startswith("OUT_") or read.dst_conn is None:
        return {}
    if not read.dst_conn.startswith("IN_"):
        return {}
    name = write.dst.data
    inner_writes = list(state.in_edges_by_connector(write.src, "IN_" + write.src_conn[4:]))
    inner_reads = list(state.out_edges_by_connector(read.dst, "OUT_" + read.dst_conn[3:]))
    writes = bare_indices(inner_writes, name, write.src.map.params)
    reads = bare_indices(inner_reads, name, read.dst.map.params)
    return {writes[d]: reads[d] for d in sorted(writes.keys() & reads.keys())}


def intermediate_index_pairs(
    state: dace.SDFGState,
    first_map_exit: nodes.MapExit,
    intermediate: nodes.AccessNode,
    second_map_entry: nodes.MapEntry,
) -> dict[str, str]:
    """Second Map parameter -> first Map parameter, per dimension of ``intermediate`` the first Map writes and the second
    reads by one parameter alone: the pairing under which ``T[i, j]`` written and ``T[j, i]`` read is one element."""
    write = next((e for e in state.in_edges(intermediate) if e.src is first_map_exit and not e.data.is_empty()), None)
    read = next((e for e in state.out_edges(intermediate) if e.dst is second_map_entry and not e.data.is_empty()), None)
    if write is None or read is None:
        return {}
    return {consumer: producer for producer, consumer in index_pairs(state, write, read).items()}


def rename_capturing_inner_params(state: dace.SDFGState, map_entry: nodes.MapEntry, names: set[str]) -> None:
    """Give each Map nested in ``map_entry``'s scope that binds one of ``names`` a fresh parameter instead, so renaming
    ``map_entry``'s parameters to ``names`` cannot be captured by the inner Map."""
    inner = [
        node
        for node in state.scope_subgraph(entry_node=map_entry, include_entry=False, include_exit=False).nodes()
        if isinstance(node, nodes.MapEntry) and not names.isdisjoint(node.map.params)
    ]
    if not inner:
        return
    taken = set(state.sdfg.symbols) | set(state.sdfg.arrays) | names
    taken.update(p for node in state.nodes() if isinstance(node, nodes.MapEntry) for p in node.map.params)
    for node in inner:
        repl: dict[str, str] = {}
        for param in node.map.params:
            if param not in names:
                continue
            k = 0
            while f"{param}_{k}" in taken:
                k += 1
            repl[param] = f"{param}_{k}"
            taken.add(repl[param])
        declared = node.new_symbols(state.sdfg, state, state.symbols_defined_at(node))
        with symbolic.serialization_symbol_dtypes({repl[p]: declared[p] for p in repl}, inherit=True):
            replace_in_scope(state, node, repl)
        node.map.params = [repl.get(p, p) for p in node.map.params]


def get_new_conn_name(
    edge_to_move: graph.MultiConnectorEdge[dace.Memlet],
    to_node: nodes.MapExit | nodes.MapEntry,
    state: dace.SDFGState,
    scope_dict: dict,
    never_consolidate_edges: bool = False,
    consolidate_edges_only_if_not_extending: bool = True,
) -> tuple[str, bool]:
    """Determine the new connector name that should be used.

    The function returns a pair. The first element is the name of the connector
    name that should be used. The second element is a boolean that indicates if
    the connector name is already present on `to_node`, `True`, or if a new
    connector was created.

    The function honors the `self.never_consolidate_edges`, in which case
    a new connector is generated every time, leading to minimal subset but
    many connections. Furthermore, it will also consider
    `self.consolidate_edges_only_if_not_extending`. If it is set it will only
    create a new connection if this would lead to an increased subset.

    :note: In case `to_node` a MapExit or a nested map, the function will always
        generate a new connector.
    """
    assert edge_to_move.dst_conn.startswith("IN_")
    old_conn = edge_to_move.dst_conn[3:]

    # If we have a MapExit or have a nested Map we never consolidate or if
    #  especially requested.
    if isinstance(to_node, nodes.MapExit) or scope_dict[to_node] is not None or never_consolidate_edges:
        return to_node.next_connector(old_conn), False

    # Now look for an edge that already referees to the data of the edge.
    edge_that_is_already_present = None
    for iedge in state.in_edges(to_node):
        if iedge.data.is_empty() or iedge.dst_conn is None:
            continue
        if not iedge.dst_conn.startswith("IN_"):
            continue
        if iedge.data.data == edge_to_move.data.data:
            # The same data is used so we reuse that connection.
            edge_that_is_already_present = iedge

    # No edge is there that is using the data, so create a new connector.
    #  TODO(phimuell): Probably should reuse the connector at `from_node`?
    if edge_that_is_already_present is None:
        return to_node.next_connector(old_conn), False

    # We also do not care if the consolidation leads to the extension of the
    #  subsets, thus we are done.
    if not consolidate_edges_only_if_not_extending:
        return edge_that_is_already_present.dst_conn[3:], True

    # We can only do the check for extension if both have a valid subset.
    edge_to_move_subset = edge_to_move.data.src_subset
    edge_that_is_already_present_subset = edge_that_is_already_present.data.src_subset
    if edge_to_move_subset is None or edge_that_is_already_present_subset is None:
        return to_node.next_connector(old_conn), False

    # The consolidation will not lead to an extension if either the edge that is
    #  there or the new edge covers each other.
    # NOTE: One could also say that we should only do that if `edge_that_is_already_there`
    #   covers the new one, but since the order, is kind of arbitrary, we test if
    #   either one covers.
    # Only a top-level Map consolidates (see above), so what holds around it is what holds in the state
    facts = SymbolResolver().facts_at(state)
    return (
        (edge_that_is_already_present.dst_conn[3:], True)
        if edge_that_is_already_present_subset.covers(edge_to_move_subset, facts)
        or edge_to_move_subset.covers(edge_that_is_already_present_subset, facts)
        else (to_node.next_connector(old_conn), False)
    )


def keep_class_line(from_entry: nodes.MapEntry, to_entry: nodes.MapEntry) -> None:
    """Carry the class line a pass gave ``from_entry`` (``parallel -- last write wins: ...``) onto ``to_entry``, which
    absorbs its body and has none of its own: the fused map does what both did."""
    hint = from_entry.specialization_hint or ""
    if hint.startswith(LoopClass.PARALLEL.prefix) and not (to_entry.specialization_hint or "").startswith(
        LoopClass.PARALLEL.prefix
    ):
        to_entry.specialization_hint = hint


def relocate_nodes(
    from_node: nodes.MapExit | nodes.MapEntry,
    to_node: nodes.MapExit | nodes.MapEntry,
    state: dace.SDFGState,
    sdfg: dace.SDFG,
    scope_dict: dict,
    never_consolidate_edges: bool = False,
    consolidate_edges_only_if_not_extending: bool = True,
) -> list[str]:
    """Move the connectors and edges from `from_node` to `to_nodes` node.

    This function will only rewire the edges, it does not remove the nodes
    themselves. Furthermore, this function should be called twice per Map,
    once for the entry and then for the exit.
    While it does not remove the node themselves if guarantees that the
    `from_node` has degree zero.
    The function assumes that the parameter renaming was already done.

    :param from_node: Node from which the edges should be removed.
    :param to_node: Node to which the edges should reconnect.
    :param state: The state in which the operation happens.
    :param sdfg: The SDFG that is modified.
    :return: The connectors of `to_node`, without prefix, that now also carry what `from_node` carried: only their
        outer memlets can have to grow, a relocated connector keeps its memlet.

    :note: After the relocation Memlet propagation should be run.
    """

    # Now we relocate empty Memlets, from the `from_node` to the `to_node`
    for empty_edge in list(filter(lambda e: e.data.is_empty(), state.out_edges(from_node))):
        helpers.redirect_edge(state, empty_edge, new_src=to_node)
    for empty_edge in list(filter(lambda e: e.data.is_empty(), state.in_edges(from_node))):
        helpers.redirect_edge(state, empty_edge, new_dst=to_node)

    # We now ensure that there is only one empty Memlet between `to_node` and any
    #  other node, i.e. we drop genuinely-duplicate empty Memlets while keeping every
    #  distinct one. The key is the `(src, dst)` pair, NOT `dst` alone: empty Memlets
    #  are ordering (WAW/WAR) dependencies, and two of them into `to_node` coming from
    #  *different* source nodes encode *different* dependencies (e.g. the write-ordering
    #  chains of two different arrays fused into one Map). Keying on `dst` alone would
    #  collapse every empty in-edge (they all share `dst == to_node`) down to one,
    #  dropping real dependencies and -- because the surviving one depends on edge
    #  iteration order -- producing an order-dependent miscompile.
    seen_empty_pairs: set[tuple[nodes.Node, nodes.Node]] = set()
    for empty_edge in list(filter(lambda e: e.data.is_empty(), state.all_edges(to_node))):
        pair = (empty_edge.src, empty_edge.dst)
        if pair in seen_empty_pairs:
            state.remove_edge(empty_edge)
        seen_empty_pairs.add(pair)

    # Relocation of the edges that carry data. A passthrough connector may carry several edges, all of which are
    #  relocated together, so each connector is handled once.
    relocated_connectors: set[str] = set()
    reused_connectors: list[str] = []
    for edge_to_move in list(state.in_edges(from_node)):
        assert isinstance(edge_to_move.dst_conn, str)

        if not edge_to_move.dst_conn.startswith("IN_"):
            # Dynamic Map Range
            #  The connector name simply defines a variable name that is used,
            #  inside the Map scope to define a variable. We handle it directly.
            dmr_symbol = edge_to_move.dst_conn

            if dmr_symbol in to_node.in_connectors:
                # Both Maps bind the same value to this dynamic map range (`can_topologically_be_fused()`): drop the duplicate.
                state.remove_edge(edge_to_move)
                if state.degree(edge_to_move.src) == 0:
                    state.remove_node(edge_to_move.src)
            else:
                if not to_node.add_in_connector(dmr_symbol, force=False):
                    raise RuntimeError(  # Might fail because of out connectors.
                        f"Failed to add the dynamic map range symbol '{dmr_symbol}' to '{to_node}'."
                    )
                helpers.redirect_edge(state=state, edge=edge_to_move, new_dst=to_node)
            from_node.remove_in_connector(dmr_symbol)

        elif edge_to_move.dst_conn not in relocated_connectors:
            # We have a Passthrough connection, i.e. there exists a matching `OUT_`.
            relocated_connectors.add(edge_to_move.dst_conn)
            old_conn = edge_to_move.dst_conn[3:]  # The connection name without prefix
            new_conn, conn_was_reused = get_new_conn_name(
                edge_to_move=edge_to_move,
                to_node=to_node,
                state=state,
                scope_dict=scope_dict,
                never_consolidate_edges=never_consolidate_edges,
                consolidate_edges_only_if_not_extending=consolidate_edges_only_if_not_extending,
            )

            # Now move the incoming edges of `to_node` to `from_node`. However,
            #  we only move `edge_to_move` if we have a new connector, if we
            #  reuse the connector we will simply remove it.
            dst_in_conn = "IN_" + new_conn
            for e in list(state.in_edges_by_connector(from_node, f"IN_{old_conn}")):
                if conn_was_reused and e is edge_to_move:
                    state.remove_edge(edge_to_move)
                    if state.degree(edge_to_move.src) == 0:
                        state.remove_node(edge_to_move.src)
                    elif state.in_degree(edge_to_move.src) > 0 and not any(
                        o.dst is to_node for o in state.out_edges(edge_to_move.src)
                    ):
                        # The reused edge reads another node of the data: what orders this one still orders the Map
                        state.add_nedge(edge_to_move.src, to_node, dace.Memlet())
                else:
                    helpers.redirect_edge(state, e, new_dst=to_node, new_dst_conn=dst_in_conn)

            # Now move the outgoing edges of `to_node` to `from_node`.
            dst_out_conn = "OUT_" + new_conn
            for e in list(state.out_edges_by_connector(from_node, f"OUT_{old_conn}")):
                helpers.redirect_edge(state, e, new_src=to_node, new_src_conn=dst_out_conn)

            # If we have used new connectors we must add the new connector names.
            if conn_was_reused:
                reused_connectors.append(new_conn)
            else:
                to_node.add_in_connector(dst_in_conn)
                to_node.add_out_connector(dst_out_conn)

            # In any case remove the old connector name from the `from_node`.
            from_node.remove_in_connector("IN_" + old_conn)
            from_node.remove_out_connector("OUT_" + old_conn)

    # Check if we succeeded.
    if state.out_degree(from_node) != 0:
        raise validation.InvalidSDFGError(
            f"Failed to relocate the outgoing edges from `{from_node}`, there are still `{state.out_edges(from_node)}`",
            sdfg,
            sdfg.node_id(state),
        )
    if state.in_degree(from_node) != 0:
        raise validation.InvalidSDFGError(
            f"Failed to relocate the incoming edges from `{from_node}`, there are still `{state.in_edges(from_node)}`",
            sdfg,
            sdfg.node_id(state),
        )
    assert len(from_node.in_connectors) == 0
    assert len(from_node.out_connectors) == 0
    return reused_connectors


def propagate_connectors(state: dace.SDFGState, node: nodes.MapEntry | nodes.MapExit, connectors: list[str]) -> None:
    """`propagation._propagate_node()` of `connectors`, given without prefix, only.

    A fusion moves a connector with its memlet, which stays right: both Maps iterate the same range. The memlets it
    changes are those of a connector that now also carries the other Map's edges, and of an intermediate rebuilt behind
    the fused Map.
    """
    if not connectors:
        return
    sdfg = state.sdfg
    entry_node = node if isinstance(node, nodes.EntryNode) else state.entry_node(node)
    use_dst = not isinstance(node, nodes.EntryNode)
    outer_prefix, inner_prefix = ("OUT_", "IN_") if use_dst else ("IN_", "OUT_")
    scope_symbols = dace.sdfg.state.sdfg_scope_symbols(sdfg)
    symbols = SymbolResolver(sdfg, scope_symbols)
    defined_variables = state.symbols_defined_at(entry_node, scope_symbols).keys() | sdfg.constants.keys()
    for connector in connectors:
        if use_dst:
            outer_edges = state.out_edges_by_connector(node, outer_prefix + connector)
            inner_edges = state.in_edges_by_connector(node, inner_prefix + connector)
        else:
            outer_edges = state.in_edges_by_connector(node, outer_prefix + connector)
            inner_edges = state.out_edges_by_connector(node, inner_prefix + connector)
        inner_edge = next((e for e in inner_edges if not e.data.is_empty()), None)
        if inner_edge is None:
            continue
        aligned_memlet = propagation.align_memlet(state, inner_edge, dst=use_dst)
        for edge in list(outer_edges):
            edge.data = propagation.propagate_memlet(
                state,
                aligned_memlet,
                node,
                True,
                connector=connector,
                defined_variables=defined_variables,
                symbols=symbols,
            )


def safe_exit_node(
    state: dace.SDFGState,
    entry_node: nodes.EntryNode,
) -> nodes.ExitNode | None:
    """The exit node of `entry_node`'s scope, or `None` if the scope is no longer intact.

    `SDFGState.exit_node()` raises a bare `StopIteration` when the exit node was removed and a
    `KeyError` when the entry node itself is gone -- both reachable from a stale match, and the
    former turns into a `RuntimeError` if it escapes into the matcher's generator (PEP 479).
    """
    try:
        return state.exit_node(entry_node)
    except (KeyError, StopIteration):
        return None


def scope_connectors_are_sound(
    state: dace.SDFGState,
    node: nodes.MapEntry | nodes.MapExit,
) -> bool:
    """`True` if `node`'s connectors and edges are shaped the way the rewrite assumes.

    `relocate_nodes()` walks the in-edges of a scope node and moves the whole `IN_x`/`OUT_x`
    group at once. A connector without an edge is therefore never visited (and trips the final
    "everything was relocated" checks *after* the graph was rewritten), and a data edge without
    a connector has no counterpart to follow into the scope. Both shapes are already rejected by
    `SDFGState` validation, so refusing them here costs no valid SDFG.
    """
    bound_in_conns = {e.dst_conn for e in state.in_edges(node)}
    bound_out_conns = {e.src_conn for e in state.out_edges(node)}
    in_conns, out_conns = node.in_connectors, node.out_connectors

    for conn in in_conns:
        if conn not in bound_in_conns:
            return False
        if conn.startswith("IN_") and ("OUT_" + conn[3:]) not in out_conns:
            return False
    for conn in out_conns:
        if conn not in bound_out_conns:
            return False
        if conn.startswith("OUT_") and ("IN_" + conn[4:]) not in in_conns:
            return False

    # The other direction: an edge naming a connector that was never declared is relocated as a
    #  dynamic map range, which then collides on the target node.
    if any(conn is not None and conn not in in_conns for conn in bound_in_conns):
        return False
    if any(conn is not None and conn not in out_conns for conn in bound_out_conns):
        return False

    # An empty Memlet is an ordering edge and legitimately carries no connector.
    if None in bound_in_conns and any(e.dst_conn is None and not e.data.is_empty() for e in state.in_edges(node)):
        return False
    if None in bound_out_conns and any(e.src_conn is None and not e.data.is_empty() for e in state.out_edges(node)):
        return False
    return True


def scope_contents(state: dace.SDFGState, entry: nodes.EntryNode) -> list[nodes.Node]:
    """The nodes inside the scope of `entry` and its exit, not `entry`: `state.scope_subgraph()` without the walk
    over the whole state that puts them in graph order. A probe asks this several times per candidate."""
    children = state._scope_dict_tochildren_cached
    if children is None:
        children = state.scope_children()
    contents: list[nodes.Node] = []
    pending = [entry]
    while pending:
        for node in children[pending.pop()]:
            contents.append(node)
            if isinstance(node, nodes.EntryNode):
                pending.append(node)
    return contents


def scope_edges(state: dace.SDFGState, entry: nodes.EntryNode, contents: list[nodes.Node]) -> Iterable[graph.Edge]:
    """The edges of the scope of `entry`, whose `scope_contents()` are `contents`."""
    return (
        edge
        for node in itertools.chain((entry,), contents)
        if not (isinstance(node, nodes.ExitNode) and state.entry_node(node) is entry)
        for edge in state.out_edges(node)
    )


def map_scope_data_is_known(
    state: dace.SDFGState,
    sdfg: dace.SDFG,
    map_entry: nodes.MapEntry,
    map_exit: nodes.MapExit,
) -> bool:
    """`True` if every array name the Map scope mentions still has a descriptor in `sdfg`.

    A name that another transformation deleted surfaces as a `KeyError` deep inside the rewrite
    (`AccessNode.desc()`, `Memlet.try_initialize()`, `sdfg.arrays[...]`), so it is refused here.
    """
    contents = scope_contents(state, map_entry)
    boundary_edges = list(state.in_edges(map_entry)) + list(state.out_edges(map_exit))
    for edge in itertools.chain(scope_edges(state, map_entry, contents), boundary_edges):
        if edge.data is not None and edge.data.data is not None and edge.data.data not in sdfg.arrays:
            return False
    boundary_nodes = (e.src for e in state.in_edges(map_entry))
    for node in itertools.chain(contents, boundary_nodes, (e.dst for e in state.out_edges(map_exit))):
        if isinstance(node, nodes.AccessNode) and node.data not in sdfg.arrays:
            return False
    return True


def is_node_reachable_from(
    graph: dace.SDFGState,
    begin: nodes.Node,
    end: nodes.Node,
    ignore_empty_edges: bool = False,
) -> bool:
    """Test if the node `end` can be reached from `begin`.

    Essentially the function starts a DFS at `begin`. If an edge is found that lead
    to `end` the function returns `True`. If the node is never found `False` is
    returned.

    :param graph: The graph to operate on.
    :param begin: The start of the DFS.
    :param end: The node that should be located.
    :param ignore_empty_edges: Do not traverse empty Memlets, i.e. only follow real
        data flow. Used to tell an ordering-only connection apart from a data one.
    """

    def next_nodes(node: nodes.Node) -> Iterable[nodes.Node]:
        return (
            edge.dst
            for edge in graph.out_edges(node)
            if not (ignore_empty_edges and edge.data is not None and edge.data.is_empty())
        )

    to_visit: list[nodes.Node] = [begin]
    seen: set[nodes.Node] = set()

    while len(to_visit) > 0:
        node: nodes.Node = to_visit.pop()
        if node == end:
            return True
        elif node not in seen:
            to_visit.extend(next_nodes(node))
        seen.add(node)

    # We never found `end`
    return False


def is_parallel(
    graph: dace.SDFGState,
    node1: nodes.Node,
    node2: nodes.Node,
) -> bool:
    """Tests if `node1` and `node2` are parallel in the data flow graph.

    The function considers two nodes parallel in the data flow graph, if `node2`
    can not be reached from `node1` and vice versa. The function does not check
    the scope of the nodes.

    :param graph: The state on which we operate.
    :param node1: The first node to check.
    :param node2: The second node to check.
    """
    # The `all_nodes_between()` function traverse the graph and returns `None` if
    #  `end` was not found. We have to call it twice, because we do not know
    #  which node is upstream if they are not parallel.
    if is_node_reachable_from(graph=graph, begin=node1, end=node2):
        return False
    elif is_node_reachable_from(graph=graph, begin=node2, end=node1):
        return False
    return True


@dataclasses.dataclass(slots=True)
class FusionProbe:
    """What the probes of one unchanged state share. Nothing here is a verdict: the driving pass makes a new one at
    every fusion, and each probe outside such a pass makes its own."""

    #: The resolver the probes of the unchanged SDFG share.
    symbols: SymbolResolver = dataclasses.field(default_factory=SymbolResolver)
    #: The nodes with a path to each node asked about, itself included.
    ancestors: dict[nodes.Node, set[nodes.Node]] = dataclasses.field(default_factory=dict)
    #: The same over the Memlets that carry data only.
    data_ancestors: dict[nodes.Node, set[nodes.Node]] = dataclasses.field(default_factory=dict)
    #: Per state, the writing access nodes of each container; a View binding writes nothing.
    writers: dict[dace.SDFGState, dict[str, list[nodes.AccessNode]]] = dataclasses.field(default_factory=dict)
    #: The Maps whose scope was seen to have only known data.
    known_scopes: set[nodes.MapEntry] = dataclasses.field(default_factory=set)
    #: The Maps whose boundary memlets are initialized.
    initialized: set[nodes.MapEntry] = dataclasses.field(default_factory=set)

    def scope_data_is_known(
        self, state: dace.SDFGState, sdfg: dace.SDFG, map_entry: nodes.MapEntry, map_exit: nodes.MapExit
    ) -> bool:
        """`map_scope_data_is_known()`, once per Map."""
        if map_entry in self.known_scopes:
            return True
        if not map_scope_data_is_known(state, sdfg, map_entry, map_exit):
            return False
        self.known_scopes.add(map_entry)
        return True

    def initialize_boundary(
        self, state: dace.SDFGState, sdfg: dace.SDFG, map_entry: nodes.MapEntry, map_exit: nodes.MapExit
    ) -> None:
        """Set `{src,dst}_subset` of the memlets through the scope nodes, the ones a probe reads. See
        [issue 1708](https://github.com/spcl/dace/issues/1703)."""
        if map_entry in self.initialized:
            return
        self.initialized.add(map_entry)
        for edge in itertools.chain(
            state.in_edges(map_entry), state.out_edges(map_entry), state.in_edges(map_exit), state.out_edges(map_exit)
        ):
            edge.data.try_initialize(sdfg, state, edge)

    def upstream(self, state: dace.SDFGState, node: nodes.Node, data_only: bool = False) -> set[nodes.Node]:
        cache = self.data_ancestors if data_only else self.ancestors
        known = cache.get(node)
        if known is None:
            known = cache[node] = {node}
            pending = [node]
            while pending:
                for edge in state.in_edges(pending.pop()):
                    if data_only and edge.data.is_empty():
                        continue
                    if edge.src not in known:
                        known.add(edge.src)
                        pending.append(edge.src)
        return known

    def reaches(self, state: dace.SDFGState, begin: nodes.Node, end: nodes.Node, data_only: bool = False) -> bool:
        """`is_node_reachable_from()`, sharing the walk between the questions about one `end`."""
        return begin in self.upstream(state, end, data_only)

    def is_parallel(self, state: dace.SDFGState, node1: nodes.Node, node2: nodes.Node) -> bool:
        """`is_parallel()`, see `reaches()`."""
        return not (self.reaches(state, node1, node2) or self.reaches(state, node2, node1))

    def written(self, state: dace.SDFGState, name: str) -> list[nodes.AccessNode]:
        index = self.writers.get(state)
        if index is None:
            index = self.writers[state] = {}
            for node in state.data_nodes():
                if not isinstance(node.desc(state.sdfg), dace.data.View) and any(
                    not e.data.is_empty() for e in state.in_edges(node)
                ):
                    index.setdefault(node.data, []).append(node)
        return index.get(name, [])


def read_overtaken_by_write(
    state: dace.SDFGState,
    reader_entry: nodes.MapEntry,
    reader_exit: nodes.MapExit,
    later_entry: nodes.MapEntry,
    probe: FusionProbe,
) -> bool:
    """Whether a container the Map ``reader_entry`` reads is written before ``later_entry`` by a node that does not
    precede ``reader_entry``. Fused, the reader runs where ``later_entry`` does and would see that write.

    ``x -> first -> t -> second`` beside ``x -> update -> x' -> ... -> second``: ``first`` reads ``x`` before
    ``update`` writes it, the fused Map after.

    :param state: The state of both Maps.
    :param reader_entry: The entry of the Map whose reads move.
    :param reader_exit: Its exit; what it or its body writes itself is not another writer.
    :param later_entry: The entry of the Map the reader is fused into.
    :param probe: What the probes of this state share.
    """
    read: dict[str, None] = {}
    for edge in state.in_edges(reader_entry):
        if edge.data.is_empty():
            continue
        source = state.memlet_path(edge)[0].src
        name = _dealias(state, source) if isinstance(source, nodes.AccessNode) else edge.data.data
        if name is None:
            return True
        read[name] = None
    # A write through a View is the write into the node it views
    candidates = [node for name in read for node in probe.written(state, name)]
    if not candidates:
        return False
    # Its own body's writes (an in-place update's inner node) are no other writer either
    own = dict.fromkeys(itertools.chain(state.successors(reader_exit), scope_contents(state, reader_entry)))
    writers = [node for node in candidates if node not in own]
    if not writers:
        return False

    def written_before(writer: nodes.AccessNode, entry: nodes.MapEntry) -> bool:
        # The node itself or what writes it, so a written sink counts at its producer
        upstream = probe.upstream(state, entry)
        return writer in upstream or any(
            e.src is not entry and e.src in upstream for e in state.in_edges(writer) if not e.data.is_empty()
        )

    return any(written_before(w, later_entry) and not written_before(w, reader_entry) for w in writers)


def anti_dependences(
    state: dace.SDFGState, first_entry: nodes.MapEntry, second_exit: nodes.MapExit
) -> list[tuple[nodes.Node, nodes.Node]]:
    """The ``(reader, writer)`` pairs of a fusion: a node of the first Map's body reads or writes a container that a
    node of the second Map's body writes. Apart, the Map boundary runs it first; fused, only a path in the body does.

    A nested scope stands for its whole body: a reader by its exit, a writer by its entry. An access node at the
    boundary only passes the access on: the nodes reading out of it read, the nodes writing into it write.
    An access node deeper in a body counts too: the second body may store a value, read it back and store it again.

    :param state: The state of both Maps.
    :param first_entry: The entry of the first Map.
    :param second_exit: The exit of the second Map.
    """
    readers: dict[str, list[nodes.Node]] = {}
    for edge in state.out_edges(first_entry):
        if edge.data.is_empty() or edge.data.data is None:
            continue
        found = (
            # The Map's own exit leaves with the fusion: a copy out of the node reads at the node
            [
                edge.dst if isinstance(e.dst, nodes.ExitNode) else e.dst
                for e in state.out_edges(edge.dst)
                if not e.data.is_empty()
            ]
            if isinstance(edge.dst, nodes.AccessNode)
            else []
        )
        for reader in found or [edge.dst]:
            reader = state.exit_node(reader) if isinstance(reader, nodes.EntryNode) else reader
            readers.setdefault(edge.data.data, []).append(reader)
    for edge in state.in_edges(state.exit_node(first_entry)):
        if not edge.data.is_empty() and edge.data.data is not None:
            readers.setdefault(edge.data.data, []).append(edge.src)
    for name, edge in inner_accesses(state, first_entry):
        node = edge.dst if isinstance(edge.src, nodes.AccessNode) and edge.src.data == name else edge.src
        node = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
        readers.setdefault(name, []).append(node)
    pairs: list[tuple[nodes.Node, nodes.Node]] = []
    for edge in state.in_edges(second_exit):
        if edge.data.is_empty() or edge.data.data not in readers:
            continue
        found = (
            # The Map's own entry leaves with the fusion: a copy into the node writes at the node
            [
                edge.src if isinstance(e.src, nodes.EntryNode) else e.src
                for e in state.in_edges(edge.src)
                if not e.data.is_empty()
            ]
            if isinstance(edge.src, nodes.AccessNode)
            else []
        )
        for writer in found or [edge.src]:
            writer = state.entry_node(writer) if isinstance(writer, nodes.ExitNode) else writer
            pairs.extend((reader, writer) for reader in readers[edge.data.data] if reader is not writer)
    for name, edge in inner_accesses(state, state.entry_node(second_exit)):
        if isinstance(edge.dst, nodes.AccessNode) and edge.dst.data == name:
            writer = state.entry_node(edge.src) if isinstance(edge.src, nodes.ExitNode) else edge.src
            pairs.extend((reader, writer) for reader in readers.get(name, ()) if reader is not writer)
    return list(dict.fromkeys(pairs))


def inner_accesses(
    state: dace.SDFGState, entry: nodes.MapEntry
) -> Iterator[tuple[str, graph.MultiConnectorEdge[dace.Memlet]]]:
    """Each data edge of an access node directly in the body of the Map ``entry`` that does not cross the Map's
    boundary, with the container of the access node."""
    boundary = (entry, state.exit_node(entry))
    for node in state.scope_children()[entry]:
        if isinstance(node, nodes.AccessNode):
            for edge in state.all_edges(node):
                if not edge.data.is_empty() and edge.src not in boundary and edge.dst not in boundary:
                    yield node.data, edge


def keep_anti_dependences(state: dace.SDFGState, pairs: list[tuple[nodes.Node, nodes.Node]]) -> None:
    """Order each reader of :func:`anti_dependences` before its writer with an empty Memlet, where no path orders
    the two either way (a token pair between two code nodes of one scope). A path from the writer to the reader means the read consumes the write (an in-place
    intermediate), and the edge would close a cycle."""
    for reader, writer in pairs:
        upstream = sdutils.find_upstream_nodes(writer, state)
        if reader not in upstream and writer not in sdutils.find_upstream_nodes(reader, state):
            state.add_order(reader, writer)


def scope_accesses(
    state: dace.SDFGState, map_entry: nodes.MapEntry, map_exit: nodes.MapExit
) -> tuple[list[tuple[str | None, Any]], list[tuple[str | None, Any]]]:
    """The ``(container, outer memlet)`` reads and writes of the Map ``map_entry``, Views resolved (``None``: one
    that does not resolve). The memlet of an access through a View is ``None``: its subset is the View's."""

    def accesses(edges, endpoint):
        found = []
        for edge in edges:
            if edge.data.is_empty():
                continue
            node = endpoint(edge)
            name = _dealias(state, node) if isinstance(node, nodes.AccessNode) else edge.data.data
            viewed = isinstance(node, nodes.AccessNode) and name != node.data
            found.append((name, None if viewed else edge.data))
        return found

    reads = accesses(state.in_edges(map_entry), lambda e: state.memlet_path(e)[0].src)
    writes = accesses(state.out_edges(map_exit), lambda e: state.memlet_path(e)[-1].dst)
    return reads, writes


def reductions_commute(first: dace.Memlet, second: dace.Memlet) -> bool:
    """Whether both Memlets reduce with the same built-in operator, so that either may run first."""
    if first.wcr is None or second.wcr is None:
        return False
    kind = detect_reduction_type(first.wcr)
    return kind is detect_reduction_type(second.wcr) and kind not in (
        dtypes.ReductionType.Custom,
        dtypes.ReductionType.Exchange,
    )


def conflicting_accesses(
    state: dace.SDFGState,
    first: tuple[nodes.MapEntry, nodes.MapExit],
    second: tuple[nodes.MapEntry, nodes.MapExit],
) -> bool:
    """Whether a write of one of two unordered Maps may meet an access of the other: fused into one scope, the two
    bodies run in no fixed order, so ``x -> first -> y`` beside an in-place ``x -> second -> x'`` may read the new
    value. Two reductions of one container by one operator commute and do not conflict."""
    first_reads, first_writes = scope_accesses(state, *first)
    second_reads, second_writes = scope_accesses(state, *second)
    facts = None
    for writes, others in ((first_writes, second_reads + second_writes), (second_writes, first_reads)):
        for name, written in writes:
            for other_name, other in others:
                if name is None or other_name is None:
                    return True
                if name != other_name:
                    continue
                if written is None or other is None:
                    return True
                if reductions_commute(written, other):
                    continue
                facts = state.sdfg.facts() if facts is None else facts
                if subsets.intersects(written.subset, other.subset, facts) is not symbolic.Truth.FALSE:
                    return True
    return False


def is_order_token(node: nodes.Node) -> bool:
    """Whether ``node`` is an empty tasklet that only carries ordering edges."""
    return (
        isinstance(node, nodes.Tasklet)
        and not node.in_connectors
        and not node.out_connectors
        and not node.code.as_string.strip()
    )


def relays_ordering(state: dace.SDFGState, node: nodes.Node, second_map_entry: nodes.MapEntry) -> bool:
    """Whether only the second Map follows ``node``, an access or order token that nothing but ordering edges enter."""
    return (
        (isinstance(node, nodes.AccessNode) or is_order_token(node))
        and state.out_degree(node) > 0
        and all(e.dst is second_map_entry for e in state.out_edges(node))
        and all(e.data.is_empty() for e in state.in_edges(node))
    )


def find_happens_before_connection(
    state: dace.SDFGState,
    first_map_entry: nodes.MapEntry,
    second_map_entry: nodes.MapEntry,
    probe: FusionProbe,
) -> list[graph.MultiConnectorEdge[dace.Memlet]] | None:
    """The empty Memlets that are the *only* connection between the two Map scopes.

    ``StateFusionExtended`` collapses an interstate edge and re-imposes the ordering it
    used to enforce with empty (happens-before) Memlets. Two Maps that were in separate
    states and had a WAR/WAW hazard therefore end up ordered but *not* connected by data.
    Such Maps look non-parallel to `is_parallel()` even though fusing them may well be
    legal, so this function recognises that situation.

    The function returns the ordering edges if, and only if, `first_map_entry` is the
    upstream Map and every connection to `second_map_entry` is an empty Memlet that
    goes *directly* from the first Map (its MapExit, or an AccessNode that only the
    first Map writes) into `second_map_entry`. In every other case -- the Maps are
    parallel, the direction is reversed, real data flows between them, or a third node
    sits in between and would lose its own ordering -- `None` is returned.

    :param state: The state in which the two Maps are.
    :param first_map_entry: Entry of the Map that must be the upstream one.
    :param second_map_entry: Entry of the Map that must be the downstream one.
    :param probe: What the probes of this state share.
    """
    first_map_exit: nodes.MapExit | None = safe_exit_node(state, first_map_entry)
    second_map_exit: nodes.MapExit | None = safe_exit_node(state, second_map_entry)
    if first_map_exit is None or second_map_exit is None:
        return None

    # `first` has to be the upstream Map. If it is the downstream one we bail out; the
    #  matcher also offers the swapped pair, which is the one that is handled.
    if not probe.reaches(state, first_map_exit, second_map_entry):
        return None
    if probe.reaches(state, second_map_exit, first_map_entry):
        return None

    # If the Maps stay connected once the empty Memlets are ignored, then real data flows
    #  between them. That is `MapFusionVertical`'s business, not ours.
    if probe.reaches(state, first_map_exit, second_map_entry, data_only=True):
        return None

    # Nodes that the first Map alone writes; an ordering edge may also start there
    #  (that is the shape a WAW hazard produces).
    own_outputs: set[nodes.Node] = {
        e.dst
        for e in state.out_edges(first_map_exit)
        if isinstance(e.dst, nodes.AccessNode) and all(ie.src is first_map_exit for ie in state.in_edges(e.dst))
    }

    ordering_edges: list[graph.MultiConnectorEdge[dace.Memlet]] = []
    for edge in state.edges():
        if edge.data is None or not edge.data.is_empty():
            continue
        if edge.src is first_map_exit and relays_ordering(state, edge.dst, second_map_entry):
            ordering_edges.append(edge)  # ``exit -> a -> entry``: the read of ``a`` only waits for the first Map
            continue
        if edge.dst is not second_map_entry or is_order_token(edge.src):
            continue  # a token still orders what else enters it; whether it relays the first Map is decided above
        if edge.src is not first_map_exit and edge.src not in own_outputs:
            # Something else orders the second Map as well. Dropping the edge would
            #  silently drop that dependency, so refuse.
            return None
        ordering_edges.append(edge)

    # Every path from the first to the second Map must be covered, otherwise the Maps
    #  would still not be parallel after the edges are removed.
    if not ordering_edges:
        return None
    reachable_without = _is_reachable_ignoring(state, first_map_exit, second_map_entry, set(ordering_edges))
    return None if reachable_without else ordering_edges


def _is_reachable_ignoring(
    state: dace.SDFGState,
    begin: nodes.Node,
    end: nodes.Node,
    ignored_edges: set[graph.MultiConnectorEdge[dace.Memlet]],
) -> bool:
    """`is_node_reachable_from()` with a set of edges cut out of the graph."""
    to_visit: list[nodes.Node] = [begin]
    seen: set[nodes.Node] = set()
    while to_visit:
        node = to_visit.pop()
        if node is end:
            return True
        if node in seen:
            continue
        seen.add(node)
        to_visit.extend(e.dst for e in state.out_edges(node) if e not in ignored_edges)
    return False


#: A body node, the subset one iteration accesses through it, and the Memlet of the access.
BoundaryAccess = tuple[nodes.Node, subsets.Subset, dace.Memlet]


def _scope_boundary_accesses(
    state: dace.SDFGState,
    map_entry: nodes.MapEntry,
    param_repl: dict[str, str] | None,
) -> tuple[dict[str, list[BoundaryAccess]], dict[str, list[BoundaryAccess]]]:
    """Per-iteration reads and writes of a Map scope, keyed by data name.

    The subsets are taken from the edges immediately *inside* the scope nodes, so they
    describe what a single iteration touches (for a nested Map the propagated subset
    covers all of its iterations, which is the conservative and correct thing here).
    The node returned alongside a subset is the one an ordering edge has to attach to, the
    Memlet the one the access goes through.

    :param state: The state in which the Map is.
    :param map_entry: The entry node of the Map.
    :param param_repl: Renaming applied to the subsets, see `find_parameter_remapping()`.
    """
    map_exit: nodes.MapExit | None = safe_exit_node(state, map_entry)
    if map_exit is None:
        return None, None
    reads: dict[str, list[BoundaryAccess]] = {}
    writes: dict[str, list[BoundaryAccess]] = {}

    read_side = (state.out_edges(map_entry), lambda e: e.dst, reads)
    write_side = (state.in_edges(map_exit), lambda e: e.src, writes)
    for edges, node_of, target in (read_side, write_side):
        for edge in edges:
            if edge.data is None or edge.data.is_empty() or edge.data.data is None:
                continue
            data, subset = _boundary_access(state, edge)
            if data is None or subset is None:
                return None, None
            subset = copy.deepcopy(subset)
            if param_repl:
                symbolic.safe_replace(param_repl, subset.replace)
            target.setdefault(data, []).append((node_of(edge), subset, edge.data))
    return reads, writes


def _boundary_access(
    state: dace.SDFGState,
    edge: graph.MultiConnectorEdge[dace.Memlet],
) -> tuple[str | None, subsets.Subset | None]:
    """What a boundary edge really touches, or `(None, None)` if that cannot be determined.

    A copy-Memlet names one END of the edge and carries the other in `other_subset`, so `data`
    alone can name an inner buffer. Views resolve to what they view.
    """
    outer = _outer_data_of_boundary_edge(state, edge)
    if outer is None:
        return None, None
    if edge.data.data == outer:
        return outer, edge.data.subset
    # The Memlet names the other end, so only `other_subset` describes the outer access.
    return outer, edge.data.other_subset


def _outer_data_of_boundary_edge(
    state: dace.SDFGState,
    edge: graph.MultiConnectorEdge[dace.Memlet],
) -> str | None:
    """The de-aliased array reached by following `edge` out through its scope node."""
    connector = edge.dst_conn if isinstance(edge.dst, nodes.MapExit) else edge.src_conn
    if connector is None or not connector.startswith(("IN_", "OUT_")):
        return None
    scope_node = edge.dst if isinstance(edge.dst, nodes.MapExit) else edge.src
    # Inside an enclosing map the scope node's outer edge reaches that map's scope node: follow the path out.
    if isinstance(scope_node, nodes.MapExit):
        outer_edges = list(state.out_edges_by_connector(scope_node, "OUT_" + connector[3:]))
        endpoints = [state.memlet_path(e)[-1].dst for e in outer_edges]
    else:
        outer_edges = list(state.in_edges_by_connector(scope_node, "IN_" + connector[4:]))
        endpoints = [state.memlet_path(e)[0].src for e in outer_edges]
    if len(endpoints) != 1 or not isinstance(endpoints[0], nodes.AccessNode):
        return None
    return _dealias(state, endpoints[0])


def resolve_view_source(
    state: dace.SDFGState,
    view_node: nodes.AccessNode,
) -> nodes.AccessNode | None:
    """The AccessNode that `view_node` ultimately views, or `None` if that is undecidable.

    `sdutils.get_view_edge()` reports every ambiguous View shape it has no rule for by
    returning `None` -- except one: a View with no incoming data edge and more than one
    outgoing edge falls through to an unguarded `in_edges[0]` and raises `IndexError`
    (`dace/sdfg/utils.py`). That escapes the `can_be_applied()` safety nets, which do not
    list `IndexError`, so it is refused here instead. The shape only occurs on a malformed
    state -- `SDFG.validate()` raises the very same `IndexError` on it -- so refusing it
    costs no valid SDFG.

    :param state: The state in which the View is.
    :param view_node: The View AccessNode to resolve.
    """
    if state.out_degree(view_node) > 1 and not any(not e.data.is_empty() for e in state.in_edges(view_node)):
        return None
    return sdutils.get_last_view_node(state, view_node)


def _dealias(state: dace.SDFGState, node: nodes.AccessNode) -> str | None:
    """The name of the array `node` ultimately refers to, resolving Views."""
    desc = node.desc(state.sdfg)
    if not isinstance(desc, dace.data.View):
        return node.data
    viewed = resolve_view_source(state, node)
    return None if viewed is None else viewed.data


def _is_iteration_private(
    first_subset: subsets.Subset,
    second_subset: subsets.Subset,
    params: list[sympy.Symbol],
) -> bool:
    """Whether two accesses of one array can only collide within the *same* iteration.

    Fusing two Maps replaces a whole-Map ordering ("all of the first Map, then all of the
    second") with a per-iteration one, so a hazard is only still covered if no iteration
    can collide with a *different* iteration. That holds when some dimensions pin every
    Map parameter: a dimension pins `p` if both accesses reduce to the same single point
    there and that point is an injective function of `p` alone (`p`, `p + 1`, `2 * p`,
    ...). Two distinct parameter tuples then differ in some `p`, hence differ in the
    dimension that pins `p`, hence touch different elements.

    :param first_subset: Subset accessed by the first Map, in its own parameters.
    :param second_subset: Subset accessed by the second Map, already renamed.
    :param params: The (common) Map parameters.
    """
    if first_subset is None or second_subset is None:
        return False
    if not isinstance(first_subset, subsets.Range) or not isinstance(second_subset, subsets.Range):
        return False
    if first_subset.dims() != second_subset.dims():
        return False

    pinned: set[sympy.Symbol] = set()
    for (first_begin, first_end, _), (second_begin, second_end, _) in zip(first_subset.ranges, second_subset.ranges):
        # A bound sympy can not handle leaves this dimension unproven, which only costs a refusal.
        try:
            first_begin = symbolic.pystr_to_symbolic(first_begin)
            first_end = symbolic.pystr_to_symbolic(first_end)
            second_begin = symbolic.pystr_to_symbolic(second_begin)
            second_end = symbolic.pystr_to_symbolic(second_end)
            # Only a single point in this dimension, and the same one on both sides, tells
            #  us anything about iterations that are not the same.
            if symbolic.simplify(first_begin - first_end) != 0 or symbolic.simplify(second_begin - second_end) != 0:
                continue
            if symbolic.simplify(first_begin - second_begin) != 0:
                continue
            for param in params:
                if param not in first_begin.free_symbols:
                    continue
                if any(other in first_begin.free_symbols for other in params if other is not param):
                    continue
                # Injective in `param` iff shifting it by one always moves the point.
                step = symbolic.simplify(first_begin.subs(param, param + 1) - first_begin)
                if step != 0 and not step.free_symbols:
                    pinned.add(param)
        except (TypeError, ValueError, AttributeError, sympy.SympifyError, sympy.PolynomialError):
            continue
    return all(param in pinned for param in params)


def analyze_happens_before_fusion(
    state: dace.SDFGState,
    sdfg: dace.SDFG,
    first_map_entry: nodes.MapEntry,
    second_map_entry: nodes.MapEntry,
    param_repl: dict[str, str],
    probe: FusionProbe | None = None,
) -> tuple[list[graph.MultiConnectorEdge[dace.Memlet]], list[tuple[nodes.Node, nodes.Node]]] | None:
    """Plan the fusion of two Maps that are ordered by happens-before edges only.

    Returns `None` if the Maps are not in that situation or if fusing them would not be
    safe. Otherwise it returns the ordering edges that have to be *removed* (they would
    become a self loop on the fused Map) together with the pairs of body nodes that have
    to be re-connected by an empty Memlet *inside* the fused scope: the whole-Map
    ordering the removed edges provided degenerates into a per-iteration one, and it is
    those inner edges that provide it.

    :param state: The state in which the two Maps are.
    :param sdfg: The SDFG on which we operate.
    :param first_map_entry: Entry of the upstream Map.
    :param second_map_entry: Entry of the downstream Map.
    :param param_repl: Renaming of the second Map's parameters, see `find_parameter_remapping()`.
    :param probe: What the probes of this state share, if any.
    """
    probe = FusionProbe() if probe is None else probe
    ordering_edges = find_happens_before_connection(state, first_map_entry, second_map_entry, probe)
    if ordering_edges is None:
        return None

    # The subset analysis below reads only the edges that cross the scope nodes, so it never
    #  books what an AccessNode *inside* a body touches, and a side effect is not expressed as
    #  a Memlet at all. Refuse what it can never be completed for, and remember the rest.
    inner_data: list[dict[str, None]] = []  # `dict` as an ordered set, one entry per Map
    for map_entry in (first_map_entry, second_map_entry):
        scope_data: dict[str, None] = {}
        for node in state.scope_subgraph(map_entry, False, False).nodes():
            if isinstance(node, nodes.AccessNode):
                # Non-transient data is reachable from outside this state entirely, so the
                #  "does the other Map name it too" test below would not bound the hazard.
                if not sdfg.arrays[node.data].transient:
                    return None
                data = _dealias(state, node)
                if data is None:
                    return None
                scope_data[data] = None
            # A side effect takes part in an ordering that no Memlet describes, so dropping the
            #  happens-before edge would silently turn a whole-Map ordering of the effects into a
            #  per-iteration interleaving of them, with nothing below able to notice.
            elif isinstance(node, nodes.CodeNode) and node.has_side_effects(sdfg):
                return None
        inner_data.append(scope_data)

    first_reads, first_writes = _scope_boundary_accesses(state, first_map_entry, None)
    second_reads, second_writes = _scope_boundary_accesses(state, second_map_entry, param_repl)
    # An access the scan could not read hides every hazard it takes part in.
    if first_reads is None or second_reads is None:
        return None

    # An inner access is invisible above, so it is only harmless while the OTHER Map does not
    #  name the same data -- otherwise the two share a buffer through a hazard that the subset
    #  test never gets to see, and the ordering edge would be deleted with nothing put in its
    #  place. Transience is NOT the discriminator: sibling Map scopes sharing even a
    #  `Scope`-lifetime transient get ONE allocation, folded up to their common parent scope by
    #  `framecode.py`, so it is exactly as shared as a global would be.
    first_inner, second_inner = inner_data[0].keys(), inner_data[1].keys()
    first_touched = first_inner | first_reads.keys() | first_writes.keys()
    second_touched = second_inner | second_reads.keys() | second_writes.keys()
    if not first_inner.isdisjoint(second_touched) or not second_inner.isdisjoint(first_touched):
        return None
    params = [symbolic.pystr_to_symbolic(param) for param in first_map_entry.map.params]

    # An ordering edge must end up in front of the second Map's access, and a nested scope
    #  is ordered as a whole, i.e. after its exit resp. before its entry.
    # Read once: nothing here mutates `state`, and `scope_dict()` copies the whole map per call.
    scope = state.scope_dict()

    def order_source(node: nodes.Node) -> nodes.Node | None:
        return safe_exit_node(state, node) if isinstance(node, nodes.EntryNode) else node

    def order_target(node: nodes.Node) -> nodes.Node | None:
        return scope.get(node) if isinstance(node, nodes.ExitNode) else node

    inner_pairs: list[tuple[nodes.Node, nodes.Node]] = []
    # Read/read is not a hazard, the other three combinations are (WAW, RAW, WAR).
    hazards = [(first_writes, second_writes), (first_writes, second_reads), (first_reads, second_writes)]
    for first_side, second_side in hazards:
        for data, first_accesses in first_side.items():
            for first_node, first_subset, first_memlet in first_accesses:
                for second_node, second_subset, second_memlet in second_side.get(data, []):
                    if first_side is first_writes and reductions_commute(first_memlet, second_memlet):
                        continue
                    if not _is_iteration_private(first_subset, second_subset, params):
                        return None
                    # A copy from another buffer into the exit runs at the exit: an edge from that buffer orders the
                    #  second body after the buffer's producer, not after the copy (a split-off seed would land last).
                    if (
                        first_side is first_writes
                        and isinstance(first_node, nodes.AccessNode)
                        and first_node.data != data
                    ):
                        return None
                    ordered_pair = (order_source(first_node), order_target(second_node))
                    # A broken nested scope leaves nothing to attach the ordering edge to.
                    if ordered_pair[0] is None or ordered_pair[1] is None:
                        return None
                    inner_pairs.append(ordered_pair)

    return ordering_edges, list(dict.fromkeys(inner_pairs))


def can_topologically_be_fused(
    first_map_entry: nodes.MapEntry,
    second_map_entry: nodes.MapEntry,
    graph: dace.SDFGState | dace.SDFG,
    sdfg: dace.SDFG,
    permissive: bool = False,
    only_inner_maps: bool = False,
    only_toplevel_maps: bool = False,
    scope: dict[nodes.Node, nodes.Node | None] | None = None,
    preferred: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Performs basic checks if the maps can be fused.

    This function only checks constrains that are common between serial and
    parallel map fusion process, which includes:
    * The scope of the maps.
    * The scheduling of the maps.
    * The map parameters.

    :return: If the maps can not be topologically fused the function returns `None`.
        If they can be fused the function returns `dict` that describes parameter
        replacement, see `find_parameter_remapping()` for more.

    :param first_map_entry: The entry of the first (in serial case the top) map.
    :param second_map_exit: The entry of the second (in serial case the bottom) map.
    :param graph: The SDFGState in which the maps are located.
    :param sdfg: The SDFG itself.
    :param permissive: Currently unused.
    :param scope: The caller's own `graph.scope_dict()`, to save recomputing it. Sound because the
        caller takes it inside the same match probe and the graph is not mutated in between; pass
        `None` to have it read here.
    :param preferred: Parameter pairs tried first, see `find_parameter_remapping()`.

    :note: It is invalid to call this function after nodes have been removed from the SDFG.
    :note: `only_inner_maps` and `only_toplevel_maps` are mutually exclusive; the transformations
        reject the combination in their constructor, i.e. it is a configuration error and never
        reported from here.
    """

    # Ensure that both have the same schedule
    if first_map_entry.map.schedule != second_map_entry.map.schedule:
        return None

    # Node-local refusals first: an incompatible iteration space rejects the overwhelming majority
    #  of candidate pairs, and everything below it has to walk the state.
    #  We check here if we can rename the Map parameter of the second Map such that they
    #  match the one of the first Map.
    param_repl = find_parameter_remapping(
        first_map=first_map_entry.map, second_map=second_map_entry.map, preferred=preferred
    )
    if param_repl is None:
        return None

    # Fusing is only possible if the two entries are in the same scope.
    if scope is None:
        scope = graph.scope_dict()
    if scope[first_map_entry] != scope[second_map_entry]:
        return None
    elif only_inner_maps:
        if scope[first_map_entry] is None:
            return None
    elif only_toplevel_maps:
        if scope[first_map_entry] is not None:
            return None

    # A colliding dynamic map range cannot be renamed, only dropped when both bind the same value.
    if not dynamic_map_ranges_agree(graph, first_map_entry, second_map_entry):
        return None

    # A kernel whose block splits into lanes would run the other kernel's body outside them, on every thread
    if (
        first_map_entry.map.schedule in dace.dtypes.GPU_KERNEL_SCHEDULES
        and len({has_thread_block_maps(graph, entry) for entry in (first_map_entry, second_map_entry)}) > 1
    ):
        return None

    return param_repl


def has_thread_block_maps(state: dace.SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether a thread-block map is nested in the scope of ``entry``, nested SDFGs included."""
    return any(
        inner.map.schedule
        in (dace.dtypes.ScheduleType.GPU_ThreadBlock, dace.dtypes.ScheduleType.GPU_ThreadBlock_Dynamic)
        for scope_state, inner in helpers.get_internal_scopes(state, entry)
        if isinstance(inner, nodes.MapEntry)
    )


def dynamic_map_range_source(
    state: dace.SDFGState, edge: graph.MultiConnectorEdge[dace.Memlet]
) -> tuple[nodes.AccessNode, nodes.AccessNode] | None:
    """
    The access node a dynamic map range binding reads, as ``(root, viewed)``: the root of the binding's Memlet path,
    and the data node it views if the root is a View (the root itself otherwise). ``None`` if the path does not start
    at an access node, or the View cannot be resolved.

    :param state: The state containing the binding.
    :param edge: The edge into the dynamic map range connector.
    """
    root = state.memlet_path(edge)[0].src
    if not isinstance(root, nodes.AccessNode):
        return None
    if not isinstance(root.desc(state.sdfg), dace.data.View):
        return root, root
    viewed = sdutils.get_last_view_node(state, root)
    return (root, viewed) if viewed is not None else None


def is_written_in_state(state: dace.SDFGState, data_name: str) -> bool:
    """
    Tests if any node of ``state`` writes ``data_name``, directly or through a View of it.

    :param state: The state to scan.
    :param data_name: The name of the (non-View) data.
    """
    for node in state.data_nodes():
        if state.in_degree(node) == 0:
            continue
        if isinstance(node.desc(state.sdfg), dace.data.View):
            viewed = sdutils.get_last_view_node(state, node)
            if viewed is None or viewed.data == data_name:
                return True
        elif node.data == data_name:
            return True
    return False


def dynamic_map_ranges_agree(state: dace.SDFGState, first: nodes.MapEntry, second: nodes.MapEntry) -> bool:
    """
    Tests if every dynamic map range both Maps bind reads the same value, and no other one of the second Map collides
    with an out connector of the first.

    Both bindings must read the same element: either through the same root node of their Memlet paths, or from two
    access nodes of the same data that nothing in the state writes, directly or through a View. Two different View
    nodes may map the same subset to different elements, so they must be the same node.

    :param state: The state containing both Maps.
    :param first: The Map that receives the dynamic map ranges.
    :param second: The Map whose dynamic map ranges are moved.
    """
    first_ranges = {conn for conn in first.in_connectors if not conn.startswith("IN_")}
    second_ranges = {conn for conn in second.in_connectors if not conn.startswith("IN_")}
    for shared_dmr in first_ranges & second_ranges:
        dmr_edges = [next(iter(state.in_edges_by_connector(node, shared_dmr)), None) for node in (first, second)]
        if None in dmr_edges:
            return False
        dmr_source_first, dmr_source_second = dmr_edges
        if (
            dmr_source_first.data.data != dmr_source_second.data.data
            or dmr_source_first.data.subset != dmr_source_second.data.subset
        ):
            return False
        roots = [dynamic_map_range_source(state, edge) for edge in dmr_edges]
        if None in roots:
            return False
        (root_first, viewed_first), (root_second, viewed_second) = roots
        if root_first is root_second:
            continue
        if root_first is not viewed_first or root_second is not viewed_second:
            return False
        if root_first.data != root_second.data or is_written_in_state(state, root_first.data):
            return False
    return not any(dmr in first.out_connectors for dmr in second_ranges - first_ranges)
