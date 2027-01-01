# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the ranges of maps.

A map runs its body once for every point of its range, in no particular order. The changes in this module keep the
points at which the body runs, and what it does at each of them:

* :func:`split_map_range` makes two maps of one, side by side: each runs the body for a part of one dimension;
* :func:`merge_map_ranges` is the reverse, for two maps with the same body;
* :func:`reparametrize_map_dimension` counts the points of one dimension with another parameter;
* :func:`remove_empty_map` removes a map whose range has no point.
"""

import json
from typing import Any

import networkx
import sympy

from dace import SDFGState, symbolic
from dace import utils as dace_utils
from dace.sdfg import graph, nodes, propagation
from dace.sdfg.scope import ScopeSubgraphView
from dace.transformation import helpers
from dace.transformation.refusal import Refusal
from dace.transformation.safe import containers, maps, occurrences
from dace.transformation.safe.composition import transactional


def unit_step_dimension(map_entry: nodes.MapEntry, parameter: str) -> tuple[int, sympy.Basic, sympy.Basic] | Refusal:
    """
    Finds a dimension of a map that visits every whole number between two bounds.

    :param map_entry: The entry node of the map.
    :param parameter: A parameter of the map.
    :return: The position of the dimension, its first and its last point, or the reason for which it is not such a
             dimension.
    """
    if parameter not in map_entry.map.params:
        return Refusal("The name is not a parameter of the map", parameter, map_entry.map.params)
    dimension = map_entry.map.params.index(parameter)
    begin, end, step = map_entry.map.range.ranges[dimension]
    if not all(isinstance(bound, sympy.Basic) for bound in (begin, end, step)):
        return Refusal("The range of the dimension is not an exact expression", parameter, map_entry)
    if map_entry.map.range.tile_sizes[dimension] != 1:
        return Refusal("The dimension has a tile size", parameter, map_entry)
    if step != 1:
        return Refusal("The dimension has a step other than one", parameter, step)
    return dimension, begin, end


def expression_from_outside(state: SDFGState, map_entry: nodes.MapEntry, value: Any) -> sympy.Basic | Refusal:
    """
    Reads an expression that is to be used in the range of a map.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param value: The expression, as text or as a symbolic expression.
    :return: The expression, or the reason for which it has no whole value that is known where the map begins.
    """
    expression = symbolic.pystr_to_symbolic(value)
    if not isinstance(expression, sympy.Basic) or expression.is_integer is not True:
        return Refusal("The expression is not known to be a whole number", expression)
    defined_outside = set(state.symbols_defined_at(map_entry))
    mentioned = occurrences.names_in_expression(expression)
    if not mentioned <= defined_outside or mentioned & set(map_entry.map.params):
        return Refusal(
            "The expression depends on names that are not defined around the map",
            expression,
            sorted(mentioned - defined_outside | mentioned & set(map_entry.map.params)),
        )
    return expression


def private_containers(state: SDFGState, scope: ScopeSubgraphView) -> set[str] | Refusal:
    """
    Names the containers that every run of the body of a scope has for itself: transients that live as long as
    their scope and that the program uses through one access node, in the body.

    :param state: The state that contains the scope.
    :param scope: The scope.
    :return: The names, or the reason for which a transient of the body is not known to be one of them.
    """
    sdfg = state.sdfg
    result: set[str] = set()
    for node in scope.nodes():
        if not isinstance(node, nodes.AccessNode):
            continue
        descriptor = sdfg.arrays[node.data.split(".")[0]]
        if not descriptor.transient or not descriptor.lifetime.is_automatic:
            continue
        located = containers.only_access_node(sdfg, node.data)
        if isinstance(located, Refusal):
            return Refusal("A transient of the body is used in more than one place", node.data, cause=located)
        result.add(node.data)
    return result


def replace_edge_memlet(state: SDFGState, edge: graph.MultiConnectorEdge, memlet: Any) -> None:
    """
    Gives an edge another memlet.

    :param state: The state that contains the edge.
    :param edge: The edge.
    :param memlet: The new memlet.
    """
    state.remove_edge(edge)
    state.add_edge(edge.src, edge.src_conn, edge.dst, edge.dst_conn, memlet)


def propagate_outer_memlets(state: SDFGState, map_entry: nodes.MapEntry) -> None:
    """
    Computes the memlets on the edges that enter and leave a map anew, from the memlets of its body and its range.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    """
    map_exit = state.exit_node(map_entry)
    for edge in state.in_edges(map_entry):
        if edge.data.is_empty() or edge.dst_conn is None or not edge.dst_conn.startswith("IN_"):
            continue
        inner = [other.data for other in state.out_edges(map_entry) if other.src_conn == "OUT_" + edge.dst_conn[3:]]
        if inner:
            replace_edge_memlet(
                state, edge, propagation.propagate_memlet(state, inner[0], map_entry, union_inner_edges=True)
            )
    for edge in state.out_edges(map_exit):
        if edge.data.is_empty() or edge.src_conn is None:
            continue
        inner = [other.data for other in state.in_edges(map_exit) if other.dst_conn == "IN_" + edge.src_conn[4:]]
        if inner:
            replace_edge_memlet(
                state, edge, propagation.propagate_memlet(state, inner[0], map_entry, union_inner_edges=True)
            )


@transactional
def split_map_range(
    state: SDFGState, map_entry: nodes.MapEntry, parameter: str, position: Any
) -> tuple[nodes.MapEntry, nodes.MapEntry] | Refusal:
    """
    Makes two maps of one. Both have the body of the map and read and write what it did; the first runs it for the
    points of one dimension that are below a position, the second for the others.

    The position may be any whole number: if it is not inside of the range, one of the two maps has no point. A
    transient that every run of the body has for itself is another transient in the second map.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param parameter: The parameter of the dimension to split, which has a step of one.
    :param position: The first point of the second map, an expression over names that are defined around the map.
    :return: The entry nodes of the two maps, or the reason for which the map is not split.
    """
    located = unit_step_dimension(map_entry, parameter)
    if isinstance(located, Refusal):
        return located
    dimension, begin, end = located
    first_of_second = expression_from_outside(state, map_entry, position)
    if isinstance(first_of_second, Refusal):
        return first_of_second
    scope = state.scope_subgraph(map_entry)
    private = private_containers(state, scope)
    if isinstance(private, Refusal):
        return private

    # The last point of the first map, which is not before the point before the range and not after its end
    last_of_first = sympy.Max(begin - 1, sympy.Min(first_of_second - 1, end))
    replica = helpers.replicate_scope(state.sdfg, state, scope)
    for node in replica.nodes():
        # A copied exit node must stand for the map of its copied entry node
        if isinstance(node, nodes.MapEntry):
            state.exit_node(node).map = node.map
        elif isinstance(node, nodes.ConsumeEntry):
            state.exit_node(node).consume = node.consume
    second_entry = replica.entry
    map_entry.map.range[dimension] = (begin, last_of_first, 1)
    second_entry.map.range[dimension] = (last_of_first + 1, end, 1)
    return map_entry, second_entry


def without_identity(value: Any) -> Any:
    """
    Returns a JSON value without the entries that tell two objects apart but say nothing about what they do.

    :param value: The JSON value.
    :return: A copy without unique identifiers and positions in source code.
    """
    if isinstance(value, dict):
        return {key: without_identity(entry) for key, entry in value.items() if key not in ("guid", "debuginfo")}
    if isinstance(value, list):
        return [without_identity(entry) for entry in value]
    return value


def body_graph(state: SDFGState, map_entry: nodes.MapEntry, private: set[str]) -> networkx.MultiDiGraph:
    """
    Describes the scope of a map as a graph whose nodes and edges carry all that they do, as text.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param private: The containers that every run of the body has for itself. Their names are left out: two
                    bodies that differ in these names only do the same.
    :return: The graph. Its nodes are those of the scope; nodes and edges have the attribute ``signature``, and
             edges the attribute ``container``.
    """
    sdfg = state.sdfg
    map_exit = state.exit_node(map_entry)
    scope = state.scope_subgraph(map_entry)
    result = networkx.MultiDiGraph()
    for node in scope.nodes():
        if node is map_entry:
            signature = "entry of the map"
        elif node is map_exit:
            signature = "exit of the map"
        elif isinstance(node, nodes.AccessNode) and node.data in private:
            signature = json.dumps(["private", without_identity(sdfg.arrays[node.data].to_json())], sort_keys=True)
        elif isinstance(node, nodes.NestedSDFG):
            attributes = {key: entry for key, entry in node.to_json(state)["attributes"].items() if key != "sdfg"}
            signature = json.dumps(["nested", node.sdfg.hash_sdfg(), without_identity(attributes)], sort_keys=True)
        else:
            described = node.to_json(state)
            signature = json.dumps([described["type"], without_identity(described["attributes"])], sort_keys=True)
        result.add_node(node, signature=signature)
    for edge in scope.edges():
        attributes = without_identity(edge.data.to_json()["attributes"])
        container = edge.data.data
        if container in private:
            attributes["data"] = "private"
        signature = json.dumps([edge.src_conn, edge.dst_conn, attributes], sort_keys=True)
        result.add_edge(edge.src, edge.dst, signature=signature, container=container)
    return result


def outside_connections(state: SDFGState, map_entry: nodes.MapEntry) -> list[tuple]:
    """
    Lists how a map is connected to what surrounds it: the node, the connectors and, where the memlet is not one
    that follows from the body, the memlet of every edge into its entry node and out of its exit node.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :return: One sorted entry for every edge.
    """
    result: list[tuple] = []
    for edge in state.in_edges(map_entry):
        follows = not edge.data.is_empty() and edge.dst_conn is not None and edge.dst_conn.startswith("IN_")
        memlet = "" if follows else json.dumps(without_identity(edge.data.to_json()["attributes"]), sort_keys=True)
        result.append(("in", state.node_id(edge.src), str(edge.src_conn), str(edge.dst_conn), memlet))
    for edge in state.out_edges(state.exit_node(map_entry)):
        memlet = "" if not edge.data.is_empty() else "empty"
        result.append(("out", state.node_id(edge.dst), str(edge.src_conn), str(edge.dst_conn), memlet))
    return sorted(result)


def same_signatures(first: dict[Any, dict[str, Any]], second: dict[Any, dict[str, Any]]) -> bool:
    """
    Tells whether the edges between two nodes of one body and those between two nodes of another do the same.

    :param first: The attributes of the edges of the first body, as networkx hands them to a matcher.
    :param second: The attributes of the edges of the second body.
    :return: True if the two sets of edges have the same signatures.
    """
    return sorted(attributes["signature"] for attributes in first.values()) == sorted(
        attributes["signature"] for attributes in second.values()
    )


@transactional
def merge_map_ranges(
    state: SDFGState, first_entry: nodes.MapEntry, second_entry: nodes.MapEntry, parameter: str
) -> bool | Refusal:
    """
    Makes one map of two maps that have the same body, read from and write to the same nodes, and whose ranges
    differ in one dimension only, where one continues where the other ends. The first map gets the points of both,
    and the second map is removed.

    Two bodies are the same if their nodes and edges can be paired such that paired ones have the same properties.
    The names of transients that every run of a body has for itself do not count.

    :param state: The state that contains the two maps.
    :param first_entry: The entry node of the map that stays.
    :param second_entry: The entry node of the map that is removed.
    :param parameter: The parameter of the dimension in which the ranges differ.
    :return: True, or the reason for which the maps are not merged.
    """
    sdfg = state.sdfg
    if first_entry is second_entry or state.entry_node(first_entry) is not state.entry_node(second_entry):
        return Refusal("The two maps are not different maps of the same scope", first_entry, second_entry)
    if first_entry.map.params != second_entry.map.params:
        return Refusal("The two maps do not have the same parameters", first_entry, second_entry)
    ranges: list[tuple[sympy.Basic, sympy.Basic]] = []
    for entry in (first_entry, second_entry):
        located = unit_step_dimension(entry, parameter)
        if isinstance(located, Refusal):
            return located
        ranges.append((located[1], located[2]))
    dimension = first_entry.map.params.index(parameter)
    for other, (first_range, second_range) in enumerate(
        zip(first_entry.map.range.ranges, second_entry.map.range.ranges)
    ):
        if other == dimension:
            continue
        same = all(containers.same_value(one, two) for one, two in zip(first_range, second_range))
        if not same or first_entry.map.range.tile_sizes[other] != second_entry.map.range.tile_sizes[other]:
            return Refusal("The two maps differ in another dimension", first_entry.map.params[other])
    (first_begin, first_end), (second_begin, second_end) = ranges
    if not containers.same_value(second_begin, first_end + 1) and not containers.same_value(
        first_begin, second_end + 1
    ):
        return Refusal("Neither range is known to begin right after the other ends", first_entry, second_entry)

    if outside_connections(state, first_entry) != outside_connections(state, second_entry):
        return Refusal("The two maps are not connected to the same nodes in the same way", first_entry, second_entry)
    bodies: list[networkx.MultiDiGraph] = []
    private_names: list[set[str]] = []
    for entry in (first_entry, second_entry):
        private = private_containers(state, state.scope_subgraph(entry))
        if isinstance(private, Refusal):
            return private
        private_names.append(private)
        bodies.append(body_graph(state, entry, private))
    matcher = networkx.algorithms.isomorphism.MultiDiGraphMatcher(
        bodies[0],
        bodies[1],
        node_match=lambda one, two: one["signature"] == two["signature"],
        edge_match=same_signatures,
    )
    if not matcher.is_isomorphic():
        return Refusal("The two maps do not have the same body", first_entry, second_entry)
    pairing: dict[nodes.Node, nodes.Node] = matcher.mapping
    # Paired private transients must be used by paired memlets
    renamed: dict[str, str] = {}
    for node, partner in pairing.items():
        if isinstance(node, nodes.AccessNode) and node.data in private_names[0]:
            renamed[node.data] = partner.data
    if len(set(renamed.values())) != len(renamed):
        return Refusal("The transients of the two bodies cannot be paired", first_entry, second_entry)
    for source, destination in set(bodies[0].edges()):
        first_edges = bodies[0].get_edge_data(source, destination).values()
        second_edges = bodies[1].get_edge_data(pairing[source], pairing[destination]).values()
        first_uses = sorted(
            (edge["signature"], str(renamed.get(edge["container"], edge["container"]))) for edge in first_edges
        )
        second_uses = sorted((edge["signature"], str(edge["container"])) for edge in second_edges)
        if first_uses != second_uses:
            return Refusal("The two bodies use their transients in different ways", source, destination)

    # A range that has no point may have any bounds: the least first and the greatest last point hold all points
    first_entry.map.range[dimension] = (sympy.Min(first_begin, second_begin), sympy.Max(first_end, second_end), 1)
    state.remove_nodes_from(state.scope_subgraph(second_entry).nodes())
    for name in sorted(private_names[1]):
        sdfg.remove_data(name, validate=False)
    propagate_outer_memlets(state, first_entry)
    return True


@transactional
def reparametrize_map_dimension(
    state: SDFGState,
    map_entry: nodes.MapEntry,
    parameter: str,
    scale: int = 1,
    offset: Any = 0,
    new_parameter: str | None = None,
) -> str | Refusal:
    """
    Counts the points of one dimension of a map with a new parameter: wherever the body mentioned the parameter, it
    mentions ``scale * new_parameter + offset``, and the new parameter runs over the values for which this
    expression is a point of the dimension.

    With an offset this shifts the range; with the step of the dimension as the scale and its first point as the
    offset, the new parameter counts from zero in steps of one.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param parameter: The parameter to replace.
    :param scale: A positive whole number that divides the step of the dimension.
    :param offset: An expression over names that are defined around the map. Its difference to the first point of
                   the dimension must be known to be a multiple of the scale.
    :param new_parameter: The name of the new parameter. If None, a name that is not in use is chosen.
    :return: The name of the new parameter, or the reason for which the dimension is not reparametrized.
    """
    sdfg = state.sdfg
    if parameter not in map_entry.map.params:
        return Refusal("The name is not a parameter of the map", parameter, map_entry.map.params)
    dimension = map_entry.map.params.index(parameter)
    begin, end, step = map_entry.map.range.ranges[dimension]
    if not all(isinstance(bound, sympy.Basic) for bound in (begin, end, step)):
        return Refusal("The range of the dimension is not an exact expression", parameter, map_entry)
    if map_entry.map.range.tile_sizes[dimension] != 1:
        return Refusal("The dimension has a tile size", parameter, map_entry)
    if step.is_integer is not True or step.is_positive is not True:
        return Refusal("The step of the dimension is not known to be a positive integer", parameter, step)
    if not isinstance(scale, int) or isinstance(scale, bool) or scale < 1:
        return Refusal("The scale is not a positive whole number", scale)
    if not containers.same_value(sympy.Mod(step, scale), 0):
        return Refusal("The scale is not known to divide the step of the dimension", scale, step)
    shift = expression_from_outside(state, map_entry, offset)
    if isinstance(shift, Refusal):
        return shift
    if not containers.same_value(sympy.Mod(begin - shift, scale), 0):
        return Refusal("The first point is not known to be the offset plus a multiple of the scale", begin, shift)

    # The new parameter must not have a meaning anywhere it becomes visible
    scope = state.scope_subgraph(map_entry)
    taken = set(state.symbols_defined_at(map_entry)) | set(sdfg.arrays) | set(sdfg.symbols) | set(sdfg.constants_prop)
    taken.update(map_entry.map.params)
    taken.update(
        occurrence.name for occurrence in occurrences.occurrences_in_dataflow(state, scope.nodes(), scope.edges())
    )
    if new_parameter is None:
        new_parameter = dace_utils.find_new_name(f"{parameter}_count", taken)
    elif new_parameter in taken:
        return Refusal("The name for the new parameter is in use", new_parameter)

    value = scale * symbolic.symbol(new_parameter) + shift
    substituted = maps.substitute_parameter(state, map_entry, parameter, value)
    if substituted is not True:
        return substituted
    parameters = list(map_entry.map.params)
    parameters[dimension] = new_parameter
    map_entry.map.params = parameters
    # scale * new_parameter + offset <= end holds up to the last whole number that is not above (end - offset) / scale
    # The division must round down also below zero, where the range has no point
    last = end - shift if scale == 1 else symbolic.py_floor(end - shift, scale)
    map_entry.map.range[dimension] = (sympy.simplify((begin - shift) / scale), last, sympy.simplify(step / scale))
    return new_parameter


@transactional
def remove_empty_map(state: SDFGState, map_entry: nodes.MapEntry) -> bool | Refusal:
    """
    Removes a map whose range is known to have no point, with its body: it runs nothing. Access nodes that only the
    map used are removed with it.

    The map also kept what leaves it ordered after what enters it. Where both remain, the state must still order
    them.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :return: True, or the reason for which the map is not removed.
    """
    empty = False
    for begin, end, step in map_entry.map.range.ranges:
        if not all(isinstance(bound, sympy.Basic) for bound in (begin, end, step)):
            continue
        if step.is_positive is True and sympy.simplify(end - begin).is_negative is True:
            empty = True
    if not empty:
        return Refusal("No dimension of the map is known to be without points", map_entry)
    map_exit = state.exit_node(map_entry)
    sources = list(dict.fromkeys(edge.src for edge in state.in_edges(map_entry)))
    destinations = list(dict.fromkeys(edge.dst for edge in state.out_edges(map_exit)))
    state.remove_nodes_from(state.scope_subgraph(map_entry).nodes())
    remaining: list[list[nodes.Node]] = []
    for neighbors in (sources, destinations):
        kept: list[nodes.Node] = []
        for node in neighbors:
            if isinstance(node, nodes.AccessNode) and state.degree(node) == 0:
                state.remove_node(node)
            else:
                kept.append(node)
        remaining.append(kept)
    for source in remaining[0]:
        for destination in remaining[1]:
            if not networkx.has_path(state.nx, source, destination):
                return Refusal("Only the map kept two nodes of the state in order", source, destination)
    return True
