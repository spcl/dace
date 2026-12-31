# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the iteration spaces of maps.

A map runs its body once for every point of its range, in no particular order. The changes in this module keep the
set of points and the body, and change only how the points are grouped into maps and dimensions:

* :func:`permute_map_dimensions` reorders the dimensions of a map;
* :func:`merge_nested_maps` turns a map that contains nothing but another map into one map;
* :func:`expand_map_dimensions` is the reverse: it turns one map into nested ones, each with some of the dimensions;
  :func:`split_map` is the case of two maps;
* :func:`interchange_maps` swaps two nested maps, as a composition of the three above.

Schedules and the other properties that say how a map is run are not part of what a program computes, and are not a
reason to refuse. A merged map keeps the properties of the outer map, and so does the outermost map of an expansion;
the maps that an expansion adds are sequential.
"""

import copy
from collections.abc import Sequence

from dace import Memlet, SDFGState, dtypes, subsets, symbolic
from dace.sdfg import nodes, propagation
from dace.sdfg import utils as sdutil
from dace.transformation.refusal import Refusal
from dace.transformation.safe.composition import transactional


@transactional
def permute_map_dimensions(state: SDFGState, map_entry: nodes.MapEntry, parameters: list[str]) -> bool | Refusal:
    """
    Reorders the dimensions of a map.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param parameters: The parameters of the map in their new order.
    :return: True, or the reason for which the order cannot be applied.
    """
    current = list(map_entry.map.params)
    if len(set(parameters)) != len(parameters):
        return Refusal("The new order names a parameter twice", parameters)
    if set(parameters) != set(current):
        return Refusal("The new order does not consist of the parameters of the map", parameters, current)
    positions = [current.index(parameter) for parameter in parameters]
    old_range = map_entry.map.range
    new_range = subsets.Range([old_range.ranges[position] for position in positions])
    new_range.tile_sizes = [old_range.tile_sizes[position] for position in positions]
    map_entry.map.range = new_range
    map_entry.map.params = list(parameters)
    return True


@transactional
def merge_nested_maps(
    state: SDFGState, outer_entry: nodes.MapEntry, inner_entry: nodes.MapEntry
) -> nodes.MapEntry | Refusal:
    """
    Merges a map with the map it contains, if it contains nothing else. The merged map has the dimensions of the
    outer map followed by those of the inner map.

    :param state: The state that contains the maps.
    :param outer_entry: The entry node of the outer map.
    :param inner_entry: The entry node of the inner map.
    :return: The entry node of the merged map, or the reason for which the maps cannot be merged.
    """
    outer_parameters = set(outer_entry.map.params)
    shared = outer_parameters & set(inner_entry.map.params)
    if shared:
        return Refusal("The two maps have a parameter of the same name", sorted(shared), outer_entry, inner_entry)
    if outer_parameters & inner_entry.map.range.free_symbols:
        return Refusal(
            "The range of the inner map depends on a parameter of the outer map",
            inner_entry.map.range,
            outer_entry.map.params,
        )
    outer_exit = state.exit_node(outer_entry)
    inner_exit = state.exit_node(inner_entry)
    for edge in state.out_edges(outer_entry):
        if edge.dst is not inner_entry:
            return Refusal("The outer map contains a node other than the inner map", outer_entry, edge.dst)
    for edge in state.in_edges(inner_entry):
        if edge.src is not outer_entry:
            return Refusal("The inner map has an input that does not pass through the outer map", inner_entry, edge)
        if edge.dst_conn is not None and not edge.dst_conn.startswith("IN_"):
            # The edge provides a value that the range of the inner map reads
            if outer_parameters & edge.data.free_symbols:
                return Refusal(
                    "A value that the range of the inner map reads depends on a parameter of the outer map",
                    edge,
                    outer_entry.map.params,
                )
    for edge in state.in_edges(outer_exit):
        if edge.src is not inner_exit:
            return Refusal("The outer map contains a node other than the inner map", outer_entry, edge.src)
    for edge in state.out_edges(inner_exit):
        if edge.dst is not outer_exit:
            return Refusal("The inner map has an output that does not pass through the outer map", inner_entry, edge)

    merged_entry, _ = sdutil.merge_maps(state, outer_entry, outer_exit, inner_entry, inner_exit)
    return merged_entry


def directly_nested_map(state: SDFGState, outer_entry: nodes.MapEntry) -> nodes.MapEntry | Refusal:
    """
    Finds the map that a map contains, if it contains exactly one map and nothing else at its top level.

    :param state: The state that contains the map.
    :param outer_entry: The entry node of the outer map.
    :return: The entry node of the contained map, or the reason for which there is none.
    """
    targets = {edge.dst for edge in state.out_edges(outer_entry)}
    if len(targets) != 1:
        return Refusal("The map does not contain exactly one node at its top level", outer_entry)
    inner_entry = next(iter(targets))
    if not isinstance(inner_entry, nodes.MapEntry):
        return Refusal("The map does not contain a map at its top level", outer_entry, inner_entry)
    return inner_entry


@transactional
def expand_map_dimensions(
    state: SDFGState, map_entry: nodes.MapEntry, dimensions_per_map: Sequence[int]
) -> list[nodes.MapEntry] | Refusal:
    """
    Turns a map into nested maps that together have its dimensions, in the same order: the outermost map gets the
    first ``dimensions_per_map[0]`` dimensions, the map inside it the next ``dimensions_per_map[1]``, and so on.

    The given map becomes the outermost one and keeps its properties. Data that enters and leaves the map passes
    through every new map; an input that a range depends on is connected to each map with such a range.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param dimensions_per_map: The number of dimensions of each of the nested maps, from the outermost inwards.
    :return: The entry nodes of the nested maps, from the outermost inwards, or the reason for which the map cannot
             be expanded this way.
    """
    outer_map = map_entry.map
    if any(count < 1 for count in dimensions_per_map) or sum(dimensions_per_map) != len(outer_map.params):
        return Refusal(
            "Every map needs at least one dimension, and every dimension of the map exactly one map",
            list(dimensions_per_map),
            outer_map.params,
        )
    if len(dimensions_per_map) == 1:
        return [map_entry]
    map_exit = state.exit_node(map_entry)

    # The given map keeps the first dimensions; the other maps are new
    parameters = list(outer_map.params)
    ranges = list(outer_map.range.ranges)
    tile_sizes = list(outer_map.range.tile_sizes)
    new_maps: list[nodes.Map] = []
    first = 0
    for position, count in enumerate(dimensions_per_map):
        map_range = subsets.Range(ranges[first : first + count])
        map_range.tile_sizes = tile_sizes[first : first + count]
        if position == 0:
            outer_map.params = parameters[:count]
            outer_map.range = map_range
        else:
            label = f"{outer_map.label}_{parameters[first]}" if count == 1 else outer_map.label
            new_maps.append(
                nodes.Map(label, parameters[first : first + count], map_range, schedule=dtypes.ScheduleType.Sequential)
            )
        first += count
    # The schedule counts the loops that it collapses, and the outermost map has fewer of them now
    schedule = outer_map.schedule
    if schedule == dtypes.ScheduleType.CPU_Multicore and schedule.collapse > len(outer_map.params):
        outer_map.schedule = schedule.replace(collapse=len(outer_map.params))
    entries = [nodes.MapEntry(new_map) for new_map in new_maps]
    exits = [nodes.MapExit(new_map) for new_map in new_maps]

    # The body moves into the innermost map
    for edge in list(state.out_edges(map_entry)):
        if edge.src_conn is not None and edge.src_conn not in entries[-1].out_connectors:
            entries[-1].add_out_connector(edge.src_conn)
        state.add_edge(entries[-1], edge.src_conn, edge.dst, edge.dst_conn, memlet=copy.deepcopy(edge.data))
        state.remove_edge(edge)

    # Data that enters the map passes through every new map; without such data, empty memlets keep the maps nested
    passing_edges = [
        edge for edge in state.in_edges(map_entry) if edge.dst_conn is not None and edge.dst_conn.startswith("IN_")
    ]
    if not passing_edges:
        state.add_memlet_path(map_entry, *entries, memlet=Memlet())
    for edge in passing_edges:
        if edge.dst_conn not in entries[-1].in_connectors:
            state.add_memlet_path(
                map_entry,
                *entries,
                memlet=copy.deepcopy(edge.data),
                src_conn="OUT_" + edge.dst_conn[3:],
                dst_conn=edge.dst_conn,
            )

    # An input that a range depends on goes to every map with such a range
    for edge in sdutil.dynamic_map_inputs(state, map_entry):
        state.remove_edge(edge)
        edge.dst.remove_in_connector(edge.dst_conn)
        path = []
        for entry in [map_entry, *entries]:
            path.append(entry)
            if any(edge.dst_conn in map(str, symbolic.symlist(dimension)) for dimension in entry.map.range):
                state.add_memlet_path(edge.src, *path, memlet=edge.data, src_conn=edge.src_conn, dst_conn=edge.dst_conn)

    # Data that leaves the map passes through the exit of every new map
    for edge in state.in_edges(map_exit):
        state.remove_edge(edge)
        state.add_memlet_path(
            edge.src, *exits[::-1], map_exit, memlet=edge.data, src_conn=edge.src_conn, dst_conn=edge.dst_conn
        )

    # The memlets between the maps describe what each map moves in all of its iterations
    scope = None
    pending = state.scope_leaves()
    while pending:
        candidate = pending.pop()
        if candidate.entry is entries[-1]:
            scope = candidate
            break
        if candidate.parent is not None:
            pending.append(candidate.parent)
    if scope is None:
        raise ValueError("The innermost of the nested maps is not a scope of the state")
    propagation.propagate_memlets_scope(state.sdfg, state=state, scopes=scope)
    sdutil.consolidate_edges(state.sdfg, scope)
    return [map_entry, *entries]


@transactional
def split_map(
    state: SDFGState, map_entry: nodes.MapEntry, outer_dimensions: int
) -> tuple[nodes.MapEntry, nodes.MapEntry] | Refusal:
    """
    Splits a map into two nested maps: an outer map with the first dimensions and an inner map with the rest.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param outer_dimensions: The number of dimensions that the outer map gets.
    :return: The entry nodes of the outer and the inner map, or the reason for which the map cannot be split.
    """
    dimensions = len(map_entry.map.params)
    if not 0 < outer_dimensions < dimensions:
        return Refusal(
            "Both maps need at least one of the dimensions of the map", outer_dimensions, map_entry.map.params
        )
    expanded = expand_map_dimensions(state, map_entry, [outer_dimensions, dimensions - outer_dimensions])
    if not expanded:
        return Refusal("The map cannot be expanded into two maps", map_entry, cause=expanded)
    outer_entry, inner_entry = expanded
    return outer_entry, inner_entry


@transactional
def interchange_maps(
    state: SDFGState, outer_entry: nodes.MapEntry, inner_entry: nodes.MapEntry
) -> tuple[nodes.MapEntry, nodes.MapEntry] | Refusal:
    """
    Swaps two nested maps, so that the dimensions of the inner map become the outer ones.

    The maps are merged, the dimensions of the merged map are reordered, and the map is split again. Each step is a
    safe change of its own, and the conditions of the interchange are the conditions of its steps.

    :param state: The state that contains the maps.
    :param outer_entry: The entry node of the outer map.
    :param inner_entry: The entry node of the inner map.
    :return: The entry nodes of the new outer and inner map, or the reason for which the maps cannot be swapped.
    """
    outer_parameters = list(outer_entry.map.params)
    inner_parameters = list(inner_entry.map.params)
    merged = merge_nested_maps(state, outer_entry, inner_entry)
    if not merged:
        return Refusal("The two maps cannot be merged into one", outer_entry, inner_entry, cause=merged)
    permuted = permute_map_dimensions(state, merged, inner_parameters + outer_parameters)
    if not permuted:
        return Refusal("The dimensions of the merged map cannot be reordered", merged, cause=permuted)
    split = split_map(state, merged, len(inner_parameters))
    if not split:
        return Refusal("The merged map cannot be split again", merged, cause=split)
    return split
