# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the iteration spaces of maps.

A map runs its body once for every point of its range, in no particular order. The changes in this module keep the
set of points and the body, and change only how the points are grouped into maps and dimensions:

* :func:`permute_map_dimensions` reorders the dimensions of a map;
* :func:`merge_nested_maps` turns a map that contains nothing but another map into one map;
* :func:`split_map` is the reverse: it turns one map into two nested ones;
* :func:`interchange_maps` swaps two nested maps, as a composition of the three above.

Schedules and the other properties that say how a map is run are not part of what a program computes, and are not a
reason to refuse. A merged map keeps the properties of the outer map.
"""

from dace import SDFGState, subsets
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation.dataflow.map_expansion import MapExpansion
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
def split_map(
    state: SDFGState, map_entry: nodes.MapEntry, outer_dimensions: int
) -> tuple[nodes.MapEntry, nodes.MapEntry] | Refusal:
    """
    Splits a map into two nested maps: an outer map with the first dimensions and an inner map with the rest.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param outer_dimensions: The number of dimensions that the outer map gets.
    :return: The entry nodes of the outer and the inner map, or the reason for which the map cannot be split.
    :note: The map is taken apart by :class:`~dace.transformation.dataflow.map_expansion.MapExpansion`, one map per
           outer dimension, and the outer maps are merged again.
    """
    dimensions = len(map_entry.map.params)
    if not 0 < outer_dimensions < dimensions:
        return Refusal(
            "Both maps need at least one of the dimensions of the map", outer_dimensions, map_entry.map.params
        )
    expansion = MapExpansion()
    expansion.expansion_limit = outer_dimensions
    expansion.setup_match(
        state.sdfg, state.parent_graph.cfg_id, state.block_id, {MapExpansion.map_entry: state.node_id(map_entry)}, 0
    )
    expansion.apply(state, state.sdfg)

    outer_entry = map_entry
    for _ in range(outer_dimensions - 1):
        following = directly_nested_map(state, outer_entry)
        if not following:
            return Refusal("The map was not split into one map per dimension", outer_entry, cause=following)
        merged = merge_nested_maps(state, outer_entry, following)
        if not merged:
            return Refusal("The outer dimensions cannot be merged into one map", outer_entry, cause=merged)
        outer_entry = merged
    inner_entry = directly_nested_map(state, outer_entry)
    if not inner_entry:
        return Refusal("The map was not split into nested maps", outer_entry, cause=inner_entry)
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
