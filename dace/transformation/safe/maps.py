# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the iteration spaces of maps.

A map runs its body once for every point of its range, in no particular order. The changes in this module keep the
set of points and the body, and change only how the points are grouped into maps and dimensions:

* :func:`permute_map_dimensions` reorders the dimensions of a map;
* :func:`merge_nested_maps` turns a map that contains nothing but another map into one map;
* :func:`expand_map_dimensions` is the reverse: it turns one map into nested ones, each with some of the dimensions;
  :func:`split_map` is the case of two maps;
* :func:`interchange_maps` swaps two nested maps, as a composition of the three above;
* :func:`remove_singleton_map_dimensions` removes dimensions that have a single point, and
  :func:`remove_single_iteration_map` removes a map that runs its body once. Both put the value of the parameter in
  its place;
* :func:`strip_mine_dimension` splits one dimension into tiles: a new map around the map runs over the tiles, and the
  dimension over the points of one tile. :func:`tile_map` does so for several dimensions, as a composition.

Schedules and the other properties that say how a map is run are not part of what a program computes, and are not a
reason to refuse. A merged map keeps the properties of the outer map, and so does the outermost map of an expansion;
the maps that an expansion adds are sequential.
"""

import copy
from collections.abc import Mapping, Sequence

import sympy

from dace import Memlet, SDFGState, dtypes, subsets, symbolic
from dace import utils as dace_utils
from dace.sdfg import nodes, propagation
from dace.sdfg import utils as sdutil
from dace.transformation.refusal import Refusal
from dace.transformation.safe import occurrences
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


def substitute_singleton_parameter(state: SDFGState, map_entry: nodes.MapEntry, parameter: str) -> bool | Refusal:
    """
    Puts the only value of a map parameter in its place, everywhere in the body of the map. The map keeps the
    dimension.

    The value is an expression over names of the surrounding program. It means the same in the body only if nothing
    in the body gives one of these names another meaning, and it can take the place of the parameter only where the
    parameter is known to be meant. Every place at which this cannot be told is a reason to refuse.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param parameter: A parameter of the map.
    :return: True, or the reason for which the parameter cannot be substituted.
    :note: Changes the program also if it refuses; to be called by a safe change, which undoes it.
    """
    sdfg = state.sdfg
    dimension = map_entry.map.params.index(parameter)
    begin, end, _ = map_entry.map.range.ranges[dimension]
    if not isinstance(begin, sympy.Basic) or not isinstance(end, sympy.Basic):
        return Refusal("The range of the dimension is not an exact expression", parameter, map_entry)
    if begin != end:
        return Refusal("The dimension is not known to have exactly one point", parameter, begin, end)
    if map_entry.map.range.tile_sizes[dimension] != 1:
        return Refusal("The dimension has a tile size", parameter, map_entry)
    value_names = occurrences.names_in_expression(begin)
    if value_names & set(map_entry.map.params):
        return Refusal("The value of the parameter depends on a parameter of the same map", parameter, begin)
    rebound = value_names | {parameter}

    scope = state.scope_subgraph(map_entry)
    for node in scope.nodes():
        if node is map_entry:
            continue
        if isinstance(node, nodes.EntryNode):
            defined = {edge.dst_conn for edge in sdutil.dynamic_map_inputs(state, node)}
            defined.update(node.map.params if isinstance(node, nodes.MapEntry) else [node.consume.pe_index])
            if defined & rebound:
                return Refusal(
                    "A scope in the map defines a name of the same spelling", node, sorted(defined & rebound)
                )
        elif isinstance(node, nodes.Tasklet):
            local_names = set(node.in_connectors) | set(node.out_connectors)
            assigned = occurrences.assigned_names(node.code)
            if assigned is None:
                if parameter in occurrences.names_in_code(node.code):
                    return Refusal(
                        "A tasklet that is not written in Python mentions the parameter", node, node.code.language
                    )
            else:
                local_names |= assigned
            if local_names & rebound:
                return Refusal(
                    "A tasklet in the map has a connector or a variable of the same spelling",
                    node,
                    sorted(local_names & rebound),
                )
            for code in (node.code_global, node.code_init, node.code_exit):
                if parameter in occurrences.names_in_code(code):
                    return Refusal("Code that a tasklet places outside of the map mentions the parameter", node)

    # A descriptor belongs to the SDFG and is not changed with the body
    containers = {node.data for node in scope.nodes() if isinstance(node, nodes.AccessNode)}
    containers.update(edge.data.data for edge in scope.edges() if edge.data.data is not None)
    for name in sorted(containers):
        descriptor = sdfg.arrays[name.split(".")[0]]
        if parameter in {str(symbol) for symbol in descriptor.free_symbols}:
            return Refusal("The descriptor of a container used in the map depends on the parameter", name, parameter)

    # The parameter list of the map itself names the parameter, and is not a place to put its value
    map_parameters = list(map_entry.map.params)
    scope.replace(parameter, begin)
    if map_entry.map.params != map_parameters:
        map_entry.map.params = map_parameters

    remaining = [
        occurrence
        for occurrence in occurrences.occurrences_in_dataflow(state, scope.nodes(), scope.edges())
        if occurrence.name == parameter and not (occurrence.defines and occurrence.owner is map_entry.map)
    ]
    if remaining:
        return Refusal("The parameter is still mentioned in the map after its value was put in its place", *remaining)
    return True


def remove_dimensions(map_entry: nodes.MapEntry, parameters: Sequence[str]) -> None:
    """
    Takes dimensions out of the range and the parameter list of a map.

    :param map_entry: The entry node of the map.
    :param parameters: The parameters of the dimensions to take out.
    """
    outer_map = map_entry.map
    kept = [position for position, parameter in enumerate(outer_map.params) if parameter not in parameters]
    new_range = subsets.Range([outer_map.range.ranges[position] for position in kept])
    new_range.tile_sizes = [outer_map.range.tile_sizes[position] for position in kept]
    outer_map.params = [outer_map.params[position] for position in kept]
    outer_map.range = new_range
    # The schedule counts the loops that it collapses
    schedule = outer_map.schedule
    if kept and schedule == dtypes.ScheduleType.CPU_Multicore and schedule.collapse > len(kept):
        outer_map.schedule = schedule.replace(collapse=len(kept))


@transactional
def remove_singleton_map_dimensions(
    state: SDFGState, map_entry: nodes.MapEntry, parameters: Sequence[str]
) -> bool | Refusal:
    """
    Removes dimensions of a map that have a single point: the body gets the value of each parameter in its place, and
    the map keeps its other dimensions.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param parameters: The parameters of the dimensions to remove.
    :return: True, or the reason for which the dimensions cannot be removed.
    """
    map_parameters = map_entry.map.params
    if len(set(parameters)) != len(parameters) or not set(parameters) <= set(map_parameters):
        return Refusal("Not each of the names is a different parameter of the map", list(parameters), map_parameters)
    if len(parameters) == len(map_parameters):
        return Refusal("A map keeps at least one dimension", map_entry)
    for parameter in parameters:
        substituted = substitute_singleton_parameter(state, map_entry, parameter)
        if not substituted:
            return substituted
    remove_dimensions(map_entry, parameters)
    return True


def remove_scope_nodes(state: SDFGState, map_entry: nodes.MapEntry) -> None:
    """
    Takes the entry and exit node of a map out of a state and connects what the map contained to what surrounded it:
    data enters and leaves the former body directly, and the body stays ordered after everything the map was ordered
    after and before everything it was ordered before.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    """
    map_exit = state.exit_node(map_entry)
    # The map orders its body after every input and before every output, also where only an empty edge carries
    # that order. Collected before the edges of the map go; a nested scope is ordered at its entry and exit.
    inputs = [edge.src for edge in state.in_edges(map_entry)]
    outputs = [edge.dst for edge in state.out_edges(map_exit)]
    heads = [edge.dst for edge in state.out_edges(map_entry) if edge.dst is not map_exit]
    tails = [edge.src for edge in state.in_edges(map_exit) if edge.src is not map_entry]

    reads_data = False
    for edge in state.out_edges(map_entry):
        if edge.data.is_empty():
            continue
        path = state.memlet_path(edge)
        position = path.index(edge)
        state.add_edge(path[position - 1].src, path[position - 1].src_conn, edge.dst, edge.dst_conn, edge.data)
        reads_data = True

    for edge in state.in_edges(map_exit):
        path = state.memlet_path(edge)
        position = path.index(edge)
        if len(path) > position + 1:
            following = path[position + 1]
            state.add_edge(edge.src, edge.src_conn, following.dst, following.dst_conn, edge.data)
            if not reads_data:
                # Without an input, only an empty edge keeps the body inside of the scope that contained the map
                surrounding_entry = state.entry_node(following.dst)
                if surrounding_entry is not None:
                    state.add_edge(surrounding_entry, None, edge.src, None, Memlet())

    state.remove_nodes_from([map_entry, map_exit])
    ordered_pairs = [(source, head) for source in inputs for head in heads]
    ordered_pairs += [(tail, destination) for tail in tails for destination in outputs]
    for source, destination in ordered_pairs:
        # A node that feeds several connectors is listed once per edge
        if not state.edges_between(source, destination):
            state.add_edge(source, None, destination, None, Memlet())


@transactional
def remove_single_iteration_map(state: SDFGState, map_entry: nodes.MapEntry) -> bool | Refusal:
    """
    Removes a map that runs its body exactly once: the body gets the value of the parameter in its place and becomes
    part of what surrounded the map.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :return: True, or the reason for which the map cannot be removed.
    """
    if len(map_entry.map.params) != 1:
        return Refusal("The map has more than one dimension", map_entry)
    if sdutil.has_dynamic_map_inputs(state, map_entry):
        return Refusal("The map defines names for its body from data that enters it", map_entry)
    if map_entry.map.schedule in dtypes.GPU_SCHEDULES:
        return Refusal("The map is what places its body on the GPU", map_entry, map_entry.map.schedule)
    substituted = substitute_singleton_parameter(state, map_entry, map_entry.map.params[0])
    if not substituted:
        return substituted
    remove_scope_nodes(state, map_entry)
    return True


@transactional
def strip_mine_dimension(
    state: SDFGState,
    map_entry: nodes.MapEntry,
    parameter: str,
    tile_size: symbolic.SymbolicType | int | str,
    tile_parameter: str | None = None,
) -> nodes.MapEntry | Refusal:
    """
    Splits one dimension of a map into tiles. A new map around the given map has one dimension, which runs over the
    first point of every tile; the dimension of the given map then runs over the points of that tile only.

    For a dimension ``begin:end:step`` (``end`` included) and a tile size ``T``, the new map runs over
    ``begin:end:T * step``, and the dimension over ``tile:min(end, tile + (T - 1) * step):step``. Every point of the
    dimension is in exactly one tile, so the body runs for the same points as before. The last tile is shorter if
    ``T`` does not divide the number of points.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param parameter: The parameter of the dimension to split.
    :param tile_size: The number of points of the dimension in one tile.
    :param tile_parameter: The name of the parameter of the new map. If None, a name that is not in use is chosen.
    :return: The entry node of the new map, or the reason for which the dimension cannot be split.
    """
    sdfg = state.sdfg
    inner_map = map_entry.map
    if parameter not in inner_map.params:
        return Refusal("The name is not a parameter of the map", parameter, inner_map.params)
    if sdutil.has_dynamic_map_inputs(state, map_entry):
        return Refusal("The map defines names for its ranges from data that enters it", map_entry)
    dimension = inner_map.params.index(parameter)
    begin, end, step = inner_map.range.ranges[dimension]
    if not all(isinstance(bound, sympy.Basic) for bound in (begin, end, step)):
        return Refusal("The range of the dimension is not an exact expression", parameter, map_entry)
    if inner_map.range.tile_sizes[dimension] != 1:
        return Refusal("The dimension has a tile size", parameter, map_entry)
    if step.is_integer is not True or step.is_positive is not True:
        return Refusal("The step of the dimension is not known to be a positive integer", parameter, step)
    size = symbolic.pystr_to_symbolic(tile_size)
    if not isinstance(size, sympy.Basic) or size.is_integer is not True or size.is_positive is not True:
        return Refusal("The tile size is not known to be a positive integer", size)

    # The new map is outside of the given map: the tile size must have a meaning there
    defined_outside = set(state.symbols_defined_at(map_entry))
    size_names = occurrences.names_in_expression(size)
    if not size_names <= defined_outside or size_names & set(inner_map.params):
        return Refusal(
            "The tile size depends on names that are not defined around the map",
            size,
            sorted(size_names - defined_outside | size_names & set(inner_map.params)),
        )

    # The parameter of the new map must not have a meaning anywhere it becomes visible
    scope = state.scope_subgraph(map_entry)
    taken = defined_outside | set(sdfg.arrays) | set(sdfg.symbols) | set(sdfg.constants_prop)
    taken.update(
        occurrence.name for occurrence in occurrences.occurrences_in_dataflow(state, scope.nodes(), scope.edges())
    )
    if tile_parameter is None:
        tile_parameter = dace_utils.find_new_name(f"tile_{parameter}", taken)
    elif tile_parameter in taken:
        return Refusal("The name for the parameter of the new map is in use", tile_parameter)
    tile = symbolic.symbol(tile_parameter)

    schedule = inner_map.schedule
    if schedule == dtypes.ScheduleType.CPU_Multicore and schedule.collapse > 1:
        # The schedule counts the loops that it collapses, and the new map has one
        schedule = schedule.replace(collapse=1)
    outer_map = nodes.Map(
        f"{inner_map.label}_{tile_parameter}",
        [tile_parameter],
        subsets.Range([(begin, end, size * step)]),
        schedule=schedule,
    )
    inner_map.schedule = dtypes.ScheduleType.Sequential
    inner_map.range[dimension] = (tile, sympy.Min(end, tile + (size - 1) * step), step)
    map_exit = state.exit_node(map_entry)

    # Between the two maps, a memlet describes what one tile uses: what the map uses over its new range.
    # Computed while the state is still in one piece.
    entering_memlets: dict[str, Memlet] = {}
    for edge in state.in_edges(map_entry):
        if edge.dst_conn is None:
            continue
        inner_memlets = [
            inner.data for inner in state.out_edges(map_entry) if inner.src_conn == "OUT_" + edge.dst_conn[3:]
        ]
        if inner_memlets:
            entering_memlets[edge.dst_conn] = propagation.propagate_memlet(
                state, inner_memlets[0], map_entry, union_inner_edges=True
            )
        else:
            entering_memlets[edge.dst_conn] = copy.deepcopy(edge.data)
    leaving_memlets: dict[str, Memlet] = {}
    for edge in state.out_edges(map_exit):
        if edge.src_conn is None:
            continue
        inner_memlets = [
            inner.data for inner in state.in_edges(map_exit) if inner.dst_conn == "IN_" + edge.src_conn[4:]
        ]
        if inner_memlets:
            leaving_memlets[edge.src_conn] = propagation.propagate_memlet(
                state, inner_memlets[0], map_entry, union_inner_edges=True
            )
        else:
            leaving_memlets[edge.src_conn] = copy.deepcopy(edge.data)

    # What entered the map enters the new map with the same memlet, and what left it leaves the new map with the same
    # memlet: all tiles together use what the map used.
    outer_entry = nodes.MapEntry(outer_map)
    outer_exit = nodes.MapExit(outer_map)
    state.add_node(outer_entry)
    state.add_node(outer_exit)
    for edge in state.in_edges(map_entry):
        state.remove_edge(edge)
        if edge.dst_conn is None:
            state.add_edge(edge.src, edge.src_conn, outer_entry, None, edge.data)
            continue
        name = edge.dst_conn[3:]
        outer_entry.add_in_connector("IN_" + name, map_entry.in_connectors[edge.dst_conn])
        outer_entry.add_out_connector("OUT_" + name)
        state.add_edge(edge.src, edge.src_conn, outer_entry, "IN_" + name, edge.data)
        state.add_edge(outer_entry, "OUT_" + name, map_entry, edge.dst_conn, entering_memlets[edge.dst_conn])
    if not state.edges_between(outer_entry, map_entry):
        state.add_edge(outer_entry, None, map_entry, None, Memlet())

    for edge in state.out_edges(map_exit):
        state.remove_edge(edge)
        if edge.src_conn is None:
            state.add_edge(outer_exit, None, edge.dst, edge.dst_conn, edge.data)
            continue
        name = edge.src_conn[4:]
        outer_exit.add_in_connector("IN_" + name)
        outer_exit.add_out_connector("OUT_" + name, map_exit.out_connectors[edge.src_conn])
        state.add_edge(map_exit, edge.src_conn, outer_exit, "IN_" + name, leaving_memlets[edge.src_conn])
        state.add_edge(outer_exit, "OUT_" + name, edge.dst, edge.dst_conn, edge.data)
    if not state.edges_between(map_exit, outer_exit):
        state.add_edge(map_exit, None, outer_exit, None, Memlet())
    return outer_entry


@transactional
def tile_map(
    state: SDFGState, map_entry: nodes.MapEntry, tile_sizes: Mapping[str, symbolic.SymbolicType | int | str]
) -> nodes.MapEntry | Refusal:
    """
    Splits several dimensions of a map into tiles: one new map around the given map runs over the tiles, with one
    dimension for every dimension that is split, and the given map runs over the points of one tile.

    Each dimension is split by :func:`strip_mine_dimension`, and the maps over the tiles are merged by
    :func:`merge_nested_maps`.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param tile_sizes: The tile size of every dimension to split, by its parameter. The map over the tiles has its
                       dimensions in the order of this mapping.
    :return: The entry node of the map over the tiles, or the reason for which the map cannot be tiled.
    """
    if not tile_sizes:
        return Refusal("No dimension to split was given", map_entry)
    tiles_entry = None
    for parameter, tile_size in tile_sizes.items():
        outer_entry = strip_mine_dimension(state, map_entry, parameter, tile_size)
        if not outer_entry:
            return Refusal("A dimension cannot be split into tiles", parameter, cause=outer_entry)
        if tiles_entry is None:
            tiles_entry = outer_entry
            continue
        merged = merge_nested_maps(state, tiles_entry, outer_entry)
        if not merged:
            return Refusal("The maps over the tiles cannot be merged into one", tiles_entry, outer_entry, cause=merged)
        tiles_entry = merged
    return tiles_entry


@transactional
def remove_all_singleton_map_dimensions(state: SDFGState, map_entry: nodes.MapEntry) -> bool | Refusal:
    """
    Removes every dimension of a map that has a single point, and the map itself if no dimension is left.

    A map that takes its ranges from data that enters it keeps its last dimension, because the map is what gives
    these values their names.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :return: True, or the reason for which nothing can be removed.
    """
    parameters = list(map_entry.map.params)
    singletons = [
        parameter for parameter, (begin, end, _) in zip(parameters, map_entry.map.range.ranges) if begin == end
    ]
    if not singletons:
        return Refusal("No dimension of the map is known to have exactly one point", map_entry.map.range)
    remove_map = len(singletons) == len(parameters) and not sdutil.has_dynamic_map_inputs(state, map_entry)
    if len(singletons) == len(parameters):
        singletons = singletons[:-1]
    if singletons:
        removed = remove_singleton_map_dimensions(state, map_entry, singletons)
        if not removed:
            return Refusal("A dimension with one point cannot be removed", map_entry, cause=removed)
    elif not remove_map:
        return Refusal("The only dimension of the map stays, because the map takes its range from data", map_entry)
    if remove_map:
        removed = remove_single_iteration_map(state, map_entry)
        if not removed:
            return Refusal("The map with one iteration cannot be removed", map_entry, cause=removed)
    return True
