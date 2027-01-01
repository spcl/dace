# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Changes that are compositions of safe changes.

A composite is plain code that calls safe changes. It decides which of them to try and in which order, and nothing
else: whatever it does to the program, it does through them, so it is as safe as they are. The composites of this
module work on a whole program or a whole map:

* :func:`minimize_all_states` runs every computation as early as it can go, in every control flow region;
* :func:`eliminate_copies` turns every transient that only holds a copy into the data that it is a copy of;
* :func:`substitute_definitions` puts assigned values in the place of symbols, in the states that follow the
  assignments;
* :func:`merge_states_and_eliminate_copies` repeats the first two until the program no longer changes;
* :func:`normalize_map_ranges` lets every dimension of a map count from zero in steps of one;
* :func:`peel_map_iterations` gives the first or the last points of a map dimension a map of their own.

Other composites are next to the changes that they consist of: :func:`~dace.transformation.safe.maps.interchange_maps`
and :func:`~dace.transformation.safe.maps.tile_map`, :func:`~dace.transformation.safe.containers.eliminate_container`,
and :func:`~dace.transformation.safe.states.merge_states`, :func:`~dace.transformation.safe.states.minimize_states`
and :func:`~dace.transformation.safe.states.split_state`.
"""

import sympy

from dace import SDFG, SDFGState
from dace.sdfg import nodes
from dace.transformation.refusal import Refusal
from dace.transformation.safe import containers, map_ranges, names, states
from dace.transformation.safe.composition import transactional


@transactional
def minimize_all_states(sdfg: SDFG) -> int:
    """
    Runs every computation of a program in the earliest state that it can run in, and removes the states that are
    left without nodes (:func:`~dace.transformation.safe.states.minimize_states`), in every control flow region of
    the SDFG and of the SDFGs nested in it.

    :param sdfg: The SDFG.
    :return: The number of states that were removed.
    """
    removed = 0
    for nested in list(sdfg.all_sdfgs_recursive()):
        for region in list(nested.all_control_flow_regions()):
            removed += states.minimize_states(region)
    return removed


@transactional
def eliminate_copies(sdfg: SDFG) -> int:
    """
    Eliminates every transient of a program that only holds a copy of other data
    (:func:`~dace.transformation.safe.containers.eliminate_container`), in the SDFG and the SDFGs nested in it. One
    elimination can make another possible, so all transients are tried until none can be eliminated.

    :param sdfg: The SDFG.
    :return: The number of transients that were eliminated.
    """
    eliminated = 0
    for nested in list(sdfg.all_sdfgs_recursive()):
        progress = True
        while progress:
            progress = False
            for name in sorted(name for name, descriptor in nested.arrays.items() if descriptor.transient):
                if name in nested.arrays and containers.eliminate_container(nested, name) is True:
                    eliminated += 1
                    progress = True
    return eliminated


@transactional
def substitute_definitions(sdfg: SDFG) -> int:
    """
    Puts the values that edges between blocks assign to symbols in the place of the symbols, in the states that the
    edges lead to (:func:`~dace.transformation.safe.names.substitute_definition`), wherever that is safe. The
    assignments stay.

    :param sdfg: The SDFG.
    :return: The number of states and symbols for which a value took the place of the symbol.
    """
    substituted = 0
    for nested in list(sdfg.all_sdfgs_recursive()):
        for region in list(nested.all_control_flow_regions()):
            for edge in region.edges():
                if not isinstance(edge.dst, SDFGState):
                    continue
                mentioned = {str(symbol) for symbol in edge.dst.free_symbols}
                for name in sorted(mentioned & set(edge.data.assignments)):
                    if names.substitute_definition(region, edge, name) is True:
                        substituted += 1
    return substituted


@transactional
def merge_states_and_eliminate_copies(sdfg: SDFG) -> tuple[int, int]:
    """
    Minimizes the states of a program (:func:`minimize_all_states`) and eliminates its copies
    (:func:`eliminate_copies`), in turns, until neither changes the program: computations that share a state show
    which transients only hold copies, and a copy that is gone no longer keeps computations in order.

    :param sdfg: The SDFG.
    :return: The number of states that were removed and the number of transients that were eliminated.
    """
    removed_states = 0
    eliminated_transients = 0
    progress = True
    while progress:
        removed = minimize_all_states(sdfg)
        eliminated = eliminate_copies(sdfg)
        removed_states += removed
        eliminated_transients += eliminated
        progress = removed + eliminated > 0
    return removed_states, eliminated_transients


@transactional
def normalize_map_ranges(state: SDFGState, map_entry: nodes.MapEntry) -> list[str] | Refusal:
    """
    Lets every dimension of a map count from zero in steps of one
    (:func:`~dace.transformation.safe.map_ranges.reparametrize_map_dimension`). Dimensions that already do keep
    their parameter.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :return: The parameters of the map after the change, or the reason for which a dimension cannot be normalized.
    """
    for parameter, (begin, _, step) in zip(list(map_entry.map.params), list(map_entry.map.range.ranges)):
        if begin == 0 and step == 1:
            continue
        if not isinstance(step, sympy.Integer):
            return Refusal("The step of the dimension is not a known number", parameter, step)
        counted = map_ranges.reparametrize_map_dimension(state, map_entry, parameter, int(step), begin)
        if isinstance(counted, Refusal):
            return Refusal("A dimension of the map cannot count from zero", parameter, cause=counted)
    return list(map_entry.map.params)


@transactional
def peel_map_iterations(
    state: SDFGState, map_entry: nodes.MapEntry, parameter: str, count: int = 1, from_end: bool = False
) -> tuple[nodes.MapEntry, nodes.MapEntry] | Refusal:
    """
    Gives the first or the last points of one dimension of a map a map of their own
    (:func:`~dace.transformation.safe.map_ranges.split_map_range`). If the dimension has fewer points, the map of
    the peeled points has them all and the other one none.

    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param parameter: The parameter of the dimension.
    :param count: The number of points to peel.
    :param from_end: If True, the last points are peeled instead of the first.
    :return: The entry node of the map with the peeled points and that of the map with the others, or the reason
             for which nothing is peeled.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return Refusal("The number of points to peel is not a positive whole number", count)
    if parameter not in map_entry.map.params:
        return Refusal("The name is not a parameter of the map", parameter, map_entry.map.params)
    begin, end, _ = map_entry.map.range.ranges[map_entry.map.params.index(parameter)]
    split = map_ranges.split_map_range(state, map_entry, parameter, end + 1 - count if from_end else begin + count)
    if isinstance(split, Refusal):
        return split
    lower_entry, upper_entry = split
    return (upper_entry, lower_entry) if from_end else (lower_entry, upper_entry)
