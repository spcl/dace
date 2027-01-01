# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Turns maps that only launch work into loops on the host."""

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import dtypes, symbolic
from dace.libraries.standard import nodes as stdnodes
from dace.sdfg import SDFG, nodes
from dace.transformation.dataflow import MapExpansion, MapToForLoop
from dace.transformation.helpers import get_internal_scopes
from dace.transformation.passes.offloading.viewed_arguments import inline_nested_sdfgs

#: Library node expansions that work inside a kernel. Only host code can issue others, such as a cub device reduce.
IN_KERNEL_IMPLEMENTATIONS = frozenset({"auto", "pure", "pure-seq", "CUDA (block)", "CUDA (block allreduce)"})


def launching_maps_to_loops(sdfg: SDFG, host_maps: OrderedSet[str], small_map_size: int) -> int:
    """Turns each outermost map that only launches work into a loop. The maps in its body can then become kernels.

    * A map of ``host_maps`` launches a map that is not in ``host_maps``.
    * A map with fewer than ``small_map_size`` iterations launches a map with at least as many or a symbolic number, if
      none of them has a GPU schedule.
    * Every map around a callback or around a library call that only the host can issue launches work.

    :return: The number of new loops.
    """
    loops = 0
    host_maps = OrderedSet(host_maps)
    callbacks = helpers.callback_symbol_names(sdfg)
    while (found := launching_map(sdfg, host_maps, callbacks, small_map_size)) is not None:
        if len(found.map.params) > 1:
            named = found.guid in host_maps
            found, *inner = MapExpansion.apply_to(sdfg, map_entry=found)
            if named:
                host_maps.update(entry.guid for entry in inner)
        (state,) = (state for state in sdfg.states() if found in state.nodes())
        helpers.separate_output_nodes(state, state.exit_node(found))
        MapToForLoop.apply_to(sdfg, map_entry=found)
        inline_nested_sdfgs(sdfg)
        loops += 1
    return loops


def launching_map(
    sdfg: SDFG, host_maps: OrderedSet[str], callbacks: OrderedSet[str], small_map_size: int
) -> nodes.MapEntry | None:
    """Finds an outermost map that must become a loop."""
    for state in sdfg.states():
        for entry in state.scope_children()[None]:
            if not isinstance(entry, nodes.MapEntry):
                continue
            body = state.scope_subgraph(entry, include_entry=False, include_exit=False)
            if any(
                helpers.is_callback_tasklet(node, callbacks) or is_device_wide_libnode(node)
                for node, _ in body.all_nodes_recursive()
            ):
                return entry
            maps = [
                (inner, parent.sdfg)
                for parent, inner in get_internal_scopes(state, entry)
                if isinstance(inner, nodes.MapEntry) and inner.guid not in host_maps
            ]
            if maps and entry.guid in host_maps:
                return entry
            if (
                entry.schedule not in dtypes.GPU_SCHEDULES
                and all(inner.schedule not in dtypes.GPU_SCHEDULES for inner, _ in maps)
                and is_small(entry, sdfg, small_map_size)
                and any(not is_small(inner, parent, small_map_size) for inner, parent in maps)
            ):
                return entry
    return None


def is_small(entry: nodes.MapEntry, sdfg: SDFG, small_map_size: int) -> bool:
    """Checks for a constant number of iterations below ``small_map_size``."""
    iterations = entry.map.range.num_elements()
    if symbolic.issymbolic(iterations, sdfg.constants):
        return False
    return bool(symbolic.evaluate(iterations, sdfg.constants) < small_map_size)


def is_device_wide_libnode(node: nodes.Node) -> bool:
    """Checks for a library node with an expansion that only host code can issue."""
    return (
        isinstance(node, nodes.LibraryNode)
        and not isinstance(node, (stdnodes.CopyLibraryNode, stdnodes.FillLibraryNode))
        and node.implementation is not None
        and node.implementation not in IN_KERNEL_IMPLEMENTATIONS
    )
