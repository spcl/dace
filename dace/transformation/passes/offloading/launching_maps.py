# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Turns launching maps into loops on the host. The maps in their bodies can then become kernels."""

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import dtypes, symbolic
from dace.libraries.comm.nodes.node import CommNode
from dace.libraries.standard import nodes as stdnodes
from dace.sdfg import SDFG, nodes
from dace.transformation.dataflow import MapExpansion, MapToForLoop
from dace.transformation.passes.offloading.viewed_arguments import inline_nested_sdfgs

#: Library node expansions that work inside a kernel. Only host code can issue others, such as a cub device reduce.
IN_KERNEL_IMPLEMENTATIONS = frozenset({"auto", "pure", "pure-seq", "CUDA (block)", "CUDA (block allreduce)"})


def launching_maps_to_loops(sdfg: SDFG, host_maps: OrderedSet[str], small_map_size: int) -> int:
    """Turns each outermost launching map into a loop. A map is a launching map in these cases:

    * It is in ``host_maps`` and contains a map that is not.
    * It has fewer than ``small_map_size`` iterations and contains a map with at least ``small_map_size`` or a symbolic
      number. None of these maps has a GPU schedule.
    * It contains a callback or a library node that only the host can run.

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
    """Finds an outermost launching map."""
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
                for inner, parent in body.all_nodes_recursive()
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
    return isinstance(node, CommNode) or (
        isinstance(node, nodes.LibraryNode)
        and not isinstance(node, (stdnodes.CopyLibraryNode, stdnodes.FillLibraryNode))
        and node.implementation is not None
        and node.implementation not in IN_KERNEL_IMPLEMENTATIONS
    )
