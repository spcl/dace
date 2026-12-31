# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Maps that only launch work run on the host, as loops."""

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import dtypes, symbolic
from dace.libraries.standard import nodes as stdnodes
from dace.sdfg import SDFG, nodes
from dace.transformation.dataflow import MapExpansion, MapToForLoop
from dace.transformation.helpers import get_internal_scopes
from dace.transformation.passes.offloading.viewed_arguments import inline_nested_sdfgs

#: Expansions of a library node that emit code for inside a kernel; any other chosen expansion is a call
#: only host code can issue (a cub device reduce, a vendor BLAS call).
IN_KERNEL_IMPLEMENTATIONS = frozenset({"auto", "pure", "pure-seq", "CUDA (block)", "CUDA (block allreduce)"})


def launching_maps_to_loops(sdfg: SDFG, host_maps: OrderedSet[str], small_map_size: int) -> int:
    """Turns each map outside every other map into a loop if it only launches work. The maps and calls in its body are
    then outside every map, and each map left there can be a kernel. These maps launch work:

    * a map of ``host_maps`` around a map that is not one;
    * a map with fewer than ``small_map_size`` iterations around a map with at least as many, or a symbolic number,
      unless one of them has a GPU schedule;
    * a map around a callback, or around a library call that only the host can issue.

    :return: how many loops were made.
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
        MapToForLoop.apply_to(sdfg, map_entry=found)
        inline_nested_sdfgs(sdfg)
        loops += 1
    return loops


def launching_map(
    sdfg: SDFG, host_maps: OrderedSet[str], callbacks: OrderedSet[str], small_map_size: int
) -> nodes.MapEntry | None:
    """A map of ``sdfg`` outside every other map that must become a loop."""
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
    """The map has a constant number of iterations below ``small_map_size``."""
    iterations = entry.map.range.num_elements()
    if symbolic.issymbolic(iterations, sdfg.constants):
        return False
    return bool(symbolic.evaluate(iterations, sdfg.constants) < small_map_size)


def is_device_wide_libnode(node: nodes.Node) -> bool:
    """A library node with a chosen expansion that host code issues, so no kernel can contain it."""
    return (
        isinstance(node, nodes.LibraryNode)
        and not isinstance(node, (stdnodes.CopyLibraryNode, stdnodes.FillLibraryNode))
        and node.implementation is not None
        and node.implementation not in IN_KERNEL_IMPLEMENTATIONS
    )
