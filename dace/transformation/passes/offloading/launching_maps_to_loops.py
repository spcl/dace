# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Prepares an SDFG for offloading: maps that launch kernels or call back into Python run on the host, as loops."""

from collections.abc import Sequence
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import dtypes, properties, symbolic
from dace.sdfg import SDFG, nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapExpansion, MapToForLoop
from dace.transformation.helpers import get_internal_scopes
from dace.transformation.interstate import InlineMultistateSDFG


@properties.make_properties
class LaunchingMapsToLoops(ppl.Pass):
    """Turns each map outside every other map into a loop if it only launches work. The maps and calls in its body are
    then outside every map, and each map left there can be a kernel. These maps launch work:

    * a map of ``host_maps`` around a map that is not one;
    * a map with fewer than ``small_map_size`` iterations around a map with more, which has the parallelism;
    * a map around a callback, or around a library call that only the host can issue.
    """

    host_maps = properties.ListProperty(element_type=str, default=[], desc="GUIDs of maps that are not offloaded.")
    small_map_size = properties.Property(
        dtype=int, default=128, desc="A map with fewer iterations is too small for a kernel if a larger map is in it."
    )

    def __init__(self, host_maps: Sequence[str] | None = None, small_map_size: int = 128) -> None:
        super().__init__()
        self.host_maps = list(host_maps or [])
        self.small_map_size = small_map_size

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        :return: how many loops were made, or None if none was.
        """
        guids = OrderedSet(node.guid for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry))
        unknown = [guid for guid in self.host_maps if guid not in guids]
        if unknown:
            raise ValueError(f"host_maps takes the GUIDs of maps, and no map has {unknown}")
        loops = 0
        host_maps = OrderedSet(self.host_maps)
        callbacks = helpers.callback_symbol_names(sdfg)
        for level in helpers.host_levels(sdfg):
            while (found := self.launching_map(level, host_maps, callbacks)) is not None:
                if len(found.map.params) > 1:
                    named = found.guid in host_maps
                    found, *inner = MapExpansion.apply_to(level, map_entry=found)
                    if named:
                        host_maps.update(entry.guid for entry in inner)
                body, _ = MapToForLoop.apply_to(level, map_entry=found)
                if InlineMultistateSDFG.can_be_applied_to(level, nested_sdfg=body):
                    InlineMultistateSDFG.apply_to(level, nested_sdfg=body)
                loops += 1
        if loops:
            sdfg.reset_cfg_list()
        return loops or None

    def launching_map(
        self, sdfg: SDFG, host_maps: OrderedSet[str], callbacks: OrderedSet[str]
    ) -> nodes.MapEntry | None:
        """A map of ``sdfg`` outside every other map that must become a loop."""
        for state in sdfg.states():
            for entry in state.scope_children()[None]:
                if not isinstance(entry, nodes.MapEntry):
                    continue
                body = state.scope_subgraph(entry, include_entry=False, include_exit=False)
                if any(
                    helpers.holds(
                        node, lambda n: helpers.is_callback_tasklet(n, callbacks) or helpers.is_device_wide_libnode(n)
                    )
                    for node in body.nodes()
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
                    and self.is_small(entry, sdfg)
                    and any(not self.is_small(inner, parent) for inner, parent in maps)
                ):
                    return entry
        return None

    def is_small(self, entry: nodes.MapEntry, sdfg: SDFG) -> bool:
        """The map has a constant number of iterations below ``small_map_size``."""
        iterations = entry.map.range.num_elements()
        if symbolic.issymbolic(iterations, sdfg.constants):
            return False
        return bool(symbolic.evaluate(iterations, sdfg.constants) < self.small_map_size)
