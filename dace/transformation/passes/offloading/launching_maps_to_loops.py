# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Maps that launch kernels or call back into Python run on the host, as loops."""

from collections.abc import Sequence
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import properties
from dace.sdfg import SDFG, nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapExpansion, MapToForLoop
from dace.transformation.interstate import InlineMultistateSDFG
from dace.transformation.transformation import explicit_cf_compatible


@properties.make_properties
@explicit_cf_compatible
class LaunchingMapsToLoops(ppl.Pass):
    """Turns each map outside every other map into a loop if it is named, holds a callback, or holds a library call that
    only the host can issue. The maps and calls in its body are then outside every map, and each map left there can be a
    kernel."""

    labels = properties.ListProperty(element_type=str, default=[], desc="Labels of maps that become loops.")

    def __init__(self, labels: Sequence[str] = ()) -> None:
        super().__init__()
        if isinstance(labels, str) or not all(isinstance(label, str) for label in labels):
            raise TypeError(f"expected a list of map labels, got {labels!r}")
        self.labels = list(labels)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        :return: how many loops were made, or None if none was.
        """
        loops = 0
        labels = OrderedSet(self.labels)
        callbacks = helpers.callback_symbol_names(sdfg)
        pending = [sdfg]
        while pending:
            level = pending.pop()
            while (found := launching_map(level, labels, callbacks)) is not None:
                if len(found.map.params) > 1:
                    named = found.map.label in labels
                    found, *inner = MapExpansion.apply_to(level, map_entry=found)
                    if named:
                        labels.update(entry.map.label for entry in inner)
                body, _ = MapToForLoop.apply_to(level, map_entry=found)
                if InlineMultistateSDFG.can_be_applied_to(level, nested_sdfg=body):
                    InlineMultistateSDFG.apply_to(level, nested_sdfg=body)
                loops += 1
            pending += [node.sdfg for state in level.states() for node in helpers.host_level_nested_sdfgs(state)]
        if loops:
            sdfg.reset_cfg_list()
        return loops or None


def launching_map(sdfg: SDFG, labels: OrderedSet[str], callbacks: OrderedSet[str]) -> nodes.MapEntry | None:
    """A map of ``sdfg`` outside every other map that must become a loop."""
    for state in sdfg.states():
        for node in state.scope_children()[None]:
            if isinstance(node, nodes.MapEntry) and (
                node.map.label in labels
                or helpers.scope_holds_callback(state, node, callbacks)
                or any(helpers.holds(inner, helpers.is_device_wide_libnode) for inner in state.scope_subgraph(node))
            ):
                return node
    return None
