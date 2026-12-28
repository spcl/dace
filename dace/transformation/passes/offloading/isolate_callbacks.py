# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A callback into Python gets a state of its own."""

from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import properties
from dace.sdfg import SDFG, nodes
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading.launching_maps_to_loops import LaunchingMapsToLoops
from dace.transformation.transformation import explicit_cf_compatible


@properties.make_properties
@explicit_cf_compatible
class IsolateCallbacks(ppl.Pass):
    """Splits each state so that no callback shares it with a map, a library node or a nested SDFG. A copy between
    host and device then fits between the callback and the kernels.

    Raises ``NotImplementedError`` for a state that cannot be split around its callback."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> OrderedSet[type[ppl.Pass]]:
        return OrderedSet([LaunchingMapsToLoops])

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        :return: how many callbacks got a state of their own, or None if none did.
        """
        isolated = 0
        callbacks = helpers.callback_symbol_names(sdfg)
        pending = list(sdfg.states())
        while pending:
            state = pending.pop()
            pending += [inner for nested in helpers.host_level_nested_sdfgs(state) for inner in nested.sdfg.states()]
            top_level = state.scope_children()[None]
            callback = next((node for node in top_level if helpers.is_callback_tasklet(node, callbacks)), None)
            if callback is None or not any(
                isinstance(node, (nodes.EntryNode, nodes.LibraryNode, nodes.NestedSDFG)) for node in top_level
            ):
                continue
            if not xfh.isolate_nested_sdfg(state, callback, test_if_applicable=True):
                raise NotImplementedError(f"State {state} cannot be split around the callback {callback}")
            before, _, after = xfh.isolate_nested_sdfg(state, callback)
            pending += [before, after]
            isolated += 1
        return isolated or None
