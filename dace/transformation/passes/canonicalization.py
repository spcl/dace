# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Passes that bring SDFGs into a canonical form, on which other passes can rely."""

from typing import Any

from dace import SDFG, SDFGState, data, properties
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl


@properties.make_properties
@transformation.explicit_cf_compatible
class SeparateRefsets(ppl.Pass):
    """
    Moves reference sets, and everything they depend on, into a state before the uses of the reference.

    Afterwards, no state sets a reference and uses its new target, with three exceptions: sets in scopes (e.g., maps),
    because a state cannot be split there, references that view a part of a structure, and uses that cannot be separated
    from the set, e.g., because they also use the view from which the reference is set.

    The pass is not necessary to generate correct code. It is not a part of simplification, which would fuse the states
    again.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.Nodes | ppl.Modifies.Edges)

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> set[str] | None:
        """
        Separates the reference sets of an SDFG, not including its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :return: The names of the references whose sets were moved, or None if nothing changed.
        """
        result: set[str] = set()
        states = list(sdfg.states())
        while states:
            state = states.pop()
            node = self._find_separable_set(state)
            if node is None:
                continue
            result.add(node.data)
            # Both states may contain more sets, e.g., if the reference is set to the target of another reference
            states.append(helpers.state_fission(SubgraphView(state, [node])))
            states.append(state)
        return result or None

    def report(self, pass_retval: set[str]) -> str:
        return f"Separated the sets of {len(pass_retval)} references from their uses: {pass_retval}."

    def _find_separable_set(self, state: SDFGState) -> nodes.AccessNode | None:
        """Returns an access node that sets a reference and can be moved to a state before its uses, if there is one."""
        for node in state.data_nodes():
            if "set" not in node.in_connectors or not isinstance(node.desc(state.sdfg), data.Reference):
                continue
            if "views" in node.out_connectors or state.entry_node(node) is not None:
                continue
            moved_nodes, shared_nodes = helpers.nodes_before_state_fission(SubgraphView(state, [node]))
            if any(use not in moved_nodes and use not in shared_nodes for use in state.successors(node)):
                return node
        return None
