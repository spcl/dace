# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Split a state in two at a top-level map, so that a node can be placed between the two halves."""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl


def dataflow_reach(state: SDFGState, start: nodes.Node, forward: bool) -> OrderedSet[nodes.Node]:
    """Every node of ``state`` that the data flow reaches from ``start`` (``forward``) or that reaches it."""
    seen: OrderedSet[nodes.Node] = OrderedSet()
    pending = [start]
    while pending:
        node = pending.pop()
        for edge in state.out_edges(node) if forward else state.in_edges(node):
            other = edge.dst if forward else edge.src
            if other not in seen:
                seen.add(other)
                pending.append(other)
    return seen


class SplitStateAtMap(ppl.Pass):
    """Split ``state`` in two at the top-level map ``entry``. With ``after`` the map and what it needs go first, into
    a new state before ``state``, so a node can follow the map; without it, what neither is nor needs the map goes
    first, so a node can precede the map. An access node on the cut is in both states, so each state keeps its own
    reads and writes of the container. The pass returns the state that holds the map.

    :param state: The state to split.
    :param entry: A map entry that is top-level in ``state``.
    :param after: Which half goes first.
    """

    CATEGORY: str = "Restructuring"

    def __init__(self, state: SDFGState, entry: nodes.MapEntry, after: bool) -> None:
        super().__init__()
        self.state = state
        self.entry = entry
        self.after = after

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.Edges | ppl.Modifies.Nodes | ppl.Modifies.AccessNodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def first_part(self) -> OrderedSet[nodes.Node]:
        """The nodes that go into the first state."""
        state, entry = self.state, self.entry
        scope = OrderedSet(state.scope_subgraph(entry, include_entry=True, include_exit=True).nodes())
        if self.after:
            return scope | dataflow_reach(state, entry, False)
        return OrderedSet(state.nodes()) - scope - dataflow_reach(state, state.exit_node(entry), True)

    def refusal(self) -> str | None:
        """Why the state cannot split here, or ``None``; nothing changes."""
        state, entry = self.state, self.entry
        if entry not in state.nodes() or state.entry_node(entry) is not None:
            return f"{entry.map.label} is no top-level map of {state.label}."
        first = self.first_part()
        for edge in state.edges():
            if edge.src in first and edge.dst not in first:
                if not isinstance(edge.src, nodes.AccessNode) and not isinstance(edge.dst, nodes.AccessNode):
                    return (
                        f"{state.label} cannot split at {entry.map.label}: {edge.src} and {edge.dst} are ordered "
                        "with no container between them."
                    )
        return None

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> SDFGState:
        """:raises ValueError: The state cannot split at the map (:meth:`refusal`)."""
        why = self.refusal()
        if why is not None:
            raise ValueError(f"SplitStateAtMap: {why}")
        state = self.state
        first = self.first_part()
        head = state.parent_graph.add_state_before(state, label=f"{state.label}_head")
        inside = [e for e in state.edges() if e.src in first and e.dst in first]
        cut = [e for e in state.edges() if e.src in first and e.dst not in first]
        twins: dict[nodes.Node, nodes.AccessNode] = {}
        for node in [n for n in state.nodes() if n in first]:
            state.remove_node(node)
            head.add_node(node)
        for edge in inside:
            head.add_edge(edge.src, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        for edge in cut:
            if isinstance(edge.src, nodes.AccessNode):  # the second state reads the container again
                twin = twins.setdefault(edge.src, state.add_access(edge.src.data))
                state.add_edge(twin, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            else:  # the first state writes the container into an access node of its own
                twin = twins.setdefault(edge.dst, head.add_access(edge.dst.data))
                head.add_edge(edge.src, edge.src_conn, twin, edge.dst_conn, edge.data)
        for part in (head, state):  # an access node whose edges all went to the other part
            for node in [n for n in part.nodes() if isinstance(n, nodes.AccessNode) and part.degree(n) == 0]:
                part.remove_node(node)
        return head if self.after else state
