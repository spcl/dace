# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which nodes of a state must stay ordered: the data each node accesses, and the conflicts a removal unorders."""

from collections.abc import Callable, Sequence

from dace import Memlet, data
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState

#: Stands in an access set for every container that may alias another; no container can have this name
ALIASED = "may alias"


def may_alias(desc: data.Data) -> bool:
    """Whether another container's name may reach the elements of ``desc``."""
    return desc.may_alias or isinstance(desc, data.Reference)


class StateFacts:
    """What the decisions in one state read and no drop, reroute or split changes: the data each view aliases and each node's accesses."""

    def __init__(self, state: SDFGState) -> None:
        self.state = state
        self.roots = viewed_data(state)
        self._accesses: dict[nodes.Node, tuple[set[str], set[str]] | None] = {}

    def accesses(self, node: nodes.Node) -> tuple[set[str], set[str]] | None:
        if node not in self._accesses:
            self._accesses[node] = accesses(self.state, node, self.roots)
        return self._accesses[node]


def crosses_scopes_whole(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether the memlet path of ``edge`` reaches its two ends: a scope that is being taken apart has edges that stop
    at its entry or exit, and :meth:`SDFGState.memlet_path` raises for them."""
    inward, outward = edge, edge
    while isinstance(inward.src, (nodes.EntryNode, nodes.ExitNode)):
        conn = (inward.src_conn or "").replace("OUT_", "IN_", 1)
        inward = next((e for e in state.in_edges(inward.src) if conn and e.dst_conn == conn), None)
        if inward is None:
            return False
    while isinstance(outward.dst, (nodes.EntryNode, nodes.ExitNode)):
        if outward.dst_conn and not outward.dst_conn.startswith("IN_"):
            break  # a range connector ends the path
        conn = (outward.dst_conn or "").replace("IN_", "OUT_", 1)
        outward = next((e for e in state.out_edges(outward.dst) if conn and e.src_conn == conn), None)
        if outward is None:
            return False
    return True


def viewed_data(state: SDFGState) -> dict[str, str | None]:
    """The data each view of ``state`` aliases, by name; ``None`` where the chain does not resolve."""
    views = [n for n in state.data_nodes() if isinstance(state.sdfg.arrays.get(n.data), data.View)]
    # One chain leads through several views: a path that ends early in any leaves them all unknown
    edges = [e for n in views for e in state.all_edges(n) if not e.data.is_empty()]
    if not all(crosses_scopes_whole(state, e) for e in edges):
        return dict.fromkeys((n.data for n in views), None)
    roots: dict[str, str | None] = {}
    for node in views:
        root = sdutil.get_last_view_node(state, node)
        roots[node.data] = root.data if root is not None else None
    return roots


def stored_beyond(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> list[str | None]:
    """The data that ``edge``, which enters a scope exit, is stored to outside; ``None`` for a path that does not reach
    an access node, as in a scope that is being taken apart."""
    if not isinstance(edge.dst, nodes.ExitNode):
        return [edge.dst.data if isinstance(edge.dst, nodes.AccessNode) else None]
    conn = (edge.dst_conn or "").replace("IN_", "OUT_", 1)
    beyond = [e for e in state.out_edges(edge.dst) if conn and e.src_conn == conn]
    return [name for e in beyond for name in stored_beyond(state, e)] or [None]


def read_beyond(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> str | None:
    """The data that ``edge``, which may leave a scope entry, is read from outside; ``None`` for a path that does not
    reach an access node, as in a scope that is being taken apart."""
    while isinstance(edge.src, nodes.EntryNode):
        conn = (edge.src_conn or "").replace("OUT_", "IN_", 1)
        beyond = [e for e in state.in_edges(edge.src) if conn and e.dst_conn == conn]
        if len(beyond) != 1:
            return None
        edge = beyond[0]
    return edge.src.data if isinstance(edge.src, nodes.AccessNode) else None


def accesses(state: SDFGState, node: nodes.Node, roots: dict[str, str | None]) -> tuple[set[str], set[str]] | None:
    """``(touched, written)`` data of ``node``, views resolved to what they alias and :data:`ALIASED` added for a container that may alias another; ``None`` where a view does not resolve, the node accesses a ``Reference``, which may point to any container, or has an ordered side effect, which no data shows."""
    if isinstance(node, nodes.CodeNode) and node.has_side_effects(state.sdfg):
        return None
    if isinstance(node, nodes.AccessNode):
        carrying = [e for e in state.all_edges(node) if not e.data.is_empty()]
        if carrying and roots.get(node.data, node.data) is None:
            return None
        binding = sdutil.get_view_edge(state, node) if node.data in roots else None
        names = [node.data] if carrying else []
        # A copy into the node runs there: the node reads the copy's source too, outside of a scope entry as well
        read = [
            read_beyond(state, e)
            for e in carrying
            if e.dst is node and e is not binding and isinstance(e.src, (nodes.AccessNode, nodes.EntryNode))
        ]
        if None in read:
            return None
        names += read
        written = [node.data] if any(e.dst is node and e is not binding for e in carrying) else []
        # A copy out of the node may run as soon as the node is there: it writes the container its path ends in, behind a
        # scope exit too (azimint_hist's ``_wcr_priv -(+)-> MapExit -> e`` adds to the ``e[i]`` a plain store of the
        # body wrote). Counted at its destination alone, it would pass for ordered by any path to that node, though
        # another writer led there (gmres' rotation: ``_Add_ -> R <- t``)
        leaving = [
            e
            for e in carrying
            if e.src is node
            and e is not binding
            and (
                isinstance(e.dst, nodes.ExitNode)
                or (
                    isinstance(e.dst, nodes.AccessNode)
                    and not (e.dst.data in roots and sdutil.get_view_edge(state, e.dst) is e)
                )
            )
        ]
        stored = [name for e in leaving for name in stored_beyond(state, e)]
        if None in stored:
            return None
        names += stored
        written += stored
    else:
        names = [e.data.data for e in state.all_edges(node) if not e.data.is_empty()]
        writes = [] if isinstance(node, nodes.EntryNode) else state.out_edges(node)
        written = [e.data.data for e in writes if not e.data.is_empty()]
    resolved = {name: roots.get(name, name) for name in names}
    if None in resolved.values():
        return None
    touched, stored = set(resolved.values()), {resolved[name] for name in written}
    for found in (touched, stored):
        descs = [state.sdfg.arrays.get(name) for name in found]
        if any(isinstance(desc, data.Reference) for desc in descs):
            return None
        if any(desc is not None and may_alias(desc) for desc in descs):
            found.add(ALIASED)
    return touched, stored


def conflict(left: tuple[set[str], set[str]] | None, right: tuple[set[str], set[str]] | None) -> bool:
    """Whether two ``(touched, written)`` access sets must stay ordered: one writes what the other touches."""
    if left is None or right is None:
        return True
    return bool(left[1] & right[0] or right[1] & left[0])


def closure(starts: Sequence[nodes.Node], step: Callable[[nodes.Node], list[nodes.Node]]) -> set[nodes.Node]:
    """``starts`` and every node repeated ``step`` leads to."""
    seen, stack = set(starts), list(starts)
    while stack:
        for node in step(stack.pop()):
            if node not in seen:
                seen.add(node)
                stack.append(node)
    return seen


def successors_first(state: SDFGState) -> list[nodes.Node]:
    """The nodes of ``state``, each after all its successors."""
    order: list[nodes.Node] = []
    seen: set[nodes.Node] = set()
    for root in state.nodes():
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(state.successors(root)))]
        while stack:
            node, following = stack[-1]
            for succ in following:
                if succ not in seen:
                    seen.add(succ)
                    stack.append((succ, iter(state.successors(succ))))
                    break
            else:
                stack.pop()
                order.append(node)
    return order


class ConflictMasks:
    """The nodes a node's accesses conflict with, as a bitset over the nodes added so far."""

    def __init__(self) -> None:
        self.touching: dict[str, int] = {}
        self.writing: dict[str, int] = {}
        self.unknown = 0
        self.all = 0

    def add(self, bit: int, access: tuple[set[str], set[str]] | None) -> None:
        self.all |= bit
        if access is None:
            self.unknown |= bit
            return
        for name in access[0]:
            self.touching[name] = self.touching.get(name, 0) | bit
        for name in access[1]:
            self.writing[name] = self.writing.get(name, 0) | bit

    def of(self, access: tuple[set[str], set[str]] | None) -> int:
        """The nodes :func:`conflict` holds for."""
        if access is None:
            return self.all
        found = self.unknown
        for name in access[0]:
            found |= self.writing.get(name, 0)
        for name in access[1]:
            found |= self.touching.get(name, 0)
        return found


def orders_a_removal_loses(
    state: SDFGState, gone: set[nodes.Node], pairs: Sequence[tuple[nodes.Node, nodes.Node]]
) -> list[tuple[nodes.Node, nodes.Node]]:
    """The ``pairs`` that must become edges when ``gone`` leaves ``state``: a node at or before the first conflicts with
    one at or after the second, and only the ``gone`` nodes order the two. The two need not touch the conflicting data
    themselves: in ``write X -> gone -> b -> read X`` the edge ``write X -> b`` keeps the order."""
    before = closure([first for first, _ in pairs], state.predecessors) - gone
    after = closure([second for _, second in pairs], state.successors) - gone
    if len(before) == len(after) == 1:
        return []  # nothing further out: the two alone, which the caller compared
    facts = StateFacts(state)

    def runs(node: nodes.Node) -> bool:
        """Whether ``node`` does work of its own. An access node stands for the code nodes that write and read it, which
        are compared themselves, unless a copy runs there."""
        if not isinstance(node, nodes.AccessNode):
            return True
        ends = [e.src if e.dst is node else e.dst for e in state.all_edges(node) if not e.data.is_empty()]
        return any(end not in gone and not isinstance(end, nodes.CodeNode) for end in ends)

    def access(node: nodes.Node) -> tuple[set[str], set[str]] | None:
        found = facts.accesses(node)
        if found is None:
            return None
        # A removal in progress may have dropped the descriptor already
        descs = [state.sdfg.arrays.get(name) for name in found[0] - {ALIASED}]
        return None if any(desc is None or may_alias(desc) for desc in descs) else found

    order = successors_first(state)
    bit = {node: 1 << i for i, node in enumerate(order)}
    masks = ConflictMasks()
    for node in after:
        if runs(node):
            masks.add(bit[node], access(node))
    # What each node reaches: at all, and by nodes that stay
    reached: dict[nodes.Node, int] = {}
    still: dict[nodes.Node, int] = {}
    for node in order:
        reached[node] = still[node] = 0
        for succ in state.successors(node):
            reached[node] |= bit[succ] | reached.get(succ, 0)
            if succ not in gone:
                still[node] |= bit[succ] | still.get(succ, 0)
    # What each node, or one before it, must stay ahead of and no path of nodes that stay orders
    lost: dict[nodes.Node, int] = {}
    for node in reversed(order):
        lost[node] = 0
        for pred in state.predecessors(node):
            lost[node] |= lost.get(pred, 0)
        if node in before and runs(node):
            unordered = reached[node] & ~still[node] & masks.all
            if unordered:
                lost[node] |= unordered & masks.of(access(node))
    return [(first, second) for first, second in pairs if lost[first] & (reached[second] | bit[second])]
