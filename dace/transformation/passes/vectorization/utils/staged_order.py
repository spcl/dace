# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The order of the accesses of a state across a pass that gives them nodes of their own."""

from typing import NamedTuple

from dace import graphlib as nx
from dace import subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation.passes.vectorization.utils.errors import VectorizeUnsupported


class Access(NamedTuple):
    """One read or write of a container by an edge at one of its access nodes."""

    edge: MultiConnectorEdge[Memlet]
    writes: bool
    #: The nodes of the original state that made the access: code nodes, or the access node a copy starts from.
    runners: frozenset[nodes.Node]

    def subset(self, state: SDFGState) -> subsets.Subset | None:
        memlet = self.edge.data
        return memlet.get_dst_subset(self.edge, state) if self.writes else memlet.get_src_subset(self.edge, state)

    @property
    def first(self) -> nodes.Node:
        """What has to follow a node for the access to follow it. A copy runs from its source on."""
        return self.edge.src if isinstance(self.edge.dst, nodes.AccessNode) or self.writes else self.edge.dst

    @property
    def last(self) -> nodes.Node:
        """The node the access is done with."""
        return self.edge.dst if isinstance(self.edge.src, nodes.AccessNode) else self.edge.src


class StagedOrder:
    """Keeps the order of a flat state's accesses while a pass stages them.

    A tasklet reads and writes when it runs, so a path between two tasklets orders their accesses as well. Staged, the
    read is a load ahead of the tasklet and the write a store behind it, and the path holds neither: in
    ``T0 -> T1``, with ``T0`` storing ``a[i]`` and ``T1`` reading it from another access node, the load may run before
    the store. Take the object before the pass changes ``state``, and call :meth:`restore` after it."""

    def __init__(self, state: SDFGState) -> None:
        self.state = state
        self.original = set(state.nodes())
        self.names = self.outer_names()
        self.after: dict[nodes.Node, set[nodes.Node]] = {}
        if self.contested(self.accesses()):
            self.after = {node: nx.descendants(state.nx, node) for node in state.nodes()}

    def outer_names(self) -> dict[str, str]:
        """The connectors of the enclosing nested SDFG, by the outer container they are bound to."""
        nest, outer = self.state.sdfg.parent_nsdfg_node, self.state.sdfg.parent
        if nest is None or outer is None:
            return {}
        edges = [(e.dst_conn, e) for e in outer.in_edges(nest)] + [(e.src_conn, e) for e in outer.out_edges(nest)]
        return {conn: e.data.data for conn, e in edges if conn and e.data.data}

    def container(self, access: Access) -> str:
        node = access.edge.dst if access.writes else access.edge.src
        return self.names.get(node.data, node.data)

    def runners(self, edge: MultiConnectorEdge[Memlet], writes: bool) -> frozenset[nodes.Node]:
        """The original nodes behind ``edge``, found through the nodes the pass added."""
        found: set[nodes.Node] = set()
        pending, seen = [edge], set()
        while pending:
            step = pending.pop()
            end = step.src if writes else step.dst
            if end in self.original:
                copied = isinstance(end, nodes.AccessNode)
                found.add(end if writes or not copied else edge.src)
            elif end not in seen:
                seen.add(end)
                further = self.state.in_edges(end) if writes else self.state.out_edges(end)
                pending += [e for e in further if not e.data.is_empty()]
        return frozenset(found)

    def accesses(self) -> list[Access]:
        """The reads and writes of containers that were there before the pass."""
        held = {node.data for node in self.original if isinstance(node, nodes.AccessNode)}
        return [
            Access(edge, writes, self.runners(edge, writes))
            for edge in self.state.edges()
            if not edge.data.is_empty()
            for writes, end in ((False, edge.src), (True, edge.dst))
            if isinstance(end, nodes.AccessNode) and end.data in held
        ]

    def contested(self, accesses: list[Access]) -> set[str]:
        """The containers something writes and something else accesses."""
        counts: dict[str, int] = {}
        for access in accesses:
            counts[self.container(access)] = counts.get(self.container(access), 0) + 1
        return {name for name in (self.container(a) for a in accesses if a.writes) if counts[name] > 1}

    def restore(self) -> None:
        """Order the staged accesses as the nodes that made them were ordered, where they may touch the same element.

        :raises VectorizeUnsupported: Where one staged access serves nodes on both sides of the other."""
        if not self.after:
            return
        accesses = self.accesses()
        facts = SymbolResolver().facts_at(self.state)
        for name in sorted(self.contested(accesses)):
            group = [access for access in accesses if self.container(access) == name]
            for one in group:
                for other in group:
                    if one is other or not (one.writes or other.writes) or not self.ran_before(one, other):
                        continue
                    if one.last is other.first or nx.has_path(self.state.nx, one.last, other.first):
                        continue
                    if self.may_meet(one, other, facts):
                        self.order(one, other)

    def ran_before(self, one: Access, other: Access) -> bool:
        return any(b in self.after[a] for a in one.runners for b in other.runners if a is not b)

    def may_meet(self, one: Access, other: Access, facts: symbolic.Facts) -> bool:
        ends = [a.edge.dst.data if a.writes else a.edge.src.data for a in (one, other)]
        if ends[0] != ends[1]:
            return True  # two connectors of one container
        a, b = one.subset(self.state), other.subset(self.state)
        return a is None or b is None or subsets.intersects(a, b, facts) is not symbolic.Truth.FALSE

    def order(self, one: Access, other: Access) -> None:
        """An ordering edge from the access node ``one`` ends in to where ``other`` starts: the access node it reads, or
        for a write the code that computes the value. A tile node takes no such edge, it counts its operands."""
        done = one.last
        if not isinstance(done, nodes.AccessNode) and done not in self.original:
            done = one.edge.dst if one.writes else next(iter(self.state.successors(done)))
        if other.writes:
            starts = sorted((n for n in other.runners if isinstance(n, nodes.CodeNode)), key=self.state.node_id)
        else:
            starts = [self.own_source(other)]
        if not starts or any(nx.has_path(self.state.nx, start, done) for start in starts):
            nest = self.state.sdfg.parent_nsdfg_node
            entry = self.state.sdfg.parent.entry_node(nest) if nest is not None else None
            raise VectorizeUnsupported(
                f"{self.state.sdfg.name}.{self.state.label}: no order of the staged accesses {one.edge.data} and "
                f"{other.edge.data} keeps the one of the nodes that made them",
                maps=(entry.map.label,) if isinstance(entry, nodes.MapEntry) else (),
            )
        for start in starts:
            self.state.add_order(done, start)

    def own_source(self, read: Access) -> nodes.AccessNode:
        """The access node of ``read``, a fresh one behind it if other reads share it."""
        # The edge may have moved to a node of its own for an earlier pair
        (edge,) = [e for e in self.state.in_edges(read.edge.dst) if e.data is read.edge.data]
        node = edge.src
        if self.state.out_degree(node) == 1:
            return node
        fresh = self.state.add_access(node.data)
        self.state.remove_edge(edge)
        self.state.add_edge(fresh, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        if self.state.in_degree(node) > 0:
            self.state.add_order(node, fresh)
        return fresh
