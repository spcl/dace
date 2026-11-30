# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Index-set join, the inverse of index-set splitting: two sibling Maps over adjacent ranges ``[a, m)`` and ``[m, b)``
whose bodies agree once the second is shifted onto the first become one Map over ``[a, b)``.

A kernel blocked by hand into whole blocks plus a remainder (``for blk in range(n // B)`` over ``B`` points, then the
leftover ``n - B * (n // B)`` points once more) leaves, once its block nest is untiled, one Map over the whole blocks
and one over the remainder with the same body; joined, the form shows one parallel loop over all points.

Proof obligations, each checked before anything is rewritten:

* both Maps open in the same scope of one state and no path joins them, so they run concurrently and their order is
  free;
* they agree on every dimension but one, ``d``, which both walk with unit step;
* with ``delta`` the shift that puts the second range right after the end of the first, the second body is the first
  body with its ``d`` iterator advanced by ``delta`` -- node for node, edge for edge, memlet for memlet, data that
  lives only in a body renamed consistently;
* both ranges provably have a length ``>= 0``, so ``[a, m)`` and ``[m, b)`` are exactly the two pieces of
  ``[a, b)``.
"""

import dataclasses
from typing import Any

import sympy

from dace import SDFG, properties, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf

#: Prefix of the canonical iterator names two bodies are compared under.
JOIN_ITERATOR_PREFIX = "join_q"


def rebound(expr: Any, names: dict[str, sympy.Expr]) -> sympy.Expr:
    """``expr`` with every free symbol named in ``names`` replaced by its value, simplified."""
    parsed = symbolic.pystr_to_symbolic(str(expr))
    if not isinstance(parsed, sympy.Basic):
        return parsed
    replacements = {s: names[str(s)] for s in parsed.free_symbols if str(s) in names}
    return symbolic.simplify(parsed.subs(replacements, simultaneous=True)) if replacements else parsed


def same_value(a: Any, b: Any) -> bool:
    """Whether ``a - b`` simplifies to the number 0."""
    difference = symbolic.simplify(symbolic.pystr_to_symbolic(str(a)) - symbolic.pystr_to_symbolic(str(b)))
    return isinstance(difference, sympy.Basic) and bool(difference.is_number) and difference == 0


def range_texts(rng: subsets.Subset | None, names: dict[str, sympy.Expr]) -> tuple[str, ...] | None:
    """Every bound of ``rng`` rebound through ``names``, as text; ``None`` for no subset."""
    if rng is None:
        return None
    bounds = rng.ndrange() if isinstance(rng, subsets.Range) else [(i, i, 1) for i in rng.indices]
    return tuple(str(rebound(bound, names)) for triple in bounds for bound in triple)


@dataclasses.dataclass
class BodyMatch:
    """A correspondence under construction between the scope of ``low`` and that of ``high``: ``names_low`` /
    ``names_high`` bind each side's Map iterators to shared canonical ones (``low``'s joined iterator advanced by
    the shift), ``local`` pairs the containers private to each body."""

    state: SDFGState
    low: nodes.MapEntry
    high: nodes.MapEntry
    names_low: dict[str, sympy.Expr]
    names_high: dict[str, sympy.Expr]
    private_low: frozenset[str]
    private_high: frozenset[str]
    pairs: dict[nodes.Node, nodes.Node] = dataclasses.field(default_factory=dict)
    local: dict[str, str] = dataclasses.field(default_factory=dict)
    next_iterator: int = 0

    def container_agrees(self, name_low: str | None, name_high: str | None) -> bool:
        """Whether two containers correspond: the same one outside the bodies, or two private ones paired once."""
        if name_low is None or name_high is None:
            return name_low is name_high
        if (name_low in self.private_low) != (name_high in self.private_high):
            return False
        if name_low not in self.private_low:
            return name_low == name_high
        if name_low in self.local:
            return self.local[name_low] == name_high
        if name_high in self.local.values():
            return False
        arrays = self.state.sdfg.arrays
        low_desc, high_desc = arrays[name_low], arrays[name_high]
        if type(low_desc) is not type(high_desc) or low_desc.dtype != high_desc.dtype:
            return False
        if low_desc.storage != high_desc.storage or len(low_desc.shape) != len(high_desc.shape):
            return False
        if not all(same_value(a, b) for a, b in zip(low_desc.shape, high_desc.shape)):
            return False
        self.local[name_low] = name_high
        return True

    def memlets_agree(self, low: Memlet, high: Memlet) -> bool:
        """Whether two memlets of corresponding edges move the same elements of corresponding containers."""
        if low.is_empty() or high.is_empty():
            return low.is_empty() and high.is_empty()
        if not self.container_agrees(low.data, high.data):
            return False
        if str(low.wcr) != str(high.wcr) or low.dynamic != high.dynamic:
            return False
        for low_subset, high_subset in ((low.subset, high.subset), (low.other_subset, high.other_subset)):
            if (low_subset is None) != (high_subset is None):
                return False
            if low_subset is None:
                continue
            low_texts = range_texts(low_subset, self.names_low)
            high_texts = range_texts(high_subset, self.names_high)
            if low_texts is None or high_texts is None or len(low_texts) != len(high_texts):
                return False
            if not all(a == b or same_value(a, b) for a, b in zip(low_texts, high_texts)):
                return False
        return True

    def nodes_agree(self, low: nodes.Node, high: nodes.Node) -> bool:
        """Whether two nodes in corresponding places do the same thing; binds the iterators of inner Maps."""
        if type(low) is not type(high):
            return False
        if isinstance(low, nodes.AccessNode):
            return self.container_agrees(low.data, high.data)
        if isinstance(low, nodes.Tasklet):
            iterators = set(self.names_low) | set(self.names_high)
            return (
                low.language == high.language
                and low.code.as_string == high.code.as_string
                and set(low.in_connectors) == set(high.in_connectors)
                and set(low.out_connectors) == set(high.out_connectors)
                and not {str(s) for s in low.free_symbols} & iterators
                and not {str(s) for s in high.free_symbols} & iterators
            )
        if isinstance(low, nodes.MapEntry):
            if low is self.low:
                return high is self.high
            return range_texts(low.map.range, self.names_low) == range_texts(high.map.range, self.names_high)
        if isinstance(low, nodes.MapExit):
            return self.pairs.get(self.state.entry_node(low)) is self.state.entry_node(high)
        # Nested SDFGs, library nodes and the like are not compared.
        return False

    def pair(self, low: nodes.Node, high: nodes.Node) -> bool:
        """Record ``low`` and ``high`` as corresponding, an inner Map's entry and exit together, its iterators bound
        to fresh canonical ones before any memlet inside it is compared; ``False`` on a conflict."""
        if low in self.pairs or high in self.pairs.values():
            return self.pairs.get(low) is high
        if type(low) is not type(high):
            return False
        self.pairs[low] = high
        if isinstance(low, (nodes.MapEntry, nodes.MapExit)):
            if isinstance(low, nodes.MapEntry):
                low_entry, high_entry = low, high
            else:
                # The scope an exit closes; ``entry_node`` of an entry would be the scope around it
                low_entry, high_entry = self.state.entry_node(low), self.state.entry_node(high)
            if isinstance(low, nodes.MapExit):
                if low_entry in self.pairs or high_entry in self.pairs.values():
                    return self.pairs.get(low_entry) is high_entry
                self.pairs[low_entry] = high_entry
            else:
                self.pairs[self.state.exit_node(low)] = self.state.exit_node(high)
            if len(low_entry.map.params) != len(high_entry.map.params):
                return False
            if low_entry.map.schedule != high_entry.map.schedule:
                return False
            for low_name, high_name in zip(low_entry.map.params, high_entry.map.params):
                canonical = symbolic.pystr_to_symbolic(f"{JOIN_ITERATOR_PREFIX}_inner{self.next_iterator}")
                self.next_iterator += 1
                self.names_low[low_name] = canonical
                self.names_high[high_name] = canonical
        return True

    def edge_key(self, edge: MultiConnectorEdge[Memlet], node: nodes.Node, outgoing: bool) -> tuple:
        """What tells ``edge`` apart among the edges of ``node`` without the names private to one body: its own
        connector (a scope node's by the container through it), the far end's connector and node type."""
        far = edge.dst if outgoing else edge.src
        own_conn, far_conn = (edge.src_conn, edge.dst_conn) if outgoing else (edge.dst_conn, edge.src_conn)
        container = edge.data.data
        if container in self.private_low or container in self.private_high:
            container = "<private>"
        if isinstance(node, (nodes.EntryNode, nodes.ExitNode)):
            own_conn = None
        if isinstance(far, (nodes.EntryNode, nodes.ExitNode)):
            far_conn = None
        return (own_conn, far_conn, type(far).__name__, container, edge.data.is_empty())

    def boundary_agrees(self) -> bool:
        """Whether both Maps read the same outside containers and write the same ones alike, one edge each (the
        propagated subsets aside: the join propagates them anew)."""
        state = self.state
        sides = []
        for entry in (self.low, self.high):
            reads = [e.data.data for e in state.in_edges(entry) if not e.data.is_empty()]
            writes = [
                (e.data.data, str(e.data.wcr)) for e in state.out_edges(state.exit_node(entry)) if not e.data.is_empty()
            ]
            if len(set(reads)) != len(reads) or len(set(writes)) != len(writes):
                return False
            sides.append((set(reads), set(writes)))
        return sides[0] == sides[1]

    def connectors_agree(self, low: MultiConnectorEdge[Memlet], high: MultiConnectorEdge[Memlet]) -> bool:
        """Whether two edges leave and enter by the same connectors, a scope node's named after its container."""
        same_src = isinstance(low.src, (nodes.EntryNode, nodes.ExitNode)) or low.src_conn == high.src_conn
        same_dst = isinstance(low.dst, (nodes.EntryNode, nodes.ExitNode)) or low.dst_conn == high.dst_conn
        return same_src and same_dst

    def edge_image(
        self, edge: MultiConnectorEdge[Memlet], candidates: list[MultiConnectorEdge[Memlet]]
    ) -> MultiConnectorEdge[Memlet] | None:
        """The edge among ``candidates`` that ``edge`` corresponds to under the node pairs, or ``None``; a private
        container pairing a rejected candidate made is undone."""
        for candidate in candidates:
            if candidate.src is not self.pairs.get(edge.src) or candidate.dst is not self.pairs.get(edge.dst):
                continue
            if not self.connectors_agree(edge, candidate):
                continue
            saved = dict(self.local)
            if self.memlets_agree(edge.data, candidate.data):
                return candidate
            self.local = saved
        return None

    def discover(self, scope_low: set[nodes.Node], scope_high: set[nodes.Node]) -> bool:
        """Pair the nodes of the two scopes, walking out from the Maps along edges whose key is unique at their node;
        ``False`` at a difference the walk sees."""
        state = self.state
        low_exit = state.exit_node(self.low)
        self.pairs[self.low] = self.high
        self.pairs[low_exit] = state.exit_node(self.high)
        work = [(self.low, self.high), (low_exit, self.pairs[low_exit])]
        visited: set[nodes.Node] = set()
        while work:
            low, high = work.pop(0)
            if low in visited:
                continue
            visited.add(low)
            if not self.nodes_agree(low, high):
                return False
            for outgoing in (True, False):
                low_edges = state.out_edges(low) if outgoing else state.in_edges(low)
                high_edges = state.out_edges(high) if outgoing else state.in_edges(high)
                low_edges = [e for e in low_edges if (e.dst if outgoing else e.src) in scope_low]
                high_edges = [e for e in high_edges if (e.dst if outgoing else e.src) in scope_high]
                low_keys = [self.edge_key(e, low, outgoing) for e in low_edges]
                high_keys = [self.edge_key(e, high, outgoing) for e in high_edges]
                if sorted(map(str, low_keys)) != sorted(map(str, high_keys)):
                    return False
                for key, low_edge in zip(low_keys, low_edges):
                    if low_keys.count(key) > 1:
                        # Ambiguous here; the far node is reached along another edge, and every edge is checked last
                        continue
                    high_edge = high_edges[high_keys.index(key)]
                    far_low = low_edge.dst if outgoing else low_edge.src
                    far_high = high_edge.dst if outgoing else high_edge.src
                    if not self.memlets_agree(low_edge.data, high_edge.data) or not self.pair(far_low, far_high):
                        return False
                    if far_low not in visited:
                        work.append((far_low, far_high))
        return True

    def match(self) -> bool:
        """Whether the two scopes are the same graph under one node pairing, edge for edge and memlet for memlet."""
        state = self.state
        scope_low = set(state.scope_subgraph(self.low).nodes())
        scope_high = set(state.scope_subgraph(self.high).nodes())
        if len(scope_low) != len(scope_high) or not self.boundary_agrees():
            return False
        if not self.discover(scope_low, scope_high) or set(self.pairs) != scope_low:
            return False
        for low in scope_low:
            if not self.nodes_agree(low, self.pairs[low]):
                return False
            low_edges = [e for e in state.out_edges(low) if e.dst in scope_low]
            high_edges = [e for e in state.out_edges(self.pairs[low]) if e.dst in scope_high]
            if len(low_edges) != len(high_edges):
                return False
            for edge in low_edges:
                image = self.edge_image(edge, high_edges)
                if image is None:
                    return False
                high_edges.remove(image)
        return True


def private_containers(state: SDFGState, entry: nodes.MapEntry, referenced_elsewhere: set[str]) -> frozenset[str]:
    """The transients accessed in the scope of ``entry`` and nowhere else in the SDFG."""
    sdfg = state.sdfg
    inside = {n.data for n in state.scope_subgraph(entry).nodes() if isinstance(n, nodes.AccessNode)}
    return frozenset(name for name in inside if sdfg.arrays[name].transient and name not in referenced_elsewhere)


def referenced_outside(sdfg: SDFG, state: SDFGState, scopes: set[nodes.Node]) -> set[str]:
    """Containers referenced anywhere in ``sdfg`` (nested SDFGs' own containers aside) outside the nodes ``scopes``."""
    names: set[str] = set()
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, SDFGState):
            for node in block.nodes():
                if isinstance(node, nodes.AccessNode) and (block is not state or node not in scopes):
                    names.add(node.data)
    for edge in sdfg.all_interstate_edges():
        names |= edge.data.free_symbols
    for region in sdfg.all_control_flow_regions():
        names |= region.used_symbols(all_symbols=True, with_contents=False)
    return names


@dataclasses.dataclass(frozen=True)
class Join:
    """``low`` keeps its body and widens dimension ``dim`` to end at ``stop`` (inclusive); ``high`` goes."""

    low: nodes.MapEntry
    high: nodes.MapEntry
    dim: int
    stop: sympy.Expr


def differing_dimension(low: nodes.MapEntry, high: nodes.MapEntry) -> int | None:
    """The one dimension where the ranges of ``low`` and ``high`` differ, both with unit step; else ``None``."""
    if len(low.map.params) != len(high.map.params) or low.map.schedule != high.map.schedule:
        return None
    differing = [
        d
        for d, (a, b) in enumerate(zip(low.map.range.ranges, high.map.range.ranges))
        if not all(x == y or same_value(x, y) for x, y in zip(a, b))
    ]
    if len(differing) != 1:
        return None
    dim = differing[0]
    if not (same_value(low.map.range.ranges[dim][2], 1) and same_value(high.map.range.ranges[dim][2], 1)):
        return None
    return dim


def try_join(sdfg: SDFG, state: SDFGState, low: nodes.MapEntry, high: nodes.MapEntry) -> Join | None:
    """The join of ``high`` onto the end of ``low``, if every proof obligation of the module holds."""
    dim = differing_dimension(low, high)
    if dim is None:
        return None
    low_begin, low_end, _ = low.map.range.ranges[dim]
    high_begin, high_end, _ = high.map.range.ranges[dim]
    facts = SymbolResolver().facts_at(state, low)
    lengths = (symbolic.simplify(low_end + 1 - low_begin), symbolic.simplify(high_end + 1 - high_begin))
    if not all(symbolic.provably_nonnegative(length, facts) for length in lengths):
        return None
    shift = symbolic.simplify(low_end + 1 - high_begin)
    canonical = [symbolic.pystr_to_symbolic(f"{JOIN_ITERATOR_PREFIX}{d}") for d in range(len(low.map.params))]
    names_low = {name: canonical[d] for d, name in enumerate(low.map.params)}
    names_low[low.map.params[dim]] = canonical[dim] + shift
    names_high = {name: canonical[d] for d, name in enumerate(high.map.params)}
    scopes = set(state.scope_subgraph(low).nodes()) | set(state.scope_subgraph(high).nodes())
    elsewhere = referenced_outside(sdfg, state, scopes)
    match = BodyMatch(
        state,
        low,
        high,
        names_low,
        names_high,
        private_containers(state, low, elsewhere),
        private_containers(state, high, elsewhere),
    )
    if not match.match():
        return None
    return Join(low, high, dim, symbolic.simplify(high_end + shift))


def concurrent(state: SDFGState, a: nodes.MapEntry, b: nodes.MapEntry) -> bool:
    """Whether no path leads from the scope of ``a`` to that of ``b`` or back."""
    from dace import graphlib

    return not graphlib.has_path(state.nx, state.exit_node(a), b) and not graphlib.has_path(
        state.nx, state.exit_node(b), a
    )


def outputs_movable(state: SDFGState, join: Join) -> bool:
    """Whether every access node ``high`` writes is written by ``high`` alone, so it can merge into ``low``'s."""
    high_exit, low_exit = state.exit_node(join.high), state.exit_node(join.low)
    for edge in state.out_edges(high_exit):
        if edge.data.is_empty():
            continue
        if not isinstance(edge.dst, nodes.AccessNode):
            return False
        # Written by ``high`` alone, or by both Maps into one node
        if any(e.src is not high_exit and e.src is not low_exit for e in state.in_edges(edge.dst)):
            return False
    return True


def apply_join(state: SDFGState, join: Join) -> None:
    """Widen ``low`` over both ranges, hand ``high``'s ordering and outputs to it, and delete ``high``'s scope."""
    low, high = join.low, join.high
    low_exit, high_exit = state.exit_node(low), state.exit_node(high)
    ranges = list(low.map.range.ranges)
    begin, _, step = ranges[join.dim]
    ranges[join.dim] = (begin, join.stop, step)
    low.map.range = subsets.Range(ranges)
    low_sources = {e.src for e in state.in_edges(low)}
    for edge in state.in_edges(high):
        # A source written in this state orders ``high`` after its writer; the joined Map keeps that order
        if edge.src not in low_sources and state.in_degree(edge.src) > 0:
            state.add_nedge(edge.src, low, Memlet())
            low_sources.add(edge.src)
    low_outputs = {e.data.data: e.dst for e in state.out_edges(low_exit) if not e.data.is_empty()}
    for edge in list(state.out_edges(high_exit)):
        target = edge.dst
        if edge.data.is_empty():
            # What ran after ``high`` runs after the joined Map
            state.add_nedge(low_exit, target, Memlet())
            continue
        kept = low_outputs.get(edge.data.data)
        if kept is None or kept is target:
            continue
        for out in list(state.out_edges(target)):
            state.add_edge(kept, out.src_conn, out.dst, out.dst_conn, out.data)
            state.remove_edge(out)
    sources = [e.src for e in state.in_edges(high)]
    targets = [e.dst for e in state.out_edges(high_exit)]
    state.remove_nodes_from(list(state.scope_subgraph(high).nodes()))
    for node in dict.fromkeys(sources + targets):
        if node in state.nodes() and state.degree(node) == 0:
            state.remove_node(node)


def join_state(sdfg: SDFG, state: SDFGState) -> int:
    """Join the Map pairs of ``state`` until none is left; returns how many were joined."""
    joined = 0
    while True:
        scope = state.scope_dict()
        entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
        found = None
        for low in entries:
            for high in entries:
                if low is high or scope[low] is not scope[high] or len(low.map.params) != len(high.map.params):
                    continue
                if differing_dimension(low, high) is None or not concurrent(state, low, high):
                    continue
                join = try_join(sdfg, state, low, high)
                if join is not None and outputs_movable(state, join):
                    found = join
                    break
            if found is not None:
                break
        if found is None:
            return joined
        apply_join(state, found)
        joined += 1


@properties.make_properties
@xf.explicit_cf_compatible
class JoinIndexSets(ppl.Pass):
    """Join two concurrent Maps over adjacent ranges with the same body (up to the shift) into one Map."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """Join every pair in every state; memlets are propagated in the states that changed."""
        total = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                # Cheapest test first: a join needs two Maps in one state
                if sum(isinstance(n, nodes.MapEntry) for n in state.nodes()) < 2:
                    continue
                joined = join_state(sd, state)
                if joined:
                    propagate_memlets_state(sd, state)
                    total += joined
        return total or None


__all__ = ["JoinIndexSets"]
