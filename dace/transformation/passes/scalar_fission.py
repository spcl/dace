# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import functools
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, InterstateEdge, data, subsets, symbolic
from dace import graphlib as nx
from dace.sdfg import nodes as nd
from dace.sdfg.scope import scope_contains_scope
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
)
from dace.sdfg.symbol_scopes import interstate_bound_names
from dace.sdfg.utils import referenced_containers
from dace.symbolic_facts import Relation, RelationKind
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import analysis as ap
from dace.transformation.passes.analysis.loop_analysis import control_reads, innermost_loop

#: A write or read of the whole container (the subset of every access to a scalar).
WHOLE = "whole"
#: A read whose element an expression picks at run time: covered only by a write of the whole container.
ANY_ELEMENT = "any_element"


def surely_stores(state: SDFGState, edge, within: "Callable[[str], Accesses] | None" = None) -> bool:
    """Whether the write ``edge`` into an access node happens on every run: no store that reaches it is dynamic, and a
    nested SDFG handing it out writes its connector on every path through its body.

    :param within: What counts as a write of a connector inside such a body, the whole container by default.
    """
    leaves = state.memlet_tree(edge).leaves() if isinstance(edge.src, nd.ExitNode) else [edge]
    for leaf in leaves:
        if isinstance(leaf.src, nd.NestedSDFG):
            body = leaf.src.sdfg
            if any(isinstance(block, ReturnBlock) for block in body.all_control_flow_blocks()):
                continue
            # The outer memlet is dynamic whenever the body branches, also when every branch writes
            accesses = (within or Accesses)(leaf.src_conn)
            if WHOLE in MustDefinition(accesses, AccessIndex(body)).defined_at_exit(body):
                return True
        elif not leaf.data.dynamic:
            return True
    return False


class AccessIndex:
    """Where each data container of one SDFG is accessed; built once per pass run, refreshed per state.

    ``nodes`` holds the access nodes of a state by container, computed on a state's first query.
    ``states`` and ``edge_sources`` index the whole SDFG on first need: the states holding an access
    node of a container, and the source block of every interstate edge naming it, in the order a walk
    of ``states()`` / ``all_interstate_edges()`` meets them.

    A rewrite keeps the index exact by calling :meth:`forget` on every state it changed.
    """

    __slots__ = ("sdfg", "by_state", "states_of", "edges_of", "headers_of", "mentioned")

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        self.by_state: dict[SDFGState, dict[str, list[nd.AccessNode]]] = {}
        self.states_of: dict[str, list[SDFGState]] | None = None
        self.edges_of: dict[str, list[ControlFlowBlock]] | None = None
        self.headers_of: dict[str, list[ControlFlowBlock]] | None = None
        self.mentioned: dict[ControlFlowBlock, frozenset[str] | None] = {}

    def nodes(self, state: SDFGState, name: str) -> list[nd.AccessNode]:
        """The access nodes of ``name`` in ``state``."""
        table = self.by_state.get(state)
        if table is None:
            table = defaultdict(list)
            for node in state.data_nodes():
                table[node.data].append(node)
            self.by_state[state] = table
        return table.get(name, [])

    def states(self, name: str) -> list[SDFGState]:
        """Every state holding an access node of ``name``."""
        if self.states_of is None:
            self.states_of = defaultdict(list)
            for state in self.sdfg.states():
                for data in dict.fromkeys(node.data for node in state.data_nodes()):
                    self.states_of[data].append(state)
        return self.states_of.get(name, [])

    def edge_sources(self, name: str) -> list[ControlFlowBlock]:
        """The source block of every interstate edge whose free symbols name ``name``."""
        if self.edges_of is None:
            self.edges_of = defaultdict(list)
            for edge in self.sdfg.all_interstate_edges():
                for symbol_name in dict.fromkeys(str(s) for s in edge.data.free_symbols):
                    self.edges_of[symbol_name].append(edge.src)
        return self.edges_of.get(name, [])

    def read_by_control_outside(self, name: str, region: ControlFlowRegion) -> bool:
        """Whether a loop header or branch condition that is not inside ``region`` names ``name``."""
        if self.headers_of is None:
            self.headers_of = defaultdict(list)
            for block in self.sdfg.all_control_flow_blocks():
                for code in block.get_meta_codeblocks():
                    for symbol_name in code.get_free_symbols():
                        self.headers_of[symbol_name].append(block)
        readers = self.headers_of.get(name)
        if not readers:
            return False
        inside = set(region.all_control_flow_blocks())
        return any(block not in inside for block in readers)

    def interstate_names(self) -> set[str]:
        """Every name free on some interstate edge."""
        self.edge_sources("")
        return set(self.edges_of)

    def confined_to(self, name: str, region: ControlFlowRegion, states: set[SDFGState]) -> bool:
        """Whether every access of ``name`` lies in ``states``, the states of ``region``, no interstate edge names it
        and no loop header or branch condition outside ``region`` does."""
        return (
            all(state in states for state in self.states(name))
            and not self.edge_sources(name)
            and not self.read_by_control_outside(name, region)
        )

    def mentions(self, block: ControlFlowBlock) -> frozenset[str] | None:
        """The names ``block`` may access at its own level: its access nodes, the free symbols of its interstate
        edges and of its loop or branch conditions, those of the blocks it holds; ``None`` when it holds a block
        that may read anything (a break, continue or return)."""
        if block in self.mentioned:
            return self.mentioned[block]
        names: set[str] | None
        if isinstance(block, SDFGState):
            self.nodes(block, "")
            names = set(self.by_state[block])
        elif isinstance(block, (ConditionalBlock, ControlFlowRegion)):
            names = set()
            for code in block.get_meta_codeblocks():
                if code is not None:
                    names |= code.get_free_symbols()
            children = (
                [branch for _, branch in block.branches] if isinstance(block, ConditionalBlock) else block.nodes()
            )
            if not isinstance(block, ConditionalBlock):
                for edge in block.edges():
                    names |= {str(sym) for sym in edge.data.free_symbols}
            for child in children:
                inner = self.mentions(child)
                if inner is None:
                    names = None
                    break
                names |= inner
        else:
            names = None
        self.mentioned[block] = None if names is None else frozenset(names)
        return self.mentioned[block]

    def forget(self, *states: SDFGState) -> None:
        """Drop what the index knows about ``states`` and the whole-SDFG tables, after a rewrite changed them."""
        for state in states:
            self.by_state.pop(state, None)
        self.mentioned.clear()
        self.states_of = None
        self.edges_of = None
        self.headers_of = None


def rename_memlet_tree(state: SDFGState, edge, old: str, new: str, node: nd.AccessNode) -> None:
    """Rename ``old`` -> ``new`` on every memlet of ``edge``'s memlet tree that belongs to ``node``'s access.

    The tree, not one path: an outer edge can fan out to several consumers inside a scope. It stops at
    another access node of ``old``: a staging copy puts two separately versioned accesses in one tree.
    ``_is_data_src`` is re-derived from the endpoints, since versioning a staging copy gives its two sides
    different names.
    """
    for pe in state.memlet_tree(edge):
        if pe.data is None or pe.data.data != old:
            continue
        if any(n is not node and isinstance(n, nd.AccessNode) and n.data == old for n in (pe.src, pe.dst)):
            continue
        pe.data.data = new
        if isinstance(pe.src, nd.AccessNode) and pe.src.data == new:
            pe.data._is_data_src = True
        elif isinstance(pe.dst, nd.AccessNode) and pe.dst.data == new:
            pe.data._is_data_src = False


def rename_access(state: SDFGState, node: nd.AccessNode, aliases: set[str], new: str) -> None:
    """Point ``node`` and every memlet on its edges that names one of ``aliases`` at ``new``.

    :param aliases: The original container name plus every version already minted for it: a node renamed
        twice in one pass no longer carries the original name on its memlets.
    """
    node.data = new
    for edge in list(state.in_edges(node)) + list(state.out_edges(node)):
        if edge.data.data in aliases:
            rename_memlet_tree(state, edge, edge.data.data, new, node)


def rename_into_nested_sdfgs(states, old: str, new: str) -> None:
    """Carry a rename ``old`` -> ``new`` across every ``NestedSDFG`` in ``states`` that an access renamed to
    ``new`` feeds or drains through a connector named ``old``.

    Renames the connector, the outer edge, the inner descriptor, inner access nodes, memlets and interstate
    edges, and a ``symbol_mapping`` key, then recurses into deeper nests. A connector is renamed only when
    its outer access node already carries ``new``: under per-scope versioning one nest is visited once per
    scope, and each scope owns only its own edges.
    """
    if not states or old == new:
        return
    for state in states:
        for n in state.nodes():
            if not isinstance(n, nd.NestedSDFG):
                continue
            in_match = old in n.in_connectors and any(
                e.dst_conn == old and isinstance(e.src, nd.AccessNode) and e.src.data == new for e in state.in_edges(n)
            )
            out_match = old in n.out_connectors and any(
                e.src_conn == old and isinstance(e.dst, nd.AccessNode) and e.dst.data == new for e in state.out_edges(n)
            )
            if not (in_match or out_match or old in n.symbol_mapping):
                continue
            if in_match:
                n.in_connectors[new] = n.in_connectors.pop(old)
                for e in state.in_edges(n):
                    if e.dst_conn == old and isinstance(e.src, nd.AccessNode) and e.src.data == new:
                        e.dst_conn = new
                        if e.data is not None and e.data.data == old:
                            e.data.data = new
            if out_match:
                n.out_connectors[new] = n.out_connectors.pop(old)
                for e in state.out_edges(n):
                    if e.src_conn == old and isinstance(e.dst, nd.AccessNode) and e.dst.data == new:
                        e.src_conn = new
                        if e.data is not None and e.data.data == old:
                            e.data.data = new
            # By hand, not ``SDFG.replace_dict``: its symbolic replacement trips on the scalar's
            # free-symbol typeclass coercion.
            inner = n.sdfg
            if old in inner.arrays:
                inner.arrays[new] = inner.arrays.pop(old)
                for inner_state in inner.states():
                    for inn in inner_state.data_nodes():
                        if inn.data == old:
                            inn.data = new
                    for ie in inner_state.edges():
                        if ie.data is not None and ie.data.data == old:
                            ie.data.data = new
            for ise in inner.all_interstate_edges():
                if any(str(s) == old for s in ise.data.free_symbols):
                    ise.data.replace_dict({old: new})
            if old in n.symbol_mapping:
                n.symbol_mapping[new] = n.symbol_mapping.pop(old)
            rename_into_nested_sdfgs(set(inner.states()), old, new)


def has_wcr_write(state: SDFGState, node: nd.AccessNode) -> bool:
    """Whether ``node`` is written through a write-conflict resolution: a read-modify-write, not a kill.

    A library node folding onto its output counts too, a ``Reduce`` with no identity or an ``Einsum`` with a nonzero
    ``beta`` (:func:`~dace.transformation.passes.analysis.analysis.has_wcr_in_edge`).
    """
    return ap.has_wcr_in_edge(state, node)


def axis_equal(a, b) -> bool:
    """Whether two ``(begin, end, step)`` axis ranges are provably identical."""
    return all(symbolic.provably_equal(x, y) for x, y in zip(a, b))


def subsets_cover(writes: list, read, facts: symbolic.Facts) -> bool:
    """Whether ``writes`` together provably cover ``read``.

    Either one write covers it (``covers_precise``: a strided write does not cover the dense box it spans),
    or several unit-step writes tile it as exactly adjacent chunks along one axis
    (``buf[0:M] = ...; buf[M:2*M] = ...`` read as ``buf[0:2*M]``). Chunk boundaries are matched by
    symbolic equality only.
    """
    if not isinstance(read, subsets.Range):
        return False
    dims = read.dims()
    if any(isinstance(w, subsets.Range) and w.dims() == dims and w.covers_precise(read, facts) for w in writes):
        return True
    chunks = [w for w in writes if isinstance(w, subsets.Range) and w.dims() == dims]
    if len(chunks) < 2:
        return False
    read_ranges = list(read.ranges)
    varying = None
    for ax in range(dims):
        if all(axis_equal(c.ranges[ax], read_ranges[ax]) for c in chunks):
            continue
        if varying is not None:
            return False
        varying = ax
    if varying is None:
        return False
    rb, re_, rs = read_ranges[varying]
    if rs != 1:
        return False
    intervals = []
    for c in chunks:
        b, e, st = c.ranges[varying]
        if st != 1:
            return False
        intervals.append((b, e))
    frontier = rb
    progressed = True
    while progressed:
        progressed = False
        for i, (b, e) in enumerate(intervals):
            if symbolic.provably_equal(b, frontier):
                frontier = e + 1
                intervals.pop(i)
                progressed = True
                break
    return symbolic.provably_equal(frontier, re_ + 1)


def point_subsets_equal(a: subsets.Range, b: subsets.Range) -> bool:
    """Equality of two single-point ranges, by the lower bound of each axis."""
    if len(a.ranges) != len(b.ranges):
        return False
    return all(
        symbolic.pystr_to_symbolic(ar[0]) == symbolic.pystr_to_symbolic(br[0]) for ar, br in zip(a.ranges, b.ranges)
    )


def edge_subset(state: SDFGState, edge, node: nd.AccessNode):
    """The subset of ``edge``'s memlet on ``node``'s side (by the memlet's own direction, so a self-copy
    ``A -> A`` reports the read on its source and the write on its destination)."""
    memlet = edge.data
    if memlet is None:
        return None
    return memlet.get_src_subset(edge, state) if edge.src is node else memlet.get_dst_subset(edge, state)


class Accesses:
    """What the access nodes of one container read and definitely write, as :class:`MustDefinition` asks.

    This base class is the whole-container view (scalars): a node with a non-empty incoming memlet that
    :func:`surely_stores` writes the container, a node with an outgoing edge reads it, and any write covers any read.
    :class:`SlotAccesses` and :class:`SubsetAccesses` narrow it to one element and to memlet subsets.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def writes(self, state: SDFGState, node: nd.AccessNode) -> list:
        stored = any(not e.data.is_empty() and surely_stores(state, e) for e in state.in_edges(node))
        return [WHOLE] if stored else []

    def reads(self, state: SDFGState, node: nd.AccessNode) -> list:
        return [WHOLE] if state.out_degree(node) > 0 else []

    def covered(self, writes: list, read) -> bool:
        return bool(writes)

    def key(self, write) -> Any:
        """Identity of a write in the must-def set, so a join keeps the writes every path made."""
        return write if write is WHOLE else str(write)

    def read_by(self, names: set[str]) -> list:
        """The reads an expression over ``names`` makes."""
        return [WHOLE] if self.name in names else []

    def widen(self, write, var: str, first, last):
        """What ``write``, made in every iteration of a loop over ``var`` from ``first`` to ``last``, writes over all of
        them; ``None`` when it is not that loop's alone to tell (the whole-container view: a loop may run zero times)."""
        return None


class SlotAccesses(Accesses):
    """One constant element ``name[slot]``: only accesses at that point count, and only a write at a state's top scope
    that :func:`surely_stores` is definite (a map with an empty range never runs its body)."""

    def __init__(self, name: str, slot: subsets.Range) -> None:
        super().__init__(name)
        self.slot = slot

    def touches(self, edges) -> bool:
        return any(
            e.data is not None
            and e.data.data == self.name
            and isinstance(e.data.subset, subsets.Range)
            and point_subsets_equal(e.data.subset, self.slot)
            for e in edges
        )

    def writes(self, state: SDFGState, node: nd.AccessNode) -> list:
        if state.entry_node(node) is not None:
            return []
        # A connector describes the whole container, so the slot is the same element inside the body
        within = functools.partial(SlotAccesses, slot=self.slot)
        stored = any(self.touches([e]) and surely_stores(state, e, within) for e in state.in_edges(node))
        return [WHOLE] if stored else []

    def reads(self, state: SDFGState, node: nd.AccessNode) -> list:
        return [WHOLE] if self.touches(state.out_edges(node)) else []

    def read_by(self, names: set[str]) -> list:
        return [ANY_ELEMENT] if self.name in names else []

    def covered(self, writes: list, read) -> bool:
        return read is not ANY_ELEMENT and bool(writes)


class SubsetAccesses(Accesses):
    """Memlet subsets of an array: every incoming memlet writes its destination subset, every outgoing one
    reads its source subset, and a read is covered when the writes together tile it (:func:`subsets_cover`).
    With ``one_element``, the container holds one element, so code that names it reads that element."""

    def __init__(self, name: str, facts: symbolic.Facts, one_element: bool = False) -> None:
        super().__init__(name)
        self.facts = facts
        self.named = subsets.Range([(0, 0, 1)]) if one_element else ANY_ELEMENT

    def writes(self, state: SDFGState, node: nd.AccessNode) -> list:
        found = (edge_subset(state, e, node) for e in state.in_edges(node) if not e.data.is_empty())
        return [w for w in found if w is not None]

    def reads(self, state: SDFGState, node: nd.AccessNode) -> list:
        return self.boxes(state, node, state.out_edges(node))

    def boxes(self, state: SDFGState, node: nd.AccessNode, edges) -> list:
        """What ``edges`` may read of ``node``: all of it where a memlet names only the other side of a copy."""
        whole = subsets.Range.from_array(state.sdfg.arrays[node.data])
        found = [edge_subset(state, e, node) for e in edges if not e.data.is_empty()]
        return [whole if box is None else box for box in found]

    def read_by(self, names: set[str]) -> list:
        return [self.named] if self.name in names else []

    def covered(self, writes: list, read) -> bool:
        return read is not ANY_ELEMENT and subsets_cover(writes, read, self.facts)

    def widen(self, write, var: str, first, last):
        """``write`` with each point dimension ``var + c`` stretched to ``first + c .. last + c``, the elements the
        iterations write (none when the loop runs zero times); ``None`` if another dimension reads ``var``, or none does
        and the loop may run zero times."""
        if not isinstance(write, subsets.Range):
            return None
        itersym = symbolic.pystr_to_symbolic(var)
        ranges = []
        stretched = False
        for begin, end, step in write.ranges:
            names = {str(x) for x in (*symbolic.symlist(begin).values(), *symbolic.symlist(end).values())}
            if var not in names:
                ranges.append((begin, end, step))
                continue
            offset = symbolic.simplify(begin - itersym)
            if symbolic.simplify(end - begin) != 0 or var in {str(x) for x in symbolic.symlist(offset).values()}:
                return None
            ranges.append((first + offset, last + offset, 1))
            stretched = True
        if not stretched and not symbolic.provably_le(first, last, self.facts):
            return None
        return subsets.Range(ranges)


class DefiniteWrites(SubsetAccesses):
    """Subset accesses whose writes only count when they surely happen in full. The memlet around a map or a nested SDFG
    bounds what is stored, so there the stores inside count."""

    def writes(self, state: SDFGState, node: nd.AccessNode) -> list:
        # Imports this module
        from dace.transformation.interstate.loop_to_map import stored_in_edge

        return [
            box
            for e in state.in_edges(node)
            if not e.data.is_empty()
            for box in stored_in_edge(state, e, self.facts, lambda condition: False)
        ]

    def reads(self, state: SDFGState, node: nd.AccessNode) -> list:
        if not has_wcr_write(state, node):
            return super().reads(state, node)
        return super().reads(state, node) + self.boxes(state, node, state.in_edges(node))


def common_row(states: list[SDFGState]) -> tuple[ControlFlowRegion, dict[ControlFlowBlock, list[SDFGState]]]:
    """The innermost region holding all of ``states`` that is no conditional, and its blocks holding them in execution
    order, each with the states it holds."""
    chains = []
    for state in states:
        chain: list[ControlFlowBlock] = [state]
        while not isinstance(chain[-1], SDFG):
            chain.append(chain[-1].parent_graph)
        chains.append(chain[::-1])
    depth = 0
    while all(len(c) > depth + 2 and c[depth + 1] is chains[0][depth + 1] for c in chains):
        depth += 1
    while isinstance(chains[0][depth], ConditionalBlock):
        depth -= 1
    region = chains[0][depth]
    held: dict[ControlFlowBlock, list[SDFGState]] = {}
    for chain in chains:
        held.setdefault(chain[depth + 1], []).append(chain[-1])
    order = topological_order(list(region.nodes()), {b: region.predecessors(b) for b in region.nodes()})
    return region, {b: held[b] for b in order or () if b in held}


def stored_in_iteration(block: ControlFlowBlock, inside: list[SDFGState], name: str) -> bool:
    """Whether a loop in ``block`` holds ``inside``, the states accessing ``name``, and each of its iterations stores what
    it reads of ``name`` (a scratch buffer), so that nothing from before ``block`` is read."""
    # Imports this module
    from dace.transformation.interstate.loop_to_map import read_before_written

    if any(has_wcr_write(state, node) for state in inside for node in state.data_nodes() if node.data == name):
        return False
    region: ControlFlowBlock = common_row(inside)[0]
    while region is not block.parent_graph:
        outside: set[str] = set()
        if isinstance(region, LoopRegion) and not read_before_written(region, OrderedSet([name]), from_outside=outside):
            return not outside
        region = region.parent_graph
    return False


def topological_order(
    blocks: list[ControlFlowBlock], incoming: dict[ControlFlowBlock, list[ControlFlowBlock]]
) -> list[ControlFlowBlock] | None:
    """``blocks`` with every block after its predecessors in ``incoming``, ties in block order; ``None`` on a cycle."""
    pending = {b: len(incoming[b]) for b in blocks}
    successors: dict[ControlFlowBlock, list[ControlFlowBlock]] = {b: [] for b in blocks}
    for b in blocks:
        for p in incoming[b]:
            successors[p].append(b)
    order = [b for b in blocks if not pending[b]]
    for b in order:
        for succ in successors[b]:
            pending[succ] -= 1
            if not pending[succ]:
                order.append(succ)
    return order if len(order) == len(blocks) else None


class RegionShapes:
    """What :class:`MustDefinition` reads of the control-flow structure, whatever the container: per region its blocks,
    start block, entering edges, topological order and sinks, per block the names it assigns, and per interstate edge the
    names it reads. Exact while no block or interstate edge is added, removed or rewritten."""

    __slots__ = ("regions", "edges", "assigned")

    def __init__(self) -> None:
        self.regions: dict[ControlFlowRegion, tuple] = {}
        self.edges: dict[Any, set[str]] = {}
        self.assigned: dict[ControlFlowBlock, set[str]] = {}

    def assigned_by(self, block: ControlFlowBlock) -> set[str]:
        """The symbols a run of ``block`` can give another value."""
        if not isinstance(block, AbstractControlFlowRegion):
            return set()  # a state, or a jump out of the loop
        if block not in self.assigned:
            self.assigned[block] = interstate_bound_names(block)
        return self.assigned[block]

    def of(self, region: ControlFlowRegion) -> tuple:
        """``(blocks, start, entering, order, sinks)`` of ``region``; ``start`` is ``None`` when it has no blocks."""
        shape = self.regions.get(region)
        if shape is None:
            blocks = list(region.nodes())
            if not blocks:
                shape = (blocks, None, {}, blocks, [])
            else:
                entering = {b: list(region.in_edges(b)) for b in blocks}
                incoming = {b: [e.src for e in edges] for b, edges in entering.items()}
                sinks = [b for b in blocks if region.out_degree(b) == 0]
                shape = (blocks, region.start_block, entering, topological_order(blocks, incoming), sinks)
            self.regions[region] = shape
        return shape

    def edge_names(self, edge) -> set[str]:
        """The names interstate ``edge`` reads (its free symbols)."""
        names = self.edges.get(edge)
        if names is None:
            names = self.edges[edge] = {str(s) for s in edge.data.free_symbols}
        return names


class MustDefinition:
    """Forward must-definition of one container over the control-flow tree, for the question "is every read
    preceded, on every path from the region's entry, by a write that covers it?".

    The region tree is walked structurally (no ``states()`` list per query). Within a state a read is covered by
    the writes of its own node and of every node with a dataflow path to it. A ``ConditionalBlock`` defines what
    all its branches define when it has an ``else``; a counted loop defines what each iteration writes, widened over its range (:meth:`loop_gen`; a loop that runs zero times widens to nothing), any other loop nothing. Cycles in a
    region are seeded pessimistically. A write whose subset names a symbol counts until the symbol is assigned: the same
    text names other elements after that. Branch and loop-header conditions, and interstate edges, read the names
    they mention. One instance per container and pass run: what a block defines is cached.
    """

    def __init__(self, accesses: Accesses, index: AccessIndex, shapes: "RegionShapes | None" = None) -> None:
        """:param shapes: The region structure, shared by the instances of a span the CFG does not change in."""
        self.accesses = accesses
        self.index = index
        self.shapes = RegionShapes() if shapes is None else shapes
        self.gen_cache: dict[ControlFlowBlock, dict] = {}
        #: Per write, by :meth:`Accesses.key`, the names its subset reads.
        self.names_cache: dict[str, set[str]] = {}

    def exposed(self, region: ControlFlowRegion, defined: dict | None = None) -> bool:
        """Whether a read in ``region`` may see a value from before ``region`` was entered.

        :param defined: The writes known to have happened on entry, by :meth:`Accesses.key`.
        """
        return self.analyze(region, defined or {})[1]

    def defined_at_exit(self, region: ControlFlowRegion, defined: dict | None = None) -> dict:
        """The writes every path through ``region`` has made at its exit."""
        return self.analyze(region, defined or {})[0]

    def before(self, block: ControlFlowBlock) -> dict:
        """The writes every path from the start of the SDFG to ``block`` has made."""
        region = block.parent_graph
        if isinstance(region, SDFG):
            return self.flow(region, {})[0][block]
        entry = self.before(region)
        if isinstance(region, ConditionalBlock):
            return entry
        # Later iterations see the names the loop assigns in earlier ones
        if isinstance(region, LoopRegion):
            entry = self.unmoved(entry, self.shapes.assigned_by(region))
        return self.flow(region, entry)[0][block]

    def through(self, block: ControlFlowBlock) -> dict:
        """The writes every path from the start of the SDFG to the end of ``block`` has made."""
        return self.after(block, {block: self.before(block)}, {block: self.gen(block)})

    def analyze(self, region: ControlFlowRegion, entry: dict) -> tuple[dict, bool]:
        blocks, *unused_order, sinks = self.shapes.of(region)
        if not blocks:
            return dict(entry), False
        defs, gen = self.flow(region, entry)
        exposed = any(self.block_exposed(b, defs[b]) for b in blocks)
        if not exposed:
            for edge in region.edges():
                reads = self.accesses.read_by(self.shapes.edge_names(edge))
                if not reads:
                    continue
                after = list(self.after(edge.src, defs, gen).values())
                if any(not self.accesses.covered(after, r) for r in reads):
                    exposed = True
                    break
        exit_defs = self.meet([self.after(b, defs, gen) for b in sinks]) if sinks else {}
        return exit_defs, exposed

    def flow(self, region: ControlFlowRegion, entry: dict) -> tuple[dict, dict]:
        """Per block of ``region``, the writes made on every path to it from ``entry`` on, and those it makes itself."""
        blocks, start, entering, order, unused_sinks = self.shapes.of(region)
        gen = {b: self.gen(b) for b in blocks}
        defs: dict[ControlFlowBlock, dict] = {b: {} for b in blocks}
        # A cycle may enter the start block again, with other values of the names the region assigns
        defs[start] = dict(entry) if order is not None else self.unmoved(entry, self.shapes.assigned_by(region))
        # Acyclic: one sweep in dependence order is the fixpoint; otherwise sweep in block order until it holds
        for _ in range(1 if order is not None else len(blocks) + 1):
            changed = False
            for b in blocks if order is None else order:
                if b is start:
                    continue
                sources = entering[b]
                if not sources or all(not defs[e.src] and not gen[e.src] for e in sources):
                    new = {}
                else:
                    new = self.meet(
                        [self.unmoved(self.after(e.src, defs, gen), set(e.data.assignments)) for e in sources]
                    )
                if new.keys() != defs[b].keys():
                    defs[b] = new
                    changed = True
            if not changed:
                break
        return defs, gen

    def names_of(self, key: str, write: subsets.Range) -> set[str]:
        """The symbols of ``write`` and the containers its bounds read."""
        names = self.names_cache.get(key)
        if names is None:
            names = {str(x) for x in write.free_symbols}
            names.update(*(symbolic.arrays(bound) for bounds in write.ndrange() for bound in bounds))
            self.names_cache[key] = names
        return names

    def unmoved(self, defined: dict, assigned: set[str]) -> dict:
        """``defined`` without the writes whose subset names one of ``assigned``. The dictionaries are never updated in
        place, so one that keeps every write is returned as it is."""
        if not assigned or not defined:
            return defined
        kept = {k: w for k, w in defined.items() if w is WHOLE or not assigned & self.names_of(k, w)}
        return defined if len(kept) == len(defined) else kept

    def after(self, block: ControlFlowBlock, defs: dict, gen: dict) -> dict:
        """What is defined where ``block`` ends."""
        held = self.unmoved(defs[block], self.shapes.assigned_by(block))
        return {**held, **gen[block]} if gen[block] else held

    @staticmethod
    def meet(sets: list[dict]) -> dict:
        if not sets:
            return {}
        first, rest = sets[0], sets[1:]
        return {k: v for k, v in first.items() if all(k in other for other in rest)}

    def silent(self, block: ControlFlowBlock) -> bool:
        """Whether ``block`` neither accesses the container nor holds a block that may read it."""
        mentioned = self.index.mentions(block)
        return mentioned is not None and self.accesses.name not in mentioned

    def gen(self, block: ControlFlowBlock) -> dict:
        """The writes every path through ``block`` makes, independent of what held on entry."""
        cached = self.gen_cache.get(block)
        if cached is not None:
            return cached
        if self.silent(block):
            self.gen_cache[block] = {}
            return self.gen_cache[block]
        self.gen_cache[block] = {}
        result: dict = {}
        if isinstance(block, SDFGState):
            for node in self.index.nodes(block, self.accesses.name):
                if block.entry_node(node) is not None:  # The scope may run no iteration
                    continue
                for w in self.accesses.writes(block, node):
                    result[self.accesses.key(w)] = w
        elif isinstance(block, ConditionalBlock):
            if any(cond is None for cond, _ in block.branches):
                result = self.meet([self.analyze(branch, {})[0] for _, branch in block.branches])
        elif isinstance(block, LoopRegion):
            result = self.loop_gen(block)
        elif isinstance(block, ControlFlowRegion):
            result = self.analyze(block, {})[0]
        self.gen_cache[block] = result
        return result

    def counted_range(self, loop: LoopRegion) -> tuple | None:
        """``(first, last)`` of a loop that runs each value in between once, in order, to its end; else ``None``."""
        first, last = ap.get_init_assignment(loop), ap.get_loop_end(loop)
        if first is None or last is None or loop.inverted or ap.get_loop_stride(loop) != 1:
            return None
        if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in loop.all_control_flow_blocks()):
            return None
        return first, last

    def loop_exposed(self, loop: LoopRegion, defined: dict) -> bool:
        """Whether a read in ``loop`` may see a value from before it; the reads of a counted loop are judged with its
        variable in ``[first, last]`` (``tmp[p]`` for ``p < P`` read after ``tmp[0:P]`` is written)."""
        bounds = self.counted_range(loop)
        # Later iterations see the names the loop assigns in earlier ones
        defined = self.unmoved(defined, self.shapes.assigned_by(loop))
        if (
            bounds is None
            or not isinstance(self.accesses, SubsetAccesses)
            or loop.loop_variable in {name for edge in loop.all_interstate_edges() for name in edge.data.assignments}
        ):
            return self.analyze(loop, defined)[1]
        itersym = symbolic.pystr_to_symbolic(loop.loop_variable)
        first, last = bounds
        saved = self.accesses.facts
        self.accesses.facts = saved.with_relations(
            [Relation(RelationKind.LE, first, itersym), Relation(RelationKind.LE, itersym, last)]
        )
        try:
            return self.analyze(loop, self.at_iteration(loop, defined, first))[1]
        finally:
            self.accesses.facts = saved

    def loop_gen(self, loop: LoopRegion) -> dict:
        """The writes a counted loop makes over all its iterations: each write every iteration makes
        (:meth:`Accesses.widen`). Nothing for a loop that may leave early, steps other than 1, or runs its test last."""
        bounds = self.counted_range(loop)
        if bounds is None:
            return {}
        # The bounds of the loop may name what its body assigns
        return self.unmoved(self.swept(loop, *bounds), self.shapes.assigned_by(loop))

    def swept(self, loop: LoopRegion, first, last) -> dict:
        """What the iterations ``first`` to ``last`` of a counted ``loop`` write together."""
        result: dict = {}
        for write in self.unmoved(self.analyze(loop, {})[0], interstate_bound_names(loop, own_loop=loop)).values():
            widened = self.accesses.widen(write, loop.loop_variable, first, last)
            if widened is not None:
                result[self.accesses.key(widened)] = widened
        return result

    def at_iteration(self, loop: LoopRegion, defined: dict, first) -> dict:
        """The writes known at the start of an iteration of a counted ``loop`` that begins at ``first``."""
        return defined

    def code_reads(self, codes) -> list:
        names: set[str] = set()
        for code in codes:
            if code is not None:
                names |= code.get_free_symbols()
        return self.accesses.read_by(names)

    def block_exposed(self, block: ControlFlowBlock, defined: dict) -> bool:
        if self.silent(block):
            return False
        acc = self.accesses
        held = list(defined.values())
        if isinstance(block, SDFGState):
            return self.state_exposed(block, held)
        if isinstance(block, (ConditionalBlock, ControlFlowRegion)):
            if any(not acc.covered(held, r) for r in self.code_reads(block.get_meta_codeblocks())):
                return True
            if isinstance(block, ConditionalBlock):
                return any(self.analyze(branch, defined)[1] for _, branch in block.branches)
            if isinstance(block, LoopRegion):
                return self.loop_exposed(block, defined)
            return self.analyze(block, defined)[1]
        # Break, continue and return blocks hold no dataflow; an unknown block is conservatively a read.
        return any(not acc.covered(held, r) for r in acc.read_by({acc.name}))

    def state_exposed(self, state: SDFGState, held: list) -> bool:
        acc = self.accesses
        accessed = self.index.nodes(state, acc.name)
        if not accessed:
            return False
        writes = {node: acc.writes(state, node) for node in accessed}
        scopes = state.scope_dict()
        for node in accessed:
            for read in acc.reads(state, node):
                if acc.covered(held + writes[node], read):
                    continue
                before = [
                    w
                    for other in accessed
                    if other is not node
                    and writes[other]
                    and scope_contains_scope(scopes, other, node)  # Another scope may run no iteration
                    and nx.has_path(state.nx, other, node)
                    for w in writes[other]
                ]
                if not before or not acc.covered(held + writes[node] + before, read):
                    return True
        return False


class CarriedDefinition(MustDefinition):
    """A must-definition in which an iteration also sees what the earlier ones wrote: ``p[0] = a`` and then
    ``for j in 1..N-1: p[j] = f(p[j - 1])`` reads nothing from before."""

    def at_iteration(self, loop: LoopRegion, defined: dict, first) -> dict:
        known = dict(defined)
        for write in self.swept(loop, first, symbolic.pystr_to_symbolic(loop.loop_variable) - 1).values():
            joined = [write, *(box for box in (adjoined(before, write) for before in defined.values()) if box)]
            known.update((self.accesses.key(box), box) for box in joined)
        return known


def adjoined(before: subsets.Subset, after: subsets.Range) -> subsets.Range | None:
    """The box of ``before`` and ``after`` if they differ in one axis, where ``after`` begins right behind ``before``.
    ``after`` may be empty there, but must not end before the last element of ``before``."""
    if not isinstance(before, subsets.Range) or before.dims() != after.dims():
        return None
    axes = [axis for axis in range(after.dims()) if not axis_equal(before.ranges[axis], after.ranges[axis])]
    if len(axes) != 1:
        return None
    (begin, end, step), (behind, last, stride) = before.ranges[axes[0]], after.ranges[axes[0]]
    if step != 1 or stride != 1 or not symbolic.provably_equal(behind, end + 1):
        return None
    ranges = list(after.ranges)
    ranges[axes[0]] = (begin, last, 1)
    return subsets.Range(ranges)


class ScalarFission(ppl.Pass):
    """
    Fission transient scalars or arrays of size 1 that are dominated by a write into separate data containers.
    """

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.AccessNodes

    def shadow_analysis(self) -> type:
        """The write-shadow-scope analysis whose result drives this pass.

        :returns: The analysis ``Pass`` subclass to read ``pipeline_results`` from.
        """
        return ap.FissionableScalarWriteShadowScopes

    def accepts(self, desc) -> bool:
        """Whether ``desc`` is a container this pass may fission.

        Scalars accept every size-1 transient: any write to one is a full write, so the analysis'
        dominance-only shadowing is already a must-def. :class:`ArrayFission` overrides both this
        and :func:`shadow_analysis`.

        :param desc: The data descriptor to test.
        :returns: ``True`` if the container may be fissioned.
        """
        return desc.transient and desc.total_size == 1

    def depends_on(self):
        return [self.shadow_analysis()]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, set[str]] | None:
        """
        Rename scalars and arrays of size 1 based on dominated scopes.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: A dictionary mapping the original name to a set of all new names created for each data container.
        """
        results: dict[str, set[str]] = defaultdict(lambda: set())
        scopes: dict[int, ap.WriteScopeDict] = pipeline_results[self.shadow_analysis().__name__]
        # The analysis spans the SDFG tree. Children first: a child renames only its own transients, and a parent's
        # rename reaches a child only through connectors, whose inner containers are not transient.
        for nested in reversed(list(sdfg.all_sdfgs_recursive())):
            if nested.cfg_id in scopes:
                self.fission_sdfg(nested, scopes[nested.cfg_id], results)
        return results

    def fission_sdfg(self, sdfg: SDFG, shadow_scope_dict: ap.WriteScopeDict, results: dict[str, set[str]]) -> None:
        """Version the containers of one SDFG of the tree, recording new names in ``results``."""
        # A loop header (init, condition, update) READS every data container it names, at points
        # the write-shadow analysis does not model, so fission would rename the writer and orphan
        # the header's reference. Leave such scalars untouched. A branch condition is modelled: it
        # reads on entry to its conditional and is renamed with its scope.
        cond_referenced: set[str] = set()
        # Read by a branch condition: versioned with its dominating write only. The undominated
        # privatization below proves its legality from access nodes, which a condition read is not.
        branch_referenced: set[str] = set()
        for region in sdfg.all_control_flow_regions():
            names = {s for cb in region.get_meta_codeblocks() for s in cb.get_free_symbols()}
            if isinstance(region, ConditionalBlock):
                branch_referenced |= names
            else:
                cond_referenced |= names
        cond_referenced &= set(sdfg.arrays.keys())

        # A scalar threaded through a single ``NestedSDFG`` inout connector is a
        # loop-carried value whose read and write share one storage location (the
        # connector); versioning its two sides into different containers is invalid
        # (see ``_inout_nsdfg_carried``). Leave it untouched, like ``cond_referenced``.
        inout_carried: set[str] = self._inout_nsdfg_carried(sdfg)
        referenced = referenced_containers(sdfg)

        index = AccessIndex(sdfg)
        for name, write_scope_dict in shadow_scope_dict.items():
            desc = sdfg.arrays[name]

            # Only containers this pass owns; a non-transient one may be used externally.
            if not self.accepts(desc):
                continue

            # A scalar read by a loop header is left whole (see ``cond_referenced``), and so is one a reference reads.
            if name in cond_referenced or name in referenced:
                continue

            # A scalar read AND written through a single NestedSDFG inout connector is
            # a carried value shared across both sides of that one connector; fission
            # would give the read side (``beta_0``) a different version from the write
            # side (``beta_1``) while the connector must name ONE array on both sides,
            # producing an invalid inout connector. Leave it (see ``_inout_nsdfg_carried``).
            if name in inout_carried:
                continue

            # Privatize the undominated (``None``) scope -- accesses whose reads are
            # not dominated by a single write, e.g. a scalar written in every
            # branch of a conditional and read after the merge (the cloudsc
            # zcor/zfac/zqe pattern). These are loop-local (no upward-exposed use),
            # so each enclosing loop gets its own copy -- scalar privatization.
            undominated = write_scope_dict.get(None)
            if undominated and name not in branch_referenced:
                # The index is filled lazily, after any renames made before. A rename only rewrites the
                # container being processed, so the entries of the rest stay exact.
                alone = len(write_scope_dict) == 1
                self._privatize_loop_local_undominated(sdfg, name, undominated, results, index, alone)

            # A write-conflict-resolution write does not KILL the previous value, it reads it
            # (see :func:`has_wcr_write`), so it cannot start a new single-assignment version.
            # Skipping just that one scope is not enough: the write before it would still be
            # versioned while the WCR write kept the old name, cutting the chain between them. So a
            # container with a version-starting WCR write is left whole. (The undominated
            # privatization above is unaffected: it renames a loop's entire access group at once,
            # a pure alpha-rename that stays correct for an accumulator.)
            if any(w is not None and has_wcr_write(w[0], w[1]) for w in write_scope_dict):
                continue

            # Nor does a write that may not happen: the analysis takes each write for one that does, so a container
            # with such a write is left whole too
            if any(
                any(not e.data.is_empty() for e in state.in_edges(node)) and not Accesses(name).writes(state, node)
                for state in index.states(name)
                for node in index.nodes(state, name)
            ):
                continue

            # One dominating scope needs no fission unless undominated accesses share its name: a dead
            # initializer before a loop that rewrites the temporary every iteration keeps the loop's
            # accesses tied to the outer scope, and LoopToMap refuses them.
            # A store of undefined contents gives no version: the values stored after it keep the name.
            dominated = [w for w in write_scope_dict if w is not None and not ap.left_undefined(*w)]
            if len(dominated) == 0 or (len(dominated) == 1 and not undominated):
                continue

            # Versioning gives each access ONE name, so an access in two scopes (a read after a
            # conditional whose branches write in nested loops, which the analysis cannot merge into
            # one scope) would read only one branch's version. Leave such a container whole.
            seen: set[int] = set()
            overlapping = False
            for accesses in write_scope_dict.values():
                for _block, access in accesses:
                    overlapping |= id(access) in seen
                    seen.add(id(access))
            if overlapping:
                continue

            for write, shadowed_reads in write_scope_dict.items():
                if write is not None and len(shadowed_reads) > 0:
                    newdesc = desc.clone()
                    # Versions already minted count too: a node can be renamed twice in one pass.
                    aliases = {name} | set(results[name])
                    newname = sdfg.add_datadesc(name, newdesc, find_new_name=True)

                    # Replace the write and any connected memlets with writes to the new data container.
                    rename_access(write[0], write[1], aliases, newname)

                    # Replace all dominated reads and connected memlets.
                    affected_states: set[SDFGState] = {write[0]} if isinstance(write[0], SDFGState) else set()
                    for read in shadowed_reads:
                        if isinstance(read[1], nd.AccessNode):
                            rename_access(read[0], read[1], aliases, newname)
                            if isinstance(read[0], SDFGState):
                                affected_states.add(read[0])
                        elif isinstance(read[1], InterstateEdge):
                            read[1].replace_dict({name: newname})
                        elif isinstance(read[1], ConditionalBlock):
                            read[1].replace_meta_accesses({name: newname})

                    # Propagate the rename across every NestedSDFG boundary
                    # touched by the renamed accesses: connector names, inner
                    # arrays catalog, inner accesses + memlets, symbol_mapping.
                    rename_into_nested_sdfgs(affected_states, name, newname)
                    results[name].add(newname)

    def report(self, pass_retval: Any) -> str | None:
        return f"Renamed {len(pass_retval)} scalars: {pass_retval}."

    @staticmethod
    def _inout_nsdfg_carried(sdfg: SDFG) -> set[str]:
        """Names threaded through a single ``NestedSDFG`` inout connector.

        A connector present in BOTH ``in_connectors`` and ``out_connectors`` reads
        and writes ONE inner array through one boundary; when both its outer sides
        reference the same array (``beta`` in / ``beta`` out) that array is a
        loop-carried value shared across the connector, not a privatizable
        per-iteration temporary. The write-shadow analysis, blind to that join,
        would give the read a different version (``beta_0``) from the write
        (``beta_1``); renaming the boundary memlets then leaves the connector --
        which must name the SAME array on both sides -- reading ``beta_0`` and
        writing ``beta_1``, an invalid inout connector (``NestedSDFG.validate``).
        This is aggravated when the NSDFG sits inside a Map: its edges terminate at
        the MapEntry/MapExit, so ``_propagate_rename_into_nsdfgs`` (which renames the
        connector only when the edge's own endpoint is the renamed AccessNode) never
        fires, while ``_rename_memlet_path`` still renames the pass-through memlets.
        Collect such names so the caller leaves them for the carry handling.
        """
        carried: set[str] = set()
        for state in sdfg.states():
            for n in state.nodes():
                if not isinstance(n, nd.NestedSDFG):
                    continue
                for conn in n.in_connectors.keys() & n.out_connectors.keys():
                    in_arrays = {
                        e.data.data
                        for e in state.in_edges(n)
                        if e.dst_conn == conn and e.data is not None and e.data.data
                    }
                    out_arrays = {
                        e.data.data
                        for e in state.out_edges(n)
                        if e.src_conn == conn and e.data is not None and e.data.data
                    }
                    carried |= in_arrays & out_arrays
        return carried

    # #
    #  Privatization of undominated (None-scope) loop-local scalars
    # #

    def _privatize_loop_local_undominated(
        self,
        sdfg: SDFG,
        name: str,
        accesses: set[tuple],
        results,
        index: AccessIndex | None = None,
        alone: bool = False,
    ):
        """Give a separate container to each loop's copy of a scalar whose reads are not dominated by a
        single write (the ``None`` write-scope), when it is provably loop-local: no upward-exposed use in
        any loop touching it (see :meth:`_carrier_free`). A scalar that may be read before it is written
        (a non-exhaustive ``if``) is loop-carried and is left alone.

        :param name: The size-1 transient scalar.
        :param accesses: The ``None``-scope ``(block, node-or-edge)`` accesses.
        :param results: Accumulator mapping the original name to new names.
        :param index: Where each container is accessed, shared by a run of queries; ``None`` builds one.
        :param alone: ``accesses`` are all there are, so the accesses of a single loop already own the container.
        """
        by_loop: dict[LoopRegion, list[tuple]] = defaultdict(list)
        for block, node in accesses:
            by_loop[innermost_loop(block)].append((block, node))
        if alone and len(by_loop) == 1:
            return
        index = index or AccessIndex(sdfg)
        if not self._carrier_free(sdfg, name, index):
            return

        for loop_accesses in by_loop.values():
            newname = sdfg.add_datadesc(name, sdfg.arrays[name].clone(), find_new_name=True)
            affected_states: set[SDFGState] = set()
            for block, node in loop_accesses:
                if isinstance(node, nd.AccessNode):
                    rename_access(block, node, {name}, newname)
                    if isinstance(block, SDFGState):
                        affected_states.add(block)
                elif isinstance(node, InterstateEdge):
                    node.replace_dict({name: newname})
            rename_into_nested_sdfgs(affected_states, name, newname)
            results[name].add(newname)

    @staticmethod
    def overwritten_unread(block: ControlFlowBlock, name: str, index: AccessIndex) -> bool:
        """Whether ``block`` is a state whose every access of ``name`` overwrites all of it and is read by nothing."""
        if not isinstance(block, SDFGState):
            return False
        desc = block.sdfg.arrays[name]
        accesses = index.nodes(block, name)
        return bool(accesses) and all(
            block.out_degree(node) == 0
            and block.in_degree(node) > 0
            and all(not e.data.is_empty() and ap.writes_whole_array(block, e, desc) for e in block.in_edges(node))
            for node in accesses
        )

    def _carrier_free(self, sdfg: SDFG, name: str, index: AccessIndex | None = None) -> bool:
        """Whether no value of ``name`` can flow from one loop to another, or out to non-loop scope.

        The undominated (``None``) write scope is one equivalence class with no def-use guarantee, so
        privatizing its loop groups independently is value-preserving only when every access of ``name``
        lives inside a loop that definitely defines it before reading it, and no such loop nests in
        another (a nested loop's last value is live out into its parent). Otherwise the producing group
        could be renamed away from its consumer (npbench ``vadv``).

        An access that only overwrites all of ``name``, read by nothing in its state, outside every loop holding another
        access (QE init_us_2's ``sk`` zeroed after the atom loop) is left out: each such loop defines ``name`` before
        reading it, so no read sees the overwrite.

        :param index: Where each container is accessed, built once for a run of queries; ``None`` builds one.
        """
        index = index or AccessIndex(sdfg)
        loops: set[LoopRegion] = set()
        kills: list[ControlFlowBlock] = []
        for block in (*index.states(name), *index.edge_sources(name)):
            if self.overwritten_unread(block, name, index):
                kills.append(block)
                continue
            loop = innermost_loop(block)
            if loop is None:
                return False
            loops.add(loop)
        # An unread overwrite inside a loop that reads the container feeds that read (amg_setup's ``rho``)
        for kill in kills:
            outer = innermost_loop(kill)
            while outer is not None:
                if outer in loops:
                    return False
                outer = innermost_loop(outer)
        for loop in loops:
            outer = innermost_loop(loop)
            while outer is not None:
                if outer in loops:
                    return False
                outer = innermost_loop(outer)
        must_def = MustDefinition(Accesses(name), index)
        return not any(must_def.exposed(loop) for loop in loops)


class PrivatizeScalarsAndArrays(ppl.Pass):
    """:class:`ScalarFission` then :class:`ArrayFission` as one pipeline, which recomputes the analyses both
    depend on only when the scalars' renames touched them.

    Applicable on its own (``PrivatizeScalarsAndArrays().apply_pass(sdfg, {})``) or as a unit of a larger
    pipeline: the fissions declare their analyses but cannot resolve them outside a pipeline.
    Returns ``{"ScalarFission": renames, "ArrayFission": renames}`` for the fissions that renamed something,
    without the analyses' results.
    """

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # One application per placement: a recipe that wants another round places it again.
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        # The analyses key their results by ``cfg_id``; a list left stale by an earlier inliner would let
        # the reachability analysis renumber it under the access-node analysis' cached result.
        sdfg.reset_cfg_list()
        fissions = [ScalarFission(), ArrayFission()]
        result = ppl.Pipeline(fissions).apply_pass(sdfg, {}) or {}
        renames = {type(f).__name__: result[type(f).__name__] for f in fissions if result.get(type(f).__name__)}
        return renames or None


class ArrayFission(ScalarFission):
    """
    Fission transient ARRAYS that every write provably overwrites in full, into separate data
    containers -- the array analogue of :class:`ScalarFission`.

    The renaming machinery is identical to the scalar case; what differs is the premise it needs.
    Versioning a container per dominating write is only value-preserving when that write is a
    must-def of the whole container, which is automatic for a scalar and has to be *proven* for an
    array. The proof lives entirely in :class:`~dace.transformation.passes.analysis.analysis.
    ArrayWriteShadowScopes`, which reports an array only when every one of its writes covers the
    full extent (all dimensions, unit stride, no WCR, not dynamic, not through a NestedSDFG
    connector). A partially written array, an array written only under a condition, or one whose
    extent cannot be simplified to the declared shape is never reported and so is never touched.

    A loop nest that stores the array element by element overwrites it too: :meth:`split_at_overwriting_blocks`.
    """

    def shadow_analysis(self) -> type:
        return ap.ArrayWriteShadowScopes

    def fission_sdfg(self, sdfg: SDFG, shadow_scope_dict: ap.WriteScopeDict, results: dict[str, set[str]]) -> None:
        super().fission_sdfg(sdfg, shadow_scope_dict, results)
        self.split_at_overwriting_blocks(sdfg, results)

    def split_at_overwriting_blocks(self, sdfg: SDFG, results: dict[str, set[str]]) -> None:
        """Version an array at each block of a row that overwrites all of it before reading any of it, and at each one
        from which on every block reads only what it stores itself.

        The write may be a whole loop nest storing one element per iteration (CloudSC's ``zdqs``, filled over the
        columns once for the melting and once for the condensation), which no single write node of the shadow scopes
        stands for. The row is the blocks of the innermost region holding every access; a loop's row also must not
        read a value the previous iteration left."""
        index = AccessIndex(sdfg)
        shapes = RegionShapes()
        named: set[str] | None = None
        referenced = referenced_containers(sdfg)
        # A version is a clone of an array under a new name, so the facts of the first one hold for all
        facts: symbolic.Facts | None = None
        for name, desc in list(sdfg.arrays.items()):
            if type(desc) is not data.Array or not self.accepts(desc) or desc.may_alias or name in referenced:
                continue
            # A state that only leaves the array undefined holds no value a version could keep
            states = [s for s in index.states(name) if not all(ap.left_undefined(s, n) for n in index.nodes(s, name))]
            writers = [s for s in states if any(s.in_degree(n) > 0 for n in index.nodes(s, name))]
            if not desc.lifetime.is_automatic or len(writers) < 2:
                continue
            if named is None:
                named = set(control_reads(sdfg))
            if name in named:
                continue
            region, row = common_row(states)
            if len(row) < 2 or any(region.in_degree(b) > 1 or region.out_degree(b) > 1 for b in region.nodes()):
                continue
            facts = facts or sdfg.facts()
            must_def = MustDefinition(DefiniteWrites(name, facts), index, shapes)
            whole = subsets.Range.from_array(desc)
            starts = {
                position
                for position, block in enumerate(row)
                if subsets_cover(list(must_def.gen(block).values()), whole, facts)
                and not must_def.block_exposed(block, {})
            }
            # From here on no block reads what another one left, however little each stores
            own = len(row)
            for block, inside in reversed(row.items()):
                if must_def.block_exposed(block, {}) and not stored_in_iteration(block, inside, name):
                    break
                own -= 1
            starts = sorted((starts | set(range(own, len(row)))) - {0})
            if not starts or (own > 0 and must_def.exposed(region)):
                continue
            for begin, end in zip(starts, [*starts[1:], len(row)]):
                newname = sdfg.add_datadesc(name, desc.clone(), find_new_name=True)
                for block, inside in list(row.items())[begin:end]:
                    for state in inside:
                        for node in index.nodes(state, name):
                            rename_access(state, node, {name}, newname)
                results[name].add(newname)
            index.forget(*states)

    def accepts(self, desc) -> bool:
        # Size-1 containers stay with ``ScalarFission``; the analysis has already discharged the
        # full-overwrite proof for everything else it reports.
        return desc.transient and desc.total_size != 1

    def report(self, pass_retval: Any) -> str | None:
        return f"Renamed {len(pass_retval)} arrays: {pass_retval}."
