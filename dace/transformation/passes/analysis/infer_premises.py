# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Premises the program itself implies, recorded as ``INFERRED`` facts: symbol bounds in the symbol repository, facts
about container contents in the premise repository.

:class:`InferPremises` runs one small pass per fact source: :class:`InferInBoundsExtents` (lower bounds on extent
symbols that always-executed accesses imply), :class:`InferDtypeBounds` (unsigned arrays are nonnegative) and
:class:`InferSignFacts` (transients every store into which is provably nonnegative: clips at zero, squares). The
sign facts of :class:`InferSignFacts` are dropped and rebuilt on a rerun, so one a later rewrite broke goes away; every
other fact only grows, so a rerun adds nothing it already recorded. Canonicalization runs it at ingest and again once
normalization has exposed accesses the frontend form hides. Properties of input values (injectivity, monotonicity,
symmetry, zero tails, level schedules) are never inferred: only a declaration states them, the caller's or a parallel
map's (:class:`~dace.transformation.passes.canonicalize.premises.declare_map_premises.DeclareMapPremises`).
"""

import dataclasses
from collections.abc import Collection
from typing import Any

import sympy

from dace import SDFG, symbolic
from dace.sdfg import facts_analysis, nodes
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import (
    BreakBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
)
from dace.sdfg.symbol_repo import UNSIGNED_TYPES
from dace.subsets import as_range
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import array_facts, loop_analysis


def range_runs(bounds: tuple[Any, Any, Any], facts: symbolic.Facts) -> bool:
    """Whether the map range ``bounds`` provably holds a point (``0:M`` may hold none)."""
    begin, end, step = map(sympy.sympify, bounds)
    return bool(step.is_number and step > 0 and symbolic.provably_le(begin, end, facts))


def map_runs(entry: nodes.EntryNode, facts: symbolic.Facts) -> bool:
    """Whether ``entry`` is a map every dimension of which provably holds a point."""
    return isinstance(entry, nodes.MapEntry) and all(range_runs(bounds, facts) for bounds in entry.map.range)


def scope_runs(state: SDFGState, entry: nodes.EntryNode) -> bool:
    """Whether everything in ``entry``'s scope runs whenever ``state`` does: every map in it provably iterates, and
    no nested SDFG in it propagates the accesses of its branches as if they ran."""
    facts = state.sdfg.facts()
    for node in state.scope_subgraph(entry).nodes():
        if isinstance(node, nodes.NestedSDFG):
            return False
        if isinstance(node, nodes.EntryNode) and not map_runs(node, facts):
            return False
    return True


def running_scope(block: ControlFlowBlock) -> ControlFlowRegion | None:
    """The outermost region of ``block``'s SDFG that runs ``block`` whenever it runs itself: past loops that provably
    iterate, up to a branch, a loop that may be empty, or the SDFG. ``None`` when a conditional edge or an early exit
    may skip ``block`` in its own region."""
    held = None
    region = block.parent_graph
    while region is not None:
        exits = ReturnBlock if isinstance(region, SDFG) else (BreakBlock, ContinueBlock, ReturnBlock)
        if any(not e.data.is_unconditional() for e in region.edges()) or any(
            isinstance(b, exits) for b in region.all_control_flow_blocks()
        ):
            return held
        held = region
        if not isinstance(region, LoopRegion) or not loop_analysis.loop_provably_at_least_one_iteration(region):
            return held
        region = region.parent_graph
    return held


def always_runs(block: ControlFlowBlock) -> bool:
    """Whether ``block`` runs on every execution of the root SDFG: no conditional around it, only loops and maps that
    provably iterate, no conditional edge or early exit in what holds it, up through every nested SDFG."""
    while True:
        sdfg = running_scope(block)
        if not isinstance(sdfg, SDFG):
            return False
        node = sdfg.parent_nsdfg_node
        if node is None:
            return True
        state = sdfg.parent
        scopes = state.scope_dict()
        entry = scopes[node]
        while entry is not None:
            assert isinstance(entry, nodes.EntryNode)
            if not map_runs(entry, state.sdfg.facts()):
                return False
            entry = scopes[entry]
        block = state


def single_symbol_bound(slack: sympy.Expr, names: frozenset[str]) -> tuple[str, int] | None:
    """``(s, k)`` when ``slack >= 0`` says ``s >= k`` for one root symbol ``s`` (``a * s + c`` with ``a > 0``)."""
    slack = sympy.expand(slack)
    free = slack.free_symbols
    if len(free) != 1:
        return None
    (sym,) = free
    if str(sym) not in names or not slack.is_polynomial(sym):
        return None
    poly = sympy.Poly(slack, sym)
    if poly.degree() != 1:
        return None
    a, c = poly.all_coeffs()
    if not (a.is_Integer and c.is_Integer and a > 0):
        return None
    return str(sym), int(sympy.ceiling(-c / a))


def infer_in_bounds_extents(sdfg: SDFG) -> dict[str, int]:
    """Declare on ``sdfg`` (the root) the single-symbol lower bounds its always-executed accesses imply; returns them."""
    names = frozenset(sdfg.free_symbols)
    bounds: dict[str, int] = {}
    # The graph is only read here, so one facts derivation per SDFG serves every proof
    with memoize_facts(sdfg):
        for nested in sdfg.all_sdfgs_recursive():
            node = nested.parent_nsdfg_node
            if node is not None and any(str(v) != k for k, v in node.symbol_mapping.items() if k in names):
                continue
            for state in nested.states():
                if not always_runs(state):
                    continue
                scopes = state.scope_dict()
                for an in state.data_nodes():
                    if scopes[an] is not None:
                        continue
                    shape = nested.arrays[an.data].shape
                    for edge in state.all_edges(an):
                        memlet = edge.data
                        if memlet.is_empty() or memlet.dynamic or memlet.data != an.data:
                            continue
                        # A nested SDFG's subset is propagated over its branches; its own accesses are visited with it.
                        other = edge.dst if edge.src is an else edge.src
                        if isinstance(other, nodes.NestedSDFG):
                            continue
                        # A map's memlet is propagated over its range, which may be empty
                        if isinstance(other, nodes.ExitNode):
                            other = state.entry_node(other)
                        if isinstance(other, nodes.EntryNode) and not scope_runs(state, other):
                            continue
                        subset = memlet.src_subset if edge.src is an else memlet.dst_subset
                        subset = subset if subset is not None else memlet.subset
                        if subset is None:
                            continue
                        window = as_range(subset)
                        if len(window) != len(shape):
                            continue
                        for (begin, end, _), extent in zip(window.ndrange(), shape):
                            for slack in (begin, extent - 1 - end):
                                found = single_symbol_bound(symbolic.pystr_to_symbolic(str(slack)), names)
                                if found is not None and found[1] > bounds.get(found[0], -(1 << 62)):
                                    bounds[found[0]] = found[1]
    for name, low in sorted(bounds.items()):
        relation = symbolic.comparison_relation(sympy.Ge(symbolic.symbol(name), low))
        if relation is not None and low > 1:
            sdfg.add_symbol_relation(relation)
    return {name: low for name, low in bounds.items() if low > 1}


#: Origin of the sign premise an unsigned dtype fixes; no rewrite of a store can break it.
DTYPE_ORIGIN = "unsigned dtype"


def infer_dtype_bounds(sdfg: SDFG) -> int:
    """Declare a nonnegative ``BOUND`` on every unsigned argument array of ``sdfg`` (the root); returns how many were new."""
    added = 0
    for name, desc in sdfg.arrays.items():
        fact = symbolic.Premise(symbolic.PremiseKind.BOUND, sympy.Integer(0))
        if desc.transient or desc.dtype not in UNSIGNED_TYPES or fact in sdfg.data_assumptions(name):
            continue
        sdfg.add_data_assumption(
            name, dataclasses.replace(fact, source=symbolic.PremiseSource.INFERRED, origin=DTYPE_ORIGIN)
        )
        added += 1
    return added


#: Where a recorded inferred sign premise comes from: every store the program performs is nonnegative.
SIGN_ORIGIN = "every store is nonnegative"

#: Origin of a recorded inferred sign premise whose proof reads a declared premise.
SIGN_FROM_DECLARED_ORIGIN = "every store is nonnegative from declared premises"


def is_sign_premise(fact: symbolic.Premise) -> bool:
    """Whether ``fact`` is a sign premise :func:`infer_sign_facts` records: a ``BOUND`` from zero with no upper end."""
    return fact.kind is symbolic.PremiseKind.BOUND and fact.lo == 0 and fact.hi is None


def recorded_signs(sdfg: SDFG) -> set[str]:
    """The containers with a recorded nonnegative premise (declared or already inferred)."""
    return {name for name in sdfg.arrays if any(fact.is_nonnegative() for fact in sdfg.data_assumptions(name))}


def proven_alone(facts: Collection[symbolic.Premise]) -> bool:
    """Whether ``facts`` establish their container without any declared premise: every sign premise in them is
    inferred from the program alone."""
    signs = [fact for fact in facts if fact.is_nonnegative()]
    return bool(signs) and all(
        fact.source is symbolic.PremiseSource.INFERRED and fact.origin in (SIGN_ORIGIN, DTYPE_ORIGIN) for fact in signs
    )


def infer_sign_facts(sdfg: SDFG) -> int:
    """Record ``INFERRED`` nonnegative ``BOUND`` on every transient every store into which is provably nonnegative; returns
    how many were new. The proof is the CPF ``Gen``: every store nonnegative holds at every point, assuming the
    flow-sensitive premises at each nesting point (``data_facts_at``: entry facts killed by a write, joined by
    intersection, dropped at loop headers, translated into nested SDFGs), never local assumptions alone. A rerun
    re-derives the exact set and drops facts whose proof a later rewrite broke. The origin tells whether the proof
    reads a declared premise."""
    added = 0
    resolver = facts_analysis.FactsAnalysis()
    for subsdfg in sdfg.all_sdfgs_recursive():
        assumed = recorded_signs(subsdfg) - array_facts.written_containers(subsdfg)
        seeds = {name for name in recorded_signs(subsdfg) if proven_alone(subsdfg.data_assumptions(name))}
        if subsdfg is not sdfg:
            node = subsdfg.parent_nsdfg_node
            state = subsdfg.parent
            if node is None or not isinstance(state, SDFGState):
                continue
            parent_facts = {name: resolver.data_facts_at(state, name) for name in state.sdfg.arrays}
            outer_known = {name for name, facts in parent_facts.items() if any(fact.is_nonnegative() for fact in facts)}
            child_written = array_facts.written_containers(subsdfg)
            for edge in state.in_edges(node):
                if (
                    edge.dst_conn
                    and not edge.data.is_empty()
                    and edge.data.data in outer_known
                    and edge.dst_conn not in child_written
                ):
                    assumed.add(edge.dst_conn)
                    if proven_alone(parent_facts[edge.data.data]):
                        seeds.add(edge.dst_conn)
            clean_outer = {name for name in outer_known if proven_alone(parent_facts[name])}
            for name, value in node.symbol_mapping.items():
                if array_facts.parses_nonnegative(str(value), outer_known):
                    assumed.add(name)
                    if array_facts.parses_nonnegative(str(value), clean_outer):
                        seeds.add(name)
        proven = array_facts.nonnegative_containers(subsdfg, frozenset(assumed))
        bare = array_facts.nonnegative_containers(subsdfg, frozenset(seeds))
        stored = array_facts.written_containers(subsdfg)
        for name in sorted(proven):
            desc = subsdfg.arrays.get(name)
            # Only what a store establishes: a transient no store writes proves nothing
            if desc is None or not desc.transient or name not in stored:
                continue
            origin = SIGN_ORIGIN if name in bare else SIGN_FROM_DECLARED_ORIGIN
            existing = [
                fact
                for fact in subsdfg.data_assumptions(name)
                if is_sign_premise(fact) and not fact.strict and fact.source is symbolic.PremiseSource.INFERRED
            ]
            if any(fact.origin == origin for fact in existing):
                continue
            for fact in existing:
                subsdfg.premise_repo.data[name].discard(fact)
            subsdfg.add_data_assumption(
                name,
                symbolic.Premise(
                    symbolic.PremiseKind.BOUND,
                    sympy.Integer(0),
                    source=symbolic.PremiseSource.INFERRED,
                    origin=origin,
                ),
            )
            added += 1
        for name in list(subsdfg.premise_repo.data.keys()):
            facts = subsdfg.premise_repo.data[name]
            for fact in [fact for fact in facts if fact.source is symbolic.PremiseSource.INFERRED]:
                if is_sign_premise(fact) and fact.origin != DTYPE_ORIGIN and name not in proven:
                    facts.discard(fact)
    return added


@transformation.explicit_cf_compatible
class InferInBoundsExtents(ppl.Pass):  # type: ignore[type-var]  # decorator is typed for instances
    """:func:`infer_in_bounds_extents` as a recipe unit, for the accesses lifting and parallelization surface."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, int] | None:
        return infer_in_bounds_extents(sdfg) or None


@transformation.explicit_cf_compatible
class InferDtypeBounds(ppl.Pass):  # type: ignore[type-var]  # decorator is typed for instances
    """:func:`infer_dtype_bounds` as a recipe unit: the value range a dtype fixes."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        return infer_dtype_bounds(sdfg) or None


@transformation.explicit_cf_compatible
class InferSignFacts(ppl.Pass):  # type: ignore[type-var]  # decorator is typed for instances
    """:func:`infer_sign_facts` as a recipe unit: the signs the program computes (clips at zero, squares)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        return infer_sign_facts(sdfg) or None


class InferPremises(ppl.Pipeline):
    """Every premise the program implies, one subpass per source. Symbol bounds go to the symbol repository, data facts
    to the premise repository. A rerun drops and rebuilds the inferred sign facts; the others only grow."""

    CATEGORY: str = "Canonicalization"

    def __init__(self):
        super().__init__([InferInBoundsExtents(), InferDtypeBounds(), InferSignFacts()])

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """Run the subpasses on results of their own."""
        return super().apply_pass(sdfg, {})
