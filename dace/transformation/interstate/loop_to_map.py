# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loop to map transformation"""

import contextlib
import contextvars
import copy
import enum
import itertools
import warnings
from collections import ChainMap, Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from math import inf
from re import findall
from typing import Any, NamedTuple, Optional

import sympy as sp
from ordered_set import OrderedSet

from dace import data as dt
from dace import dtypes, memlet, nodes, properties, subsets, symbolic
from dace import sdfg as sd
from dace.config import Config
from dace.cpf_lowering import LoopClass
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import Scan
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.sdfg import SDFG, InterstateEdge, SDFGState, dealias
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.propagation import align_memlet, propagate_memlet, propagate_subset
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.sdfg import interstate_bound_names, scope_bound_names
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SymbolResolver,
    is_written,
)
from dace.sdfg.symbol_repo import bound_names
from dace.sdfg.type_inference import infer_expr_type
from dace.sdfg.utils import data_in_edges
from dace.symbolic import as_basic
from dace.transformation import helpers
from dace.transformation import transformation as xf
from dace.transformation.dataflow.wcr_conversion import wcr_operator
from dace.transformation.passes.analysis import array_facts, canon_stats, loop_analysis, smt_dependence
from dace.transformation.passes.analysis.loop_analysis import innermost_loop
from dace.transformation.passes.parallelization.facts import SolverFacts
from dace.transformation.passes.scalar_fission import subsets_cover

IndexExpr = str | int | symbolic.SymbolicType
#: What a write guarantees in :func:`read_before_written`: a whole container, or elements and the scope storing them
Store = str | tuple[str, subsets.Subset, nodes.EntryNode | None]


def _align_itersym(expr, itersym):
    """Re-point free symbols named like ``itersym`` at ``itersym``: same-named sympy symbols
    with different assumptions are distinct objects and silently mismatch in ``.match()``."""
    repl = {s: itersym for s in expr.free_symbols if s.name == itersym.name and s is not itersym}
    return expr.subs(repl) if repl else expr


def _check_range(subset, a, itersym, b, step, span=None, memo: dict | None = None):
    """Whether some dimension of ``subset`` starts at ``a*itersym+b``. ``span`` (``end - start`` of the loop) marks
    a WRITE, whose dimension must moreover be disjoint across iterations: ``Q[k:M, :]`` under ``k`` is not.

    :param memo: verdicts of earlier calls (:attr:`LiftInvariants.check_range`). The answer is a function of the
                 subset's bounds and the other arguments alone, so a sweep re-probing the same accesses asks once.
    """
    key = None
    if memo is not None:
        # Typed: a ``SymExpr`` compares equal to its main expression, a Python int to a SymPy one.
        bounds = tuple(tuple((type(x), x) for x in rng) for rng in subset.ndrange())
        key = (bounds, a, itersym, b, step, span)
        cached = memo.get(key)
        if cached is not None:
            return cached
    found = False
    for rb, re_, rs in subset.ndrange():
        # ``ndrange()`` yields plain ints as well as sympy expressions, and an int has no ``match``
        # -- a fixed-slot write such as a scalar's ``[0]`` would raise instead of failing the test.
        rb = _align_itersym(sp.sympify(rb), itersym)
        # The LOWER bound is what identifies the element this iteration starts at. Matching the
        # upper bound instead whenever the lower one happened to fold to ``0`` accepted a range
        # that GROWS with the iteration -- ``a[0:i+1]`` reads as "uniquely indexed by ``i``" while
        # every iteration rewrites element 0. tsvc_2_5 ``wf_diff_skew`` is the wavefront it
        # parallelized; the branch only ever fired on a 0-based range, which is never injective.
        m = rb.match(a * itersym + b)
        if m is None and rb.has(sp.Mul):
            # A product hides the slope: ``2*nc*(2*i*nc + j)`` is ``2*nc*j + 4*i*nc**2``
            rb = sp.expand(rb)
            m = rb.match(a * itersym + b)
        if m is None:
            continue
        if (abs(m[a]) >= 1) != True and not slope_covers_width(m[a] * step, rb, sp.sympify(re_)):
            continue
        if span is not None and not symbolic.slabs_disjoint(
            m[a] * step, rb, _align_itersym(sp.sympify(re_), itersym), rs, m[a] * span
        ):
            continue
        found = True
        break
    if memo is not None:
        memo[key] = found
    return found


def slope_covers_width(stride: Any, begin: Any, end: Any) -> bool:
    """Whether the range ``begin:end+1`` provably fits in ``|stride|``, a symbolic slope such as ``4 * nc**2`` whose
    distance from 0 is unknown: where the slope is 0 the range is empty, so iterations still store apart."""
    width = end - begin + 1
    return any(
        symbolic.provably_nonnegative(symbolic.simplify(bound - width), symbolic.Facts.none())
        for bound in (stride, -stride)
    )


def moves_within_an_iteration(subset: subsets.Subset | None, itersym, varying: set[str]) -> bool:
    """Whether a dimension of ``subset`` names both the iterator and a symbol varying inside an iteration: ``A[2 * i + j]``
    under a loop over ``j`` is not one element per iteration, whatever :func:`_check_range` reads off its ``a*i+b``."""
    for rng in subset.ndrange() if subset is not None and varying else ():
        names = {s.name for bound in rng[:2] for s in sp.sympify(bound).free_symbols}
        if itersym.name in names and names & varying:
            return True
    return False


def pinned_once_swept(
    sdfg: SDFG, data: str, subset: subsets.Subset, loop: LoopRegion, varying: set[str], facts: symbolic.Facts
) -> subsets.Range:
    """What one iteration of ``loop`` touches of ``data`` through ``subset``, as the dimensions that hold still in it:
    ``subset`` widened over the iterators of the loops and maps inside ``loop``, less every dimension still naming a
    symbol of ``varying`` (one the body assigns, or an iterator of unknown range)."""
    ranges: dict[str, subsets.Range | None] = {}

    def note(name: str, rng: subsets.Range | None) -> None:
        # One name over two ranges is no single box
        ranges[name] = rng if name not in ranges or ranges[name] == rng else None

    for region in loop.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region is not loop and region.loop_variable:
            bounds = [f(region) for f in (loop_analysis.get_init_assignment, loop_analysis.get_loop_end)]
            stride = loop_analysis.get_loop_stride(region)
            known = None not in bounds and stride is not None and step_direction(stride, facts) == 1
            note(region.loop_variable, subsets.Range([(*bounds, stride)]) if known else None)
    for state in loop.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                for param, rng in zip(node.map.params, node.map.range):
                    note(param, subsets.Range([rng]))
    hull = swept_hull(
        subset,
        [(name, as_basic(rng[0][0]), as_basic(rng[0][1])) for name, rng in reversed(ranges.items()) if rng is not None],
        facts,
    )
    if hull is not None:
        subset = hull
    for _ in range(len(ranges)):
        named = sorted(n for n in subset.free_symbols if ranges.get(n) is not None)
        if not named:
            break
        subset = propagate_subset(
            [memlet.Memlet(data=data, subset=subset)], sdfg.arrays[data], [named[0]], ranges[named[0]], facts
        ).subset
    return subsets.Range(
        [rng for rng in subset.ndrange() if not varying & {s.name for b in rng[:2] for s in sp.sympify(b).free_symbols}]
    )


def swept_hull(
    subset: subsets.Subset, bounds: list[tuple[str, Any, Any]], facts: symbolic.Facts
) -> subsets.Range | None:
    """The box ``subset`` sweeps while each ``(name, lo, hi)`` of ``bounds`` (innermost first) runs, each dimension
    from the least value of its begin to the largest of its end (:func:`value_interval`). The slopes may be symbols
    whose sign follows from the ranges being nonempty (``2 * nc * j + k`` over ``j, k`` in ``[0, 2 * nc - 1]``),
    which propagation cannot widen over, and a clamp ``Min(nc - 1, Max(0, e))`` stays in its own range whatever
    ``e``. ``None`` when a dimension cannot be bounded so."""
    if not bounds:
        return None
    nonempty = facts.with_relations(symbolic.Relation(symbolic.RelationKind.LE, lo, hi) for unused, lo, hi in bounds)
    dims = []
    for begin, end, unused in subset.ndrange():
        low = value_interval(sp.sympify(begin), bounds, nonempty)[0]
        high = value_interval(sp.sympify(end), bounds, nonempty)[1]
        if low is None or high is None:
            return None
        dims.append((low, high, 1))
    return subsets.Range(dims)


def value_interval(value: Any, bounds: list[tuple[str, Any, Any]], facts: symbolic.Facts) -> tuple[Any, Any]:
    """The least and largest value of ``value`` while ``bounds`` run, either ``None`` where unknown, by interval
    arithmetic: an affine part exactly (:func:`array_facts.extreme`), a sum termwise, a product of a fixed factor and
    a bounded one scaled, a ``Max`` at least any argument's least and a ``Min`` at most any argument's largest, so
    ``Min(nc - 1, Max(0, e))`` lies in ``[Min(nc - 1, 0), nc - 1]`` whatever ``e``."""
    names = {name for name, unused, unused2 in bounds}
    if not names & {str(x) for x in value.free_symbols}:
        return value, value
    # An extremum or a division is no affine part: bound it structurally
    if not value.has(sp.Min, sp.Max, sp.floor, sp.Mod) and not value.atoms(sp.Function):
        try:
            exact = array_facts.extreme(value, bounds, False, facts), array_facts.extreme(value, bounds, True, facts)
        except (TypeError, ValueError):
            exact = (None, None)
        if None not in exact:
            return exact
    if isinstance(value, sp.Add):
        parts = [value_interval(term, bounds, facts) for term in value.args]
        lows, highs = [p[0] for p in parts], [p[1] for p in parts]
        return (None if None in lows else sp.Add(*lows)), (None if None in highs else sp.Add(*highs))
    if isinstance(value, sp.Mul):
        fixed = [f for f in value.args if not names & {str(x) for x in f.free_symbols}]
        moving = [f for f in value.args if names & {str(x) for x in f.free_symbols}]
        if len(moving) != 1:
            return None, None
        low, high = value_interval(moving[0], bounds, facts)
        if low is None or high is None:
            return None, None
        scale = sp.Mul(*fixed)
        direction = array_facts.sign(scale, facts)
        if direction is not None:
            return (scale * low, scale * high) if direction > 0 else (scale * high, scale * low)
        return extremum([scale * low, scale * high], False, facts), extremum([scale * low, scale * high], True, facts)
    if isinstance(value, (sp.Min, sp.Max)):
        parts = [value_interval(arg, bounds, facts) for arg in value.args]
        lows, highs = [p[0] for p in parts], [p[1] for p in parts]
        upper = isinstance(value, sp.Max)
        # A Max is at least its arguments' least values, a Min at most their largest
        bounded = [x for x in (lows if upper else highs) if x is not None]
        partial = extremum(bounded, upper, facts) if bounded else None
        whole = highs if upper else lows
        full = None if None in whole else extremum(whole, upper, facts)
        return (partial, full) if upper else (full, partial)
    return None, None


def extremum(values: list[Any], upper: bool, facts: symbolic.Facts) -> Any:
    """The largest (``upper``) or least of ``values``, those another one provably dominates left out; an unevaluated
    ``Max``/``Min`` of the rest (evaluating one compares its arguments pairwise, slowly). Values that hold an extremum
    are kept unproven."""

    def above(a: Any, b: Any) -> bool:
        # ``a`` dominates ``b``
        low, high = (b, a) if upper else (a, b)
        return symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, low, high), facts)

    kept: list[Any] = []
    for value in dict.fromkeys(values):
        plain = not sp.sympify(value).has(sp.Min, sp.Max)
        rivals = [k for k in kept if plain and not sp.sympify(k).has(sp.Min, sp.Max)]
        if any(above(k, value) for k in rivals):
            continue
        kept = [k for k in kept if k not in rivals or not above(value, k)] + [value]
    if len(kept) == 1:
        return kept[0]
    return sp.Max(*kept, evaluate=False) if upper else sp.Min(*kept, evaluate=False)


def _through_symbol_mapping(subset: subsets.Subset, nsdfg_node: nodes.NestedSDFG) -> subsets.Subset:
    """Copy of an inner ``subset`` in terms of the outer symbols; matches by name, so the inner
    symbol's dtype does not matter."""
    outer = copy.deepcopy(subset)
    inner_syms = {s for rng in outer.ndrange() for x in rng if symbolic.issymbolic(x) for s in x.free_symbols}
    outer.replace(
        {
            s: symbolic.pystr_to_symbolic(nsdfg_node.symbol_mapping[s.name])
            for s in inner_syms
            if s.name in nsdfg_node.symbol_mapping
        }
    )
    return outer


def _nested_writes_iter_indexed(nsdfg_node, conn, itersym, a, b, step, span, start, varying: set[str]) -> bool:
    """Whether every write to ``conn``'s array INSIDE ``nsdfg_node`` is indexed by the (mapped)
    iteration variable.

    A NestedSDFG loop body propagates a whole-array external write memlet (union over the loop)
    that hides the per-iteration write. Look past the connector: rewrite inner write subsets
    through ``symbol_mapping`` into the outer itersym; each must match the ``a*i+b`` pattern
    :func:`_check_range` enforces. Conservative: needs ≥1 inner write and ALL must pass; nested
    NestedSDFGs recurse, composing symbol maps.

    Example: ``for i: if c: b[i] = a[i] + 1`` after a ``LoopToMap -> MapToForLoop`` round-trip
    (guard forced a NestedSDFG body). The external connector memlet ``b[0:N]`` (union, no ``i``)
    fails _check_range, but the inner ``b[i]`` maps through {i: i} to ``b[i]`` → matches ``1*i+0``
    → independence proven → LoopToMap fires.

    :param nsdfg_node: NestedSDFG node feeding the outer write.
    :param conn: output connector (== inner array name) written.
    :param itersym: outer loop iteration symbol.
    :param span: ``end - start`` of the outer loop, see :func:`_check_range`.
    :param start: The first iterate of the outer loop.
    :param varying: Symbols varying inside one outer iteration, see :func:`loop_varying_symbols`.
    :returns: True iff every inner write to ``conn`` is iter-indexed, and any two distinct ones never meet.
    """
    found = False
    written: dict[str, subsets.Subset] = {}
    varying = varying | loop_varying_symbols(nsdfg_node.sdfg)
    for state in nsdfg_node.sdfg.states():
        for dn in state.data_nodes():
            if dn.data != conn or state.in_degree(dn) == 0:
                continue
            for e in state.in_edges(dn):
                # An EMPTY memlet is a happens-before edge, not a write: it moves no data and has
                # no subset, so reading it as a write would refuse a perfectly parallel body (the
                # same skip the outer per-array write walk applies).
                if e.data is not None and e.data.is_empty():
                    continue
                if e.data is None or e.data.wcr is not None:
                    return False
                if isinstance(e.src, nodes.NestedSDFG):
                    if not _nested_writes_iter_indexed(e.src, e.src_conn, itersym, a, b, step, span, start, varying):
                        return False
                    found = True
                    continue
                dst_subset = e.data.get_dst_subset(e, state)
                if dst_subset is None:
                    return False
                outer = _through_symbol_mapping(dst_subset, nsdfg_node)
                if not _check_range(outer, a, itersym, b, step, span) or moves_within_an_iteration(
                    outer, itersym, varying
                ):
                    return False
                found = True
                # ``b[i]`` and ``b[i + 1]`` are each one-to-one, and meet across two iterations
                if str(outer) not in written and not all(
                    meet_within_one_iteration(outer, other, itersym, step, start, varying) for other in written.values()
                ):
                    return False
                written[str(outer)] = outer
    return found


def meet_within_one_iteration(
    first: subsets.Subset, second: subsets.Subset, itersym, step, start, varying: set[str]
) -> bool:
    """Whether two subsets of one body never share an element across two iterations: some dimension is the same
    one-to-one index in both, or keeps them apart in any iteration pair."""
    return any(
        low == high
        and other_low == other_high
        and not varying & {s.name for s in sp.sympify(low).free_symbols | sp.sympify(other_low).free_symbols}
        and (
            _same_injective_index(low, other_low, itersym)
            or _dim_provably_disjoint(low, other_low, itersym, step, start)
        )
        for (low, high, _), (other_low, other_high, _) in zip(first.ndrange(), second.ndrange())
    )


class Access(NamedTuple):
    """One access a nested SDFG makes (:func:`exact_accesses`): its memlet, and the branch conditions it runs under
    inside the nested SDFG in the caller's names (``None``: none known)."""

    memlet: memlet.Memlet
    guard: sp.Basic | None = None
    #: A write that a tasklet makes from a read of the same element (or that read): a read-modify-write, a reduction once
    #: its container is accumulated
    update: bool = False

    @property
    def subset(self) -> subsets.Subset:
        return self.memlet.subset

    @property
    def wcr(self) -> str | None:
        return self.memlet.wcr


def clamp_bindings(sdfg: SDFG) -> dict[str, sp.Basic]:
    """The symbols ``sdfg``'s top-level chain sets once and then clamps, with their final values as ``Min``/``Max``:
    ``ci = e; if e < 0: ci = 0; if ci > nc - 1: ci = nc - 1`` binds ``ci`` to ``Min(Max(e, 0), nc - 1)`` (mg's
    prolongation). Each clamp is a one-branch conditional on ``s < c`` (or ``<=``, a ``Max``) or ``s > c`` (a ``Min``),
    ``s`` the symbol or its value so far, whose branch sets the symbol to ``c`` and reads it nowhere else; nothing
    else reads the symbol before its last clamp."""
    chain: list[ControlFlowBlock] = []
    block: ControlFlowBlock | None = sdfg.start_block
    while block is not None and block not in chain:
        chain.append(block)
        out = sdfg.out_edges(block)
        block = out[0].dst if len(out) == 1 and out[0].data.is_unconditional() else None
    if block is not None or len(chain) != sdfg.number_of_nodes():
        return {}
    values: dict[str, sp.Basic] = {}
    final: dict[str, int] = {}
    reads: dict[str, list[int]] = defaultdict(list)
    for position, block in enumerate(chain):
        clamp = clamp_of(block, values)
        if clamp is not None:
            name, value = clamp
            values[name], final[name] = value, position
            continue
        inside = block.free_symbols if isinstance(block, SDFGState) else block.used_symbols(all_symbols=False)
        for name in {str(x) for x in inside}:
            reads[name].append(position)
        if isinstance(block, ControlFlowRegion) and interstate_bound_names(block) & values.keys():
            for name in interstate_bound_names(block) & values.keys():
                final[name] = -1
        for edge in sdfg.out_edges(block):
            for name in edge.data.read_symbols():
                reads[name].append(position)
            for name, text in edge.data.assignments.items():
                values[name] = symbolic.pystr_to_symbolic(text) if name not in values else None
                final[name] = position if name not in final else -1
    return {
        name: value
        for name, value in values.items()
        if value is not None
        and final.get(name, -1) >= 0
        and isinstance(value, (sp.Min, sp.Max))
        and all(position > final[name] for position in reads.get(name, ()))
    }


def clamp_of(block: ControlFlowBlock, values: dict[str, sp.Basic]) -> tuple[str, sp.Basic] | None:
    """``(s, Max(v, c))`` or ``(s, Min(v, c))`` when ``block`` clamps ``s``, whose value so far is ``v`` (see
    :func:`clamp_bindings`)."""
    if not isinstance(block, ConditionalBlock) or len(block.branches) != 1 or block.branches[0][0] is None:
        return None
    condition, branch = block.branches[0]
    sets = [(e, n, t) for e in branch.all_interstate_edges() for n, t in e.data.assignments.items()]
    if len(sets) != 1 or not all(isinstance(b, SDFGState) for b in branch.nodes()):
        return None
    edge, name, text = sets[0]
    if name not in values or values[name] is None or not edge.data.is_unconditional():
        return None
    if any(name in {str(x) for x in st.free_symbols} for st in branch.nodes()):
        return None
    try:
        relation = symbolic.pystr_to_symbolic(condition.as_string)
        bound = symbolic.pystr_to_symbolic(text)
    except Exception:
        return None
    if name in {str(x) for x in bound.free_symbols} or not isinstance(relation, sp.core.relational.Relational):
        return None
    left, right = relation.lhs, relation.rhs
    current = values[name]
    # A flag (``s = a > b``) is no number to clamp; a plain symbol is a ``Boolean`` too, so test the boolean forms
    flags = (sp.core.relational.Relational, sp.logic.boolalg.BooleanFunction, sp.logic.boolalg.BooleanAtom)
    if any(isinstance(v, flags) for v in (left, right, current, bound)):
        return None
    if not any(symbolic.simplify(left - x) == 0 for x in (sp.Symbol(name), current)) and str(left) != name:
        return None
    if symbolic.simplify(right - bound) != 0:
        return None
    if isinstance(relation, (sp.StrictLessThan, sp.LessThan)):
        return name, sp.Max(current, bound, evaluate=False)
    if isinstance(relation, (sp.StrictGreaterThan, sp.GreaterThan)):
        return name, sp.Min(current, bound, evaluate=False)
    return None


def nested_bindings(state: SDFGState, ns: nodes.NestedSDFG) -> dict[str, sp.Basic]:
    """The symbols ``ns`` assigns exactly once, or clamps (:func:`clamp_bindings`), with their values in the namespace
    outside it where they read only symbols and the arrays it receives or the constant tables it reads (named as the
    outer containers): ``target = imelt[jm]``. A value that reads anything else is left out."""
    outer = {e.dst_conn: e.data.data for e in state.in_edges(ns) if e.dst_conn} | {
        e.src_conn: e.data.data for e in state.out_edges(ns) if e.src_conn
    }
    # A constant table is no connector: the nest reads it by its name
    top = state.sdfg
    while top.parent_sdfg is not None:
        top = top.parent_sdfg
    outer |= {name: name for name in top.constants}
    counts: Counter = Counter(name for edge in ns.sdfg.all_interstate_edges() for name in edge.data.assignments)
    found: dict[str, sp.Basic] = {}
    values = [
        (name, text)
        for edge in ns.sdfg.all_interstate_edges()
        for name, text in edge.data.assignments.items()
        if counts[name] == 1
    ]
    values += [(name, value) for name, value in clamp_bindings(ns.sdfg).items()]
    for name, text in values:
        try:
            value = text if isinstance(text, sp.Basic) else symbolic.pystr_to_symbolic(text)
        except Exception:
            continue
        arrays = {str(a.args[0]) for a in value.atoms(symbolic.Subscript)}
        if arrays <= outer.keys():
            found[name] = value.replace(
                lambda x: isinstance(x, symbolic.Subscript),
                lambda x: symbolic.Subscript(sp.Symbol(outer[str(x.args[0])]), *x.args[1:]),
            )
    return found


def resolved(expr: sp.Basic, bindings: dict[str, sp.Basic], assigned: set[str]) -> sp.Basic | None:
    """``expr`` with every assigned symbol replaced by its binding, or ``None`` while one without a binding remains."""
    for depth in range(8):
        pending = {s: bindings[s.name] for s in expr.free_symbols if s.name in bindings}
        if not pending:
            break
        expr = expr.xreplace(pending)
    return None if {s.name for s in expr.free_symbols} & assigned else expr


def access_guard(
    block: SDFGState, ns: nodes.NestedSDFG, bindings: dict[str, sp.Basic], assigned: set[str], scope: set[str]
) -> sp.Basic | None:
    """The conditions inside ``ns`` that hold wherever ``block`` runs and can be written in the namespace outside it, as
    a list of conjuncts; those that cannot (they read data computed inside) are left out, which only weakens the guard."""
    held = cfg_analysis.collect_enclosing_conditions(block, stop=ns.sdfg)
    todo, kept = [held], []
    while todo:
        c = todo.pop()
        if isinstance(c, sp.And) or type(c).__name__ == "AND":
            todo += c.args
        elif c != sp.true and (r := resolved(c, bindings, assigned)) is not None:
            r = r.xreplace({sp.Symbol(k): sp.sympify(v) for k, v in ns.symbol_mapping.items()})
            bases = {str(a.args[0]) for a in r.atoms(symbolic.Subscript)}
            names = {str(x) for x in r.free_symbols} - bases
            # Data the nest holds in a scratch scalar (``x_index > 0``) means nothing outside it
            if not names & scope and not names & set(ns.sdfg.arrays):
                kept.append(r)
    return symbolic.pystr_to_symbolic(" and ".join(f"({c})" for c in kept)) if kept else None


def exact_accesses(
    state: SDFGState, e: gr.MultiConnectorEdge[memlet.Memlet], symbols: SymbolResolver | None = None
) -> list[Access] | None:
    """The accesses of ``e``'s array that the nested SDFG behind ``e`` really makes, one memlet each (a reduction keeps
    its WCR), when ``e`` joins a nested SDFG to the array directly or through one map scope (a MapExit's output for
    writes, a MapEntry's input for reads), each propagated over the map; ``None`` (the caller keeps ``e``'s bounding box)
    when an access sits in a deeper SDFG or names a symbol the nested SDFG assigns.

    Propagation unions the accesses behind one connector into a box: ``a[jm, c, jl]`` and ``a[c, jm, jl]`` in a map over
    ``jl`` leave it as ``a[Min(c, jm):Max(c, jm) + 1, ..., 0:L]``, which meets every other ``jm`` though no element is
    shared; a reduction into one row and the zeroing of another leave as the box of both. ``symbols`` resolves the
    facts of the map scope, shared by the caller's probes."""
    if e.data.is_empty():
        return None
    write = isinstance(e.src, (nodes.MapExit, nodes.NestedSDFG))
    scope = e.src if write else e.dst
    if isinstance(scope, nodes.NestedSDFG):
        joins = [(scope, e.src_conn if write else e.dst_conn)]
        entry = None
    elif isinstance(scope, nodes.MapExit if write else nodes.MapEntry):
        entry = state.entry_node(scope) if write else scope
        suffix = (e.src_conn if write else e.dst_conn or "")[len("OUT_" if write else "IN_") :]
        inner = list(
            state.in_edges_by_connector(scope, "IN_" + suffix)
            if write
            else state.out_edges_by_connector(scope, "OUT_" + suffix)
        )
        if any(ie.data.is_empty() or ie.data.data != e.data.data for ie in inner):
            return None
        joins = []
        for ie in inner:
            node, conn, chain = (ie.src, ie.src_conn, [entry]) if write else (ie.dst, ie.dst_conn, [entry])
            # Through nested maps down to the nested SDFG (a map per loop of a nest not yet collapsed)
            while isinstance(node, nodes.MapExit if write else nodes.MapEntry) and conn:
                deeper = list(
                    state.in_edges_by_connector(node, "IN_" + conn[len("OUT_") :])
                    if write
                    else state.out_edges_by_connector(node, "OUT_" + conn[len("IN_") :])
                )
                if len(deeper) != 1 or deeper[0].data.is_empty() or deeper[0].data.data != e.data.data:
                    return None
                chain.append(state.entry_node(node) if write else node)
                node, conn = (deeper[0].src, deeper[0].src_conn) if write else (deeper[0].dst, deeper[0].dst_conn)
            joins.append((node, conn, chain))
    else:
        return None
    if entry is None:
        joins = [(joins[0][0], joins[0][1], [])]
    found: dict[tuple[str, str, str], Access] = {}
    for ns, conn, chain in joins:
        if not isinstance(ns, nodes.NestedSDFG):
            return None
        mapped = {s: sp.sympify(v) for s, v in ns.symbol_mapping.items()}
        inner_desc, outer_desc = ns.sdfg.arrays.get(conn), state.sdfg.arrays.get(e.data.data)
        # Indices are absolute only while the connector's array has the shape of the outer one
        if (
            inner_desc is None
            or outer_desc is None
            or [str(sp.sympify(d).subs({sp.Symbol(k): v for k, v in mapped.items()})) for d in inner_desc.shape]
            != [str(d) for d in outer_desc.shape]
        ):
            return None
        assigned = {name for edge in ns.sdfg.all_interstate_edges() for name in edge.data.assignments}
        bindings = nested_bindings(state, ns)
        accessed: list[tuple[subsets.Subset | None, str | None, SDFGState | None, bool]] = []
        for block in ns.sdfg.all_control_flow_blocks():
            if isinstance(block, SDFGState):
                for dn in block.data_nodes():
                    if dn.data != conn:
                        continue
                    for ne in block.in_edges(dn) if write else block.out_edges(dn):
                        if ne.data.is_empty():
                            continue
                        if isinstance(ne.src if write else ne.dst, nodes.NestedSDFG):
                            return None
                        subset = ne.data.get_dst_subset(ne, block) if write else ne.data.get_src_subset(ne, block)
                        tasklet = ne.src if write else ne.dst
                        # The element the tasklet updates is both read and written by it
                        peers = (
                            (block.in_edges(tasklet) if write else block.out_edges(tasklet))
                            if isinstance(tasklet, nodes.Tasklet)
                            else []
                        )
                        update = any(
                            pe.data.data == conn
                            and not pe.data.is_empty()
                            and (pe.data.get_src_subset(pe, block) if write else pe.data.get_dst_subset(pe, block))
                            == subset
                            for pe in peers
                        )
                        accessed.append((subset, ne.data.wcr, block, update))
            elif not write and isinstance(block, (LoopRegion, ConditionalBlock)):
                accessed += [(m.subset, None, None, False) for m in block.get_meta_read_memlets() if m.data == conn]
        if not write:
            accessed += [
                (m.subset, None, None, False)
                for edge in ns.sdfg.all_interstate_edges()
                for m in edge.data.get_read_memlets(ns.sdfg.arrays)
                if m.data == conn
            ]
        for subset, wcr, block, update in accessed:
            if subset is None:
                return None
            ranges = [tuple(resolved(sp.sympify(x), bindings, assigned) for x in dim) for dim in subset.ndrange()]
            if any(x is None for dim in ranges for x in dim):
                return None
            outer = _through_symbol_mapping(subsets.Range(ranges), ns)
            scope_params = {p for scope_entry in chain for p in scope_entry.map.params}
            guard = None if block is None else access_guard(block, ns, bindings, assigned, scope_params)
            # Propagation gives up on a clamped index, slowly: the hull bounds it directly
            clamped = any(sp.sympify(b).has(sp.Min, sp.Max) for dim in outer.ndrange() for b in dim[:2])
            # No volume for a clamped box: its count builds extrema slowly and no caller reads it
            access = (
                memlet.Memlet(data=e.data.data, subset=outer, wcr=wcr, volume=1, dynamic=True)
                if clamped
                else memlet.Memlet(data=e.data.data, subset=outer, wcr=wcr)
            )
            for scope_entry in [] if clamped else reversed(chain):
                access = propagate_memlet(state, access, scope_entry, False, symbols=symbols)
                access.wcr = wcr
            # Propagation gives up on a symbolic slope too: the hull still bounds the access
            if chain and (clamped or access.subset.num_elements() == outer_desc.total_size):
                swept = [
                    (p, as_basic(r[0]), as_basic(r[1]))
                    for scope_entry in chain
                    for p, r in zip(scope_entry.map.params, scope_entry.map.range)
                ]
                facts = symbols.facts_at(state, entry) if symbols is not None else symbolic.Facts.none()
                hull = swept_hull(outer, list(reversed(swept)), facts)
                if hull is not None:
                    access = memlet.Memlet(data=e.data.data, subset=hull, wcr=wcr, volume=1, dynamic=True)
            found[(str(access.subset), str(wcr), str(guard))] = Access(access, guard, update)
    return list(found.values()) or None


def read_subsets(
    state: SDFGState,
    e: gr.MultiConnectorEdge[memlet.Memlet],
    closed_forms: dict[str, Any] | None,
    symbols: SymbolResolver | None = None,
) -> list[subsets.Subset | None]:
    """The subsets to check for the read ``e``: what a nested SDFG behind it really reads, else ``e``'s own subset."""
    exact = exact_accesses(state, e, symbols)
    if exact is None:
        return [in_closed_form(e.data.get_src_subset(e, state), closed_forms)]
    return [in_closed_form(access.subset, closed_forms) for access in exact]


def nested_write_subsets(nsdfg_node, conn) -> list[subsets.Subset]:
    """The writes to ``conn``'s array in ``nsdfg_node``'s own states, through its symbol mapping."""
    return [
        _through_symbol_mapping(e.data.get_dst_subset(e, state), nsdfg_node)
        for state in nsdfg_node.sdfg.states()
        for dn in state.data_nodes()
        if dn.data == conn
        for e in state.in_edges(dn)
        if not e.data.is_empty() and not isinstance(e.src, nodes.NestedSDFG)
    ]


def _nested_reads_match_writes(nsdfg_node, conn, itersym, a, b, step, writes, start, varying: set[str]) -> bool:
    """Whether every read of ``conn``'s array INSIDE ``nsdfg_node`` matches the SAME ``a*i+b``
    pattern as the writes, or is loop-invariant.

    Companion of :func:`_nested_writes_iter_indexed`, which only proves write UNIQUENESS. A
    loop-carried READ at a DIFFERENT iter-indexed position (``a[i] = ... + a[i+1] * ...``) still
    races: iteration ``i`` reads ``a[i+1]`` while ``i+1`` writes it. Conservative: each inner read
    must match ``a*i+b`` OR be loop-invariant (no outer ``itersym``). Nested NestedSDFGs recurse.

    :param writes: The subsets written in the body: an itersym-dependent read must stay clear of them across iterations.
    :returns: True if no carried-read pattern found; False if any inner read hits the carrier
              array outside the write's affine form.
    """
    varying = varying | loop_varying_symbols(nsdfg_node.sdfg)
    for state in nsdfg_node.sdfg.states():
        for dn in state.data_nodes():
            if dn.data != conn or state.out_degree(dn) == 0:
                continue
            for e in state.out_edges(dn):
                # Empty memlets are ordering edges, not reads; see _nested_writes_iter_indexed.
                if e.data is None or e.data.is_empty():
                    continue
                if isinstance(e.dst, nodes.NestedSDFG):
                    # The read enters another nested SDFG; descend.
                    if not _nested_reads_match_writes(e.dst, e.dst_conn, itersym, a, b, step, writes, start, varying):
                        return False
                    continue
                src_subset = e.data.get_src_subset(e, state)
                if src_subset is None:
                    return False
                outer = _through_symbol_mapping(src_subset, nsdfg_node)
                # Loop-invariant read (no itersym) -- safe, same value every iteration.
                free = set()
                for rb, re, _ in outer.ndrange():
                    for expr in (rb, re):
                        if isinstance(expr, (sp.Basic, symbolic.SymExpr)):
                            free |= set(as_basic(expr).free_symbols)
                if itersym not in free:
                    continue
                # itersym-dependent read: must match the writes' a*i+b, else it's a carried read.
                if not _check_range(outer, a, itersym, b, step):
                    return False
                if not all(meet_within_one_iteration(outer, write, itersym, step, start, varying) for write in writes):
                    return False
    return True


def _dependent_indices(itervar: str, subset: subsets.Subset) -> set[int]:
    """Finds the indices or ranges of a subset that depend on the iteration
    variable. Returns their index in the subset's indices/ranges list.
    """
    return {
        i
        for i, rng in enumerate(subset.ndrange())
        if any(symbolic.issymbolic(t) and itervar in {str(s) for s in t.free_symbols} for t in rng)
    }


def _sanitize_by_index(indices: set[int], subset: subsets.Subset) -> subsets.Range:
    """Keeps the indices or ranges of subsets that are in `indices`."""
    return subsets.Range([t for i, t in enumerate(subset.ndrange()) if i in indices])


def _affine_coeffs(
    expr: IndexExpr, itersym: symbolic.symbol
) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType] | None:
    """``(a, b)`` with ``expr == a*itersym + b``, or ``None`` if not affine. Derivative and
    value at zero, since ``expand`` + ``coeff`` hung on tiled indices; a derivative still naming
    ``itersym`` is the degree test."""
    e = symbolic.pystr_to_symbolic(expr)
    if not e.is_polynomial(itersym):
        return None
    a = sp.diff(e, itersym)
    if itersym in a.free_symbols:  # degree >= 2 -> not affine
        return None
    return a, e.subs(itersym, 0)


def _same_injective_index(idx1: IndexExpr, idx2: IndexExpr, itersym: symbolic.symbol) -> bool:
    """True iff ``idx1`` and ``idx2`` are the same injective affine ``a*i+b`` (``a != 0``) of ``itersym``."""
    e1, e2 = symbolic.pystr_to_symbolic(idx1), symbolic.pystr_to_symbolic(idx2)
    coeffs = _affine_coeffs(e1, itersym)
    return coeffs is not None and coeffs[0] != 0 and sp.simplify(e1 - e2) == 0


def _dim_provably_disjoint(idx1, idx2, itersym, step=1, start=0) -> bool:
    """True iff ``idx1`` at any iteration can never equal ``idx2`` at any
    iteration, for any pair of in-domain iterations and any loop bounds.

    Uses the linear-Diophantine solvability criterion. The iteration
    variable ``i`` only takes the strided values ``start + step * t``
    (``t`` a non-negative integer), so the accesses are reparameterized
    w.r.t. the iteration counter ``t``: ``a * i + b == (a*step)*t +
    (a*start + b)``. Writing ``A_k = a_k*step`` and ``B_k = a_k*start +
    b_k``, ``A1*t1 + B1 == A2*t2 + B2`` has an integer solution iff
    ``gcd(A1, A2)`` divides ``B2 - B1``. If it does not, the accesses
    never alias -- even accounting for the loop's stride (so a stride-2
    ``a[i] = a[i-1] + ...`` writes odd indices / reads even indices and is
    provably disjoint). The Diophantine ranges over ALL integers ``t``,
    which is conservative w.r.t. the bounded iteration domain (a solution
    only outside the domain still reports "may alias"), hence sound.

    ``step``/``start`` default to ``1``/``0`` (identity reparameterization)
    so callers that pass only the affine indices keep the classic behavior.
    """
    f1 = _affine_coeffs(idx1, itersym)
    f2 = _affine_coeffs(idx2, itersym)
    if f1 is None or f2 is None:
        return False
    a1, b1 = f1
    a2, b2 = f2
    if not (a1.is_Integer and a2.is_Integer):
        return False
    step_s = symbolic.pystr_to_symbolic(step)
    start_s = symbolic.pystr_to_symbolic(start)
    # Plain arithmetic, not ``sp.simplify``. Nothing below asks these for a canonical form -- only
    # ``is_Integer`` / ``is_number`` and a gcd -- and sympy already folds numeric products and sums
    # on construction. ``simplify`` is the general simplifier: it descends into ``factor_terms``
    # and ``Factors``, which on this kernel's write set ran long enough to look like a hang (the
    # two-level tiled Jacobi stencil, whose every write pair reaches here). Only the DIFFERENCE
    # needs cancellation, and only across a product an ``Add`` will not flatten on its own
    # (``2*(t + 1) - 2*t - 2``), which is exactly what ``expand`` is for.
    A1 = a1 * step_s
    A2 = a2 * step_s
    B1 = a1 * start_s + b1
    B2 = a2 * start_s + b2
    # One name can be TWO sympy symbols here -- identity folds in the assumptions and the DaCe dtype,
    # so a subset rebuilt through arithmetic carries a differently-tagged ``i`` from the one a bound
    # was reparsed into. They never cancel, so the ``a[i]``/``a[i-1]`` pair of an inner loop leaves
    # ``i - 1 - i`` symbolic, ``is_number`` False, and a provably disjoint pair reads as "may alias".
    B1, B2 = symbolic.equalize_symbols(B1, B2)
    diff = sp.expand(B2 - B1)
    if A1 == 0 and A2 == 0:
        return diff.is_number and diff != 0
    # A strided or offset loop yields symbolic ``A_k`` only when the step/start
    # are symbolic; the gcd criterion then cannot be evaluated -- stay safe.
    if not (A1.is_Integer and A2.is_Integer):
        return False
    g = sp.igcd(int(A1), int(A2))
    if g == 0:
        return diff.is_number and diff != 0
    if not diff.is_number:
        return False
    if not diff.is_Integer:
        return True
    return sp.Integer(diff) % g != 0


#: ``(lo, hi, is_point, itervar, start, end, step)`` as text: everything the injective-write oracle parses.
SmtWriteKey = tuple[str, str, bool, str, str, str, str, str, Any]


def smt_proves_injective_write(
    dst_subset: subsets.Subset | None,
    itersym: symbolic.SymbolicType,
    start: Any,
    end: Any,
    step: Any,
    verdicts: dict[SmtWriteKey, tuple[bool, tuple]] | None = None,
    facts: Any = None,
    guard: sp.Basic = sp.true,
) -> bool:
    """Ask the SMT oracle whether a non-affine write touches a distinct location on
    every iteration, under the loop's ``facts`` (a
    :class:`~dace.transformation.passes.parallelization.facts.SolverFacts`) when given.

    A point subset must be injective in the iteration variable; a range subset must have
    intervals that never intersect across iterations. Conservative: returns ``False`` whenever z3
    is unavailable, there is no write subset to reason about, the subset is multi-dimensional, or
    the solver returns ``unknown``.

    :param verdicts: Optional memo keyed by the exact texts the oracle parses (see
                     :attr:`LiftInvariants.smt_injective`).
    :param guard: What the write is conditioned on (:func:`write_guard`): a point write need only be distinct between
                  iterations that satisfy it.
    """
    if dst_subset is None:
        # ``get_dst_subset`` yields ``None`` for an edge that names no data -- an empty memlet,
        # which is an ordering edge and writes nothing. The callers that test the subset directly
        # already guard this (``bool(dst_subset) and _check_range(...)``); the oracle is reached
        # only along the path where that test FAILED, so it inherits the ``None`` and must refuse
        # it rather than dereference it.
        return False
    if not smt_dependence.has_z3():
        return False
    nd = list(dst_subset.ndrange())
    if len(nd) != 1:
        return False  # nothing to write, or a multi-dimensional non-affine write: out of scope
    itervar = str(itersym)
    rb, re_, _ = nd[0]
    point = rb == re_
    # Everything the oracle reads, as text: every input below is parsed from exactly these strings.
    key = (
        str(rb),
        str(re_),
        point,
        itervar,
        str(start),
        str(end),
        str(step),
        str(guard),
        None if facts is None else facts.key,
    )
    if verdicts is not None:
        cached = verdicts.get(key)
        if cached is not None:
            if facts is not None:
                facts.replay(cached[1])
            return cached[0]
    before = 0 if facts is None else len(facts.used)
    verdict = smt_injective_verdict(key, facts)
    if verdicts is not None:
        verdicts[key] = (verdict, () if facts is None else tuple(facts.used[before:]))
    return verdict


def smt_injective_verdict(key: SmtWriteKey, facts: Any = None) -> bool:
    """The uncached body of :func:`smt_proves_injective_write`, over its text key."""
    rb, re_, point, itervar, start, end, step, guard, unused = key
    try:
        args = (itervar, symbolic.pystr_to_symbolic(start), symbolic.pystr_to_symbolic(end))
        kwargs = dict(step=symbolic.pystr_to_symbolic(step), facts=facts)
        lo, hi = symbolic.pystr_to_symbolic(rb), symbolic.pystr_to_symbolic(re_)
        if facts is not None:
            lo, hi = facts.expand(lo), facts.expand(hi)
        if point:
            r = smt_dependence.prove_injective_write(lo, *args, guard=symbolic.pystr_to_symbolic(guard), **kwargs)
        else:
            # A RANGE write: the iteration owns the whole interval, so the property that makes the
            # loop parallel is that two iterations' intervals never intersect. Chunked rewrites land
            # here -- anti-dependence chunking writes ``[i, Min(N - 2, i + 4095)]`` at ``step = 4096``,
            # disjoint by construction but not of the ``a*i+b`` form the affine matcher accepts. An
            # inner stride only thins the interval, so proving the intervals disjoint proves the
            # written sets disjoint whatever that stride is.
            r = smt_dependence.prove_disjoint_write_ranges(lo, hi, *args, **kwargs)
    except Exception:
        return False
    return r is True


def smt_proves_disjoint_boxes(
    sub1: subsets.Subset,
    sub2: subsets.Subset,
    itersym,
    start,
    end,
    step,
    varying: set[str],
    verdicts: dict[tuple[Any, ...], tuple[bool, tuple]] | None = None,
    facts: Any = None,
) -> bool:
    """Ask the SMT oracle whether two multi-dimensional RANGE accesses can collide across iterations, under the
    loop's ``facts`` when given (see :func:`smt_proves_injective_write`).

    The range counterpart of :func:`_collision_forces_same_iteration`, which only accepts point
    subsets: a mirrored triangular access such as covariance's ``cov[i, i:M]`` against
    ``cov[i:M, i]`` has no point dimension at all, so the affine certificate never gets to run.

    ``varying`` carries the same soundness screen the affine certificate applies: the oracle shares
    one constant per non-iteration symbol between the two boxes, which only describes the loop while
    that symbol is fixed for the loop's whole execution. Conservative: returns ``False`` whenever z3
    is unavailable, a body-varying symbol appears, the ranks differ, or the solver returns
    ``unknown``.
    """
    if not smt_dependence.has_z3():
        return False
    nd1 = list(sub1.ndrange())
    nd2 = list(sub2.ndrange())
    if len(nd1) != len(nd2) or not nd1:
        return False
    try:

        def parsed(bound):
            expr = symbolic.pystr_to_symbolic(str(bound))
            return expr if facts is None else facts.expand(expr)

        box1 = [(parsed(rb), parsed(re_)) for rb, re_, _ in nd1]
        box2 = [(parsed(rb), parsed(re_)) for rb, re_, _ in nd2]
        for lo, hi in box1 + box2:
            if any(str(s) in varying for s in set(lo.free_symbols) | set(hi.free_symbols)):
                return False
        # Everything z3 is asked, as the texts it is parsed from; the verdict is a function of them alone
        # (see ``LiftInvariants.smt_injective``), and a sweep re-asks it on every re-probe.
        key = tuple(str(x) for rb, re_, _ in nd1 + nd2 for x in (rb, re_)) + (
            str(itersym),
            str(start),
            str(end),
            str(step),
            str(len(nd1)),
            None if facts is None else facts.key,
        )
        cached = None if verdicts is None else verdicts.get(key)
        if cached is not None:
            if facts is not None:
                facts.replay(cached[1])
            return cached[0]
        before = 0 if facts is None else len(facts.used)
        r = smt_dependence.prove_disjoint_access_boxes(
            box1,
            box2,
            str(itersym),
            symbolic.pystr_to_symbolic(str(start)),
            symbolic.pystr_to_symbolic(str(end)),
            step=symbolic.pystr_to_symbolic(str(step)),
            facts=facts,
        )
    except Exception:
        return False
    if verdicts is not None:
        verdicts[key] = (r is True, () if facts is None else tuple(facts.used[before:]))
    return r is True


def _smt_classify_read_write_pair(
    read_subset: subsets.Subset,
    write_subset: subsets.Subset,
    itervar: str,
    start,
    end,
    step,
    read_state: SDFGState | None = None,
    facts: Any = None,
    write_guard: sp.Basic | None = None,
    private: tuple[str, ...] = (),
) -> str | None:
    """SMT fallback classification for a single read/write pair, under the loop's ``facts`` when given.

    Returns ``'none'``, ``'RAW'``, ``'WAR'``, or ``None`` (inconclusive).  Only
    handles point subsets of equal rank; non-point subsets are left inconclusive so the
    existing conservative fallback applies. ``write_guard`` is the branch condition the write
    runs under; ``private`` are the symbols each iteration sets on its own (inner loop counters),
    which each side of the query chooses independently.
    """
    if not smt_dependence.has_z3():
        return None
    read_nd = list(read_subset.ndrange())
    write_nd = list(write_subset.ndrange())
    if not read_nd or len(read_nd) != len(write_nd):
        return None
    if any(rb != re_ for rb, re_, _ in read_nd) or any(rb != re_ for rb, re_, _ in write_nd):
        return None
    try:
        read_expr = tuple(symbolic.pystr_to_symbolic(str(rb)) for rb, _, _ in read_nd)
        write_expr = tuple(symbolic.pystr_to_symbolic(str(wb)) for wb, _, _ in write_nd)
        if facts is not None:
            read_expr = tuple(facts.expand(e) for e in read_expr)
            write_expr = tuple(facts.expand(e) for e in write_expr)
    except Exception:
        return None
    if len(read_expr) == 1:
        read_expr, write_expr = read_expr[0], write_expr[0]
    read_guard = None
    if read_state is not None:
        conds = smt_dependence.collect_enclosing_conditions(read_state)
        if conds is not sp.true:
            read_guard = conds
    try:
        return smt_dependence.classify_read_write_pair(
            read_expr,
            write_expr,
            itervar,
            symbolic.pystr_to_symbolic(str(start)),
            symbolic.pystr_to_symbolic(str(end)),
            step=symbolic.pystr_to_symbolic(str(step)),
            read_guard=read_guard,
            facts=facts,
            write_guard=write_guard,
            private=private,
        )
    except Exception:
        return None


def in_closed_form(subset: subsets.Subset | None, closed_forms: dict[str, Any] | None) -> subsets.Subset | None:
    """``subset`` with the symbols of ``closed_forms`` replaced by their closed forms (a copy when any occurs)."""
    if subset is None or not closed_forms or not closed_forms.keys() & {str(s) for s in subset.free_symbols}:
        return subset
    subset = copy.deepcopy(subset)
    subset.replace({symbolic.symbol(name): form for name, form in closed_forms.items()})
    return subset


def memlet_in_closed_form(m: memlet.Memlet, closed_forms: dict[str, Any] | None) -> memlet.Memlet:
    """``m`` with its subsets :func:`in_closed_form` (a copy when either changes)."""
    subset, other = in_closed_form(m.subset, closed_forms), in_closed_form(m.other_subset, closed_forms)
    if subset is m.subset and other is m.other_subset:
        return m
    m = copy.copy(m)
    m.subset, m.other_subset = subset, other
    return m


def destination_memlet(e: Any, state: SDFGState, dn: nodes.AccessNode, closed_forms: dict[str, Any] | None):
    """``e``'s memlet with ``subset`` the part of ``dn`` it writes, in closed form: a copy's memlet can name its source."""
    dst = e.data.get_dst_subset(e, state)
    if dst is None or dst is e.data.subset:
        return memlet_in_closed_form(e.data, closed_forms)
    return memlet.Memlet(data=dn.data, subset=in_closed_form(dst, closed_forms), wcr=e.data.wcr)


def write_guard(state: SDFGState, loop: Any, itersym: sp.Symbol, varying: set[str]) -> sp.Basic:
    """The branch conditions inside ``loop`` that ``state`` runs under and that mean the same in every iteration: they
    read only the iteration variable and symbols the loop never changes, and no array."""
    held = cfg_analysis.collect_enclosing_conditions(state, stop=loop)
    # A conjunction may be sympy's ``And`` or DaCe's ``AND`` function: take the conjuncts of either
    todo, kept = [held], []
    while todo:
        c = todo.pop()
        if isinstance(c, sp.And) or type(c).__name__ == "AND":
            todo += c.args
        elif c != sp.true and not (
            c.atoms(symbolic.Subscript, sp.Indexed) or {str(x) for x in c.free_symbols} & (varying - {str(itersym)})
        ):
            kept.append(c)
    return symbolic.pystr_to_symbolic(" and ".join(f"({c})" for c in kept)) if kept else sp.true


def write_refusal(
    sdfg: SDFG,
    state: SDFGState,
    dn: nodes.AccessNode,
    e: gr.MultiConnectorEdge[memlet.Memlet],
    itersym: sp.Symbol,
    a: sp.Wild,
    b: sp.Wild,
    start,
    end,
    step,
    varying: set[str],
    permissive: bool,
    ctx: Optional["LiftContext"],
    facts: Any = None,
    closed_forms: dict[str, Any] | None = None,
    lift: Optional["LoopLift"] = None,
    exact: subsets.Subset | None = None,
) -> "tuple[Refusal, str] | None":
    """Why (kind and message) :meth:`LoopToMap.can_be_applied` refuses the loop on the write ``e`` into ``dn``, or
    ``None``; ``closed_forms`` as :attr:`LoopToMap.closed_forms`. A Z3 proof marks ``lift``'s probe. ``exact`` is one
    subset really written behind ``e`` (:func:`exact_accesses`), checked in place of ``e``'s bounding box."""
    if e.data.dynamic and e.data.wcr is None:
        # Dynamic write (no WCR) is safe across iterations if its dst subset
        # pins an axis to the iter var (same ``a*i+b`` as non-dynamic below):
        # each iteration writes a disjoint slab, so a lane firing or not can't
        # race another iteration's write.
        dst_subset = in_closed_form(e.data.get_dst_subset(e, state) if exact is None else exact, closed_forms)
        ranges = None if ctx is None else ctx.invariants.check_range
        # A container a caller vouched for (``contract_arrays``: a solver proof that no two iterations store alike) is not refused
        vouched = lift is not None and dn.data in lift.contract_arrays
        if not vouched and not (dst_subset and _check_range(dst_subset, a, itersym, b, step, end - start, ranges)):
            return (
                Refusal.DYNAMIC_WRITE,
                f"dynamic write to {dn.data} is not indexed by the iteration variable - dst_subset={dst_subset}",
            )

    # Unique write index per iteration: match ``a*i+b``, ``|a| >= 1``, i the
    # iteration variable (which must be used).
    if e.data.wcr is None:
        dst_subset = in_closed_form(e.data.get_dst_subset(e, state) if exact is None else exact, closed_forms)
        ranges = None if ctx is None else ctx.invariants.check_range
        ok = bool(dst_subset) and _check_range(dst_subset, a, itersym, b, step, end - start, ranges)
        # NestedSDFG body propagates a whole-array external write hiding an
        # inner per-iteration write; look past the connector.
        if not ok and isinstance(e.src, nodes.NestedSDFG):
            ok = _nested_writes_iter_indexed(e.src, e.src_conn, itersym, a, b, step, end - start, start, varying)
            # NSDFG descent only proves WRITE uniqueness. A carried READ at a
            # DIFFERENT iter position (``a[i+1]`` while writing ``a[i]``) is a
            # forward/backward dependence that races. Require every inner read
            # of ``conn`` to match the writes' ``a*i+b`` (or be loop-invariant).
            # The same array can enter on a connector of its own.
            read_as = {e.src_conn, *(r.dst_conn for r in state.in_edges(e.src) if r.data.data == dn.data)}
            writes = nested_write_subsets(e.src, e.src_conn) if ok else []
            if ok and not all(
                _nested_reads_match_writes(e.src, c, itersym, a, b, step, writes, start, varying) for c in read_as
            ):
                ok = False
        if not ok and not permissive:
            verdicts = None if ctx is None else ctx.invariants.smt_injective
            # A dimension fixed for the whole loop is the same on every iteration: the write is distinct per
            # iteration exactly when the remaining dimensions are (``key[r, 2*i - i % s]`` inside a map over r)
            fixed = varying | {itersym.name}
            moving = [
                rng
                for rng in (dst_subset.ndrange() if dst_subset else ())
                if fixed & {str(s) for b in rng for s in symbolic.pystr_to_symbolic(b).free_symbols}
            ]
            if dst_subset and 0 < len(moving) < dst_subset.dims():
                dst_subset = subsets.Range(moving)
            with canon_stats.timed("z3", sdfg):
                # A write unique only through its branch needs the loop to read the container nowhere: another iteration
                # reading the stored element would see it, which the shared-subset read test assumes it does not
                lone = lift is not None and dn.data not in lift.loop.read_and_write_sets()[0]
                # (A loop that runs at most once has no two iterations to tell apart: nothing is proven for the body)
                lone = lone and not array_facts.runs_at_most_once(lift.loop, (start, end, step))
                guard = write_guard(state, lift.loop, itersym, varying) if lone else sp.true
                injective = smt_proves_injective_write(dst_subset, itersym, start, end, step, verdicts, facts, guard)
            if not injective:
                return (
                    Refusal.NON_UNIQUE_WRITE,
                    f"write to {dn.data} is not uniquely indexed by the iteration variable "
                    f"(needs an a*i+b subset) - dst_subset={dst_subset}",
                )
            if lift is not None:
                lift.used_solver = True
    return None


def rmw_edges(states: Iterable[SDFGState], names: frozenset[str] | None = None) -> tuple[set[int], set[int], set[str]]:
    """The ``id`` of every write edge of ``names`` (any container if ``None``) in ``states`` that a read of the same
    container and subset in its state feeds, of those reads, and their containers: the read-modify-writes
    ``AugAssignToWCR`` turns into WCR writes."""
    writes: set[int] = set()
    reads: set[int] = set()
    containers: set[str] = set()
    if names is not None and not names:
        return writes, reads, containers
    for state in states:
        nodes_of = [n for n in state.data_nodes() if names is None or n.data in names]
        stores = [(e, str(e.data.get_dst_subset(e, state))) for n in nodes_of for e in state.in_edges(n)]
        if not stores:
            continue
        for node in nodes_of:
            for read in state.out_edges(node):
                if read.data.is_empty():
                    continue
                subset = str(read.data.get_src_subset(read, state))
                matched = [w for w, s in stores if s == subset and w.dst is not node and w.dst.data == node.data]
                if not matched:
                    continue
                reached = set(state.bfs_nodes(read.dst))
                fed = [w for w in matched if w.dst in reached]
                if fed:
                    reads.add(id(read))
                    writes.update(id(w) for w in fed)
                    containers.add(node.data)
    return writes, reads, containers


def stores_may_meet(
    loop: LoopRegion, names: Iterable[str], apart: Callable[[subsets.Subset, subsets.Subset], bool] | None = None
) -> bool:
    """Whether two stores of ``loop`` into one container of ``names``, at different subsets and not both accumulating,
    may share an element across two iterations: a contract on how one store is indexed keeps its own instances apart,
    not ``A[idx[i]]`` and ``A[i]``.

    :param apart: Whether the contract itself keeps two subsets apart (the lanes of an unrolled scatter).
    """
    bounds = [f(loop) for f in (loop_analysis.get_init_assignment, loop_analysis.get_loop_end)]
    step = loop_analysis.get_loop_stride(loop)
    if None in bounds or step is None:
        return True
    itersym, varying = symbolic.pystr_to_symbolic(loop.loop_variable), loop_varying_symbols(loop)
    stores: dict[str, dict[str, memlet.Memlet]] = defaultdict(dict)
    for state in loop.states():
        for dn in state.data_nodes():
            for e in state.in_edges(dn) if dn.data in names else ():
                if counted_write(state.sdfg, state, dn, e):
                    stored = destination_memlet(e, state, dn, None)
                    stores[dn.data].setdefault(str(stored.subset), stored)
    return any(
        (x.wcr is None or y.wcr is None)
        and not (apart is not None and apart(x.subset, y.subset))
        and _writes_may_overlap(x, y, itersym, step, *bounds, varying)
        for found in stores.values()
        for x, y in itertools.combinations(found.values(), 2)
    )


def reduction_family(wcr: str) -> str:
    """What identifies a WCR's operator: a difference accumulates like a sum; any other reducer stands for itself."""
    op = wcr_operator(wcr)
    return wcr if op is None else ("+" if op == "-" else op)


def counted_write(sdfg: SDFG, state: SDFGState, dn: nodes.AccessNode, e: gr.MultiConnectorEdge[memlet.Memlet]) -> bool:
    """Whether the probe's write analysis looks at ``e`` at all: an empty memlet orders, a view's defining edge
    binds, neither moves data."""
    if e.data is None or e.data.is_empty():
        return False
    return not (isinstance(sdfg.arrays[dn.data], dt.View) and e is sdutil.get_view_edge(state, dn))


def carried_local_transients(
    loop: LoopRegion,
    candidates: set[str],
    ctx: Optional["LiftContext"] = None,
    symbols: SymbolResolver | None = None,
) -> set[str]:
    """Among ``candidates`` -- transients that appear ONLY inside ``loop`` -- the ones an iteration
    can READ before it writes them, so their value comes from the PREVIOUS iteration.

    :func:`LoopToMap.apply` privatizes every loop-local transient into the loop-body NestedSDFG,
    giving each iteration a private copy. That is sound only when the iteration writes the
    transient before it reads it; one that is read first is a loop-carried dependency and
    privatizing it silently drops the carry (``if c: t = x`` / ``use(t)`` keeps ``t`` from the
    last iteration that took the branch). Such a transient is reported here so it re-enters the
    ordinary write-index analysis, which refuses the lift: a carrier is written at a fixed slot,
    never at ``a*i+b``.

    A write inside a ``ConditionalBlock`` counts only when the conditional is exhaustive (has an
    else arm) and every branch writes -- the partially-guarded write IS the carry shape. A write
    inside a nested ``LoopRegion`` counts: treating a nested loop as possibly-empty would report
    every scratch array CloudSC fills in one inner ``jl`` loop and reads back in the next, and
    refuse the outer loops this pass exists to parallelize.

    A carry nothing outside ``candidates`` depends on is dropped again by
    :func:`observable_locals`: dead scratch left behind by an earlier rewrite would otherwise
    cost the loop its lift.
    """
    carried = read_before_written(loop, candidates, ctx=ctx, symbols=symbols)
    if not carried:
        return carried
    return carried & observable_locals(loop, candidates, ctx)


def unclamped_whole(desc: dt.Data) -> subsets.Range:
    """Every element of ``desc``, an extent ``Max(0, e)`` read as ``e``: the two differ only when the container is
    empty, and any write covers an empty container (a compaction mask sized ``Max(0, i_end - i_start + 1)`` that a map
    over ``i_start..i_end`` fills)."""
    extents = []
    for extent in desc.shape:
        if isinstance(extent, sp.Max) and len(extent.args) == 2 and 0 in extent.args:
            extent = next(arg for arg in extent.args if arg != 0)
        extents.append((0, extent - 1, 1))
    return subsets.Range(extents)


def read_before_written(
    loop: LoopRegion,
    candidates: OrderedSet[str],
    holders: Iterable[SDFGState] | None = None,
    ctx: Optional["LiftContext"] = None,
    symbols: SymbolResolver | None = None,
) -> OrderedSet[str]:
    """Among ``candidates``, the containers an iteration of ``loop`` can read before it writes them (see
    :func:`carried_local_transients`). Each name's verdict depends on its own accesses alone, so asking about one
    name gives that name's verdict of the whole set.

    :param holders: states holding every access node of ``candidates`` in ``loop`` (a superset is fine); found by a
                    scan of the loop when ``None``. Blocks holding none of them are not walked.
    :param symbols: resolves the facts at the reads, shared by the caller's probes; a fresh one when ``None``.
    """
    if holders is None:
        holders = [
            block
            for block in loop.all_control_flow_blocks()
            if isinstance(block, SDFGState) and any(dn.data in candidates for dn in block.data_nodes())
        ]
    # A branch condition, nested loop header or interstate edge can read a candidate without an access node.
    flow_read = control_flow_reads(loop, ctx) & candidates

    def flow_reads(block: ControlFlowBlock) -> OrderedSet[str]:
        reads = OrderedSet() if isinstance(block, SDFGState) else OrderedSet(_own_reads(block, ctx))
        # The edges into the block read their conditions and assignment values
        for edge in block.parent_graph.in_edges(block):
            reads.update(edge_read_symbols(edge.data, ctx))
        return reads & flow_read

    if flow_read:
        holders = [*holders, *filter(flow_reads, loop.all_control_flow_blocks())]
    # The blocks on a path from ``loop`` down to an access: everything else neither reads nor writes a candidate.
    relevant: OrderedSet[ControlFlowBlock] = OrderedSet()
    for state in holders:
        block = state
        while block is not loop and block not in relevant and block is not None:
            relevant.add(block)
            block = block.parent_graph
    if not relevant:
        return OrderedSet()

    carried: OrderedSet[str] = OrderedSet()
    changes: dict[ControlFlowBlock, OrderedSet[str]] = {}
    moving = loop_varying_symbols(loop)

    def fixed_subset(subset: subsets.Subset | None) -> bool:
        """Whether ``subset`` names the same elements wherever an iteration reaches it."""
        return subset is not None and not subset.free_symbols & moving

    def widened(state: SDFGState, dn: nodes.AccessNode, subset: subsets.Subset) -> subsets.Subset:
        """``subset`` over every iteration of the scopes around ``dn``: an axis a name they bind indexes spans whole."""
        bound: OrderedSet[str] = OrderedSet()
        scope = state.entry_node(dn)
        while scope is not None:
            bound |= bound_names(scope)
            scope = state.entry_node(scope)
        whole = subsets.Range.from_array(state.sdfg.arrays[dn.data])
        if not bound or not subset.free_symbols & bound:
            return subset
        if not isinstance(subset, subsets.Range) or subset.dims() != whole.dims():
            return whole
        return subsets.Range(
            [
                axis if not subsets.Range([axis]).free_symbols & bound else full
                for axis, full in zip(subset.ranges, whole.ranges)
            ]
        )

    def stored_by(state: SDFGState, dn: nodes.AccessNode) -> OrderedSet[Store]:
        """What the writes into ``dn`` guarantee: the bare name when they span the container outside any scope or a
        write has no subset, else its elements as (name, subset, scope entry). A write inside a scope stores its
        elements for the scope's own iteration only, so it holds only that same element read in that scope."""
        elements = [
            e.data.get_dst_subset(e, state)
            for e in state.in_edges(dn)
            if not e.data.is_empty() and not (isinstance(e.src, nodes.EntryNode) and e.data.data == dn.data)
        ]
        if any(subset is None for subset in elements):
            return {dn.data}
        scope = state.entry_node(dn)
        whole = unclamped_whole(state.sdfg.arrays[dn.data])
        if scope is None and subsets_cover(elements, whole, symbolic.Facts.none()):
            return {dn.data}
        return OrderedSet((dn.data, subset, scope) for subset in elements)

    def same_slot(part: subsets.Subset, read: subsets.Subset) -> bool:
        """Whether ``part`` can hold ``read`` when their elements are not both known: only a dimension where each
        names one element, and no moving symbol separates them, tells them apart."""
        if part.dims() != read.dims():
            return True
        for (first, last, _), (low, high, _) in zip(part.ndrange(), read.ndrange()):
            if first != last or low != high or first == low:
                continue
            gap = symbolic.equalize_symbol(first - low)
            if not {str(s) for s in gap.free_symbols} & moving and symbolic.simplify(gap) != 0:
                return False
        return True

    def read_covered(state: SDFGState, dn: nodes.AccessNode, stored: OrderedSet[Store]) -> bool:
        """Whether ``stored`` holds what ``dn`` reads. A read inside a scope is first widened over the scope's
        iterations, unless a store in that scope wrote the very elements. Elements a nested loop or a moving symbol
        names are not known here: such a store holds what :func:`same_slot` cannot tell apart, an unknown read needs
        only some store."""
        if dn.data in stored:
            return True
        entries = [entry for entry in stored if isinstance(entry, tuple) and entry[0] == dn.data]
        if not entries:
            return False
        scope = state.entry_node(dn)
        parts = [entry[1] for entry in entries if entry[2] is None]
        for e in state.out_edges(dn):
            # An edge into a scope exit passes a write out; it reads nothing
            if e.data.is_empty() or isinstance(e.dst, nodes.ExitNode):
                continue
            subset = e.data.get_src_subset(e, state)
            if subset is None:
                continue
            if scope is not None and any(
                entry[2] is scope and subsets_cover([entry[1]], subset, symbolic.Facts.none()) for entry in entries
            ):
                continue
            subset = widened(state, dn, subset)
            if fixed_subset(subset) and not any(part.free_symbols & moving for part in parts):
                # Under the ranges of the loops around the read: QE vexx's ``aux2(1)`` is inside the block fill
                # ``aux2[0:Min(256, ngm - 256*iblock + 256)]`` only because ``iblock`` stays within the block count.
                if not subsets_cover(parts, subset, resolver.facts_at(state)):
                    return False
            elif not any(same_slot(part, subset) for part in parts):
                return False
        return True

    resolver = SymbolResolver() if symbols is None else symbols

    def changed_by(block: ControlFlowBlock) -> OrderedSet[str]:
        """The names ``block`` can change: containers it writes (any written access node, no memlet analysis),
        interstate assignments and loop variables inside it."""
        names = changes.get(block)
        if names is None:
            states = block.all_control_flow_blocks() if isinstance(block, AbstractControlFlowRegion) else [block]
            names = OrderedSet(
                dn.data for st in states if isinstance(st, SDFGState) for dn in st.data_nodes() if is_written(st, dn)
            )
            if isinstance(block, AbstractControlFlowRegion):
                names |= OrderedSet(name for edge in block.all_interstate_edges() for name in edge.data.assignments)
                names |= OrderedSet(
                    r.loop_variable for r in [block, *block.all_control_flow_regions()] if isinstance(r, LoopRegion)
                )
            changes[block] = names
        return names

    # Per enclosing nested loop: its iterator, its first value, and what one full iteration of its body stores in the
    # same elements every iteration. A branch false on the first iteration runs after such an iteration.
    earlier: list[tuple[str, sp.Basic, OrderedSet[Store]]] = []

    def false_at(cond: str, var: str, start: sp.Basic) -> bool:
        """Whether the condition ``cond`` is false when the iterator named ``var`` holds ``start``."""
        test = symbolic.pystr_to_symbolic(cond)
        names = {str(x): x for x in test.free_symbols}
        return var in names and test.subs(names[var], start) == sp.false

    def skips_first(cond: str) -> OrderedSet[Store]:
        """The stores an earlier iteration made when ``cond`` is false on an enclosing nested loop's first iteration
        (cloudsc's ``IF (JK > NCLDTOP)`` reading ``ZQXNM1``, which the end of the previous ``JK`` iteration set)."""
        seen: OrderedSet[Store] = OrderedSet()
        for var, start, stores in earlier:
            if false_at(cond, var, start):
                seen |= stores
        return seen

    def skips_first_stored(cond: str, name: str) -> OrderedSet[Store]:
        """:func:`skips_first` for a read inside a nested SDFG, when ``name`` is accessed in more than one state of the
        loop: a transient only one state touches is allocated inside that state, afresh every iteration of an inner
        loop, so the previous iteration's store is gone."""
        if sum(1 for st in holders if isinstance(st, SDFGState) and any(dn.data == name for dn in st.data_nodes())) < 2:
            return OrderedSet()
        return skips_first(cond)

    def iteration_stores(block: LoopRegion, written: OrderedSet[Store], guarded: dict) -> OrderedSet[Store]:
        """What every iteration of ``block`` stores to the same elements, when a branch in it skips the first
        iteration and nothing leaves an iteration early; empty otherwise. Walks the body once without recording."""
        var, start = block.loop_variable, loop_analysis.get_init_assignment(block)
        if not var or start is None:
            return OrderedSet()
        body = list(block.all_control_flow_blocks())
        if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in body):
            return OrderedSet()
        changed = changed_by(block)
        if not any(
            cond is not None and false_at(cond.as_string, var, start)
            for b in [*body, *nested_blocks(block)]
            if isinstance(b, ConditionalBlock)
            for cond, branch in b.branches
        ):
            return OrderedSet()
        trial, before = OrderedSet(written), OrderedSet(carried)
        scan(block, trial, dict(guarded))
        carried.clear()
        carried.update(before)
        stores = OrderedSet(
            store
            for store in trial - written
            if isinstance(store, str) or (store[2] is None and not {str(x) for x in store[1].free_symbols} & changed)
        )
        if stores:
            earlier.append((var, start, stores))
        return stores

    def first_trip_stores(
        region: ControlFlowRegion, block: ConditionalBlock, stored: OrderedSet[Store]
    ) -> OrderedSet[Store]:
        """What the first branch of ``block`` stores when ``region`` is a nested loop whose first trip takes that
        branch: the body runs it unconditionally, nothing leaves an iteration early, and the stores name the same
        elements every trip, so every later block of the walk runs after them (graupel's ``IF (k == kstart) vt = 0``
        at the top of the sedimentation loop)."""
        if region is loop or not isinstance(region, LoopRegion) or block.parent_graph is not region:
            return OrderedSet()
        var, start = region.loop_variable, loop_analysis.get_init_assignment(region)
        cond = block.branches[0][0]
        if not var or start is None or cond is None:
            return OrderedSet()
        test = symbolic.pystr_to_symbolic(cond.as_string)
        names = {str(x): x for x in test.free_symbols}
        if var not in names or test.subs(names[var], start) != sp.true:
            return OrderedSet()
        if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in region.all_control_flow_blocks()):
            return OrderedSet()
        changed = changed_by(region)
        if (OrderedSet(names) - {var}) & changed:
            return OrderedSet()
        return OrderedSet(
            store
            for store in stored
            if isinstance(store, str) or (store[2] is None and not {str(x) for x in store[1].free_symbols} & changed)
        )

    def forget(guarded: dict[str, tuple[OrderedSet[str], OrderedSet[str]]], names: OrderedSet[str]) -> None:
        for key in [key for key, (reads, _) in guarded.items() if reads & names]:
            del guarded[key]

    def scan(
        region: ControlFlowRegion,
        written: OrderedSet[str],
        guarded: dict[str, tuple[OrderedSet[str], OrderedSet[str]]],
        flags: dict[str, OrderedSet[Store] | None] | None = None,
    ) -> None:
        """Walk one pass through ``region``. ``guarded`` maps a condition to the names it reads and what a branch on
        it wrote earlier in this pass, while those names keep their value: a later branch on the same condition runs
        exactly when that one did (warpx's two ``if rz_modes:`` blocks, one filling ``a_re``, one reading it;
        velocity_tendencies' ``continue`` guard split into two conditionals). A branch body and a nested loop's body
        each walk a copy, so what they record stays theirs; a nested loop's copy has first lost what the loop
        changes, since its later iterations see those changes.

        ``flags`` maps a scalar flag to what this pass had stored when the flag was last set, or to ``None`` when it was
        last set to a constant false: a branch that needs the flag true then holds those stores too (graupel's
        ``if_cond = .false.; IF (...) THEN sig = ...; if_cond = .true.`` before ``IF (if_cond) ... IF (sig)``)."""
        flags = {} if flags is None else flags
        for block in cfg_analysis.blockorder_topological_sort(region, recursive=False, ignore_nonstate_blocks=False):
            single_entry = region.in_degree(block) == 1
            # Assignments on the edges into this block drop the guards and flags they overwrite
            for edge in region.in_edges(block):
                if edge.data.assignments:
                    if guarded:
                        forget(guarded, OrderedSet(edge.data.assignments))
                    # A flag set unconditionally on the single entry keeps a meaning; any other assignment loses it
                    for name, value in edge.data.assignments.items():
                        if single_entry and edge.data.is_unconditional():
                            flags[name] = None if value.strip() in FALSE_LITERALS else OrderedSet(written)
                        else:
                            flags.pop(name, None)
            if flow_read:
                carried.update(flow_reads(block) - {e[0] if isinstance(e, tuple) else e for e in written})
            if block not in relevant:
                if guarded:
                    forget(guarded, changed_by(block))
                if isinstance(block, SDFGState):
                    set_flags(block, written, flags)
                else:
                    # A block outside the candidates' reach still changes flags it assigns
                    for name in changed_by(block):
                        flags.pop(name, None)
                continue
            if isinstance(block, SDFGState):
                accessed = [dn for dn in block.data_nodes() if dn.data in candidates]
                stores = {dn: stored_by(block, dn) for dn in accessed if block.in_degree(dn) > 0}
                stored = written.union(*stores.values())
                reached = {writer: OrderedSet(block.bfs_nodes(writer)) for writer in stores}
                for dn in accessed:
                    if block.out_degree(dn) == 0:
                        continue
                    # A read sees the stores that reach it along the state's edges, its own included; an in-edge from
                    # elsewhere (an ordering edge) orders it after none of them (cloudsc's zcldtopdist)
                    seen = written.union(*(s for writer, s in stores.items() if dn in reached[writer]))
                    if (
                        not read_covered(block, dn, seen)
                        and not any(
                            read_covered(
                                block, dn, guarded[key][1] if key in guarded else skips_first_stored(key, dn.data)
                            )
                            for key in nested_read_guards(block, dn)
                        )
                        and not nested_writes_first(block, dn)
                    ):
                        carried.add(dn.data)
                written |= stored
                set_flags(block, written, flags)
            elif isinstance(block, ConditionalBlock):
                per_branch = []
                per_branch_flags = []
                per_branch_guarded = []
                recorded = {}
                for position, (cond, body) in enumerate(block.branches):
                    key = None if cond is None else cond.as_string
                    branch_written = OrderedSet(written)
                    if key in guarded:
                        branch_written |= guarded[key][1]
                    if cond is not None and earlier:
                        branch_written |= skips_first(cond.as_string)
                    if cond is not None and position == 0:
                        # A flag the first branch needs true brings the stores made when it was set
                        for flag in true_flags(cond.as_string) & flags.keys():
                            branch_written |= flags[flag] or OrderedSet()
                    branch_flags = dict(flags)
                    branch_guarded = dict(guarded)
                    scan(body, branch_written, branch_guarded, branch_flags)
                    # A flag this branch set is seen set after the branch only once all of it ran (graupel sets
                    # ``if_cond`` before ``sig`` in one arm)
                    for flag, stores in branch_flags.items():
                        if stores is not None and stores is not flags.get(flag):
                            branch_flags[flag] = OrderedSet(branch_written)
                    per_branch.append(branch_written)
                    per_branch_flags.append(branch_flags)
                    per_branch_guarded.append(branch_guarded)
                    # An ``elif`` arm also needs the earlier conditions false: a later branch on its own can run without it
                    if key is not None and position == 0:
                        recorded[key] = ({str(name) for name in cond.get_free_symbols()}, branch_written)
                exhaustive = any(cond is None for cond, branch in block.branches)
                if exhaustive:
                    merge_guards(guarded, per_branch_guarded, per_branch)
                guarded.update(recorded)
                if not exhaustive:
                    per_branch_flags.append(flags)
                merge_flags(flags, per_branch_flags)
                if per_branch and any(cond is None for cond, _ in block.branches):
                    written |= per_branch[0].intersection(*per_branch[1:])
                elif per_branch:
                    written |= first_trip_stores(region, block, per_branch[0])
            elif isinstance(block, LoopRegion):
                inner = dict(guarded)
                forget(inner, changed_by(block))
                # Flags a nested loop changes have no fixed value in its body
                for name in changed_by(block):
                    flags.pop(name, None)
                pushed = bool(iteration_stores(block, written, inner))
                scan(block, written, inner, dict(flags))
                if pushed:
                    earlier.pop()
            elif isinstance(block, ControlFlowRegion):
                # Straight-line: its walk is part of this pass and forgets as it goes.
                scan(block, written, guarded, flags)
                continue
            if guarded:
                forget(guarded, changed_by(block))

    scan(loop, OrderedSet(), {})
    return carried


FALSE_LITERALS = ("False", "false", "0", "0.0")


def true_flags(cond: str) -> OrderedSet[str]:
    """The names ``cond`` needs nonzero: the condition itself, or a conjunct, is ``f``, ``f != 0``, ``f == 1`` or
    ``f == True``."""
    test = symbolic.pystr_to_symbolic(cond)
    names: OrderedSet[str] = OrderedSet()
    # Each conjunct that names a flag on its own requires that flag nonzero
    for part in sp.And.make_args(test):
        if isinstance(part, sp.Symbol):
            names.add(str(part))
        elif isinstance(part, sp.Ne) and part.rhs == 0 and isinstance(part.lhs, sp.Symbol):
            names.add(str(part.lhs))
        elif isinstance(part, sp.Eq) and part.rhs in (1, sp.true) and isinstance(part.lhs, sp.Symbol):
            names.add(str(part.lhs))
    return names


def constant_false_write(state: SDFGState, dn: nodes.AccessNode) -> bool | None:
    """For a scalar flag ``dn`` that ``state`` sets whole from one input-free tasklet: whether the value is a constant
    false. ``None`` when the write is anything else (several writers, a dynamic memlet, a computed value from a
    nested SDFG, a partial write), so the flag's meaning is lost."""
    desc = state.sdfg.arrays[dn.data]
    edges = data_in_edges(state, dn)
    if len(edges) != 1 or desc.total_size != 1 or edges[0].data.dynamic or edges[0].data.wcr is not None:
        return None
    src = edges[0].src
    if not isinstance(src, nodes.Tasklet):
        return None
    if any(not e.data.is_empty() for e in state.in_edges(src)):
        return False
    code = src.code.as_string.strip()
    if "=" not in code or "\n" in code:
        return False
    return code.split("=", 1)[1].strip().rstrip(";").strip() in FALSE_LITERALS


def set_flags(state: SDFGState, written: OrderedSet[Store], flags: dict[str, OrderedSet[Store] | None]) -> None:
    """Record in ``flags`` each flag ``state`` writes: ``None`` for a constant false, else what ``written`` holds now.
    A write whose value cannot be told drops the flag."""
    # Each written container in the state is a flag candidate
    for dn in state.data_nodes():
        if state.in_degree(dn) == 0 or not is_written(state, dn):
            continue
        verdict = constant_false_write(state, dn)
        if verdict is None:
            flags.pop(dn.data, None)
        else:
            flags[dn.data] = None if verdict else OrderedSet(written)


def merge_guards(
    guarded: dict[str, tuple[OrderedSet[str], OrderedSet[Store]]],
    paths: list[dict[str, tuple[OrderedSet[str], OrderedSet[Store]]]],
    written: list[OrderedSet[Store]],
) -> None:
    """``guarded`` after every arm of an exhaustive conditional: a condition an arm recorded keeps what each arm
    guarantees once it is true, its own record there or else all that arm wrote (graupel's ``IF (t < tmelt)`` arm
    stores ``ice_dep`` under ``IF (sig)``, the other arm stores it outright, so a later ``IF (sig)`` reads it)."""
    # Each condition some arm recorded anew, once, in arm order (a dict keeps the order deterministic)
    changed = dict.fromkeys(
        key for path in paths for key in path if key not in guarded or path[key] is not guarded[key]
    )
    for key in changed:
        reads = next(path[key][0] for path in paths if key in path)
        stores = [path[key][1] if key in path else arm for path, arm in zip(paths, written)]
        guarded[key] = (reads, stores[0].intersection(*stores[1:]))


def merge_flags(flags: dict[str, OrderedSet[Store] | None], paths: list[dict[str, OrderedSet[Store] | None]]) -> None:
    """``flags`` after paths meet: a flag keeps a meaning only when every path gives it one; a path where it is false
    adds nothing, the others keep what they all stored."""
    merged: dict[str, OrderedSet[Store] | None] = {}
    # Each flag every path knows, in the first path's order
    for name in [name for name in paths[0] if all(name in p for p in paths[1:])] if paths else []:
        stores = [p[name] for p in paths if p[name] is not None]
        merged[name] = stores[0].intersection(*stores[1:]) if stores else None
    flags.clear()
    flags.update(merged)


def nested_blocks(region: ControlFlowRegion) -> Iterator[ControlFlowBlock]:
    """The control-flow blocks of the SDFGs nested in the states of ``region``, at any depth."""
    for state in region.all_control_flow_blocks():
        if isinstance(state, SDFGState):
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    yield from node.sdfg.all_control_flow_blocks()


def nested_writes_first(state: SDFGState, dn: nodes.AccessNode) -> bool:
    """Whether every use of ``dn``'s value ends in a NestedSDFG that writes each element of the connector before it
    reads it, so the outer value is never read: an in-place map body such as cloudsc's
    ``ZLDIFDT(JL)=RCLDIFF*PTSPHY; ZLDIFDT(JL)=RCLDIFF_CONVI*ZLDIFDT(JL)`` passes ``zldifdt`` in only because it also
    passes it out."""
    leaves = [
        leaf
        for edge in state.out_edges(dn)
        if not edge.data.is_empty() and not isinstance(edge.dst, nodes.ExitNode)
        for leaf in state.memlet_tree(edge).leaves()
    ]
    return bool(leaves) and all(
        isinstance(leaf.dst, nodes.NestedSDFG)
        and leaf.dst_conn is not None
        and leaf.dst_conn not in read_before_written(leaf.dst.sdfg, {leaf.dst_conn})
        for leaf in leaves
    )


def nested_read_guards(state: SDFGState, dn: nodes.AccessNode) -> set[str]:
    """Conditions (as their outer-scope strings) under which every use of ``dn``'s value runs: each read path ends in a
    NestedSDFG whose every access of the connector sits in a single-condition branch of that condition. A condition
    counts only when each symbol it reads reaches the NestedSDFG unrenamed and nothing inside it, or a map around it,
    rebinds that symbol. Empty when some use is unguarded."""
    common: set[str] | None = None
    for edge in state.out_edges(dn):
        if edge.data.is_empty():
            continue
        for leaf in state.memlet_tree(edge).leaves():
            node = leaf.dst
            if not isinstance(node, nodes.NestedSDFG) or leaf.dst_conn is None:
                return set()
            conds = connector_guards(state, node, leaf.dst_conn)
            common = conds if common is None else common & conds
            if not common:
                return set()
    return common or set()


def connector_guards(state: SDFGState, node: nodes.NestedSDFG, conn: str) -> set[str]:
    """The conditions guarding every access of ``conn`` inside ``node`` that read only identity-mapped symbols no
    enclosing map and no inner assignment or loop rebinds (see :func:`nested_read_guards`)."""
    inner = node.sdfg
    rebound = {name for edge in inner.all_interstate_edges() for name in edge.data.assignments}
    rebound |= {r.loop_variable for r in inner.all_control_flow_regions() if isinstance(r, LoopRegion)}
    scope = state.entry_node(node)
    while scope is not None:
        rebound |= set(scope.map.params)
        scope = state.entry_node(scope)
    common: set[str] | None = None
    for st in inner.states():
        for an in st.data_nodes():
            if an.data != conn:
                continue
            conds: set[str] = set()
            block = st
            while block is not None and block is not inner:
                parent = block.parent_graph
                if isinstance(parent, ConditionalBlock) and len(parent.branches) == 1:
                    cond, body = parent.branches[0]
                    if body is block and cond is not None:
                        free = {str(s) for s in cond.get_free_symbols()}
                        if not free & rebound and all(str(node.symbol_mapping.get(s)) == s for s in free):
                            conds.add(cond.as_string)
                block = parent
            common = conds if common is None else common & conds
            if not common:
                return set()
    return common or set()


def edge_read_symbols(edge: InterstateEdge, ctx: Optional["LiftContext"]) -> set[str]:
    """``edge.read_symbols()``, memoized on ``ctx`` when one is available. Callers must not mutate it."""
    if ctx is None:
        return edge.read_symbols()
    memo = ctx.invariants.edge_read_symbols
    names = memo.get(edge)
    if names is None:
        names = memo[edge] = edge.read_symbols()
    return names


def control_flow_reads(loop: LoopRegion, ctx: Optional["LiftContext"] = None) -> set[str]:
    """The names read by ``loop``'s interstate edges and by the headers of ``loop`` and of the loops and
    conditionals inside it, each edge's and header's share memoized on ``ctx`` when one is available."""
    memo = None if ctx is None else ctx.invariants.control_flow_reads
    reads: set[str] = set()
    for e in loop.all_interstate_edges():
        names = None if memo is None else memo.get(e.data)
        if names is None:
            names = set(e.data.free_symbols)
            if memo is not None:
                memo[e.data] = names
        reads |= names
    headers = [loop] + [b for b in loop.all_control_flow_blocks() if isinstance(b, (LoopRegion, ConditionalBlock))]
    for h in headers:
        names = None if memo is None else memo.get(h)
        if names is None:
            names = {s for c in h.get_meta_codeblocks() for s in c.get_free_symbols()}
            if memo is not None:
                memo[h] = names
        reads |= names
    return reads


def observable_locals(loop: LoopRegion, candidates: set[str], ctx: Optional["LiftContext"] = None) -> set[str]:
    """Among ``candidates`` -- transients that appear ONLY inside ``loop`` -- the ones whose value
    can be observed outside the set: it flows into a container that is not a candidate, or a
    header/interstate edge of ``loop`` reads it.

    Everything else is dead within the loop, so no privatization of it can change an output.
    The pipeline reaches ``LoopToMap`` with such scratch in hand: lifting a recurrence to a
    ``Scan`` leaves the original loop behind writing a renamed private copy nothing reads, and
    refusing that loop on its own dead carry keeps it as a residual ``LoopRegion`` that
    fragments the maps around it.
    """
    downstream: dict[str, set[str]] = defaultdict(set)
    for block in loop.all_control_flow_blocks():
        if not isinstance(block, SDFGState):
            continue
        for dn in block.data_nodes():
            if dn.data not in candidates:
                continue
            for reached in block.bfs_nodes(dn):
                if isinstance(reached, nodes.AccessNode) and reached is not dn:
                    downstream[dn.data].add(reached.data)

    read_by_control_flow = control_flow_reads(loop, ctx)

    observable = {n for n in candidates if n in read_by_control_flow or (downstream[n] - candidates)}
    changed = True
    while changed:
        changed = False
        for name in candidates - observable:
            if downstream[name] & observable:
                observable.add(name)
                changed = True
    return observable


def problem_sized(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` has neither a literal nor a ``SMALL`` size."""
    size = symbolic.pystr_to_symbolic(sdfg.arrays[name].total_size)
    return not (size.is_number or symbolic.is_small(size, sdfg.facts()))


#: Whether a problem-sized buffer a loop refills gets a private copy per iteration. A pipeline sets it for its target:
#: on the CPU each copy goes to the heap; on the thread stacks a copy per concurrent iteration overflowed them
#: (icon_aes_graupel's level loop), and on the GPU it left a host map around kernels.
PRIVATE_LARGE_FILLS: contextvars.ContextVar[bool] = contextvars.ContextVar("private_large_fills", default=False)


@contextlib.contextmanager
def private_large_fills(value: bool):
    """Sets :data:`PRIVATE_LARGE_FILLS` within the block."""
    token = PRIVATE_LARGE_FILLS.set(value)
    try:
        yield
    finally:
        PRIVATE_LARGE_FILLS.reset(token)


def dead_fill(state: SDFGState, name: str) -> bool:
    """Whether ``state`` writes ``name`` and never reads it: an initialization nothing consumes, which a loop that
    writes ``name`` before each read leaves dead (``counts = np.zeros(3)`` ahead of a loop that refills it). A
    problem-sized buffer stays shared unless :data:`PRIVATE_LARGE_FILLS` is set."""
    if not all(all(e.data.is_empty() for e in state.out_edges(n)) for n in state.data_nodes() if n.data == name):
        return False
    return PRIVATE_LARGE_FILLS.get() or not problem_sized(state.sdfg, name)


def split_loop_containers(sdfg: SDFG, loop_states: OrderedSet, ctx: "LiftContext") -> tuple[set[str], set[str]]:
    """The containers the loop's states access, split into the ones live outside the loop (every non-transient, and
    each transient ``ctx.access_states`` finds outside) and the loop-local transients."""
    shared: set[str] = set()
    local: set[str] = set()
    for state in loop_states:
        for n in state.data_nodes():
            if not sdfg.arrays[n.data].transient:
                shared.add(n.data)  # non-transients are shared by definition
            elif n.data not in shared and n.data not in local:
                # ``.get``, not ``[]``: ``access_states`` is a ``defaultdict`` and indexing
                # it would INSERT an empty entry for every name probed.
                holders = ctx.access_states.get(n.data)
                if holders is not None and any(st not in loop_states and not dead_fill(st, n.data) for st in holders):
                    shared.add(n.data)
                else:
                    local.add(n.data)
    return shared, local


def observable_from(
    loop: LoopRegion, name: str, candidates: set[str], loop_states: OrderedSet, ctx: "LiftContext"
) -> bool:
    """Whether :func:`observable_locals` puts ``name`` in its set, found by walking only the candidates ``name``'s
    value flows into: it is observable iff one of them flows into a non-candidate or is read by control flow.
    ``ctx.access_states`` finds the states to walk; a state it misses can only hide a path, so ``False`` means
    "not shown", never "dead"."""
    seen = {name}
    frontier = [name]
    while frontier:
        current = frontier.pop()
        for state in ctx.access_states.get(current, ()):
            if state not in loop_states:
                continue
            for dn in state.data_nodes():
                if dn.data != current:
                    continue
                for reached in state.bfs_nodes(dn):
                    if not isinstance(reached, nodes.AccessNode) or reached is dn:
                        continue
                    if reached.data not in candidates:
                        return True
                    if reached.data not in seen:
                        seen.add(reached.data)
                        frontier.append(reached.data)
    read_by_control_flow = control_flow_reads(loop, ctx)
    return not seen.isdisjoint(read_by_control_flow)


def owns_slot(subset: subsets.Subset, itervar: str, varying: set[str]) -> bool:
    """Whether ``subset`` confines a dimension to a slot that moves with ``itervar`` by at least its width, and with
    nothing else that varies in the loop (``tmp[i]``, ``tmp[n*i : n*i + n]``): no two iterations then share an
    element."""
    for begin, end, _ in subset.ndrange():
        begin, end = symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(end)
        names = {str(s) for s in begin.free_symbols | end.free_symbols}
        if itervar not in names or names & varying:
            continue
        (iterator,) = {s for s in begin.free_symbols | end.free_symbols if str(s) == itervar}
        slope, width = sp.diff(begin, iterator), sp.expand(end - begin)
        if iterator in width.free_symbols:
            continue
        step = slope if slope.is_positive else -slope if slope.is_negative else None
        if step is not None and (step - width - 1).is_nonnegative:
            return True
    return False


def loop_varying_symbols(loop: ControlFlowRegion) -> set[str]:
    """Symbols whose value can change *while* ``loop`` runs, other than its own iterator:
    the iterators of loops and maps nested inside its body, and everything its
    interstate edges assign.

    Every OTHER symbol a body subset mentions -- an enclosing loop's iterator, an array
    size, a free parameter -- holds one fixed value for the loop's whole execution, so a
    symbolic comparison of two indices that mention it is a valid statement about every
    pair of iterations. That is what :func:`_read_write_dims_disjoint` needs.
    """
    varying: set[str] = set()
    for cfr in loop.all_control_flow_regions(recursive=True):
        if isinstance(cfr, LoopRegion) and cfr is not loop and cfr.loop_variable:
            varying.add(cfr.loop_variable)
    for state in loop.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                varying.update(node.map.params)
    for e in loop.all_interstate_edges():
        varying.update(e.data.assignments.keys())
    return varying


def head_assignments(region: LoopRegion) -> dict[str, str]:
    """What the sole unconditional edge out of ``region``'s start state assigns, less what that state or the loop
    header reads: every iteration of ``region`` sets these before it uses them."""
    head = region.start_block
    edges = region.out_edges(head) if isinstance(head, SDFGState) else []
    if len(edges) != 1 or not edges[0].data.is_unconditional():
        return {}
    header = {str(x) for x in region.loop_condition.get_free_symbols()} | {region.loop_variable}
    if region.update_statement is not None:
        header |= {str(x) for x in region.update_statement.get_free_symbols()}
    return {
        name: str(value)
        for name, value in edges[0].data.assignments.items()
        if name not in header and name not in head.free_symbols
    }


def invariant_heads(loop: LoopRegion) -> dict[str, str]:
    """The symbols that hold one value wherever ``loop`` uses them, with that value: assigned once in ``loop``, at the
    head of a loop ``R`` in it (:func:`head_assignments`), read only inside ``R``, to a value that reads no varying
    symbol, no iterator and no container ``loop`` writes (mg's ``off = offs[up]`` in the innermost of its ``i, j, k``
    loops). The value is not known before ``loop``: a test of it may not be hoisted."""
    varying = loop_varying_symbols(loop)
    counts = Counter(name for e in loop.all_interstate_edges() for name in e.data.assignments)
    holders: dict[str, tuple[str, LoopRegion]] = {}
    for region in [loop, *(r for r in loop.all_control_flow_regions() if isinstance(r, LoopRegion))]:
        for name, value in head_assignments(region).items():
            if counts[name] == 1:
                holders[name] = (value, region)
    if not holders:
        return {}
    # Every read outside the holding loop would see a stale value
    for block in loop.all_control_flow_blocks():
        outside = [name for name, (unused, region) in holders.items() if not in_region(block, region)]
        for name in set(outside) & header_reads(block):
            del holders[name]
    for edge in loop.all_interstate_edges():
        for name in [n for n, (unused, region) in holders.items() if not in_region(edge.src, region)]:
            if name in edge.data.read_symbols():
                del holders[name]
    written = set(loop.read_and_write_sets()[1])
    invariant: dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        for name, (value, unused) in holders.items():
            read = set(symbolic.free_symbols_and_functions(value))
            if name not in invariant and not read & ((varying - invariant.keys()) | written | {loop.loop_variable}):
                invariant[name] = value
                changed = True
    return invariant


def iteration_varying_symbols(loop: LoopRegion) -> set[str]:
    """:func:`loop_varying_symbols` less :func:`invariant_heads`: two iterations see the same value of those, so the
    dependence tests may compare subsets that name them (only dependence tests use this)."""
    return loop_varying_symbols(loop) - invariant_heads(loop).keys()


def header_reads(block: ControlFlowBlock) -> set[str]:
    """The symbols ``block`` reads itself: a state's, or a loop's or conditional's header (not its body)."""
    if isinstance(block, SDFGState):
        return {str(x) for x in block.free_symbols}
    codes = []
    if isinstance(block, LoopRegion):
        codes = [block.loop_condition, block.init_statement, block.update_statement]
    elif isinstance(block, ConditionalBlock):
        codes = [condition for condition, unused in block.branches]
    return {str(x) for code in codes if code is not None for x in code.get_free_symbols()}


def in_region(block: ControlFlowBlock, region: ControlFlowRegion) -> bool:
    """Whether ``block`` lies inside ``region``, at any depth of its control flow (not through nested SDFGs)."""
    current = block.parent_graph
    while current is not None and not isinstance(current, SDFG):
        if current is region:
            return True
        current = current.parent_graph
    return current is region


def _read_write_dims_disjoint(
    read: subsets.Subset, write: subsets.Subset, itersym, step, start, varying: set[str]
) -> bool:
    """True iff some dimension's read/write point-indices are provably disjoint
    across every pair of in-domain iterations (step-aware
    linear-Diophantine, see :func:`_dim_provably_disjoint`).

    This is the read/write analog of the write/write per-dimension test in
    :func:`_writes_may_overlap`. It additionally accounts for the loop STEP
    (stride-2 write-odds/read-evens) and keeps CONSTANT disproving
    dimensions (``aa[0, i]`` write vs ``aa[1, i-1]`` read -- row 0 can never
    equal row 1), which the propagate+intersect fallback drops when it
    restricts to iteration-dependent dimensions only.

    ``varying`` is :func:`loop_varying_symbols` for the loop being lifted.
    """
    rnd = list(read.ndrange())
    wnd = list(write.ndrange())
    if len(rnd) != len(wnd) or len(rnd) == 0:
        return False
    for (rb, re_, _), (wb, we_, _) in zip(rnd, wnd):
        if rb != re_ or wb != we_:  # non-point dimension: cannot decide here
            continue
        # SOUNDNESS: the verdict is valid only when every symbol in the dimension holds ONE
        # value for the loop's whole execution. ``itersym`` is exempt -- the Diophantine test
        # reparameterizes it independently for the reading and the writing iteration. A symbol
        # that varies INSIDE the body is not: ``a[i-1, j-1]`` vs ``a[i, j]`` seen from the ``i``
        # loop makes ``j-1`` and ``j`` look like two distinct constants, yet the sets overlap as
        # ``j`` sweeps -- a genuine diagonal recurrence (TSVC s119's OUTER loop). An ENCLOSING
        # loop's iterator is fixed here, and admitting it is what lets s119's inner loop prove
        # row ``i-1`` can never be row ``i`` (previously refused, losing all its parallelism).
        # ``ndrange()`` yields plain ints as well as sympy exprs; ``sympify`` gives both a
        # uniform ``.free_symbols`` (an int has none) without a ``getattr`` guard.
        rw_syms = {s.name for s in sp.sympify(rb).free_symbols} | {s.name for s in sp.sympify(wb).free_symbols}
        if rw_syms & varying:
            continue
        if _dim_provably_disjoint(rb, wb, itersym, step, start):
            return True
    return False


def _read_write_same_iteration(read: subsets.Subset, write: subsets.Subset, itersym, varying: set[str]) -> bool:
    """True iff some point dimension indexes both ``read`` and ``write`` by the SAME injective
    affine function of the iteration variable (see :func:`_same_injective_index`).

    Then a read/write collision on that dimension forces the reading and writing iterations to
    coincide, so the read and write touch the same element only WITHIN one iteration (where the
    map body preserves program order) and never across iterations. This is the read/write analog
    of the injective-index rule in :func:`_writes_may_overlap`: it recognizes that iteration
    ``i`` reads and writes only its own slab (e.g. syrk's ``C[i, :i+1]`` row), so lifting the
    loop to a DOALL map is safe even though the read and write overlap in-iteration.

    Only ONE such dimension is required: if a collision on dimension ``d`` already forces
    ``p == q``, no pair of distinct iterations can address the same multidimensional element.
    """
    rnd = list(read.ndrange())
    wnd = list(write.ndrange())
    if len(rnd) != len(wnd) or len(rnd) == 0:
        return False
    for (rb, re_, _), (wb, we_, _) in zip(rnd, wnd):
        if rb != re_ or wb != we_:  # only point dimensions carry an injective index
            continue
        # ``A[i + j, 5]`` read and ``A[i + j, i]`` written under a loop over ``j``: the same index, in two iterations
        if varying & {s.name for s in sp.sympify(rb).free_symbols}:
            continue
        if _same_injective_index(rb, wb, itersym):
            return True
    return False


def _collision_forces_same_iteration(sub1: subsets.Subset, sub2: subsets.Subset, itersym, varying: set[str]) -> bool:
    """Prove that two point subsets ``sub1``, ``sub2`` of the same container can only address
    the same element when their loop iterations coincide.

    Substitute the iteration variable by a fresh symbol ``p`` in ``sub1`` and ``q`` in ``sub2``
    and build the collision system ``{sub1[d]|i=p == sub2[d]|i=q  for every dim d}`` (all other
    symbols are free parameters). If this affine system linearly implies ``p == q`` -- i.e. a
    rational combination ``sum_d lam_d * (sub1[d]|p - sub2[d]|q)`` equals ``p - q`` identically
    -- then a cross-iteration collision is impossible: any overlap between the two accesses
    happens only within a single iteration, where program order in the map body is preserved.

    Whenever such a certificate exists, ``sub1@p == sub2@q`` forces ``p == q``, so the equality
    holds on the whole (affine) solution set and the proof is sound for every parameter value.
    Conservative: returns ``False`` on any non-point subset, any non-affine index, or when no
    certificate is found, so the caller keeps its safe ``may-alias`` answer.

    This handles transpose/permutation-symmetric accesses such as covariance's ``cov[i,j]`` and
    ``cov[j,i]``, where the iteration variable lands in *different* dimensions of the two
    accesses so no single dimension is provably disjoint, yet a collision forces ``i == j`` (the
    diagonal of one iteration). Used for write/write pairs (:func:`_writes_may_overlap`) and for
    read/write pairs (:meth:`LoopToMap.test_read_memlet`).

    ``varying`` is :func:`loop_varying_symbols` for the loop being lifted.
    """
    nd1 = list(sub1.ndrange())
    nd2 = list(sub2.ndrange())
    if len(nd1) != len(nd2) or len(nd1) == 0:
        return False
    p, q = sp.Dummy("p"), sp.Dummy("q")
    indices = []
    for (b1, e1, _), (b2, e2, _) in zip(nd1, nd2):
        if b1 != e1 or b2 != e2:  # only point subsets participate in the collision system
            return False
        x1 = symbolic.pystr_to_symbolic(b1)
        x2 = symbolic.pystr_to_symbolic(b2)
        # SOUNDNESS: every symbol but ``itersym`` becomes ONE parameter shared by both accesses,
        # which describes the loop only while that symbol holds a single value for the loop's whole
        # execution. A symbol that varies INSIDE the body (an inner loop/map iterator, an interstate
        # assignment) takes independent values in the two iterations, and sharing it manufactures a
        # bogus certificate: read ``aa[j,i]`` vs write ``aa[i,j]`` seen from the ``i`` loop "proves"
        # p == q, yet p really reads ``aa[j_p, p]`` and q writes ``aa[q, j_q]``, which alias for
        # p != q -- TSVC s114's OUTER transpose anti-dependence, a genuine carried dependence.
        if any(str(s) in varying for s in x1.free_symbols) or any(str(s) in varying for s in x2.free_symbols):
            return False
        indices.append((x1, x2))

    # One name can reach us as SEVERAL sympy symbols, and each instance then occupies its own monomial
    # that no choice of ``lam_d`` can cancel, so a certificate that exists is never found: s114's read
    # ``aa[j,i]`` and write ``aa[i,j]`` carry three different instances of ``i`` between them. The clash
    # is across DIMENSIONS as much as within one, hence the whole group at once, not pair by pair.
    flat = symbolic.equalize_symbols_across(*[x for pair in indices for x in pair])
    indices = list(zip(flat[::2], flat[1::2]))

    eqs = [sp.expand(x1.subs(itersym, p) - x2.subs(itersym, q)) for x1, x2 in indices]
    params = {s for x1, x2 in indices for s in (set(x1.free_symbols) | set(x2.free_symbols)) if str(s) != str(itersym)}
    monomials = [p, q] + sorted(params, key=str)
    # Require every equation affine (total degree <= 1) in {p, q, params}; bail conservatively
    # on anything non-linear (e.g. ``A[i*i]``) where a linear certificate would be unsound.
    for eq in eqs:
        try:
            if sp.Poly(eq, *monomials).total_degree() > 1:
                return False
        except sp.PolynomialError:
            return False
    # Look for rationals ``lam_d`` with ``sum_d lam_d * eq_d == p - q`` as a polynomial identity in
    # {p, q, params}. Matching every monomial's coefficient to that of ``p - q`` gives a linear
    # system in the ``lam_d``; a solution is a soundness certificate that a collision forces p == q.
    lambdas = list(sp.symbols(f"_l2m_lam0:{len(eqs)}"))
    diff = sp.expand(sum(l * e for l, e in zip(lambdas, eqs)) - (p - q))
    lin_eqs = [diff.coeff(mono) for mono in monomials]
    const = diff
    for mono in monomials:
        const = const.subs(mono, 0)
    lin_eqs.append(const)
    return len(sp.linsolve(lin_eqs, lambdas)) > 0


def _writes_may_overlap(
    m1: memlet.Memlet,
    m2: memlet.Memlet,
    itersym,
    step,
    start,
    end,
    varying: set[str],
    facts: Any = None,
    lift: Optional["LoopLift"] = None,
) -> bool:
    """Conservatively decide whether two write memlets to the same container
    can address the same element on different loop iterations. Returns
    ``False`` only if some subset dimension is provably disjoint (the
    multidimensional element can then never coincide), or if a collision
    provably forces the two iterations to coincide (see
    :func:`_collision_forces_same_iteration`).

    ``step``/``start`` describe the loop's strided iteration domain and are
    threaded into the per-dimension disjointness test, so a step-4 unrolled
    body's writes ``a[i], a[i+1], a[i+2], a[i+3]`` (all distinct modulo 4)
    are recognised as disjoint.

    ``varying`` is :func:`loop_varying_symbols` for the loop being lifted.
    """
    nd1 = list(m1.subset.ndrange())
    nd2 = list(m2.subset.ndrange())
    if len(nd1) != len(nd2):
        return True
    for (b1, e1, _), (b2, e2, _) in zip(nd1, nd2):
        if b1 != e1 or b2 != e2:  # non-point range dimension: cannot decide here
            continue
        # A symbol varying inside an iteration is no constant: ``A[i, j]`` and ``A[i + 1, j + 1]`` under a loop over
        # ``j`` meet in the next iteration (see :func:`_read_write_dims_disjoint`).
        if varying & ({s.name for s in sp.sympify(b1).free_symbols} | {s.name for s in sp.sympify(b2).free_symbols}):
            continue
        # Both writes index this dim by the same injective function of the iter var: a collision
        # forces the two iterations equal, so they coincide only within one iteration (program
        # order in the map body), never across distinct iterations.
        if _same_injective_index(b1, b2, itersym):
            return False
        if _dim_provably_disjoint(b1, b2, itersym, step, start):
            return False
    # No single dimension settled it. Fall back to the whole-subset collision system: the iter var
    # may appear in different dimensions of the two writes (a transpose), yet a collision can still
    # force the two iterations to coincide.
    if _collision_forces_same_iteration(m1.subset, m2.subset, itersym, varying):
        return False
    # Still undecided, and the certificate above needs POINT subsets. A mirrored triangular write
    # (``cov[i, i:M]`` against ``cov[i:M, i]``) has none, yet the two boxes provably meet only on
    # the diagonal of a single iteration -- which the SMT oracle can show directly.
    with contextlib.nullcontext() if lift is None else canon_stats.timed("z3", lift.loop):
        disjoint = smt_proves_disjoint_boxes(m1.subset, m2.subset, itersym, start, end, step, varying, facts=facts)
    if disjoint:
        if lift is not None:
            lift.used_solver = True
        return False
    return True


class Refusal(enum.Enum):
    """Why :class:`LoopToMap` keeps a loop a loop."""

    #: The loop is pinned sequential.
    PINNED = enum.auto()
    #: The body holds a node whose side effect is ordered (a communication, a print): its iterations run in order.
    ORDERED_SIDE_EFFECT = enum.auto()
    #: The range cannot be analyzed: incomplete or non-integer bounds, a bound reading a container, a range symbol
    #: the body assigns, a step of unknown direction.
    UNANALYZABLE_RANGE = enum.auto()
    #: The range spans SMALL symbols only.
    SMALL = enum.auto()
    #: The body holds a block a map cannot (a return, a break or continue of the loop, a StructureView).
    UNSUPPORTED_BODY = enum.auto()
    #: A symbol is carried from one iteration to the next.
    CARRIED_SYMBOL = enum.auto()
    #: A write is not uniquely indexed by the iteration variable.
    NON_UNIQUE_WRITE = enum.auto()
    #: A dynamic write (one that may not happen) is not indexed by the iteration variable.
    DYNAMIC_WRITE = enum.auto()
    #: Two writes may hit the same element in different iterations.
    OVERLAPPING_WRITES = enum.auto()
    #: A read may see an element another iteration writes.
    CARRIED_DEPENDENCE = enum.auto()
    #: A symbol the loop defines is read after it.
    LIVE_OUT_SYMBOL = enum.auto()

    @property
    def carried(self) -> bool:
        """Whether the refusal is a dependence between iterations, of a symbol or of a container."""
        return self in (Refusal.CARRIED_SYMBOL, Refusal.OVERLAPPING_WRITES, Refusal.CARRIED_DEPENDENCE)


@dataclass(frozen=True, slots=True)
class LoopRefusal:
    """A refusal of :meth:`LoopToMap.can_be_applied`: its kind, its message and what it names."""

    kind: Refusal
    message: str
    #: The container whose dependence it refuses on.
    container: str | None = None
    #: The symbols it names: carried, live out, or the range symbols the body assigns.
    symbols: frozenset[str] = frozenset()
    #: The conflicting writes and reads of ``container``.
    writes: tuple[subsets.Subset, ...] = ()
    reads: tuple[subsets.Subset, ...] = ()


@dataclass(slots=True)
class LiftInvariants:
    """Per-SDFG facts a lift CANNOT change, so a pass computes them once and never rebuilds them.

    A ``LoopToMap`` lift replaces a ``LoopRegion`` with a state holding a Map plus a NestedSDFG.
    The map range reuses the loop's own bound expressions, and the iterate was defined by the loop
    before and is defined by the map scope after -- so no surviving block gains or loses a free
    symbol, no descriptor becomes a StructureView, and the bound expressions resolve against the
    same symbol/array types. Verified rather than argued, by
    ``tests/passes/parallelize_loops_test.py::test_lift_never_changes_a_surviving_blocks_free_symbols``.
    """

    #: symbols + array descriptors, the name -> type map ``infer_expr_type`` resolves bounds
    #: against. A lift only ever ADDS descriptors, and bounds name only pre-existing ones.
    sset: dict[str, Any]
    #: whether ANY descriptor of this SDFG is a StructureView. When none is, no loop body can hold
    #: one, so the per-loop scan over every data node of every loop state is skipped outright.
    has_structure_views: bool
    #: block -> its ``free_symbols``, memoized for the life of the pass. Recomputing it was 26% of
    #: the pass on CloudSC: the two probes that read it -- the loop's own block walk and the
    #: "used after the loop" walk -- each trigger a full recursive symbol collection per block per
    #: candidate loop. Blocks a lift creates are new objects and simply miss.
    block_free_symbols: dict[Any, set[str]]
    #: SMT injective-write verdicts, keyed by every text the oracle parses. A pure function of the
    #: key: the parse is cached on (text, dtype authority) and the authority is fixed for the pass,
    #: and the only graph state entering the query is the loop's facts, which a lift preserves. Every
    #: sweep restart re-probes each refused loop, and re-asking z3 the same question per lift was 21%
    #: of the pass on CloudSC. The value carries the array facts the proof relied on.
    smt_injective: dict[SmtWriteKey, tuple[bool, tuple]] = field(default_factory=dict)
    #: disjoint-box verdicts of :func:`smt_proves_disjoint_boxes`, keyed by the texts z3 parses, on the
    #: same grounds; a read witness re-asks every read-write pair of its container per re-probe.
    smt_disjoint_boxes: dict[tuple[Any, ...], tuple[bool, tuple]] = field(default_factory=dict)
    #: :func:`_check_range` verdicts, keyed by the subset's bounds and the loop's iterator, step and span: a pure
    #: function of the key, re-asked of the same accesses by every re-probe of a sweep.
    check_range: dict[Any, bool] = field(default_factory=dict)
    #: interstate edge or loop/conditional header -> the names it reads, for :func:`control_flow_reads`.
    #: A lift edits neither: it moves the lifted loop's edges and headers as they are and re-attaches its
    #: out-edges' data unchanged, so an entry never goes stale.
    control_flow_reads: dict[Any, set[str]] = field(default_factory=dict)
    #: interstate edge -> ``read_symbols()``, for :func:`edge_read_symbols`; stays exact for the same reason.
    edge_read_symbols: dict[Any, set[str]] = field(default_factory=dict)
    #: whether a lift in this SDFG already re-derived the parent references of every SDFG nested below
    #: it. They stay exact from then on -- ``add_node`` re-homes the blocks a lift moves, and the body
    #: SDFG is nested by ``add_nested_sdfg`` -- so the walk that re-derives them runs once per SDFG.
    nested_references_current: bool = False


def build_lift_invariants(sdfg: SDFG) -> LiftInvariants:
    """Collect the facts of :class:`LiftInvariants`. Call once per SDFG, at the start of a pass."""
    sset: dict[str, Any] = {}
    sset.update(sdfg.symbols)
    sset.update(sdfg.arrays)
    return LiftInvariants(
        sset=sset,
        has_structure_views=any(isinstance(desc, dt.StructureView) for desc in sdfg.arrays.values()),
        block_free_symbols={},
    )


def region_flow_reads(region: ControlFlowRegion, memo: dict[Any, set[str]] | None) -> list[set[str]]:
    """The names each interstate edge of ``region``, and each header of a loop or conditional block of it, reads."""
    out = []
    for edge in region.edges():
        reads = None if memo is None else memo.get(edge.data)
        if reads is None:
            reads = set(edge.data.free_symbols)
            if memo is not None:
                memo[edge.data] = reads
        out.append(reads)
    for block in region.nodes():
        if not isinstance(block, (LoopRegion, ConditionalBlock)):
            continue
        reads = None if memo is None else memo.get(block)
        if reads is None:
            reads = {str(s) for c in block.get_meta_codeblocks() for s in c.get_free_symbols()}
            if memo is not None:
                memo[block] = reads
        out.append(reads)
    return out


def index_flow_region(ctx: "LiftContext", region: ControlFlowRegion) -> None:
    """Record in ``ctx`` the names ``region``'s edges and headers read."""
    reads = ctx.flow_reads_of[region] = region_flow_reads(region, ctx.invariants.control_flow_reads)
    for names in reads:
        for name in names:
            ctx.flow_readers.setdefault(name, Counter())[region] += 1


def unindex_flow_region(ctx: "LiftContext", region: ControlFlowRegion) -> None:
    """Drop from ``ctx`` what :func:`index_flow_region` recorded for ``region``."""
    for names in ctx.flow_reads_of.pop(region, ()):
        for name in names:
            counts = ctx.flow_readers[name]
            counts[region] -= 1
            if not counts[region]:
                del counts[region]


def flow_read_outside(sdfg: sd.SDFG, loop: LoopRegion, names: set[str], ctx: Optional["LiftContext"]) -> set[str]:
    """``names & control_flow_reads_outside(sdfg, loop, ctx)``, answered from ``ctx``'s index when there is one."""
    if ctx is None:
        return names & control_flow_reads_outside(sdfg, loop)
    if ctx.flow_readers is None:
        ctx.flow_readers, ctx.flow_reads_of = {}, {}
        for region in sdfg.all_control_flow_regions():
            index_flow_region(ctx, region)
    found = set()
    for name in names:
        for region in ctx.flow_readers.get(name, ()):
            # Outside unless ``loop`` encloses the region (or is it): the loop's own header lives in its parent
            while region is not None and region is not loop and not isinstance(region, SDFG):
                region = region.parent_graph
            if region is not loop:
                found.add(name)
                break
    return found


def control_flow_reads_outside(sdfg: sd.SDFG, loop: LoopRegion, ctx: Optional["LiftContext"] = None) -> set[str]:
    """The names read by the interstate edges and by the loop and conditional headers of ``sdfg`` that lie
    outside ``loop``'s body: ``loop``'s own header included, nested SDFGs excluded (they read through their
    connectors). Each edge's and header's share is memoized on ``ctx`` as :func:`control_flow_reads` does.

    :param sdfg: the SDFG holding ``loop``.
    :param loop: the loop region.
    :param ctx: the lift context, if a pass holds one.
    :returns: the names.
    """
    memo = None if ctx is None else ctx.invariants.control_flow_reads
    # The loop's own region, and every region within it, holds the body; the loop's header is read outside it.
    inside = set(loop.all_control_flow_regions(recursive=True)) | {loop}
    names: set[str] = {str(s) for c in loop.get_meta_codeblocks() for s in c.get_free_symbols()}
    for region in sdfg.all_control_flow_regions():
        if region not in inside:
            names.update(*region_flow_reads(region, memo))
    return names


def block_free_symbols(block, ctx: Optional["LiftContext"]) -> set[str]:
    """``block.free_symbols``, memoized on ``ctx`` when one is available."""
    if ctx is None:
        return block.free_symbols
    memo = ctx.invariants.block_free_symbols
    cached = memo.get(block)
    if cached is None:
        cached = memo[block] = block.free_symbols
    return cached


UNCOMPUTED = object()


@dataclass(slots=True)
class LoopFacts:
    """Facts about ONE loop's own body, memoized for as long as that body is unchanged.

    None of these is a verdict about the loop -- they are what a probe derives by walking the
    loop's own blocks, so only a lift landing INSIDE the loop can change them. The owner drops
    the entry for every ancestor region of each applied lift; a lift anywhere else leaves them
    valid. Every field starts at :data:`UNCOMPUTED` so a probe refused before it reaches one
    never pays for it.
    """

    #: ``loop.read_and_write_sets()``
    read_write: Any = UNCOMPUTED
    #: the loop's blocks in ``blockorder_topological_sort`` order, or ``None`` when no interstate
    #: edge of the body carries an assignment and the (dominator-heavy) sort is not needed.
    block_order: Any = UNCOMPUTED
    #: ``(candidates, carried_local_transients(loop, candidates))``. Keyed by the candidate set as
    #: well: it is derived from the SDFG-wide access-state index, so a lift elsewhere can change
    #: which of the loop's transients are loop-local even though the body did not move.
    carried: Any = UNCOMPUTED
    #: ``(kind, container)`` of the write (``kind='write'``) or read (``'read'``) the last probe refused the
    #: loop on. Not a verdict: :meth:`LoopToMap.witnessed_refusal` re-checks it against the current graph,
    #: and only a refusal it re-derives there stands. Kept across lifts inside the loop.
    refusal_witness: Any = None


def loop_facts_of(memo: dict[Any, LoopFacts], loop) -> LoopFacts:
    """The :class:`LoopFacts` entry for ``loop``, created empty on first ask."""
    facts = memo.get(loop)
    if facts is None:
        facts = memo[loop] = LoopFacts()
    return facts


@dataclass(slots=True)
class LiftContext:
    """Per-SDFG facts that every :meth:`LoopToMap.can_be_applied` probe otherwise recomputes.

    A pass probing many loops of one SDFG builds this ONCE and hands it to each probe through
    ``xform.lift_context``; a standalone match leaves the attribute unset and every probe derives
    what it needs by itself, exactly as before. Every field here is invalidated by ANY change to
    the SDFG's blocks or access nodes, so a holder must rebuild it after each lift IN this SDFG. A
    lift elsewhere only renumbers ``cfg_ids``, and moves ``sdfg_free_symbols`` only when it
    changed the mapping of a node nesting a child of this SDFG.
    """

    #: the facts a lift cannot invalidate, built once by the caller
    invariants: LiftInvariants
    #: data name -> the states holding an AccessNode for it. Deliberately NOT ``FindAccessStates``:
    #: that one also counts interstate-edge and region-condition reads, which would mark more
    #: containers as live outside the loop and refuse loops the plain access-node scan accepts.
    access_states: dict[str, OrderedSet]
    #: whole-SDFG block order and each block's position in it, for the "used after the loop" walk
    block_order: list[Any]
    block_index: dict[Any, int]
    #: loop -> the :class:`LoopFacts` derived from that loop's own body. Caller-owned, so it
    #: survives the per-lift context rebuild -- unlike everything else here, a lift OUTSIDE the
    #: loop cannot invalidate it. Recomputing these walks every state and edge of the loop, per
    #: candidate, per sweep.
    loop_facts: dict[Any, LoopFacts]
    #: ``sdfg.free_symbols`` as of this context. ``LoopToMap.apply`` needs it as the BEFORE
    #: snapshot to spot variables a lift turns into free symbols, and recomputing it there is a
    #: full recursive walk of every state, node, memlet and subset of the whole SDFG -- per lift.
    #: A context is rebuilt after every lift, so this is the same value apply would compute.
    sdfg_free_symbols: set[str]
    #: control flow region -> its index in ``cfg_list``. ``ControlFlowRegion.cfg_id`` is
    #: ``cfg_list.index(self)``, a linear scan of every CFG in the tree, and a pass setting up one
    #: match per candidate loop pays it per candidate.
    cfg_ids: dict[Any, int]
    #: the same set as of the END of the lift ``apply`` just performed, for the holder to seed the
    #: NEXT context with. ``apply`` computes it anyway; recomputing it in ``build_lift_context`` is
    #: the same whole-SDFG walk a third time. Left ``None`` when the lift removed a loop-body-local
    #: array, since dropping a name from ``sdfg.arrays`` drops it from the walk's defined set.
    post_lift_free_symbols: set[str] | None = None
    #: container names the lift ``apply`` just performed moved INTO its nested SDFG. The only thing
    #: that can leave an enclosing region's read/write set: a lift adds no access, it re-homes the
    #: ones it finds behind a nested node that re-exposes them, so an ancestor's cached sets can be
    #: patched by subtracting these instead of being dropped and walked again.
    internalized_data: set[str] | None = None
    #: how many interstate edges of the SDFG (not across nested SDFGs) assign each name, and how many
    #: loops of the SDFG and every SDFG nested in it bind each name as their iterator: what
    #: :func:`declare_lifted_symbols` otherwise walks the whole SDFG for, per lift. Built on first use.
    edge_assignments: Counter | None = None
    loop_variables: Counter | None = None
    #: name -> the interstate edges of the SDFG that ever assigned it, moved ones included, and the symbol types array
    #: extents give, both for :func:`declare_lifted_symbols`. Built on first use.
    assigning_edges: dict[str, list[Any]] | None = None
    extent_types: dict[str, dtypes.typeclass] | None = None
    #: :func:`~dace.sdfg.sdfg.scope_bound_names` of the SDFG, and the iterators lifted since: a superset. Built on first
    #: use.
    scope_bound: set[str] | None = None
    #: name -> the blocks of ``block_order`` that read it (in their contents or on an out-edge), and the
    #: blocks all of whose out-edges assign it: the "used after the loop" walk as an index. Entries of
    #: blocks that left the order are skipped by ``block_index``. Built on first use.
    symbol_uses: dict[str, list[Any]] | None = None
    symbol_kills: dict[str, list[Any]] | None = None
    #: name -> the regions whose interstate edges or loop/conditional block headers read it, each with how many of
    #: them do, and region -> the names each of those reads: :func:`control_flow_reads_outside` as an index over the
    #: SDFG's regions. Built on first use.
    flow_readers: dict[str, Counter] | None = None
    flow_reads_of: dict[Any, list[set[str]]] | None = None
    #: name -> the loops of ``block_order`` whose iterator it is (see :func:`rebinds_after`).
    symbol_binders: dict[str, list[Any]] | None = None


def index_block_symbols(ctx: LiftContext, block) -> None:
    """Record in ``ctx`` which names ``block`` reads and which all of its out-edges assign."""
    for name in block_free_symbols(block, ctx):
        ctx.symbol_uses.setdefault(name, []).append(block)
    killed = None
    for e in block.parent_graph.out_edges(block):
        for name in edge_read_symbols(e.data, ctx):
            ctx.symbol_uses.setdefault(name, []).append(block)
        killed = set(e.data.assignments.keys()) if killed is None else killed & e.data.assignments.keys()
    for name in killed or ():
        ctx.symbol_kills.setdefault(name, []).append(block)
    if isinstance(block, LoopRegion) and block.loop_variable:
        ctx.symbol_binders.setdefault(block.loop_variable, []).append(block)


def rebinds_after(loop: LoopRegion, block: Any, name: str) -> bool:
    """Whether ``block`` is a loop of ``loop``'s own region, or of a region enclosing it in the same SDFG, whose
    iterator is ``name``: its init assigns ``name`` before anything after it reads it, so a value ``loop`` left behind
    is dead from there on."""
    if not isinstance(block, LoopRegion) or block.loop_variable != name:
        return False
    region = loop.parent_graph
    while region is not None:
        if block.parent_graph is region:
            return True
        if isinstance(region, SDFG):
            return False
        region = region.parent_graph
    return False


def rebound_around(loop: LoopRegion, block: Any, name: str) -> bool:
    """Whether ``block`` lies in the body of a loop other than (and not enclosing) ``loop`` whose iterator is ``name``:
    a read of ``name`` there reads that loop's own binding, not a value ``loop`` left behind."""
    region = block.parent_graph
    while region is not None and not isinstance(region, SDFG):
        if region is loop:
            return False
        if isinstance(region, LoopRegion) and region.loop_variable == name:
            return not any(r is region for r in _enclosing_regions(loop))
        region = region.parent_graph
    return False


def _enclosing_regions(block: Any):
    region = block.parent_graph
    while region is not None and not isinstance(region, SDFG):
        yield region
        region = region.parent_graph


def live_after_loop(ctx: LiftContext, loop: LoopRegion, names: set[str]) -> set[str]:
    """Those of ``names`` read after ``loop`` before a kill: by a later block of a region around ``loop``, on the way
    out of such a region, or in the next iteration of a loop around it. Only blocks of those regions run on every path
    from ``loop``, so only they kill, and only they need a look: a region's free symbols cover what nests in it."""
    if ctx.symbol_uses is None:
        ctx.symbol_uses, ctx.symbol_kills, ctx.symbol_binders = {}, {}, {}
        for block in ctx.block_order:
            index_block_symbols(ctx, block)
    index = ctx.block_index
    start = index[loop]
    chain = [*_enclosing_regions(loop), loop.sdfg]
    depth = {id(region): level for level, region in enumerate(chain)}
    around = {id(region) for region in chain}

    def positions(blocks: Iterable[Any], low: int, high: float, below: int) -> list[int]:
        """Where ``blocks`` of the regions up to level ``below`` lie in ``[low, high]``, regions around ``loop`` out."""
        return [
            index[block]
            for block in blocks
            if block in index
            and depth.get(id(block.parent_graph), below) < below
            and id(block) not in around
            and low <= index[block] <= high
        ]

    live: set[str] = set()
    for name in names:
        kills = ctx.symbol_kills.get(name, [])
        binders = [b for b in ctx.symbol_binders.get(name, ()) if rebinds_after(loop, b, name)]
        after = positions([*kills, *binders], start + 1, inf, len(chain))
        kill = min(after, default=inf)
        uses = [b for b in ctx.symbol_uses.get(name, ()) if not rebound_around(loop, b, name)]
        if positions(uses, start + 1, kill, len(chain)):
            live.add(name)
            continue
        by_position = {index[b]: b for b in (*kills, *binders) if b in index}
        escaped = chain[:-1] if kill == inf else chain[: depth[id(by_position[kill].parent_graph)]]
        for level, region in enumerate(escaped):
            edges = () if isinstance(region.parent_graph, ConditionalBlock) else region.parent_graph.out_edges(region)
            if any(name in edge_read_symbols(e.data, ctx) for e in edges):
                live.add(name)
            elif isinstance(region, LoopRegion):
                # The next iteration: its reads up to here, unless a block of this iteration's prefix kills first.
                first = index[region]
                reset = min(positions(kills, first + 1, start - 1, level + 1), default=inf)
                if (
                    name in _own_reads(region, ctx)
                    or positions(uses, first + 1, min(start - 1, reset), level + 1)
                    or any(name in _own_reads(r, ctx) and index.get(r, first) <= reset for r in chain[:level])
                ):
                    live.add(name)
    return live


def symbol_bindings(ctx: LiftContext, sdfg: SDFG) -> tuple[Counter, Counter]:
    """``(ctx.edge_assignments, ctx.loop_variables)``, built from ``sdfg`` on first use."""
    if ctx.edge_assignments is None:
        ctx.edge_assignments = Counter(k for e in sdfg.all_interstate_edges() for k in e.data.assignments)
        ctx.loop_variables = Counter(
            r.loop_variable
            for r in sdfg.all_control_flow_regions(recursive=True)
            if isinstance(r, LoopRegion) and r.loop_variable
        )
    return ctx.edge_assignments, ctx.loop_variables


def build_lift_context(
    sdfg: SDFG,
    invariants: LiftInvariants | None = None,
    loop_facts: dict[Any, LoopFacts] | None = None,
    sdfg_free_symbols: set[str] | None = None,
) -> LiftContext:
    """Collect the volatile per-SDFG facts of :class:`LiftContext` in one pass over ``sdfg``.

    Call after every lift. The invariant half is built once by :func:`build_lift_invariants`.

    :param invariants: The facts a lift cannot change, to carry across rebuilds. Omit it and this
                       context builds its own, which is correct but recomputes them per lift.
    """
    if invariants is None:
        invariants = build_lift_invariants(sdfg)

    access_states: dict[str, OrderedSet] = defaultdict(OrderedSet)
    for state in sdfg.states():
        for anode in state.data_nodes():
            access_states[anode.data].add(state)

    block_order = list(cfg_analysis.blockorder_topological_sort(sdfg, recursive=True, ignore_nonstate_blocks=False))
    # A dict keyed by the block, not ``list.index``: the walk below asks for one loop's position
    # per probe, and a linear scan of a few thousand blocks per probe is quadratic over a sweep.
    block_index = {block: i for i, block in enumerate(block_order)}
    cfg_ids = {cfg: i for i, cfg in enumerate(sdfg.cfg_list)}
    return LiftContext(
        invariants=invariants,
        loop_facts={} if loop_facts is None else loop_facts,
        sdfg_free_symbols=set(sdfg.free_symbols) if sdfg_free_symbols is None else sdfg_free_symbols,
        access_states=access_states,
        block_order=block_order,
        block_index=block_index,
        cfg_ids=cfg_ids,
    )


def iterator_type(
    loop: LoopRegion, rebound: Callable[[str], bool], table: Mapping[str, dtypes.typeclass]
) -> dtypes.typeclass | None:
    """The type ``loop`` gives its iterator when every other name its header reads keeps the type ``table``
    declares (none is ``rebound``), so the walk of ``defined_symbols`` would infer the same one."""
    if not loop.init_statement:
        return None
    itervar = loop.loop_variable
    header = " ".join(c.as_string for c in (loop.init_statement, loop.loop_condition, loop.update_statement) if c)
    if any(rebound(name) for name in findall(r"[A-Za-z_]\w*", header) if name != itervar):
        return None
    return loop.new_symbols(table).get(itervar)


def lift_facts(ctx: LiftContext, sdfg: SDFG) -> symbolic.Facts:
    """``sdfg.facts()``, the names its interstate edges assign read off ``ctx`` instead of a walk."""
    edge_assignments, _ = symbol_bindings(ctx, sdfg)
    return sdfg.facts({name for name, count in edge_assignments.items() if count > 0})


def declare_or_retype(sdfg: SDFG, name: str, dtype: dtypes.typeclass) -> None:
    """Declares ``name`` in ``sdfg`` at ``dtype``, retyping an existing declaration."""
    if name in sdfg.symbols:
        sdfg.symbol_repo.set_type(name, dtype)
    else:
        sdfg.add_symbol(name, dtype)


def assignments_in(sdfg: SDFG, ctx: LiftContext | None) -> dict[str, list[Any]]:
    """Name -> the interstate edges of ``sdfg`` assigning it (:attr:`LiftContext.assigning_edges`)."""
    edges = None if ctx is None else ctx.assigning_edges
    if edges is None:
        edges = {}
        for e in sdfg.all_interstate_edges():
            for name in e.data.assignments:
                edges.setdefault(name, []).append(e)
        if ctx is not None:
            ctx.assigning_edges = edges
    return edges


def array_extent_types(sdfg: SDFG, ctx: LiftContext | None) -> dict[str, dtypes.typeclass]:
    """The symbol types the extents of ``sdfg``'s arrays give (:attr:`LiftContext.extent_types`)."""
    types = None if ctx is None else ctx.extent_types
    if types is None:
        types = {}
        for desc in sdfg.arrays.values():
            types.update({s.name: s.dtype for s in desc.free_symbols if s.dtype is not None})
        if ctx is not None:
            ctx.extent_types = types
    return types


def declare_lifted_symbols(nsdfg: SDFG, sdfg: SDFG, loop: LoopRegion, ctx: LiftContext | None = None) -> None:
    """Declare in the lifted body the free symbols whose type the parent SDFG settles without a walk.

    ``add_nested_sdfg`` types every symbol the body leaves undeclared from ``defined_symbols``, a walk
    over every interstate edge of ``sdfg``, and each lift leaves at least its own iterator undeclared.
    A symbol is declared here only when that walk provably yields the type used: one no interstate
    edge assigns and no other loop binds keeps the type the SDFG (or an array extent) declares, and
    the iterator of the lifted loop, or of a loop around it in ``sdfg`` that alone binds it, is typed by
    that loop from header names that are all of that kind. Any other free symbol is left for
    ``add_nested_sdfg`` to type as before.
    """
    free = nsdfg.free_symbols - {"NoneSymbol"} - nsdfg.symbols.keys()
    if not free:
        return
    if ctx is not None:
        edge_assignments, loop_variables = symbol_bindings(ctx, sdfg)
    else:
        edge_assignments = Counter(k for e in sdfg.all_interstate_edges() for k in e.data.assignments)
        loop_variables = Counter(
            r.loop_variable
            for r in sdfg.all_control_flow_regions(recursive=True)
            if isinstance(r, LoopRegion) and r.loop_variable
        )

    def rebound(name: str) -> bool:
        """Whether an edge assigns ``name``, or a loop other than ``loop`` binds it."""
        return edge_assignments[name] > 0 or loop_variables[name] > (name == loop.loop_variable)

    # A declared symbol type wins over the type an array extent's symbol carries.
    table = ChainMap(sdfg.symbols, array_extent_types(sdfg, ctx))
    itervar = loop.loop_variable
    for name in sorted(n for n in free - {itervar} if not rebound(n)):
        if name in table:
            declare_or_retype(nsdfg, name, table[name])
    if itervar in free and not rebound(itervar):
        itertype = iterator_type(loop, rebound, table)
        if itertype is not None:
            declare_or_retype(nsdfg, itervar, itertype)
    # An enclosing loop's iterator: the walk ends by re-typing it from that loop's header, which reads the
    # same types as here when no edge assigns the iterator and no other loop binds it.
    region = loop.parent_graph
    while region is not None and not isinstance(region, SDFG):
        name = region.loop_variable if isinstance(region, LoopRegion) else None
        if name in free and edge_assignments[name] == 0 and loop_variables[name] == 1:
            itertype = iterator_type(region, rebound, table)
            if itertype is not None:
                declare_or_retype(nsdfg, name, itertype)
        region = region.parent_graph
    # A symbol one interstate edge assigns, from names no edge assigns and no loop binds, is typed by the walk from
    # that edge alone: find the edge instead of inferring every assignment of the SDFG.
    once = {name for name in free - nsdfg.symbols.keys() if edge_assignments[name] == 1 and loop_variables[name] == 0}
    if not once:
        return
    edges = assignments_in(sdfg, ctx)
    for name in sorted(once):
        for edge in edges.get(name, ()):
            # An edge a lift moved into a body assigns there: the one left is the only edge of ``sdfg``
            if edge.src.sdfg is not sdfg or name not in edge.data.new_symbol_names():
                continue
            rhs = edge.data.assignments[name]
            reads = set(findall(r"[A-Za-z_]\w*", rhs))
            if any(edge_assignments[n] or loop_variables[n] for n in reads):
                continue
            env = {
                n: sdfg.arrays[n].dtype if n in sdfg.arrays else sdfg.symbols[n]
                for n in reads
                if n in sdfg.arrays or n in sdfg.symbols
            }
            dtype = infer_expr_type(rhs, env)
            if dtype is not None:
                declare_or_retype(nsdfg, name, dtype)


def only_definitions_in(sdfg: SDFG, loop: LoopRegion, names: set[str], ctx: LiftContext) -> bool:
    """Whether the interstate edges of ``loop`` are the only definition in ``sdfg`` of every one of ``names``, and
    nothing in ``sdfg`` but a declaration names them outside it. Each of them is then free once the lift moved those
    edges into the body, exactly while it stays declared, with no walk of ``sdfg``."""
    edge_assignments, loop_variables = symbol_bindings(ctx, sdfg)
    inside = Counter(k for e in loop.all_interstate_edges() for k in e.data.assignments)
    if ctx.scope_bound is None:
        ctx.scope_bound = scope_bound_names(sdfg)
    extents = array_extent_types(sdfg, ctx)
    assumed = {name for relation in sdfg.symbol_repo.runtime_assumptions for name in symbolic.relation_names(relation)}
    return all(
        edge_assignments[name] == inside[name]
        and not loop_variables[name]
        and not any(name in held for held in (ctx.scope_bound, extents, sdfg.arrays, sdfg.constants_prop, assumed))
        for name in names
    )


def exhaustively_assigned(block: ConditionalBlock) -> set[str]:
    """The symbols every branch of ``block`` assigns; empty unless it has an else arm."""
    if not any(c is None for c, body in block.branches):
        return set()
    per_branch = [
        {
            k
            for inner in body.all_control_flow_blocks()
            for e in inner.parent_graph.out_edges(inner)
            for k in e.data.assignments
        }
        for cond, body in block.branches
    ]
    return set.intersection(*per_branch) if per_branch else set()


def _own_reads(block, ctx: Optional["LiftContext"]) -> set[str]:
    """The symbols ``block`` reads itself: a state's dataflow, a conditional's branch conditions, a loop's init,
    condition and update. A region's ``free_symbols`` also hold what its nested blocks read, possibly after a nested
    assignment; the walk visits those blocks on their own."""
    if isinstance(block, SDFGState):
        return {str(s) for s in block_free_symbols(block, ctx)}
    if isinstance(block, ConditionalBlock):
        return {
            str(s) for condition, _ in block.branches if condition is not None for s in condition.get_free_symbols()
        }
    if isinstance(block, LoopRegion):
        codes = (block.init_statement, block.loop_condition, block.update_statement)
        return {str(s) for code in codes if code is not None for s in code.get_free_symbols()} - {block.loop_variable}
    return set()


def _blocks_then_exits(order: list[ControlFlowBlock]) -> Iterator[tuple[ControlFlowBlock, bool]]:
    """``(block, False)`` for each block of ``order``, and ``(block, True)`` once everything nested in it has run: a
    region's out-edges are taken after its body, so a value its branches assign reaches them."""
    position = {block: i for i, block in enumerate(order)}
    exits_at: dict[int, list[ControlFlowBlock]] = defaultdict(list)
    for i, block in enumerate(order):
        nested = block.all_control_flow_blocks() if isinstance(block, AbstractControlFlowRegion) else ()
        exits_at[max((position[b] for b in nested if b in position), default=i)].append(block)
    for i, block in enumerate(order):
        yield block, False
        # Innermost first: a region closes after the regions nested in it
        for closing in reversed(exits_at[i]):
            yield closing, True


def symbols_assigned_before_use(
    loop: LoopRegion,
    itervar: str,
    ctx: Optional["LiftContext"] = None,
    blocks: list[ControlFlowBlock] | None = None,
    refusal: list[tuple[str, set[str]]] | None = None,
    closed: frozenset[str] = frozenset(),
) -> set[str] | None:
    """The symbols ``loop``'s body assigns, plus ``itervar``; ``None`` if an iteration reads one before assigning it.

    :param blocks: the body in topological order, if the caller has it.
    :param refusal: receives why the loop carries a symbol, when it does.
    :param closed: symbols every iteration reads as a closed form of the iteration: neither read nor assigned.
    """
    symbols_that_may_be_used: set[str] = {itervar}
    used_before_assignment: set[str] = set()
    assigned: set[str] = set()
    at_entry: dict[ControlFlowBlock, set[str]] = {}
    if blocks is None:
        blocks = cfg_analysis.blockorder_topological_sort(loop, recursive=True, ignore_nonstate_blocks=False)
    # Blocks are visited in order, so a symbol not yet assigned in this iteration comes from the previous one.
    for block, leaving in _blocks_then_exits(list(blocks)):
        if not leaving:
            # ``read_symbols()`` sees only interstate-edge reads; a read in the block's dataflow (``b[im]``) counts.
            try:
                block_reads = _own_reads(block, ctx)
            except Exception:
                block_reads = set()
            used_before_assignment |= block_reads - symbols_that_may_be_used - closed
            at_entry[block] = set(symbols_that_may_be_used)
            continue
        # An assignment in a branch or a possibly zero-trip loop defines nothing past it; one in every arm does.
        if isinstance(block, AbstractControlFlowRegion):
            symbols_that_may_be_used = at_entry[block]
            if isinstance(block, ConditionalBlock):
                symbols_that_may_be_used |= exhaustively_assigned(block)
        for e in block.parent_graph.out_edges(block):
            used_before_assignment |= edge_read_symbols(e.data, ctx) - symbols_that_may_be_used - closed
            for k, v in e.data.assignments.items():
                if k in closed:
                    continue
                try:
                    fsyms = {str(s) for s in symbolic.pystr_to_symbolic(v).free_symbols}
                except AttributeError:
                    fsyms = set()
                if k == itervar or (k in fsyms and k not in symbols_that_may_be_used):
                    # ``k = f(k)`` before any reset this iteration reads the previous iteration's ``k``.
                    if refusal is not None:
                        refusal.append((f"self-recurrent carried symbol '{k}' (assignment {k} = {v})", {k}))
                    return None
            symbols_that_may_be_used |= e.data.assignments.keys() - closed
            assigned |= e.data.assignments.keys() - closed
    if assigned & used_before_assignment:
        if refusal is not None:
            carried = assigned & used_before_assignment
            refusal.append((f"carried symbol dependency - {carried} read before being assigned", carried))
        return None
    return assigned | {itervar}


def spans_small_symbols(loop: LoopRegion, facts: symbolic.Facts | None = None) -> bool:
    """Whether ``loop``'s iteration range spans ``SMALL`` symbols only (``range(nblks)``), at the facts inside it."""
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if start is None or end is None:
        return False
    if facts is None:
        facts = SymbolResolver().facts_at(loop)
    return symbolic.is_small(end - start, facts)


def step_direction(step: Any, facts: symbolic.Facts) -> int | None:
    """``1`` for a step provably ``>= 0``, ``-1`` for one provably ``<= 0``, else None. A provably zero step has no
    direction (``i = i + 0`` never advances): it is ``None``, not ``1``, so no caller maps it to a stride-0 range."""
    zero = sp.Integer(0)
    if symbolic.holds(symbolic.Relation(symbolic.RelationKind.EQ, sp.sympify(step), zero), facts):
        return None
    if symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, zero, sp.sympify(step)), facts):
        return 1
    if symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, sp.sympify(step), zero), facts):
        return -1
    return None


def last_iteration(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """The iteration variable's value in the last iteration: the loop's inclusive end moved onto its stride."""
    end = loop_analysis.get_loop_end(loop)
    start, step = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_stride(loop)
    if end is None or start is None or step is None or step in (1, -1):
        return end
    if step == 0:
        return None
    return symbolic.simplify(start + symbolic.py_floor(end - start, step) * step)


def whole_container(sdfg: sd.SDFG, inner: memlet.Memlet) -> memlet.Memlet:
    """A dynamic memlet over the whole container of ``inner``, with its WCR: an external memlet until propagation."""
    outer = memlet.Memlet.from_array(inner.data, sdfg.arrays[inner.data], wcr=inner.wcr)
    outer.wcr_nonatomic = inner.wcr_nonatomic
    outer.dynamic = True
    return outer


def library_lowers_externally(library: nodes.LibraryNode, state: SDFGState, sdfg: SDFG) -> bool:
    implementation = library.implementation
    if implementation is None:
        name = getattr(type(library), "_dace_library_name", "")
        try:
            if Config.get("library", name, "override"):
                implementation = Config.get("library", name, "default_implementation")
        except KeyError:
            pass
    if implementation is None:
        implementation = type(library).default_implementation
    if implementation is None:
        try:
            import dace.library  # Avoid cyclic dependency

            implementation = dace.library._DACE_REGISTERED_LIBRARIES[
                getattr(type(library), "_dace_library_name", "")
            ].default_implementation
        except (KeyError, AttributeError):
            pass
    if implementation is None:
        try:
            implementation = Config.get(
                "library", getattr(type(library), "_dace_library_name", ""), "default_implementation"
            )
        except KeyError:
            pass
    if implementation in ("pure", "sequential", "rowwise", "CPU", "Auto", "TTGT"):
        return False
    if implementation is None or implementation == "specialize":
        return library.schedule in dtypes.GPU_SCHEDULES or is_devicelevel_gpu(sdfg, state, library)
    return True


class LoopLift:
    """The probe and the rewrite that turn one loop into a map, without the transformation machinery: set
    :attr:`loop`, ask :meth:`probe`, then :meth:`rewrite`. :class:`LoopToMap` is the transformation over them."""

    #: The loop probed and rewritten.
    loop: LoopRegion | None = None
    #: Shared analysis a pass probing many loops hands its probes (see :class:`LiftContext`); unset on a plain match.
    lift_context: "LiftContext | None" = None
    #: The resolver probes of one pass share; unset on a plain match.
    symbol_resolver: "SymbolResolver | None" = None
    #: Arrays the caller vouches for (a contract), whose conflicts are waived.
    contract_arrays: frozenset = frozenset()
    #: Arrays whose reads the caller vouches never see another iteration's write (a runtime distance check), so the
    #: read-after-write tests skip them.
    contract_reads: frozenset = frozenset()
    #: Containers the caller makes iteration-private before lifting (a per-iteration slot or scalar each); the
    #: dependence analysis leaves them out, as it does a loop-local transient.
    assume_private: frozenset = frozenset()
    #: Containers whose read-modify-writes (:func:`rmw_edges`) the caller turns into WCR writes before lifting: each
    #: such write counts as a WCR and the read feeding it is dropped; their other accesses are analyzed as usual.
    assume_wcr: frozenset = frozenset()
    #: Symbols the caller rewrites into a closed form of the iteration, ``{name: expression}``: every check reads them
    #: through it and ignores their assignments in the body.
    closed_forms: dict[str, Any] | None = None
    #: Probe the loop as if it were not pinned: a caller asking whether the loop would parallelize, not lifting it.
    ignore_pin: bool = False
    #: What z3 may assume in this probe's dependence queries, set by ``can_be_applied``.
    solver_facts: SolverFacts | None = None
    #: Why the last probe refused, or ``None`` after an accept.
    last_refusal: LoopRefusal | None = None
    #: Whether a Z3 query proved a pair in the last probe (the canonicalization statistics' level 3).
    used_solver: bool = False
    #: Leave a loop whose iteration range spans only SMALL symbols (e.g. ``range(n1 + n2)``) sequential. Off: whether
    #: a small parallel loop gets threads is the specializations' decision, not the canonical form's.
    keep_small_loops_sequential: bool = False
    #: Propagate each memlet routed through the new map; unset by a caller that propagates the lifted state after.
    propagate_edges: bool = True
    #: The map entry and state of the last rewrite.
    lifted_entry: nodes.MapEntry | None = None
    lifted_state: SDFGState | None = None

    def probe(self, permissive: bool = False) -> bool:
        """Whether :attr:`loop` lifts as the graph stands; on a refusal, :attr:`last_refusal` says why."""
        return self.can_lift(self.loop.parent_graph, self.loop.sdfg, permissive)

    def rewrite(self) -> None:
        """Lift :attr:`loop`, which :meth:`probe` accepted on the current graph."""
        self.lift_in(self.loop.parent_graph, self.loop.sdfg)

    def waives(self, name: str, permissive: bool) -> bool:
        """Whether the dependence test waives conflicts on container ``name``: all of them under ``permissive``,
        else only the ``contract_arrays`` a caller set, whose writes a runtime contract check guards (the scatter
        targets of :class:`~dace.transformation.passes.parallelization.contracts.guarded_scatter.ScatterToGuardedMaps`)."""
        return permissive or name in self.contract_arrays or name in loop_analysis.conflict_free_writes(self.loop)

    def probe_resolver(self) -> SymbolResolver:
        """The resolver a probe derives its facts with: the ``symbol_resolver`` a pass probing many loops shares
        until its next change to the graph, or a fresh one."""
        resolver = self.symbol_resolver
        return SymbolResolver() if resolver is None else resolver

    def can_lift(self, graph: ControlFlowRegion, sdfg: SDFG, permissive: bool = False) -> bool:
        """:meth:`probe` of :attr:`loop` in ``graph`` of ``sdfg``."""
        # A probe changes nothing, so its checks share one resolver when no pass shares one: each made its own, and QE
        # vexx's LoopToMap spent most of its time re-deriving the facts of the same scopes
        shared = self.symbol_resolver
        if shared is None:
            self.symbol_resolver = SymbolResolver()
        try:
            return self.lift_verdict(graph, sdfg, permissive)
        finally:
            self.symbol_resolver = shared

    def lift_verdict(self, graph: ControlFlowRegion, sdfg: SDFG, permissive: bool) -> bool:
        """:meth:`can_lift` under the probe's resolver."""
        # Exposed so companion passes can distinguish a genuine loop-carried
        # dependence from structural/typing inapplicability without re-running
        # the dependence analysis.
        self.last_refusal = None
        self.used_solver = False

        # Optional, set by a pass that probes many loops of this SDFG (see :class:`LiftContext`).
        ctx: LiftContext | None = self.lift_context

        def refuse(
            kind: Refusal,
            message: str,
            container: str | None = None,
            symbols: Iterable[str] = (),
            writes: Iterable[subsets.Subset] = (),
            reads: Iterable[subsets.Subset] = (),
        ) -> bool:
            """Refuse the match and record why (:class:`LoopRefusal`)."""
            self.last_refusal = LoopRefusal(kind, message, container, frozenset(symbols), tuple(writes), tuple(reads))
            return False

        # A loop pinned sequential is a deliberate fallback (the else branch of an
        # ``if cond: parallel else: sequential`` specialization); never parallelize it.
        if self.loop.pinned_by and not self.ignore_pin:
            return refuse(Refusal.PINNED, f"loop is pinned sequential by {self.loop.pinned_by}")
        effects = loop_analysis.ordered_side_effects(self.loop)
        if effects:
            return refuse(
                Refusal.ORDERED_SIDE_EFFECT, f"{effects[0]} has an ordered side effect; iterations run in order"
            )

        # If loop information cannot be determined, fail.
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        step = loop_analysis.get_loop_stride(self.loop)
        itervar = self.loop.loop_variable
        if start is None or end is None or step is None or itervar is None:
            return refuse(
                Refusal.UNANALYZABLE_RANGE,
                f"loop information incomplete - start={start}, end={end}, step={step}, itervar={itervar}",
            )

        if ctx is None:
            sset = {}
            sset.update(sdfg.symbols)
            sset.update(sdfg.arrays)
        else:
            sset = ctx.invariants.sset
        t = dtypes.result_type_of(infer_expr_type(start, sset), infer_expr_type(step, sset), infer_expr_type(end, sset))
        # Bounds must be integer-derived: non-sequential map schedules are otherwise invalid.
        if not t in dtypes.INTEGER_TYPES:
            return refuse(Refusal.UNANALYZABLE_RANGE, f"loop bounds are not integer types - result_type={t}")

        facts = self.probe_resolver().facts_at(self.loop)
        closed_forms = self.closed_forms
        closed = frozenset(closed_forms or ())
        # Fixed for the whole loop, so computed once and shared with every dependence test below.
        varying = iteration_varying_symbols(self.loop) - closed
        self.solver_facts = SolverFacts(self.loop, facts, varying)
        # A loop known parallel since it was marked is mapped whatever its scale: the CPU specialization sequentializes
        # a small map, a loop it never sees.
        known_parallel = loop_analysis.is_known_parallel(self.loop)
        if self.keep_small_loops_sequential and not known_parallel and spans_small_symbols(self.loop, facts):
            return refuse(Refusal.SMALL, f"loop range {start}..{end} spans SMALL symbols only")

        # Requires a step of known sign
        if step_direction(step, facts) is None:
            return refuse(Refusal.UNANALYZABLE_RANGE, f"the direction of step {step} is unknown")

        # Loops containing a return, or a break / continue of their own, may not be turned into a map. A break
        # or continue of a nested loop leaves only that loop.
        for blk in self.loop.all_control_flow_blocks():
            if isinstance(blk, ReturnBlock) or (
                isinstance(blk, (BreakBlock, ContinueBlock)) and innermost_loop(blk) is self.loop
            ):
                if not permissive:
                    return refuse(Refusal.UNSUPPORTED_BODY, f"loop body contains a {type(blk).__name__}")

        # We cannot handle symbols read from data containers unless they are scalar.
        for expr in (start, end, step):
            if symbolic.contains_sympy_functions(expr):
                return refuse(
                    Refusal.UNANALYZABLE_RANGE, f"bound expression reads a non-scalar data container - expr={expr}"
                )

        # Refuse when the range (start/end/step) references a symbol the body defines via an
        # interstate assignment. After conversion the body → a ``loop_body`` NSDFG (assignment
        # goes with it) but the Map's range stays outer, referencing a symbol only defined inside
        # the NSDFG → ``Missing symbols on nested SDFG`` downstream.
        range_syms: set[str] = set()
        for expr in (start, end, step):
            try:
                range_syms |= {str(s) for s in expr.free_symbols}
            except AttributeError:
                pass
        body_assigned_syms: set[str] = set()
        for e in self.loop.all_interstate_edges():
            body_assigned_syms.update(e.data.assignments.keys() - closed)
        if range_syms & body_assigned_syms:
            return refuse(
                Refusal.UNANALYZABLE_RANGE,
                f"loop range references symbol(s) {range_syms & body_assigned_syms} assigned inside the body",
                symbols=range_syms & body_assigned_syms,
            )

        # Block order, not address order: companion passes act on the FIRST refusal reason.
        loop_states = OrderedSet(self.loop.states())

        # Cannot have StructView in loop body. ``any``, not a list build, and skipped entirely when
        # the SDFG holds no StructureView descriptor at all -- then no loop state can hold one.
        if ctx is None or ctx.invariants.has_structure_views:
            for loop_state in loop_states:
                if any(isinstance(n.desc(sdfg), dt.StructureView) for n in loop_state.data_nodes()):
                    return refuse(Refusal.UNSUPPORTED_BODY, f"loop body contains a StructureView in state {loop_state}")
        # A symbolic-size transient only blocks the lift for an external lowering with a fixed
        # workspace (doitgen's GPU regression); inline CPU lowerings (and unresolved autos on the
        # host, resolved like the actual expansion) privatize it per iteration. Reduce/Scan/StateScan
        # expand in loop/block scope already, so they stay exempt (lavamd boxes, s126, batched_dfa).
        decided: dict[int, bool] = {}
        for loop_state in loop_states:
            for edge in loop_state.edges():
                library = edge.src if isinstance(edge.src, nodes.LibraryNode) else edge.dst
                access = edge.dst if library is edge.src else edge.src
                if (
                    isinstance(library, nodes.LibraryNode)
                    and not isinstance(library, (Reduce, Scan, StateScan))
                    and isinstance(access, nodes.AccessNode)
                    and access.desc(sdfg).transient
                    and any(not isinstance(size, (int, sp.Integer)) for size in access.desc(sdfg).shape)
                ):
                    key = id(library)
                    if key not in decided:
                        decided[key] = library_lowers_externally(library, loop_state, sdfg)
                    if decided[key]:
                        return refuse(
                            Refusal.UNSUPPORTED_BODY,
                            f"library node {library} uses symbolic-size transient {access.data}",
                        )

        # A loop that provably runs at most once carries no cross-iteration dependence, so it is
        # trivially DOALL -- accept here, skipping the dependence analysis below (which a clamped
        # ``Max``/``Min`` bound would otherwise confound). This maps the single-iteration middle
        # segment a range split leaves behind (e.g. the ``{x}`` clamp of the s1113 broadcast split),
        # where the dependence analysis has nothing to prove. The structural guards above still gate.
        def leaves_nothing_live(names: set[str]) -> bool:
            """Iteration variable + other symbols must not be read after the loop before reassignment."""
            reassigned: set[str] | None = None
            for e in graph.out_edges(self.loop):
                if live := names & edge_read_symbols(e.data, ctx):
                    break
                reassigned = set(e.data.assignments) if reassigned is None else reassigned & e.data.assignments.keys()
            else:
                # Every loop-defined symbol reassigned on the way out: no whole-SDFG order is needed
                names = names - (reassigned or set())
                live = names and live_after_loop(ctx or build_lift_context(sdfg), self.loop, names)
            if live:
                return refuse(
                    Refusal.LIVE_OUT_SYMBOL, f"loop-defined symbol(s) used after the loop - {live}", symbols=live
                )
            return True

        # Independent by construction (a map lowered to this loop, or a piece of one): the signature covers the
        # non-transient accesses, the indexing assignments and the conditions, but not a transient the body carries
        # between iterations (``tmp[0] = tmp[0] + x[i]``) nor what a nested SDFG behind a bounding memlet really
        # accesses (``a[i - 1]`` under a bounding ``a[i]``) -- those verdicts are re-derived here, and a hit falls
        # through to the full analysis below.
        if loop_analysis.loop_provably_at_most_one_iteration(
            self.loop, None if ctx is None else lift_facts(ctx, sdfg)
        ) or (
            known_parallel
            and not closed
            and not self.known_parallel_carries_transient(sdfg, ctx)
            and not self.known_parallel_scoped_access_differs()
        ):
            return leaves_nothing_live(
                {k for e in self.loop.all_interstate_edges() for k in e.data.assignments} | {itervar}
            )

        # Collect symbol reads and writes from inter-state assignments. The read-before-assigned
        # analysis needs the loop's blocks in topological order, but that (dominator-heavy) sort is
        # only meaningful when the loop body actually has inter-state assignments. A loop whose
        # interstate edges carry none -- the common single-statement post-MapToForLoop case, ~all of
        # a stencil's probes -- has nothing to check, so skip the sort and leave
        # ``symbols_that_may_be_used`` at its initial ``{itervar}`` (identical to what the loop below
        # would produce with no assignments).
        # The per-loop cache holds verdicts on the loop as written, not on its closed form.
        facts = None if ctx is None or closed else loop_facts_of(ctx.loop_facts, self.loop)
        # Every accept above is behind us, so a refusal re-derived from the current graph is the verdict.
        # A sweep re-probes the loops enclosing each lift; they stay refused on the same write or read,
        # and this re-checks that one site instead of re-running the whole analysis (CloudSC: 8 loops,
        # 3051 probes each). A witness on a container this probe waives or assumes is not re-derived: probes with
        # different waivers share the per-loop facts (one ``ProbeSession``), so the full analysis decides there.
        if (
            facts is not None
            and facts.refusal_witness is not None
            and facts.refusal_witness[1]
            not in self.assume_private | self.assume_wcr | self.contract_arrays | self.contract_reads
        ):
            witnessed = self.witnessed_refusal(sdfg, facts, loop_states, ctx, itervar, start, end, step, permissive)
            if witnessed is not None:
                return refuse(*witnessed, facts.refusal_witness[1])
        in_order_loop_blocks = None if facts is None else facts.block_order
        if in_order_loop_blocks is UNCOMPUTED or facts is None:
            in_order_loop_blocks = None
            if any(
                e.data.assignments.keys() - closed
                for block in self.loop.all_control_flow_blocks()
                for e in block.parent_graph.out_edges(block)
            ):
                in_order_loop_blocks = list(
                    cfg_analysis.blockorder_topological_sort(self.loop, recursive=True, ignore_nonstate_blocks=False)
                )
            if facts is not None:
                facts.block_order = in_order_loop_blocks
        symbols_that_may_be_used: set[str] = {itervar}
        if in_order_loop_blocks is not None:
            refusal: list[tuple[str, set[str]]] = []
            symbols_that_may_be_used = symbols_assigned_before_use(
                self.loop, itervar, ctx, in_order_loop_blocks, refusal, closed
            )
            if symbols_that_may_be_used is None:
                message, carried = refusal[0]
                return refuse(Refusal.CARRIED_SYMBOL, message, symbols=carried)

        # Which containers the analysis below must consider: a loop data node is only interesting
        # when it is ALSO live outside the loop.
        if ctx is None:
            # Get access nodes from other states to isolate local loop variables
            other_access_nodes: set[str] = set()
            for state in sdfg.states():
                if state in loop_states:
                    continue
                other_access_nodes |= {n.data for n in state.data_nodes() if sdfg.arrays[n.data].transient}
            # Add non-transient nodes from loop state
            for state in loop_states:
                other_access_nodes |= {n.data for n in state.data_nodes() if not sdfg.arrays[n.data].transient}
            local_transients = {
                n.data for state in loop_states for n in state.data_nodes() if sdfg.arrays[n.data].transient
            } - other_access_nodes
        else:
            # Same answer from the prebuilt index, without sweeping the SDFG per probe: only the
            # loop's OWN transients can ever be looked up here, so resolve exactly those. (The
            # scan above also collects transients of states the loop never touches, but every
            # consumer below filters by a loop data node, so they can never be read.)
            other_access_nodes, local_transients = split_loop_containers(sdfg, loop_states, ctx)
        # A loop transient an outside header or interstate edge reads is live outside, though no access node there
        # names it (a symbol demoted to a scalar, read by a later loop's conditions): ``apply`` must not privatize it.
        if local_transients:
            read_outside = flow_read_outside(sdfg, self.loop, local_transients, ctx)
            local_transients -= read_outside
            other_access_nodes |= read_outside

        # A transient living ONLY in the loop is exempt from the analysis below because ``apply``
        # gives every iteration a private copy -- sound only while each iteration writes it before
        # reading it (see :func:`carried_local_transients`). The whole loop-local set is the
        # analysis universe; a pure-read access node or control-flow read among them is the cheap
        # trigger that keeps the block-order walk off most loops.
        if any(
            n.data in local_transients and state.out_degree(n) > 0 for state in loop_states for n in state.data_nodes()
        ) or (local_transients & control_flow_reads(self.loop, ctx)):
            cached_carried = None if facts is None else facts.carried
            if cached_carried is UNCOMPUTED or cached_carried is None or cached_carried[0] != local_transients:
                carried = carried_local_transients(self.loop, local_transients, ctx, self.probe_resolver())
                if facts is not None:
                    facts.carried = (set(local_transients), carried)
            else:
                carried = cached_carried[1]
            other_access_nodes |= carried
        other_access_nodes -= self.assume_private

        # read_and_write_sets() walks every state/edge of the loop and is only needed from here
        # on (the per-array write analysis below). Computing it lazily -- after the cheaper
        # bound/break/StructView/carried-symbol refusals above -- lets a loop refused by any of
        # those return without paying for it (on channel_flow that is ~41k of ~44k probes).
        if facts is None:
            _, write_set = self.loop.read_and_write_sets()
        else:
            if facts.read_write is UNCOMPUTED:
                facts.read_write = self.loop.read_and_write_sets()
            _, write_set = facts.read_write

        write_memlets: dict[str, list[memlet.Memlet]] = defaultdict(list)
        # The branch condition each plain write runs under, by ``id`` of its memlet in ``write_memlets``
        write_guards: dict[int, sp.Basic] = {}
        rmw_writes, rmw_reads, _ = rmw_edges(loop_states, self.assume_wcr & other_access_nodes)

        itersym = symbolic.pystr_to_symbolic(itervar)
        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])

        for state in loop_states:
            for dn in state.data_nodes():
                if dn.data not in other_access_nodes:
                    continue
                # Take all writes that are not conflicted into consideration
                if dn.data in write_set:
                    for e in state.in_edges(dn):
                        # An EMPTY memlet is a happens-before edge, not a write: no data moves
                        # along it, so it cannot carry a dependency from one iteration into the
                        # next, and the intra-iteration order it encodes survives verbatim inside
                        # the map body. It has no subset, so the ``a*i+b`` test below would read it
                        # as an unindexed whole-array write and refuse a perfectly parallel loop --
                        # which is what ``StateFusionExtended`` produces for an intra-iteration WAR
                        # (TSVC ``s1251``: ``s = b[i]+c[i]; b[i] = a[i]+d[i]; a[i] = s*e[i]`` fuses
                        # with ordering edges into ``a``/``d`` and stopped parallelizing).
                        # ``_read_and_write_sets`` already skips empty memlets for the same reason.
                        # The edge that DEFINES a view rebinds it; it moves no data. Every
                        # iteration re-establishes the same binding, so it carries no dependence --
                        # but its subset spans whatever the view looks at (``np.reshape(Xi, ...)``
                        # binds all of ``Xi``), which the ``a*i+b`` test below reads as an
                        # unindexed whole-array store and refuses on (npbench ``mandelbrot2``).
                        # Real traffic THROUGH the view keeps its own edges and is still analyzed:
                        # a write-through view's defining edge is its OUT edge, which never appears
                        # here, and a store into the view node is a separate in-edge.
                        if not counted_write(sdfg, state, dn, e):
                            continue
                        if id(e) in rmw_writes:
                            accumulated = copy.copy(destination_memlet(e, state, dn, closed_forms))
                            accumulated.wcr = "lambda a, b: a + b"
                            write_memlets[dn.data].append(accumulated)
                            continue
                        # Each access behind a nested SDFG's bounding box is checked alone: the box meets other iterations'
                        for access in exact_accesses(state, e, self.probe_resolver()) or [None]:
                            exact = None if access is None else access.subset
                            if access is not None and access.wcr is not None:
                                # A reduction combines the writes of any iterations; the other writes are checked against it
                                write_memlets[dn.data].append(
                                    memlet.Memlet(
                                        data=dn.data, subset=in_closed_form(exact, closed_forms), wcr=access.wcr
                                    )
                                )
                                continue
                            reason = write_refusal(
                                sdfg,
                                state,
                                dn,
                                e,
                                itersym,
                                a,
                                b,
                                start,
                                end,
                                step,
                                varying,
                                self.waives(dn.data, permissive),
                                ctx,
                                self.solver_facts,
                                closed_forms,
                                self,
                                exact,
                            )
                            stored = in_closed_form(
                                e.data.get_dst_subset(e, state) if exact is None else exact, closed_forms
                            )
                            if (
                                reason is None
                                and not self.waives(dn.data, permissive)
                                # A reduction (WCR) combines colliding writes in any order
                                and e.data.wcr is None
                                and moves_within_an_iteration(stored, itersym, varying)
                                # One iteration's writes, over its inner iterators, must stay clear of another's
                                and not _check_range(
                                    pinned_once_swept(
                                        sdfg, dn.data, stored, self.loop, varying, self.solver_facts.symbols
                                    ),
                                    a,
                                    itersym,
                                    b,
                                    step,
                                    end - start,
                                )
                            ):
                                reason = (
                                    Refusal.NON_UNIQUE_WRITE,
                                    f"write to {dn.data} is offset by a symbol varying inside an iteration",
                                )
                            if reason is not None:
                                if facts is not None:
                                    facts.refusal_witness = ("write", dn.data)
                                return refuse(
                                    *reason,
                                    dn.data,
                                    writes=[e.data.get_dst_subset(e, state) if exact is None else exact],
                                )

                            written = (
                                destination_memlet(e, state, dn, closed_forms)
                                if exact is None
                                else memlet.Memlet(data=dn.data, subset=in_closed_form(exact, closed_forms))
                            )
                            write_memlets[dn.data].append(written)
                            write_guards[id(written)] = write_guard(state, self.loop, itersym, set())

        # Carried-read check: for every array also written, each in-loop READ subset must be
        # loop-invariant (no itersym) or match the writes' ``a*i+b``. A read at a DIFFERENT iter
        # offset (``a[i+1]`` while writing ``a[i]``) is a carried dependency that races (iter ``i``
        # reads ``a[i+1]`` while ``i+1`` writes it). The same-iteration disjoint check below only
        # catches within-ONE-iteration overlaps; cross-iteration carries slip through.
        for state in loop_states:
            for dn in state.data_nodes():
                data = dn.data
                if data not in write_memlets:
                    continue
                for e in state.out_edges(dn):
                    if e.data is None or id(e) in rmw_reads:
                        continue
                    # Each access behind a nested SDFG's bounding box is checked alone (see ``exact_accesses``)
                    for src_subset in read_subsets(state, e, closed_forms, self.probe_resolver()):
                        if src_subset is None:
                            continue
                        # Loop-invariant read (no itersym) -- safe, same input every iteration.
                        free = set()
                        for rb, re_, stride in src_subset.ndrange():
                            for expr in (rb, re_):
                                if isinstance(expr, (sp.Basic, symbolic.SymExpr)):
                                    free |= set(as_basic(expr).free_symbols)
                        if itersym not in free:
                            continue
                        # itersym-dependent read: must match a*i+b like the writes, else this
                        # iteration reads a value another iteration writes.
                        ranges = None if ctx is None else ctx.invariants.check_range
                        boxes = None if ctx is None else ctx.invariants.smt_disjoint_boxes
                        if (
                            not _check_range(src_subset, a, itersym, b, step, memo=ranges)
                            and not self.waives(data, permissive)
                            and data not in self.contract_reads
                            # The element a write of this iteration stores, which no other iteration's write meets
                            and not any(src_subset == m.subset and m.wcr is None for m in write_memlets[data])
                            # A non-affine read no write of another iteration reaches (a bitonic stage's comparator pairs)
                            and not all(
                                smt_proves_disjoint_boxes(
                                    src_subset, m.subset, itersym, start, end, step, varying, boxes, self.solver_facts
                                )
                                for m in write_memlets[data]
                            )
                        ):
                            return refuse(
                                Refusal.CARRIED_DEPENDENCE,
                                f"read of {data} at {src_subset} is iter-indexed but does not match the "
                                f"write pattern a*i+b -- loop-carried forward/backward dependency",
                                data,
                                writes=[m.subset for m in write_memlets.get(data, ())],
                                reads=[src_subset],
                            )

        # Two distinct-affine writes to the same container can hit the same element on different
        # iterations even when each is individually injective (``A[5*i]`` and ``A[3*i]`` collide
        # at ``A[15]``); parallelizing reorders them. Allow only if some dim is provably disjoint
        # for all iterations (``A[2*i]`` vs ``A[2*i+1]``).
        for data, mmlts in write_memlets.items():
            distinct: dict[str, memlet.Memlet] = {}
            for m in mmlts:
                if m.wcr is None:
                    distinct.setdefault(str(m.subset), m)
            reps = list(distinct.values())
            for x in range(len(reps)):
                for y in range(x + 1, len(reps)):
                    if _writes_may_overlap(
                        reps[x], reps[y], itersym, step, start, end, varying, self.solver_facts, self
                    ) and not self.waives(data, permissive):
                        return refuse(
                            Refusal.OVERLAPPING_WRITES,
                            f"writes {reps[x].subset} and {reps[y].subset} to {data} may overlap across iterations",
                            data,
                            writes=[reps[x].subset, reps[y].subset],
                        )
            # WCR writes combine with each other in any order only under one operator: ``s += x`` and ``s *= y`` on
            # two iterations do not commute.
            combines = [m for m in mmlts if m.wcr is not None]
            for x, y in itertools.combinations(combines, 2):
                if (
                    reduction_family(x.wcr) != reduction_family(y.wcr)
                    and _writes_may_overlap(x, y, itersym, step, start, end, varying, self.solver_facts, self)
                    and not self.waives(data, permissive)
                ):
                    return refuse(
                        Refusal.OVERLAPPING_WRITES,
                        f"accumulations of {data} under two operators may overlap across iterations: "
                        f"{x.subset} and {y.subset}",
                        data,
                        writes=[x.subset, y.subset],
                    )
            # Nor with a plain write: ``A[N-1] += 1`` on one iteration and ``A[i] = ...`` on iteration N-1 race once
            # the loop is a map.
            accumulated = {str(m.subset): m for m in combines}
            for acc in accumulated.values():
                for plain in reps:
                    if _writes_may_overlap(
                        acc, plain, itersym, step, start, end, varying, self.solver_facts, self
                    ) and not self.waives(data, permissive):
                        return refuse(
                            Refusal.OVERLAPPING_WRITES,
                            f"accumulated write {acc.subset} and plain write {plain.subset} to {data} "
                            "may overlap across iterations",
                            data,
                            writes=[acc.subset, plain.subset],
                        )

        # After looping over relevant writes, consider reads that may overlap
        for state in loop_states:
            for dn in state.data_nodes():
                if dn.data not in other_access_nodes:
                    continue
                data = dn.data
                if data in write_memlets:
                    for e in state.out_edges(dn):
                        # Mirror of the write scan above: an empty memlet is a happens-before
                        # edge, not a read, and its missing subset would be taken for a
                        # whole-array read.
                        if e.data is None or e.data.is_empty() or id(e) in rmw_reads:
                            continue

                        # Lowering a map scope leaves a copy of a container onto itself: it moves nothing.
                        if isinstance(e.dst, nodes.AccessNode) and e.dst.data == data and e.data.other_subset is None:
                            continue

                        # Container read AND written: match only if the locations can't race.
                        # Each access behind a nested SDFG's bounding box is checked alone (see ``exact_accesses``)
                        for src_subset in read_subsets(state, e, closed_forms, self.probe_resolver()):
                            if data not in self.contract_reads and not self.test_read_memlet(
                                sdfg,
                                state,
                                e,
                                itersym,
                                itervar,
                                start,
                                end,
                                step,
                                write_memlets,
                                memlet_in_closed_form(e.data, closed_forms),
                                src_subset,
                                varying,
                                write_guards,
                            ):
                                if facts is not None:
                                    facts.refusal_witness = ("read", data)
                                return refuse(
                                    Refusal.CARRIED_DEPENDENCE,
                                    f"read-after-write conflict on {data} within the loop body - src_subset={src_subset}",
                                    data,
                                    writes=[m.subset for m in write_memlets.get(data, ())],
                                    reads=[src_subset],
                                )

        # Consider reads in inter-state edges (could be in assignments or in condition)
        isread_set: set[memlet.Memlet] = set()
        for e in self.loop.all_interstate_edges():
            isread_set |= set(e.data.get_read_memlets(sdfg.arrays))
        # And in the headers inside the body: ``if a[i + 1] > 0`` reads what iteration ``i + 1`` writes.
        for block in self.loop.all_control_flow_blocks() if write_memlets else ():
            if isinstance(block, (LoopRegion, ConditionalBlock)):
                isread_set.update(block.get_meta_read_memlets())
        for mmlt in [memlet_in_closed_form(m, closed_forms) for m in isread_set]:
            if mmlt.data in write_memlets and mmlt.data not in self.contract_reads:
                if not self.test_read_memlet(
                    sdfg, None, None, itersym, itervar, start, end, step, write_memlets, mmlt, mmlt.subset, varying
                ):
                    return refuse(
                        Refusal.CARRIED_DEPENDENCE,
                        f"read-after-write conflict on {mmlt.data} via an inter-state edge - subset={mmlt.subset}",
                        mmlt.data,
                        writes=[m.subset for m in write_memlets.get(mmlt.data, ())],
                        reads=[mmlt.subset],
                    )

        return leaves_nothing_live(symbols_that_may_be_used)

    def witnessed_refusal(
        self,
        sdfg: SDFG,
        facts: LoopFacts,
        loop_states: OrderedSet,
        ctx: "LiftContext",
        itervar: str,
        start,
        end,
        step,
        permissive: bool,
    ) -> str | None:
        """The refusal :attr:`LoopFacts.refusal_witness` names, if the current graph still refuses on it.

        Re-derives what :meth:`can_be_applied` decides for the witness's container alone: the analysis
        still looks at it (non-transient, or a transient the access index finds outside the loop -- a
        subset of what the probe considers, so never more), and one of its writes, or one of its reads
        against those writes, still fails. The container, not the edge: a lift inside the loop moves the
        failing edge into the lifted body, and the write then leaves that body through a fresh one.
        Anything else returns ``None`` and the full analysis runs.
        """
        kind, name = facts.refusal_witness
        if name in self.contract_reads:
            return None
        desc = sdfg.arrays.get(name)
        if desc is None:
            return None
        if desc.transient:
            holders = ctx.access_states.get(name)
            if holders is None:
                return None
            if all(st in loop_states for st in holders) and not self.carried_witness(sdfg, name, loop_states, ctx):
                return None
        if facts.read_write is UNCOMPUTED:
            facts.read_write = self.loop.read_and_write_sets()
        if name not in facts.read_write[1]:
            return None
        itersym = symbolic.pystr_to_symbolic(itervar)
        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])
        # The probe visits the writes in this order, and a write that fails refuses the loop by itself. Only the
        # states the access index lists can hold ``name``; a state it misses only defers to the full analysis.
        varying = loop_varying_symbols(self.loop)
        writes: list[memlet.Memlet] = []
        holders = set(ctx.access_states.get(name, ()))
        accesses = [(st, dn) for st in loop_states if st in holders for dn in st.data_nodes() if dn.data == name]
        for st, dn in accesses:
            for w in st.in_edges(dn):
                if not counted_write(sdfg, st, dn, w):
                    continue
                reason = write_refusal(
                    sdfg,
                    st,
                    dn,
                    w,
                    itersym,
                    a,
                    b,
                    start,
                    end,
                    step,
                    varying,
                    self.waives(name, permissive),
                    ctx,
                    self.solver_facts,
                    lift=self,
                )
                if reason is not None:
                    return reason
                writes.append(w.data)
        if kind == "write" or not writes:
            return None
        for st, dn in accesses:
            for e in st.out_edges(dn):
                if e.data is None or e.data.is_empty():
                    continue
                src_subset = e.data.get_src_subset(e, st)
                if not self.test_read_memlet(
                    sdfg, st, e, itersym, itervar, start, end, step, {name: writes}, e.data, src_subset, varying
                ):
                    return (
                        Refusal.CARRIED_DEPENDENCE,
                        f"read-after-write conflict on {name} within the loop body - src_subset={src_subset}",
                    )
        return None

    def known_parallel_carries_transient(self, sdfg: SDFG, ctx: Optional["LiftContext"]) -> bool:
        """Whether a loop-local transient is carried between iterations with an observable value
        (:func:`carried_local_transients`): the one dependence the known-parallel signature cannot see, since it
        covers non-transient accesses only. Decided for the loop's local set as the probe decides it below."""
        loop_states = OrderedSet(self.loop.states())
        if ctx is None:
            # As :func:`split_loop_containers` decides without an access index: a transient an outside state only
            # fills (never reads) does not make it shared.
            local_transients = {
                n.data for state in loop_states for n in state.data_nodes() if sdfg.arrays[n.data].transient
            }
            for name in list(local_transients):
                outside = [
                    state
                    for state in sdfg.states()
                    if state not in loop_states and any(dn.data == name for dn in state.data_nodes())
                ]
                if any(not dead_fill(state, name) for state in outside):
                    local_transients.discard(name)
        else:
            _, local_transients = split_loop_containers(sdfg, loop_states, ctx)
        if local_transients:
            local_transients -= flow_read_outside(sdfg, self.loop, local_transients, ctx)
            local_transients -= self.assume_private
        if not local_transients:
            return False
        if not (
            any(
                n.data in local_transients and state.out_degree(n) > 0
                for state in loop_states
                for n in state.data_nodes()
            )
            or (local_transients & control_flow_reads(self.loop, ctx))
        ):
            return False
        return bool(carried_local_transients(self.loop, local_transients, ctx, self.probe_resolver()))

    def known_parallel_scoped_access_differs(self) -> bool:
        """Whether the accesses inside nested SDFGs in ``self.loop`` read a container at a different affine
        pattern than they write it: the signature digests only the propagated bounding memlets, so rewriting a
        nested body to read ``a[i - 1]`` (writing ``a[i]``) -- before propagation rewrites the boxes -- keeps
        the mark. A hit falls through to the full analysis. An access that is not an affine range in the
        iteration variable never hits, and a container only written has no pair to disagree: the mark vouches
        for it, as it does for a dynamic bounding box the narrower accesses fill."""
        if not self.loop.loop_variable:
            return False
        loop_states = list(self.loop.states())
        nested = [
            (state, node) for state in loop_states for node in state.nodes() if isinstance(node, nodes.NestedSDFG)
        ]
        if not nested:
            return False
        itersym = symbolic.pystr_to_symbolic(self.loop.loop_variable)

        def pattern(subset) -> tuple | None:
            """The (slope, offset, width) of each dimension of ``subset`` as affine in the iteration variable, or
            ``None`` when a dimension is not."""
            if not isinstance(subset, subsets.Range):
                return None
            dims = []
            for low, high, unused_stride in subset.ndrange():
                lo = sp.sympify(low)
                slope = sp.diff(lo, itersym)
                if itersym in slope.free_symbols:
                    return None
                offset = sp.expand(lo - slope * itersym)
                if itersym in offset.free_symbols:
                    return None
                dims.append((str(slope), str(offset), str(sp.expand(sp.sympify(high) - lo))))
            return tuple(dims)

        def collect(ns_node, outers_by_conn, seen):
            """The accesses ``ns_node``'s SDFG makes to each connector, through deeper nested SDFGs: (subset in
            the deepest SDFG's terms, the nodes whose symbol mappings carry it outwards innermost first, the
            outer containers the connector is wired to, whether a write)."""
            found = []
            for conn, outers in outers_by_conn.items():
                for inner_state in ns_node.sdfg.states():
                    for dn in inner_state.data_nodes():
                        if dn.data != conn:
                            continue
                        if inner_state.out_degree(dn) > 0:
                            for e in inner_state.out_edges(dn):
                                if e.data is None or e.data.is_empty():
                                    continue
                                if isinstance(e.dst, nodes.NestedSDFG):
                                    if id(e.dst) not in seen:
                                        for subset, chain, names, is_write in collect(
                                            e.dst, {e.dst_conn: outers}, seen | {id(e.dst)}
                                        ):
                                            found.append((subset, chain + [ns_node], names, is_write))
                                elif (subset := e.data.get_src_subset(e, inner_state)) is not None:
                                    found.append((subset, [ns_node], outers, False))
                        for e in inner_state.in_edges(dn):
                            if e.data is None or e.data.is_empty():
                                continue
                            if isinstance(e.src, nodes.NestedSDFG):
                                if id(e.src) not in seen:
                                    for subset, chain, names, is_write in collect(
                                        e.src, {e.src_conn: outers}, seen | {id(e.src)}
                                    ):
                                        found.append((subset, chain + [ns_node], names, is_write))
                            elif (subset := e.data.get_dst_subset(e, inner_state)) is not None:
                                found.append((subset, [ns_node], outers, True))
            return found

        reads: dict[str, list[tuple]] = {}
        writes: dict[str, list[tuple]] = {}
        for state, ns_node in nested:
            # The outer container each connector is wired to in this state: the data name of its memlet, through
            # a map scope (``MapEntry OUT_a -> kern[a]``) as directly (``a -> kern[a]``).
            wired: dict[str, set[str]] = {}
            for edge in state.edges():
                if edge.data is None or edge.data.is_empty():
                    continue
                if edge.src is ns_node:
                    wired.setdefault(edge.src_conn, set()).add(edge.data.data)
                elif edge.dst is ns_node:
                    wired.setdefault(edge.dst_conn, set()).add(edge.data.data)
            for subset, chain, outers, is_write in collect(ns_node, wired, {id(ns_node)}):
                mapped = subset
                for carrying in chain:
                    mapped = _through_symbol_mapping(mapped, carrying)
                pat = pattern(mapped)
                if pat is None:
                    continue
                for outer_name in outers:
                    (writes if is_write else reads).setdefault(outer_name, []).append(pat)
        return any(
            read_pat != write_pat
            for name, read_pats in reads.items()
            for read_pat in read_pats
            for write_pat in writes.get(name, ())
        )

    def carried_witness(self, sdfg: SDFG, name: str, loop_states: OrderedSet, ctx: "LiftContext") -> bool:
        """Whether the probe still analyzes the loop-local transient ``name``: an iteration reads it before
        writing it and the value is observable (:func:`carried_local_transients`), decided for ``name`` alone.
        The loop enclosing many lifts is typically refused on such a carrier (CloudSC's level loop on
        ``zcovptot``), and the full analysis behind it walks the whole body once per lift."""
        holders = [st for st in ctx.access_states.get(name, ()) if st in loop_states]
        if name not in read_before_written(self.loop, {name}, holders, ctx, self.probe_resolver()):
            return False
        _, local_transients = split_loop_containers(sdfg, loop_states, ctx)
        local_transients -= flow_read_outside(sdfg, self.loop, local_transients, ctx)
        return name in local_transients and observable_from(self.loop, name, local_transients, loop_states, ctx)

    def test_read_memlet(
        self,
        sdfg: SDFG,
        state: SDFGState,
        edge: gr.MultiConnectorEdge[memlet.Memlet],
        itersym: symbolic.SymbolicType,
        itervar: str,
        start: symbolic.SymbolicType,
        end: symbolic.SymbolicType,
        step: symbolic.SymbolicType,
        write_memlets: dict[str, list[memlet.Memlet]],
        mmlt: memlet.Memlet,
        src_subset: subsets.Range,
        varying: set[str],
        write_guards: dict[int, sp.Basic] | None = None,
    ):
        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])
        lift_ctx = self.lift_context
        ranges = None if lift_ctx is None else lift_ctx.invariants.check_range
        data = mmlt.data
        # The loop's facts, not those at the read: a fact that holds at the read only (a sibling loop's bounds, a
        # guard around it) need not hold at the writes it is compared with
        facts = self.probe_resolver().facts_at(self.loop)

        if not _check_range(src_subset, a, itersym, b, step, memo=ranges):
            # ``_check_range`` accepts only reads that MOVE with the iteration (some dim
            # ``a*i+b``, ``|a| >= 1``). An itersym read not matching that is conservatively a
            # conflict. A loop-INVARIANT read (no itersym) is a conflict only if it overlaps a
            # write: ``a[0]`` is safe against writes to ``a[1:N]`` but not ``a[0:N]``. Defer both
            # to the propagated-overlap check below.
            if itersym in src_subset.free_symbols:
                return False

        # Always use the source data container for the memlet test
        if state is not None and edge is not None:
            mmlt = memlet_in_closed_form(align_memlet(state, edge, dst=False), self.closed_forms)
            data = mmlt.data

        # The read propagated over the whole loop, for the last-resort overlap test only: most candidates are decided
        # before it, so it is built on first use.
        pread = None
        for candidate in write_memlets[data]:
            # Simple case: read and write are in the same subset
            read = src_subset
            # A one-sided copy memlet (e.g. a whole-array ``a[0:N] -> a`` boundary
            # passthrough) carries its subset in ``.subset`` and leaves
            # ``.dst_subset`` None; fall back to ``.subset`` so the dependency test
            # doesn't crash on ``None.ndrange()``.
            write = candidate.dst_subset if candidate.dst_subset is not None else candidate.subset
            # A WCR write is a read-modify-write of its destination, and the write tests above
            # exempt it -- sound only for a reduction whose accumulator the loop never reads back.
            if (
                candidate.wcr is not None
                and not _check_range(write, a, itersym, b, step, memo=ranges)
                and subsets.intersects(read, write, facts) is not symbolic.Truth.FALSE
            ):
                return False
            if read == write:
                continue
            # Step-aware per-dimension disjointness: if any dimension's read/write
            # indices can never coincide for any pair of in-domain iterations
            # (linear-Diophantine over the strided iteration counter), the accesses
            # never alias -- no cross-iteration RAW. This is strictly more precise
            # than the propagate+intersect fallback below, which drops constant
            # disproving dims and ignores the loop stride.
            if _read_write_dims_disjoint(read, write, itersym, step, start, varying):
                continue
            # Same-iteration collision: if some point dimension indexes both the read and the write
            # by the same injective function of the iter var (e.g. syrk's ``C[i, :i+1]`` -- row ``i``
            # read and written by iteration ``i``), a collision forces the read and write iterations
            # to coincide. The overlap is then confined to one iteration (program order in the map
            # body preserves it) and is never a cross-iteration RAW. Mirrors the write/write
            # injective-index rule in :func:`_writes_may_overlap`.
            if _read_write_same_iteration(read, write, itersym, varying):
                continue
            # Same-iteration collision across SEVERAL dimensions at once: the iteration variable can
            # land in DIFFERENT dimensions of the read and the write (a transpose), so no single
            # dimension is disjoint and none carries the same injective index, yet the whole-subset
            # collision system still certifies that any alias forces the reading and the writing
            # iteration to coincide. Such a dependence has distance 0 in THIS loop's dimension, i.e.
            # it is loop-INDEPENDENT: it lives inside one iteration, whose body ``apply`` transplants
            # verbatim into the map, so it never becomes a cross-iteration dependency and does not
            # block a DOALL lift. TSVC s114's inner loop ``aa[i,j] = aa[j,i] + bb[i,j]`` (for a fixed
            # ``i``, read and write alias only at ``j == i``) is exactly this case; the ``varying``
            # guard inside the certificate is what keeps its OUTER ``i`` loop sequential.
            if _collision_forces_same_iteration(read, write, itersym, varying):
                continue
            # The range form of the same certificate: neither subset need be a point, so a
            # triangular read against its mirrored write (covariance reads ``cov[i, i:M]`` back to
            # store ``cov[i:M, i]``) is decided here rather than falling through to the
            # propagate+intersect fallback, which widens both to the whole array and always aliases.
            ctx = self.lift_context
            boxes = None if ctx is None else ctx.invariants.smt_disjoint_boxes
            with canon_stats.timed("z3", self.loop):
                disjoint = smt_proves_disjoint_boxes(
                    read, write, itersym, start, end, step, varying, boxes, self.solver_facts
                )
            if disjoint:
                self.used_solver = True
                continue
            # SMT fallback for non-affine read/write pairs. Only a proven 'none' (the accesses
            # never alias across iterations) admits the pair. A 'WAR' verdict is NOT enough:
            # BreakAntiDependence runs before this transformation and has no SMT path, so an
            # anti-dependence still standing here was never snapshot-renamed and lifting it
            # would race. 'WAR' and inconclusive both fall through to the affine checks below.
            if smt_dependence.has_z3():
                with canon_stats.timed("z3", self.loop):
                    classification = _smt_classify_read_write_pair(
                        read,
                        write,
                        itervar,
                        start,
                        end,
                        step,
                        state,
                        self.solver_facts,
                        None if write_guards is None else write_guards.get(id(candidate)),
                        tuple(sorted(varying - {itervar})),
                    )
                if classification == "none":
                    self.used_solver = True
                    continue
                if classification == "RAW":
                    return False
            ridx = _dependent_indices(itervar, read)
            widx = _dependent_indices(itervar, write)
            indices = set(ridx) | set(widx)
            if not indices:
                indices = set(range(len(read)))
            read = _sanitize_by_index(indices, read)
            write = _sanitize_by_index(indices, write)
            if read == write:
                continue
            # Propagated read does not overlap with propagated write
            if pread is None:
                pread = propagate_subset(
                    [mmlt], sdfg.arrays[data], [itervar], subsets.Range([(start, end, step)]), facts
                )
            pwrite = propagate_subset(
                [candidate], sdfg.arrays[data], [itervar], subsets.Range([(start, end, step)]), facts, use_dst=True
            )
            t_pread = _sanitize_by_index(indices, pread.src_subset if pread.src_subset is not None else pread.subset)
            pwrite = _sanitize_by_index(indices, pwrite.dst_subset if pwrite.dst_subset is not None else pwrite.subset)
            if subsets.intersects(t_pread, pwrite, facts) is symbolic.Truth.FALSE:
                continue
            return False

        return True

    def _is_array_thread_local(self, name: str, itervar: str, sdfg: SDFG, states: list[SDFGState]) -> bool:
        """
        This helper method checks whether an array used exclusively in the body of a detected for-loop is thread-local,
        i.e., its whole range is may be used in every loop iteration, or is can be shared by multiple iterations.

        For simplicity, it is assumed that the for-loop can be safely transformed to a Map. The method applies only to
        bodies that become a NestedSDFG.

        :param name: The name of array.
        :param itervar: The for-loop iteration variable.
        :param sdfg: The SDFG containing the states that comprise the body of the for-loop.
        :param states: A list of states that comprise the body of the for-loop.
        :return: True if the array is thread-local, otherwise False.
        """

        desc = sdfg.arrays[name]
        if not isinstance(desc, dt.Array):
            # Scalars are always thread-local.
            return True
        if itervar in (str(s) for s in desc.free_symbols):
            # If the shape or strides of the array depend on the iteration variable, then the array is thread-local.
            return True
        # Shared only when every access stays in its own iteration's slot (``tmp[i]``). An access that merely mentions
        # the iterator can still overlap another iteration's: vexx's block buffer ``aux1[0:min(256, ngm - 256*i)]``
        # starts at 0 in every block, and sharing it raced (the analysis exempted it as private to each iteration).
        varying = loop_varying_symbols(self.loop) - {itervar}
        accessed: list[subsets.Subset] = []
        for state in states:
            for node in state.data_nodes():
                if node.data == name:
                    accessed += [e.data.get_src_subset(e, state) for e in state.out_edges(node)]
                    accessed += [e.data.get_dst_subset(e, state) for e in state.in_edges(node)]
        # An empty memlet orders, it accesses nothing
        accessed = [subset for subset in accessed if subset is not None]
        return not accessed or not all(owns_slot(subset, itervar, varying) for subset in accessed)

    def lift_in(self, graph: ControlFlowRegion, sdfg: sd.SDFG) -> None:
        """:meth:`rewrite` of :attr:`loop` in ``graph`` of ``sdfg``."""
        # Precomputed per-SDFG analysis, when a pass supplies it (see :class:`LiftContext`).
        # Everything read from it here is a value ``apply`` would otherwise recompute per lift.
        lift_ctx: LiftContext | None = self.lift_context

        canon_stats.lifted(self.loop, self.used_solver)

        # Obtain loop information
        itervar = self.loop.loop_variable
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        step = loop_analysis.get_loop_stride(self.loop)
        # The facts the probe derived for this loop on the graph as it still is (a fresh resolver on a plain match).
        negative_step = step_direction(step, self.probe_resolver().facts_at(self.loop)) == -1

        nsdfg = None

        # Nest loop-body states
        states = OrderedSet(self.loop.states())
        # Find read/write sets
        read_set, write_set = set(), set()
        for state in self.loop.states():
            rset, wset = state.read_and_write_sets()
            read_set |= rset
            write_set |= wset
            # And arrays a memlet subset reads (``B[i + off[0]]``): no access node names them, so the nest lost them --
            # QE vexx_bp_k_gpu after symbol propagation: ``rhoc_d[ir, jbnd - Max(jstart_0, ... + all_start[wegrp])]``
            # left ``all_start`` a free symbol of the nest that nothing maps.
            read_set |= {s for e in state.edges() for s in e.data.subset_containers() if s in sdfg.arrays}
            # Add to write set also scalars between tasklets
            for src_node in state.nodes():
                if not isinstance(src_node, nodes.Tasklet):
                    continue
                for dst_node in state.nodes():
                    if src_node is dst_node:
                        continue
                    if not isinstance(dst_node, nodes.Tasklet):
                        continue
                    for e in state.edges_between(src_node, dst_node):
                        if e.data.data and e.data.data in sdfg.arrays:
                            write_set.add(e.data.data)

        # Add headers of any nested loops and conditional blocks, at EVERY depth: a walk that
        # recurses only into LoopRegion / ConditionalBlock stops at a ConditionalBlock's branch,
        # which is a plain ControlFlowRegion. A container a header below that point reads then
        # stayed a free symbol of the body, which ``add_nested_sdfg`` types ``int`` -- truncating
        # CloudSC's float64 ``yrecldp_rlmin`` threshold to 0 and flipping the branch it guards.
        for block in self.loop.all_control_flow_blocks():
            if isinstance(block, (LoopRegion, ConditionalBlock)):
                free_syms = {s for c in block.get_meta_codeblocks() for s in c.get_free_symbols()}
                read_set |= {s for s in free_syms if s in sdfg.arrays}

        # Add data from edges
        for edge in self.loop.all_interstate_edges():
            for s in edge.data.free_symbols:
                if s in sdfg.arrays:
                    read_set.add(s)

        # Build mapping of view data to their root data
        view_to_data = {}
        for state in states:
            for node in state.data_nodes():
                if isinstance(sdfg.arrays[node.data], dt.View):
                    root_node = sdutil.get_last_view_node(state, node)
                    assert root_node is not None
                    if node.data in view_to_data:
                        assert view_to_data[node.data] == root_node.data

                    view_to_data[node.data] = root_node.data

        # Find NestedSDFG's / Loop's unique data
        rw_set = read_set | write_set
        # A constant array is declared in every nested SDFG it inherits ``constants_prop`` into: copied
        # in, never a connector, never moved out of the parent (other blocks may still read it). One this SDFG receives
        # through a connector is an argument here, and stays one.
        constant_set = {name for name in rw_set if name in sdfg.constants_prop and sdfg.arrays[name].transient}
        unique_set = set()
        filled: set[str] = set()
        outside_reads: set[str] | None = None
        for name in rw_set - constant_set:
            if not sdfg.arrays[name].transient:
                continue
            # A container a header or an interstate edge outside the loop reads is not the body's to privatize,
            # though no access node outside names it: a symbol demoted to a scalar is read by the conditions of
            # a LATER loop (fv3_dycore's ``if abs(__inl2_ord_inner) == 5``). Moved into the nest, those reads
            # were left naming a symbol nothing defines.
            if lift_ctx is not None:
                if flow_read_outside(sdfg, self.loop, {name}, lift_ctx):
                    continue
            else:
                if outside_reads is None:
                    outside_reads = control_flow_reads_outside(sdfg, self.loop)
                if name in outside_reads:
                    continue
            if lift_ctx is not None:
                # The same question the scan below asks -- "does an access node for this name live
                # in a state outside the loop?" -- answered from the prebuilt index. The scan is
                # per transient over every state and node of the SDFG, and it does not even stop at
                # the first hit: the ``break`` leaves the node loop, not the state loop.
                holders = lift_ctx.access_states.get(name)
                outside = [st for st in holders if st not in states] if holders is not None else []
            else:
                outside = [
                    state
                    for state in sdfg.states()
                    if state not in states
                    and any(isinstance(node, nodes.AccessNode) and node.data == name for node in state.nodes())
                ]
            found = any(not dead_fill(st, name) for st in outside)
            # Written outside and never read there: the nest gets its own copy, and the outside writes stay on the
            # original, if every iteration writes it before it reads it (else the loop reads those writes)
            if outside and not found:
                found = bool(carried_local_transients(self.loop, {name}, lift_ctx))
                if not found:
                    filled.add(name)

            iatl_name = name
            if name in view_to_data:
                iatl_name = view_to_data[name]

            if not found and self._is_array_thread_local(iatl_name, itervar, sdfg, states):
                unique_set.add(name)

        # Find NestedSDFG's connectors
        read_set = {n for n in read_set if n not in unique_set or not sdfg.arrays[n].transient}
        write_set = {n for n in write_set if n not in unique_set or not sdfg.arrays[n].transient}

        # Do not route views through the NestedSDFG
        view_set = set(view_to_data.keys())
        read_set -= view_set | constant_set
        write_set -= view_set | constant_set

        # Ordered from here on: these name the nested SDFG's connectors and fix the order its
        # access nodes are wired in, which is what numbers the enclosing map's IN_n / OUT_n. Left
        # as sets they get numbered differently per interpreter run, because set iteration order
        # for strings is hash order. Sorted, since a set of container names carries no order of
        # its own to preserve.
        read_set = OrderedSet(sorted(read_set))
        write_set = OrderedSet(sorted(write_set))

        # Create NestedSDFG and add the loop contents to it. Gather symbols defined in it.
        # Same value, without the whole-SDFG walk, when a pass already has it (see LiftContext).
        fsymbols = set(lift_ctx.sdfg_free_symbols) if lift_ctx is not None else set(sdfg.free_symbols)
        # A lift can only stop DEFINING what the body assigns on its interstate edges (they move inside
        # the nested SDFG): the iterate stays bound at this level, by the map instead of the loop
        # (``scope_bound_names``), and every other symbol keeps its definition exactly where it was, so
        # nothing else can become free. When none of those is a DECLARED symbol of this SDFG,
        # ``sdfg.free_symbols`` cannot move and the two whole-graph walks below have nothing to find.
        # Read off the loop HERE, while it is still intact.
        loop_defined: set[str] = set()
        for region in self.loop.all_control_flow_regions(recursive=True):
            for e in region.edges():
                loop_defined |= e.data.assignments.keys()
        freed = loop_defined & sdfg.symbols.keys()
        frees_nothing = not freed
        # Known without a walk (a lift a caller's proof replaces the probe of has no context): the loop has the only
        # definitions of what it frees, and a probe saw nothing read them after it.
        freed_known = (
            lift_ctx is not None and not frees_nothing and only_definitions_in(sdfg, self.loop, freed, lift_ctx)
        )
        body = graph.add_state_before(self.loop, "single_state_body")
        nsdfg = SDFG("loop_body", constants=sdfg.constants_prop, parent=body)
        nsdfg.add_node(self.loop.start_block, is_start_block=True)
        nsymbols = dict()
        for block in self.loop.nodes():
            if block is self.loop.start_block:
                continue
            nsdfg.add_node(block)
        for e in self.loop.edges():
            nsdfg.add_edge(e.src, e.dst, e.data)
        # Every symbol the body assigns, also inside its branches, keeps the type the parent declares; inferring it
        # from the assigned expression widens ``j = 1 if c else start`` from ``int`` to ``int64_t``.
        for e in self.loop.all_interstate_edges():
            nsymbols.update({s: sdfg.symbols[s] for s in e.data.assignments.keys() if s in sdfg.symbols})

        # Add NestedSDFG arrays
        for name in read_set.union(write_set):
            if "." in name:
                root_data_name = name.split(".")[0]
                name = root_data_name
            nsdfg.arrays[name] = copy.deepcopy(sdfg.arrays[name])
            nsdfg.arrays[name].transient = False
        for name in unique_set | view_set | constant_set:
            if "." in name:
                root_data_name = name.split(".")[0]
                name = root_data_name
            nsdfg.arrays[name] = copy.deepcopy(sdfg.arrays[name])

        # A loop the relaxed fill rule lifts takes every problem-sized private copy to the per-iteration heap, not the
        # pinned thread stack: an explicit storage escapes the register default of a map body, and a state lifetime
        # escapes ``force_map_scoped_registers``
        if any(name in filled and problem_sized(sdfg, name) for name in unique_set):
            for name in unique_set:
                if type(nsdfg.arrays.get(name)) is dt.Array and problem_sized(sdfg, name):
                    nsdfg.arrays[name].storage = dtypes.StorageType.CPU_Heap
                    nsdfg.arrays[name].lifetime = dtypes.AllocationLifetime.State

        # Add NestedSDFG node
        declare_lifted_symbols(nsdfg, sdfg, self.loop, lift_ctx)
        read_set, write_set = dict.fromkeys(sorted(read_set)), dict.fromkeys(sorted(write_set))
        cnode = body.add_nested_sdfg(nsdfg, read_set, write_set)
        passed_on: dict[str, dtypes.typeclass] = {}
        if sdfg.parent:
            # Only what the loop body uses: a mapped symbol it never reads is an unused mapping
            used = nsdfg.free_symbols
            for s in sdfg.parent_nsdfg_node.symbol_mapping.keys():
                if s in used and s not in cnode.symbol_mapping:
                    cnode.symbol_mapping[s] = symbolic.pystr_to_symbolic(s)
                    # Undeclared mapped symbols get the default type
                    passed_on[s] = sdfg.symbols.get(s, symbolic.DEFAULT_SYMBOL_TYPE)
                    nsdfg.add_symbol(s, passed_on[s])
        for name in read_set:
            r = body.add_read(name)
            body.add_edge(r, None, cnode, name, memlet.Memlet.from_array(name, sdfg.arrays[name]))
        for name in write_set:
            w = body.add_write(name)
            body.add_edge(cnode, name, w, None, memlet.Memlet.from_array(name, sdfg.arrays[name]))

        # Fix SDFG symbols. Skipped outright when the loop declared nothing: the walk would be a
        # whole-SDFG traversal whose result is provably empty.
        freed_known = freed_known and not freed & nsdfg.free_symbols
        if not frees_nothing and not freed_known:
            for sym in sdfg.free_symbols - fsymbols:
                if sym in sdfg.symbols:
                    sdfg.remove_symbol(sym)
        for sym, dtype in nsymbols.items():
            nsdfg.add_symbol(sym, dtype)
        # Declares the symbols passed on from the parent
        for sym, dtype in passed_on.items():
            if sym not in sdfg.symbols:
                sdfg.add_symbol(sym, dtype)

        # Symbols the nested SDFG assigns on its own interstate edges are internal → keep off the
        # node's ``symbol_mapping``. Surfacing them makes the outer SDFG appear to need them as
        # free symbols; a later pruning pass removing them from ``sdfg.symbols`` desyncs the
        # mapping (codegen ``sdfg.symbols[sym]`` → KeyError).
        internally_defined = set()
        for e in nsdfg.all_interstate_edges():
            internally_defined.update(e.data.assignments.keys())

        # Propagate free symbols in nested array shapes/strides/offsets: deepcopy carries them
        # but they must be added to the NestedSDFG's symbol mapping.
        for desc in nsdfg.arrays.values():
            for sym in desc.free_symbols:
                sym_name = str(sym)
                if sym_name in internally_defined:
                    continue
                if sym_name in sdfg.symbols:
                    if sym_name not in nsdfg.symbols:
                        nsdfg.add_symbol(sym_name, sdfg.symbols[sym_name])
                    if sym_name not in cnode.symbol_mapping:
                        cnode.symbol_mapping[sym_name] = symbolic.pystr_to_symbolic(sym_name)

        # Propagate symbols, where types cannot be inferred
        alltypes = dict(nsdfg.symbols)
        alltypes.update({k: v.dtype for k, v in nsdfg.arrays.items()})
        for e in self.loop.all_interstate_edges():
            for k, v in e.data.assignments.items():
                # Skip if the symbol is already in the SDFG
                if k in nsdfg.symbols:
                    continue

                # Should not happen: Cannot infer type and parent SDFG also does not have an explicit type
                vtype = infer_expr_type(v, alltypes)
                if k not in sdfg.symbols:
                    if vtype is None:
                        warnings.warn(f"Symbol {k} not found in parent SDFG symbols.")
                    continue

                # If the inferred type and the symbol type are the same, skip
                ktype: dtypes.typeclass = sdfg.symbols[k]
                if ktype == vtype:
                    continue

                # Only add explicit type, if it cannot be inferred
                if vtype is None:
                    nsdfg.add_symbol(k, ktype)

        # The registrations above can free a symbol after ``add_nested_sdfg`` fixed the mapping;
        # a free symbol missing from the node's mapping fails validation, so self-map leftovers.
        nconnectors = cnode.in_connectors.keys() | cnode.out_connectors.keys()
        for sym in sorted(nsdfg.free_symbols):
            if sym in nconnectors or sym in cnode.symbol_mapping:
                continue
            cnode.symbol_mapping[sym] = symbolic.pystr_to_symbolic(sym)
            if sym not in nsdfg.symbols and sym in sdfg.symbols:
                nsdfg.add_symbol(sym, sdfg.symbols[sym])

        if negative_step:
            # If step is negative, we have to flip start and end to produce a correct map with a positive increment.
            # The map counts up from its lower bound, so that bound is the last iterate, not the loop's end.
            start, end, step = last_iteration(self.loop), start, -step

        source_nodes = body.source_nodes()
        sink_nodes = body.sink_nodes()

        # Check intermediate nodes
        intermediate_nodes: list[nodes.AccessNode] = []
        for node in body.nodes():
            if isinstance(node, nodes.AccessNode) and body.in_degree(node) > 0 and node not in sink_nodes:
                # Scalars written without WCR must be thread-local
                if isinstance(node.desc(sdfg), dt.Scalar) and any(e.data.wcr is None for e in body.in_edges(node)):
                    continue
                # Arrays written with subsets that do not depend on the loop variable must be thread-local
                map_dependency = False
                for e in body.in_edges(node):
                    subset = e.data.get_dst_subset(e, body)
                    if any(str(s) == itervar for s in subset.free_symbols):
                        map_dependency = True
                        break
                if not map_dependency:
                    continue
                intermediate_nodes.append(node)

        map_node = nodes.Map(body.label + "_map", [itervar], [(start, end, step)])
        entry = nodes.MapEntry(map_node)
        exit = nodes.MapExit(map_node)
        body.add_node(entry)
        body.add_node(exit)

        # If the map uses symbols from data containers, instantiate reads
        containers_to_read = entry.free_symbols & sdfg.arrays.keys()
        # Filter out views
        containers_to_read = {c for c in containers_to_read if not isinstance(sdfg.arrays[c], dt.View)}
        for rd in containers_to_read:
            # Guaranteed scalar: can_be_applied rejects sympy functions in the loop expressions.
            access_node = body.add_read(rd)
            body.add_memlet_path(access_node, entry, dst_conn=rd, memlet=memlet.Memlet(rd))

        # Add views as symbols
        views_to_read = (entry.free_symbols & sdfg.arrays.keys()) - containers_to_read
        view_assignments = {}
        for rd in views_to_read:
            rd_name = f"{rd}_map"
            view_assignments[rd_name] = rd

            rd_sym = symbolic.pystr_to_symbolic(rd)
            rd_name_sym = symbolic.pystr_to_symbolic(rd_name)

            for i in range(len(map_node.range)):
                lb, up, st = map_node.range[i]
                lb = lb.replace(rd_sym, rd_name_sym)
                up = up.replace(rd_sym, rd_name_sym)
                st = st.replace(rd_sym, rd_name_sym)
                map_node.range[i] = (lb, up, st)

        if view_assignments:
            graph.add_state_before(body, "map_views", assignments=view_assignments)

        # Direct edges among source and sink access nodes must pass through a tasklet.
        # We first gather them and handle them later.
        # List, not a set: ``MultiConnectorEdge`` hashes by id(), so set order varies run to run
        # (it tracks allocation history) and would perturb the node insertion order below.
        direct_edges: list[gr.MultiConnectorEdge[memlet.Memlet]] = []
        for n1 in source_nodes:
            if not isinstance(n1, nodes.AccessNode):
                continue
            for n2 in sink_nodes:
                if not isinstance(n2, nodes.AccessNode):
                    continue
                for e in body.edges_between(n1, n2):
                    e.data.try_initialize(sdfg, body, e)
                    direct_edges.append(e)
                    body.remove_edge(e)

        # Reroute all memlets through the entry and exit nodes. Each pair propagates its memlet over
        # the map, at the facts inside it: rerouting only adds edges and ``IN_``/``OUT_`` connectors,
        # which neither the symbols nor the facts there read, so one resolver serves every pair.
        resolver = SymbolResolver()
        for n in source_nodes:
            if isinstance(n, nodes.AccessNode):
                for e in body.out_edges(n):
                    # Fix memlet to contain outer data as subset
                    new_memlet = align_memlet(body, e, dst=False)

                    body.remove_edge(e)
                    body.add_edge_pair(
                        entry,
                        e.dst,
                        n,
                        new_memlet,
                        external_memlet=None if self.propagate_edges else whole_container(sdfg, new_memlet),
                        internal_connector=e.dst_conn,
                        symbols=resolver,
                    )
            else:
                body.add_nedge(entry, n, memlet.Memlet())
        for n in sink_nodes:
            if isinstance(n, nodes.AccessNode):
                for e in body.in_edges(n):
                    # Fix memlet to contain outer data as subset
                    new_memlet = align_memlet(body, e, dst=True)

                    body.remove_edge(e)
                    body.add_edge_pair(
                        exit,
                        e.src,
                        n,
                        new_memlet,
                        external_memlet=None if self.propagate_edges else whole_container(sdfg, new_memlet),
                        internal_connector=e.src_conn,
                        symbols=resolver,
                    )
            else:
                body.add_nedge(n, exit, memlet.Memlet())
        intermediate_sinks: dict[str, nodes.AccessNode] = {}
        for n in intermediate_nodes:
            if isinstance(sdfg.arrays[n.data], dt.View):
                continue
            if n.data in intermediate_sinks:
                sink = intermediate_sinks[n.data]
            else:
                sink = body.add_access(n.data)
                intermediate_sinks[n.data] = sink
            helpers.make_map_internal_write_external(sdfg, body, exit, n, sink)

        # Here we handle the direct edges among source and sink access nodes.
        for e in direct_edges:
            src: str = e.src.data
            dst: str = e.dst.data
            if e.data.subset.num_elements() == 1:
                t = body.add_tasklet(f"{src}_{dst}", {"__inp"}, {"__out"}, "__out =  __inp")
                src_conn, dst_conn = "__out", "__inp"
            else:
                desc = sdfg.arrays[src]
                # Generic name into a graph with connectors this pass did not choose -- see
                # find_new_name_avoiding_connectors.
                tname, _ = sdfg.add_transient(
                    sdutil.find_new_name_avoiding_connectors(sdfg, "tmp"),
                    e.data.src_subset.size(),
                    desc.dtype,
                    desc.storage,
                )
                t = body.add_access(tname)
                src_conn, dst_conn = None, None
            # Endpoints must come from ``e``; ``n1``/``n2`` here are the leftover values of the
            # collection loops above, so every edge would be wired to the same last-seen pair.
            body.add_memlet_path(
                e.src, entry, t, memlet=memlet.Memlet(data=src, subset=e.data.src_subset), dst_conn=dst_conn
            )
            body.add_memlet_path(
                t,
                exit,
                e.dst,
                memlet=memlet.Memlet(
                    data=dst, subset=e.data.dst_subset, wcr=e.data.wcr, wcr_nonatomic=e.data.wcr_nonatomic
                ),
                src_conn=src_conn,
            )

        if not source_nodes and not sink_nodes:
            body.add_nedge(entry, exit, memlet.Memlet())

        # Redirect outgoing edges connected to the loop to connect to the body state instead.
        for e in graph.out_edges(self.loop):
            graph.add_edge(body, e.dst, e.data)
        # Delete the loop and connected edges.
        graph.remove_node(self.loop)

        # Remove any variable this turned into a free symbol. Guard both branches with ``in
        # sdfg.symbols`` -- the array-descriptor-symbol propagation above may have cleared them.
        # One walk, not three: both loops below ask the same question -- which variables this lift
        # turned into free symbols -- and nothing between them touches the graph. ``remove_symbol``
        # only deregisters a declaration; it moves no use, so it cannot change what is used.
        if frees_nothing:
            post_free_symbols, newly_free = fsymbols, set()
        elif freed_known:
            newly_free = freed - fsymbols
            post_free_symbols = fsymbols | newly_free
        else:
            post_free_symbols = sdfg.free_symbols
            newly_free = post_free_symbols - fsymbols
        deregistered = False
        for var in newly_free:
            if var not in sdfg.symbols:
                continue
            if sdfg.parent_nsdfg_node:
                if var not in sdfg.parent_nsdfg_node.symbol_mapping:
                    sdfg.remove_symbol(var)
                    deregistered = True
            else:
                sdfg.remove_symbol(var)
                deregistered = True
        # A declaration alone makes a symbol free, so deregistering one the body was the only definer and user of
        # un-frees it
        if deregistered:
            post_free_symbols = (
                {sym for sym in post_free_symbols if sym in sdfg.symbols or sym in fsymbols}
                if freed_known
                else sdfg.free_symbols
            )
            newly_free &= post_free_symbols

        # Deregistering does not un-free a symbol whose uses remain; the parent node must map it.
        if sdfg.parent_nsdfg_node is not None:
            pnode = sdfg.parent_nsdfg_node
            pconnectors = pnode.in_connectors.keys() | pnode.out_connectors.keys()
            for var in sorted(newly_free - pnode.symbol_mapping.keys() - pconnectors):
                pnode.symbol_mapping[var] = symbolic.pystr_to_symbolic(var)

        # Also remove arrays that are unique to the loop body
        internalized = set()
        # With a context, no state outside the loop held these names (the access-state index said so),
        # and the loop's states just left the SDFG, so ``body`` is the only state that can still name
        # one. Scan it, and let ``remove_data`` rescan the whole SDFG only when it would raise anyway.
        body_data = None if lift_ctx is None else {n.data for n in body.data_nodes()}
        for name in unique_set - filled:
            if name in sdfg.arrays:
                sdfg.remove_data(name, validate=body_data is None or name in body_data)
                internalized.add(name)
        if lift_ctx is not None:
            lift_ctx.internalized_data = internalized
            if internalized or direct_edges:
                lift_ctx.extent_types = None
            if view_assignments:
                lift_ctx.assigning_edges = None
            if lift_ctx.scope_bound is not None:
                lift_ctx.scope_bound.add(itervar)

        # Hand the post-lift free symbols to the holder, so the context it rebuilds next does not
        # walk the whole SDFG for a set this already has. Nothing between the snapshot above and
        # here changes it: it was retaken after ``remove_symbol``, and the parent's
        # ``symbol_mapping`` belongs to the parent SDFG. ``remove_data`` DOES change
        # it -- a name leaving ``sdfg.arrays`` leaves the walk's defined set -- so skip the handoff
        # whenever the loop had body-local arrays to drop.
        if lift_ctx is not None and (frees_nothing or freed_known or not unique_set):
            lift_ctx.post_lift_free_symbols = post_free_symbols

        # Every nested SDFG of the tree, as ``all_nodes_recursive`` reaches them, without yielding every
        # dataflow node of every state on the way (7% of a lift on warpx_field_gather).
        if lift_ctx is None or not lift_ctx.invariants.nested_references_current:
            pending = [sdfg]
            while pending:
                for state in pending.pop().states():
                    for n in state.nodes():
                        if isinstance(n, nodes.NestedSDFG):
                            n.sdfg.parent = state
                            n.sdfg.parent_nsdfg_node = n
                            n.sdfg.parent_sdfg = state.sdfg
                            if n.sdfg:
                                pending.append(n.sdfg)
            if lift_ctx is not None:
                lift_ctx.invariants.nested_references_current = True

        # Integrate the nested SDFG into the parent SDFG
        dealias.integrate_nested_sdfg(nsdfg.sdfg)
        # A class line a pass gave the loop before lifting it (a last-write copy-out) describes the map
        if (self.loop.specialization_hint or "").startswith(LoopClass.PARALLEL.prefix):
            entry.specialization_hint = self.loop.specialization_hint
        self.lifted_entry, self.lifted_state = entry, body


@properties.make_properties
@xf.explicit_cf_compatible
class LoopToMap(LoopLift, xf.MultiStateTransformation):
    """
    Convert a control flow loop into a dataflow map. Currently only supports the simple case where there is no overlap
    between inputs and outputs in the body of the loop, and where the loop body only consists of a single state.
    The transformation over :class:`LoopLift`.
    """

    loop = xf.PatternNode(LoopRegion)

    keep_small_loops_sequential = properties.Property(
        dtype=bool,
        default=False,
        desc="Leave a loop whose iteration range spans only SMALL symbols (e.g. ``range(n1 + n2)``) sequential",
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.loop)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        return self.can_lift(graph, sdfg, permissive)

    def apply(self, graph: ControlFlowRegion, sdfg: sd.SDFG):
        self.lift_in(graph, sdfg)
