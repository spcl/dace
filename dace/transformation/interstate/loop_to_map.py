# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loop to map transformation"""

import ast
import contextlib
import contextvars
import copy
import enum
import functools
import itertools
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from functools import lru_cache
from math import inf
from re import findall
from typing import Any, NamedTuple, Optional

import sympy as sp
from ordered_set import OrderedSet

from dace import data as dt
from dace import dtypes, memlet, nodes, properties, subsets, symbolic
from dace import sdfg as sd
from dace.cpf_lowering import LoopClass
from dace.frontend.python import astutils
from dace.sdfg import SDFG, InterstateEdge, SDFGState, dealias
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.analysis.injectivity import wrapped_write_is_injective
from dace.sdfg.propagation import align_memlet, connector_offset_shift, propagate_memlet, propagate_subset
from dace.sdfg.sdfg import interstate_bound_names, memoize_facts, scope_bound_names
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
from dace.sdfg.type_inference import infer_expr_type
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.symbolic import Facts, as_basic, provably_nonnegative, simplify
from dace.transformation import helpers
from dace.transformation import transformation as xf
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR, wcr_lambda, wcr_operator
from dace.transformation.passes.analysis import array_facts, canon_stats, loop_analysis, smt_dependence
from dace.transformation.passes.analysis.analysis import stores_whole_subset, writes_whole_array
from dace.transformation.passes.analysis.loop_analysis import innermost_loop, without_names
from dace.transformation.passes.parallelization.facts import SolverFacts
from dace.transformation.passes.scalar_fission import subsets_cover

IndexExpr = str | int | symbolic.SymbolicType
#: What a write guarantees in :func:`read_before_written`: a container, or elements and their storing scope
Store = str | tuple[str, subsets.Subset, nodes.EntryNode | None]


class PossibleStore(NamedTuple):
    """A store that an iteration makes only if the loop around it gets that far: it may make no trip, or leave early."""

    store: Store


def _align_itersym(expr, itersym):
    """Re-point symbols named like ``itersym`` at it."""
    repl = {s: itersym for s in expr.free_symbols if s.name == itersym.name and s is not itersym}
    return expr.subs(repl) if repl else expr


def slabs_disjoint(stride: Any, begin: Any, end: Any, step: Any = 1, reach: Any = None) -> bool:
    """Whether the range ``begin:end+1:step`` and its shifts by nonzero multiples of the integer ``stride`` provably
    never share an element: the range fits in ``|stride|`` (each argument of a ``Min`` term of ``end`` bounds it),
    or every shift, at most ``reach`` in the direction of ``stride``, is shorter than ``step`` and so falls between two
    of its elements."""
    clamps = [term for term in sp.Add.make_args(end) if isinstance(term, sp.Min)]
    ends = [arg + end - clamps[0] for arg in clamps[0].args] if len(clamps) == 1 else [end]
    if any(
        provably_nonnegative(simplify(bound - last - 1 + begin), Facts.none())
        for last in ends
        for bound in (1, stride, -stride)
    ):
        return True
    if reach is None:
        return False
    # The shifts run in the direction of ``stride`` (a loop's span has its step's sign); testing ``-reach`` as well
    # passed every upward loop (``Q[k:5]`` under ``k < 4`` reaches 3 with step 1)
    if provably_nonnegative(simplify(stride), Facts.none()):
        shift = reach
    elif provably_nonnegative(simplify(-stride), Facts.none()):
        shift = -reach
    else:
        return False
    return provably_nonnegative(simplify(step - 1 - shift), Facts.none())


def _check_range(subset, a, itersym, b, step, span=None, memo: dict | None = None):
    """Whether ``subset`` has a dimension starting at ``a*itersym+b``; with ``span``, also prove writes disjoint."""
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
        # ``ndrange()`` may yield plain ints, which have no ``match``.
        rb = _align_itersym(sp.sympify(rb), itersym)
        # Match the lower bound; a 0-based upper bound would accept growing ranges like ``a[0:i+1]``.
        m = rb.match(a * itersym + b)
        if m is None and rb.has(sp.Mul):
            # A product hides the slope: ``2*nc*(2*i*nc + j)`` is ``2*nc*j + 4*i*nc**2``
            rb = sp.expand(rb)
            m = rb.match(a * itersym + b)
        if m is None:
            continue
        if (abs(m[a]) >= 1) != True and not slope_covers_width(m[a] * step, rb, sp.sympify(re_)):
            continue
        if span is not None and not slabs_disjoint(
            m[a] * step, rb, _align_itersym(sp.sympify(re_), itersym), rs, m[a] * span
        ):
            continue
        found = True
        break
    if memo is not None:
        memo[key] = found
    return found


def slope_covers_width(stride: Any, begin: Any, end: Any) -> bool:
    """Whether a symbolic slope covers the full range width when its sign is unknown."""
    width = end - begin + 1
    return any(
        symbolic.provably_nonnegative(symbolic.simplify(bound - width), symbolic.Facts.none())
        for bound in (stride, -stride)
    )


def moves_within_an_iteration(subset: subsets.Subset | None, itersym, varying: set[str]) -> bool:
    """Whether a subset dimension mixes the iterator with a body-varying symbol."""
    for rng in subset.ndrange() if subset is not None and varying else ():
        names = {s.name for bound in rng[:2] for s in sp.sympify(bound).free_symbols}
        if itersym.name in names and names & varying:
            return True
    return False


def pinned_once_swept(
    sdfg: SDFG, data: str, subset: subsets.Subset, loop: LoopRegion, varying: set[str], facts: symbolic.Facts
) -> subsets.Range:
    """Dimensions of ``subset`` that stay fixed per iteration of ``loop``."""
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
    """Box ``subset`` sweeps as bounded variables run, or ``None`` if a dimension cannot be bounded."""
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
    """Interval bounds of ``value`` over ``bounds``, by interval arithmetic."""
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
    """Largest/least of values, dropping values provably dominated; keeps extrema unevaluated."""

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


def connector_shift(nsdfg_node: nodes.NestedSDFG, conn: str) -> list[symbolic.SymbolicType] | None:
    """:func:`connector_offset_shift` of ``conn`` and the container it is connected to."""
    state = nsdfg_node.sdfg.parent
    container = next(
        e.data.data
        for e in state.all_edges(nsdfg_node)
        if (e.dst_conn if e.dst is nsdfg_node else e.src_conn) == conn and not e.data.is_empty()
    )
    return connector_offset_shift(nsdfg_node.sdfg.arrays[conn], state.sdfg.arrays[container], nsdfg_node.symbol_mapping)


def _through_symbol_mapping(subset: subsets.Subset, nsdfg_node: nodes.NestedSDFG, conn: str) -> subsets.Subset | None:
    """Copy of an inner subset of ``conn`` in the parent's symbols (by name) and indices; ``None`` where the offsets
    cannot be restated."""
    shift = connector_shift(nsdfg_node, conn)
    if shift is None:
        return None
    outer = copy.deepcopy(subset)
    inner_syms = {s for rng in outer.ndrange() for x in rng if symbolic.issymbolic(x) for s in x.free_symbols}
    outer.replace(
        {
            s: symbolic.pystr_to_symbolic(nsdfg_node.symbol_mapping[s.name])
            for s in inner_syms
            if s.name in nsdfg_node.symbol_mapping
        }
    )
    if any(shift):
        outer.offset(shift, False)
    return outer


def _nested_writes_iter_indexed(nsdfg_node, conn, itersym, a, b, step, span, start, varying: set[str]) -> bool:
    """Whether all writes to ``conn``'s array inside ``nsdfg_node`` are uniquely indexed by the mapped iteration."""
    found = False
    written: dict[str, subsets.Subset] = {}
    varying = varying | loop_varying_symbols(nsdfg_node.sdfg)
    for state in nsdfg_node.sdfg.states():
        for dn in state.data_nodes():
            if dn.data != conn or state.in_degree(dn) == 0:
                continue
            for e in state.in_edges(dn):
                # Empty memlets order work, write no data and have no subset.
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
                outer = _through_symbol_mapping(dst_subset, nsdfg_node, conn)
                if (
                    outer is None
                    or not _check_range(outer, a, itersym, b, step, span)
                    or moves_within_an_iteration(outer, itersym, varying)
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
    """Whether two subsets never share an element across iterations in some single-indexed dimension."""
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
    """One access made by a nested SDFG: memlet and branch guards."""

    memlet: memlet.Memlet
    guard: sp.Basic | None = None
    #: A tasklet's write of an element it also read (or that read): read-modify-write or accumulated reduction
    update: bool = False

    @property
    def subset(self) -> subsets.Subset:
        return self.memlet.subset

    @property
    def wcr(self) -> str | None:
        return self.memlet.wcr


def clamp_bindings(sdfg: SDFG) -> dict[str, sp.Basic]:
    """Symbols clamped by the top-level chain, with final ``Min``/``Max`` bounds."""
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
    """``(s, bound)`` when ``block`` clamps ``s`` whose value so far is ``v``."""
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
    # A flag is a Boolean, not a number to clamp.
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


def shifted_indices(indices: tuple, shift: list[symbolic.SymbolicType] | None) -> tuple:
    """``indices`` moved by ``shift``, one per axis; unchanged without one."""
    if not shift or not any(shift):
        return indices
    return tuple(index + move for index, move in zip(indices, shift, strict=True))


def nested_bindings(state: SDFGState, ns: nodes.NestedSDFG) -> dict[str, sp.Basic]:
    """Symbols ``ns`` assigns once or clamps, with outer-namespace value expressions."""
    outer = {e.dst_conn: e.data.data for e in state.in_edges(ns) if e.dst_conn} | {
        e.src_conn: e.data.data for e in state.out_edges(ns) if e.src_conn
    }
    shifts = {conn: connector_shift(ns, conn) for conn in outer if conn in ns.sdfg.arrays}
    # An element whose index cannot be restated binds nothing
    outer = {conn: name for conn, name in outer.items() if conn not in shifts or shifts[conn] is not None}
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
                lambda x: symbolic.Subscript(
                    sp.Symbol(outer[str(x.args[0])]), *shifted_indices(x.args[1:], shifts.get(str(x.args[0])))
                ),
            )
    return found


def resolved(expr: sp.Basic, bindings: dict[str, sp.Basic], assigned: set[str]) -> sp.Basic | None:
    """Resolve replacements in ``expr``, or ``None`` if an unbound symbol remains."""
    for depth in range(8):
        pending = {s: bindings[s.name] for s in expr.free_symbols if s.name in bindings}
        if not pending:
            break
        flags = array_facts.truth_values({s.name: value for s, value in pending.items()})
        if flags and (expr := array_facts.compared_flags(expr, flags)) is None:
            return None
        expr = expr.xreplace(pending)
    return None if {s.name for s in expr.free_symbols} & assigned else expr


def moved_origin(ns: nodes.NestedSDFG, names: set[str]) -> bool:
    """Whether one of ``names`` is a connector of ``ns`` whose indices are not the container's."""
    for conn in names & {*ns.in_connectors, *ns.out_connectors}:
        shift = connector_shift(ns, conn)
        if shift is None or any(shift):
            return True
    return False


def access_guard(
    block: SDFGState, ns: nodes.NestedSDFG, bindings: dict[str, sp.Basic], assigned: set[str], scope: set[str]
) -> sp.Basic | None:
    """Conditions inside ``ns`` valid wherever ``block`` runs, in outer namespace."""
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
            # A condition on an element the nest counts from another origin names another element outside
            if moved_origin(ns, bases):
                continue
            # Data the nest holds in a scratch scalar (``x_index > 0``) means nothing outside it
            if not names & scope and not names & set(ns.sdfg.arrays):
                kept.append(r)
    return symbolic.pystr_to_symbolic(" and ".join(f"({c})" for c in kept)) if kept else None


def exact_accesses(
    state: SDFGState, e: gr.MultiConnectorEdge[memlet.Memlet], symbols: SymbolResolver | None = None
) -> list[Access] | None:
    """Memlets accessed through ``e``'s nested SDFG, resolving reductions and guards."""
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
        interstate = {name for edge in ns.sdfg.all_interstate_edges() for name in edge.data.assignments}
        assigned = loop_varying_symbols(ns.sdfg)
        scoped = assigned - interstate
        bindings = {k: v for k, v in nested_bindings(state, ns).items() if k not in scoped}
        accessed: list[tuple[subsets.Subset | None, str | None, SDFGState | None, bool, sp.Basic | None]] = []
        for block in ns.sdfg.all_control_flow_blocks():
            if isinstance(block, SDFGState):
                for dn in block.data_nodes():
                    if dn.data != conn:
                        continue
                    for ne in block.in_edges(dn) if write else block.out_edges(dn):
                        if ne.data.is_empty():
                            continue
                        peer = ne.src if write else ne.dst
                        if isinstance(peer, (nodes.NestedSDFG, nodes.MapExit if write else nodes.MapEntry)):
                            nested_found = exact_accesses(block, ne, symbols)
                            if nested_found is not None:
                                accessed.extend(
                                    (acc.memlet.subset, acc.memlet.wcr, block, acc.update, acc.guard)
                                    for acc in nested_found
                                )
                                continue
                            if isinstance(peer, nodes.NestedSDFG):
                                return None
                        subset = ne.data.get_dst_subset(ne, block) if write else ne.data.get_src_subset(ne, block)
                        tasklet = peer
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
                        accessed.append((subset, ne.data.wcr, block, update, None))
            elif not write and isinstance(block, (LoopRegion, ConditionalBlock)):
                accessed += [
                    (m.subset, None, None, False, None) for m in block.get_meta_read_memlets() if m.data == conn
                ]
        if not write:
            accessed += [
                (m.subset, None, None, False, None)
                for edge in ns.sdfg.all_interstate_edges()
                for m in edge.data.get_read_memlets(ns.sdfg.arrays)
                if m.data == conn
            ]
        for subset, wcr, block, update, inner_guard in accessed:
            if subset is None:
                return None
            ranges = [tuple(resolved(sp.sympify(x), bindings, assigned) for x in dim) for dim in subset.ndrange()]
            if any(x is None for dim in ranges for x in dim):
                return None
            outer = _through_symbol_mapping(subsets.Range(ranges), ns, conn)
            if outer is None:
                return None
            scope_params = {p for scope_entry in chain for p in scope_entry.map.params}
            guard = None if block is None else access_guard(block, ns, bindings, assigned, scope_params)
            if inner_guard is not None:
                r = resolved(sp.sympify(inner_guard), bindings, assigned)
                if r is not None:
                    r = r.xreplace({sp.Symbol(k): sp.sympify(v) for k, v in ns.symbol_mapping.items()})
                    bases = {str(a.args[0]) for a in r.atoms(symbolic.Subscript)}
                    names = {str(x) for x in r.free_symbols} - bases
                    if not names & scope_params and not names & set(ns.sdfg.arrays) and not moved_origin(ns, bases):
                        guard = r if guard is None else symbolic.pystr_to_symbolic(f"({guard}) and ({r})")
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
    """Subsets read by ``e``: nested SDFG accesses if any, else ``e``'s subset."""
    exact = exact_accesses(state, e, symbols)
    if exact is None:
        return [in_closed_form(e.data.get_src_subset(e, state), closed_forms)]
    return [in_closed_form(access.subset, closed_forms) for access in exact]


def nested_write_subsets(nsdfg_node, conn) -> list[subsets.Subset]:
    """The writes to ``conn``'s array in ``nsdfg_node``'s own states, through its symbol mapping."""
    return [
        _through_symbol_mapping(e.data.get_dst_subset(e, state), nsdfg_node, conn)
        for state in nsdfg_node.sdfg.states()
        for dn in state.data_nodes()
        if dn.data == conn
        for e in state.in_edges(dn)
        if not e.data.is_empty() and not isinstance(e.src, nodes.NestedSDFG)
    ]


def _nested_reads_match_writes(nsdfg_node, conn, itersym, a, b, step, writes, start, varying: set[str]) -> bool:
    """Whether every inner read of ``conn`` matches the writes' ``a*itersym+b`` or is invariant."""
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
                    # The deeper reads come back in this nest's indices, which must be the parent's
                    shift = connector_shift(nsdfg_node, conn)
                    if shift is None or any(shift):
                        return False
                    # The read enters another nested SDFG; descend.
                    if not _nested_reads_match_writes(e.dst, e.dst_conn, itersym, a, b, step, writes, start, varying):
                        return False
                    continue
                src_subset = e.data.get_src_subset(e, state)
                if src_subset is None:
                    return False
                outer = _through_symbol_mapping(src_subset, nsdfg_node, conn)
                if outer is None:
                    return False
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
    """Indices/ranges of a subset that depend on the iteration."""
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
    """``(a, b)`` for affine ``expr == a*itersym+b``, or ``None``."""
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
    """Whether two affine indices can never coincide across iterations under loop facts."""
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
    # Plain arithmetic, not ``sp.simplify``: only gcd/is_number queries and difference cancellation are needed.
    A1 = a1 * step_s
    A2 = a2 * step_s
    B1 = a1 * start_s + b1
    B2 = a2 * start_s + b2
    # The same name can carry differently-tagged sympy symbols after subset arithmetic; align before cancelling.
    B1, B2 = symbolic.equalize_symbols(B1, B2)
    diff = sp.expand(B2 - B1)
    if A1 == 0 and A2 == 0:
        return diff.is_number and diff != 0
    # Symbolic loop bounds yield symbolic ``A_k``: stay conservative when the gcd test is undecidable.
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


#: Text key ``(lo, hi, is_point, itervar, start, end, step)`` for the injective-write oracle.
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
    """Ask SMT whether a non-affine write accesses a distinct location each iteration."""
    if dst_subset is None:
        # ``get_dst_subset`` may be ``None`` for an empty memlet; refuse it here.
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
            # Range writes need disjoint iteration intervals (chunked forms may not be affine ``a*i+b``).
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
    """Ask SMT whether two range accesses cannot collide across iterations under facts."""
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
        # Key z3 queries by all parsed inputs; the verdict is pure across re-probes.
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
    """Classify a single read/write pair with SMT under loop facts."""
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
    """Subset with closed-form replacements applied."""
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
    """``e``'s memlet writing part of ``dn`` in closed form."""
    dst = e.data.get_dst_subset(e, state)
    if dst is None or dst is e.data.subset:
        return memlet_in_closed_form(e.data, closed_forms)
    return memlet.Memlet(data=dn.data, subset=in_closed_form(dst, closed_forms), wcr=e.data.wcr)


def write_guard(state: SDFGState, loop: Any, itersym: sp.Symbol, varying: set[str]) -> sp.Basic:
    """Branch conditions under ``loop`` that are loop-invariant: none names data or a symbol the loop changes."""
    held = cfg_analysis.collect_enclosing_conditions(state, stop=loop)
    if held == sp.true:
        return held
    varying = (varying | loop.read_and_write_sets()[1]) - {str(itersym)}
    # A conjunction may be sympy's ``And`` or DaCe's ``AND`` function: take the conjuncts of either
    todo, kept = [held], []
    while todo:
        c = todo.pop()
        if isinstance(c, sp.And) or type(c).__name__ == "AND":
            todo += c.args
        elif c != sp.true and not (
            c.atoms(symbolic.Subscript, sp.Indexed) or {str(x) for x in c.free_symbols} & varying
        ):
            kept.append(c)
    return symbolic.pystr_to_symbolic(" and ".join(f"({c})" for c in kept)) if kept else sp.true


def cyclic_shift_write(
    subset: subsets.Subset, itervar: str, swept: tuple[Any, Any, Any], varying: set[str], sdfg: SDFG, name: str
) -> bool:
    """Whether a dimension of ``subset`` is ``(i + off) mod M`` over at most ``M`` values of ``i``, so no two
    iterations write one element. Asked before z3, whose answer to this product of unknowns hangs on its budget."""
    if varying & {str(s) for s in subset.free_symbols}:
        return False
    start, end, step = (sp.sympify(bound) for bound in swept)
    direction = step_direction(step, symbolic.Facts.none())
    if direction is None:
        return False
    low, high = (start, end) if direction > 0 else (end, start)
    dims = subsets.Range(subset.ndrange())
    return wrapped_write_is_injective(dims, itervar, (low, high, step), sdfg.arrays[name], symbolic.Facts.none())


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
    """Why the loop is refused for write ``e`` into ``dn``: ``(kind, message)``."""
    if e.data.dynamic and e.data.wcr is None:
        # Dynamic write without WCR is safe iff its subset pins an axis to the iteration (disjoint slabs).
        dst_subset = in_closed_form(e.data.get_dst_subset(e, state) if exact is None else exact, closed_forms)
        ranges = None if ctx is None else ctx.invariants.check_range
        # Caller-vouched containers (``contract_arrays``) are not refused.
        vouched = lift is not None and dn.data in lift.contract_arrays
        if not vouched and not (dst_subset and _check_range(dst_subset, a, itersym, b, step, end - start, ranges)):
            return (
                Refusal.DYNAMIC_WRITE,
                f"dynamic write to {dn.data} is not indexed by the iteration variable - dst_subset={dst_subset}",
            )

    # Unique write index: match ``a*i+b`` with ``|a| >= 1`` in the iteration variable.
    if e.data.wcr is None:
        dst_subset = in_closed_form(e.data.get_dst_subset(e, state) if exact is None else exact, closed_forms)
        ranges = None if ctx is None else ctx.invariants.check_range
        ok = bool(dst_subset) and _check_range(dst_subset, a, itersym, b, step, end - start, ranges)
        # Look through an enclosing nested SDFG write to its inner per-iteration writes.
        if not ok and isinstance(e.src, nodes.NestedSDFG):
            ok = _nested_writes_iter_indexed(e.src, e.src_conn, itersym, a, b, step, end - start, start, varying)
            # Nested reads must match the writes' ``a*i+b`` or be loop-invariant (otherwise carried dependence).
            read_as = {e.src_conn, *(r.dst_conn for r in state.in_edges(e.src) if r.data.data == dn.data)}
            writes = nested_write_subsets(e.src, e.src_conn) if ok else []
            if ok and not all(
                _nested_reads_match_writes(e.src, c, itersym, a, b, step, writes, start, varying) for c in read_as
            ):
                ok = False
        if not ok and not permissive:
            verdicts = None if ctx is None else ctx.invariants.smt_injective
            # Thread-fixed dimensions are invariant; uniqueness depends only on remaining dimensions.
            fixed = varying | {itersym.name}
            moving = [
                rng
                for rng in (dst_subset.ndrange() if dst_subset else ())
                if fixed & {str(s) for b in rng for s in symbolic.pystr_to_symbolic(b).free_symbols}
            ]
            if dst_subset and 0 < len(moving) < dst_subset.dims():
                dst_subset = subsets.Range(moving)
            if dst_subset and cyclic_shift_write(dst_subset, itersym.name, (start, end, step), varying, sdfg, dn.data):
                return None
            with canon_stats.timed("z3", sdfg):
                # A branch-unique write also requires the loop not to read the container elsewhere.
                lone = lift is not None and dn.data not in lift.loop.read_and_write_sets()[0]
                # Single-trip loops prove nothing for the body.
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


def update_wcr(state: SDFGState, write: gr.MultiConnectorEdge[memlet.Memlet]) -> str:
    """The WCR the read-modify-write ``write`` becomes: its tasklet's operator, so updates of one container under two
    operators stay apart. An update no operator spells keeps ``+``: it is no reduction, and the conversion that would
    act on this verdict refuses it."""
    inner = state.memlet_path(write)[0]
    tasklet = inner.src
    if isinstance(tasklet, nodes.Tasklet):
        found = AugAssignToWCR.update(tasklet, [e for e in state.in_edges(tasklet) if e.dst_conn], inner)
        if found is not None:
            return wcr_lambda(found[0])
    return "lambda a, b: a + b"


def rmw_edges(states: Iterable[SDFGState], names: frozenset[str] | None = None) -> tuple[set[int], set[int], set[str]]:
    """Ids of write edges in ``states`` that read the same container element (RMW)."""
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
    """Whether two non-accumulating stores of ``loop`` into one container may meet across iterations."""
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
    """Canonical operator family of a WCR; difference accumulates like sum."""
    op = wcr_operator(wcr)
    return wcr if op is None else ("+" if op == "-" else op)


def counted_write(sdfg: SDFG, state: SDFGState, dn: nodes.AccessNode, e: gr.MultiConnectorEdge[memlet.Memlet]) -> bool:
    """Whether write analysis considers ``e``: empty memlets and view-defining edges are skipped."""
    if e.data is None or e.data.is_empty():
        return False
    return not (isinstance(sdfg.arrays[dn.data], dt.View) and e is sdutil.get_view_edge(state, dn))


def carried_local_transients(
    loop: LoopRegion,
    candidates: set[str],
    ctx: Optional["LiftContext"] = None,
    symbols: SymbolResolver | None = None,
    from_outside: set[str] | None = None,
    missed: list["MissedRead"] | None = None,
) -> set[str]:
    """Loop-local transients among candidates whose carried read is written first each iteration."""
    carried = read_before_written(loop, candidates, ctx=ctx, symbols=symbols, from_outside=from_outside, missed=missed)
    if not carried:
        return carried
    return carried & observable_locals(loop, candidates, ctx)


def unclamped_whole(desc: dt.Data) -> subsets.Range:
    """``desc`` with ``Max(0, e)`` extents read as ``e``."""
    extents = []
    for extent in desc.shape:
        if isinstance(extent, sp.Max) and len(extent.args) == 2 and 0 in extent.args:
            extent = next(arg for arg in extent.args if arg != 0)
        extents.append((0, extent - 1, 1))
    return subsets.Range(extents)


def reads_through(edge: gr.MultiConnectorEdge[memlet.Memlet]) -> bool:
    """Whether ``edge`` out of an access node reads it: an edge into a scope exit passes a write out."""
    return not edge.data.is_empty() and not isinstance(edge.dst, nodes.ExitNode)


def passes_through(state: SDFGState, e: gr.MultiConnectorEdge[memlet.Memlet], name: str) -> bool:
    """Whether ``e`` hands the container ``name`` itself through a scope entry: a copy into ``name`` stores, whichever
    of its two ends its memlet names."""
    if not isinstance(e.src, nodes.EntryNode) or e.data.data != name:
        return False
    source = state.memlet_path(e)[0].src
    return not isinstance(source, nodes.AccessNode) or source.data == name


def read_before_written(
    loop: LoopRegion,
    candidates: OrderedSet[str],
    holders: Iterable[SDFGState] | None = None,
    ctx: Optional["LiftContext"] = None,
    symbols: SymbolResolver | None = None,
    from_outside: set[str] | None = None,
    missed: list["MissedRead"] | None = None,
) -> OrderedSet[str]:
    """Candidates an iteration can read before writing, via guarded first trip and prior stores.

    ``from_outside`` collects the other candidates that may read an element no iteration stores. ``missed`` collects
    every read that stores ahead of it in the iteration may cover, without a proof, for the candidates carried by such
    reads alone.
    """
    if holders is None:
        holders = [
            block
            for block in loop.all_control_flow_blocks()
            if isinstance(block, SDFGState) and any(dn.data in candidates for dn in block.data_nodes())
        ]
    # Branch conditions, loop headers and interstate edges can read candidates without an access node.
    flow_read = control_flow_reads(loop, ctx) & candidates

    def flow_reads(block: ControlFlowBlock) -> OrderedSet[str]:
        reads = OrderedSet() if isinstance(block, SDFGState) else OrderedSet(_own_reads(block, ctx))
        # The edges into the block read their conditions and assignment values
        for edge in block.parent_graph.in_edges(block):
            reads.update(edge_read_symbols(edge.data, ctx))
        return reads & flow_read

    if flow_read:
        holders = [*holders, *filter(flow_reads, loop.all_control_flow_blocks())]
    # Blocks on a path from ``loop`` to an access: others cannot touch a candidate.
    relevant: OrderedSet[ControlFlowBlock] = OrderedSet()
    for state in holders:
        block = state
        while block is not loop and block not in relevant and block is not None:
            relevant.add(block)
            block = block.parent_graph
    if not relevant:
        return OrderedSet()

    carried: OrderedSet[str] = OrderedSet()
    # Reads of an element that a store ahead of them can, but need not, hold
    undecided: OrderedSet[tuple[SDFGState, nodes.AccessNode, Any]] = OrderedSet()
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
            bound |= scope.bound_names()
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

    guard_key = fixed_guard_key(loop, ctx)

    def keyed(cond: str) -> str:
        """The key ``cond`` has in ``guarded``: its terms, each written by value where that is fixed."""
        return " and ".join(f"({guard_key(term) or term})" for term in sorted(guard_terms(cond)))

    def stored_by(state: SDFGState, dn: nodes.AccessNode, held: str | None = None) -> OrderedSet[Store]:
        """What writes into ``dn`` guarantee: whole container, or ``(name, subset, scope_entry)`` elements. ``held`` is
        the key of a condition that is true."""
        elements, bounds = [], []
        for e in state.in_edges(dn):
            if e.data.is_empty() or passes_through(state, e, dn.data):
                continue
            subset = e.data.get_dst_subset(e, state)
            view = isinstance(e.src, nodes.AccessNode) and isinstance(e.src.desc(state.sdfg), dt.View)
            copied = isinstance(e.src, (nodes.AccessNode, nodes.EntryNode)) and not view
            if copied and not e.data.dynamic:
                elements.append(subset)
                continue
            # The subset only bounds what is stored: around a map that a lifted loop left it is the whole container, and so
            # it is at a store through an index array. The stores themselves tell
            holds = lambda cond: held is not None and terms_imply(guard_terms(held), guard_terms(keyed(cond)))
            elements += joined(stored_in_edge(state, e, resolver.facts_at(state), holds))
            if not e.data.dynamic:
                bounds.append(subset)
        if any(subset is None for subset in elements):
            return {dn.data}
        scope = state.entry_node(dn)
        whole = unclamped_whole(state.sdfg.arrays[dn.data])
        if scope is None and subsets_cover(elements, whole, symbolic.Facts.none()):
            return {dn.data}
        certain = OrderedSet((dn.data, subset, scope) for subset in elements)
        return certain | OrderedSet(
            PossibleStore(dn.data if subset is None else (dn.data, subset, scope)) for subset in bounds
        )

    def store_guards(state: SDFGState, dn: nodes.AccessNode) -> OrderedSet[str]:
        """For each write into ``dn`` that nested SDFGs may skip, the key of the terms under which they make it. A term
        with a name of several values in the iteration keeps that name: it holds until something changes the name, which
        ``forget`` sees."""
        found: OrderedSet[str] = OrderedSet()
        for edge in state.in_edges(dn):
            guards = nested_guards(state, [edge], write=True) if edge.data.dynamic else ()
            if guards:
                found.add(keyed(" and ".join(f"({term})" for term in sorted(guards))))
        return found

    def same_slot(part: subsets.Subset, read: subsets.Subset) -> bool:
        """Whether ``part`` can hold ``read`` when elements are not both known."""
        if part.dims() != read.dims():
            return True
        for (first, last, _), (low, high, _) in zip(part.ndrange(), read.ndrange()):
            if first != last or low != high or first == low:
                continue
            gap = symbolic.equalize_symbol(first - low)
            if not {str(s) for s in gap.free_symbols} & moving and symbolic.simplify(gap) != 0:
                return False
        return True

    def read_covered(state: SDFGState, read: gr.MultiConnectorEdge[memlet.Memlet], stored: OrderedSet[Store]) -> bool:
        """Whether ``stored`` holds what the edge ``read`` out of an access node reads. A read that only possible stores
        hold is judged later (``undecided``)."""
        if certainly_covered(state, read, stored):
            return True
        name = read.src.data
        if any(
            isinstance(e, PossibleStore) and name == (e.store if isinstance(e.store, str) else e.store[0])
            for e in stored
        ):
            undecided.add((state, read.src, read))
            return True
        return False

    def certainly_covered(
        state: SDFGState, read: gr.MultiConnectorEdge[memlet.Memlet], stored: OrderedSet[Store]
    ) -> bool:
        """Whether the stores ``stored`` hold what ``read`` reads, widening scoped reads and handling unknown slots."""
        dn = read.src
        if dn.data in stored:
            return True
        # A possible store is a tuple too, but guarantees nothing
        entries = [
            entry
            for entry in stored
            if isinstance(entry, tuple) and not isinstance(entry, PossibleStore) and entry[0] == dn.data
        ]
        if not entries:
            return False
        subset = read.data.get_src_subset(read, state)
        if subset is None:
            return True
        scope = state.entry_node(dn)
        if scope is not None and any(
            entry[2] is scope and subsets_cover([entry[1]], subset, symbolic.Facts.none()) for entry in entries
        ):
            return True
        parts = [entry[1] for entry in entries if entry[2] is None]
        subset = widened(state, dn, subset)
        if fixed_subset(subset) and not any(part.free_symbols & moving for part in parts):
            # Check reads under enclosing loop bounds (e.g. a guarded block fill).
            return subsets_cover(parts, subset, resolver.facts_at(state))
        if not any(same_slot(part, subset) for part in parts):
            return False
        undecided.add((state, dn, read))
        return True

    resolver = SymbolResolver() if symbols is None else symbols

    def changed_by(block: ControlFlowBlock) -> OrderedSet[str]:
        """Names ``block`` can change: written containers, interstate assignments, loop variables."""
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

    def makes_a_whole_trip(block: LoopRegion) -> bool:
        """Whether ``block`` runs its body to the end at least once, wherever an iteration reaches it."""
        if any(may_end(inner, block) for inner in block.nodes()):
            return False
        # The facts at the loop itself hold in its body, which only a running trip reaches
        return block.inverted or loop_analysis.provably_runs(block, 1, resolver.facts_at(block.parent_graph))

    # Per enclosing nested loop: iterator, first value, and elements its body stores every iteration.
    earlier: list[tuple[str, sp.Basic, OrderedSet[Store]]] = []

    def false_at(cond: str, var: str, start: sp.Basic) -> bool:
        """Whether the condition ``cond`` is false when the iterator named ``var`` holds ``start``."""
        test = symbolic.pystr_to_symbolic(cond)
        names = {str(x): x for x in test.free_symbols}
        return var in names and test.subs(names[var], start) == sp.false

    def skips_first(cond: str) -> OrderedSet[Store]:
        """Stores an earlier iteration made when ``cond`` is false on a nested loop's first trip."""
        seen: OrderedSet[Store] = OrderedSet()
        for var, start, stores in earlier:
            if false_at(cond, var, start):
                seen |= stores
        return seen

    def skips_first_stored(cond: str, name: str) -> OrderedSet[Store]:
        """Like :func:`skips_first` for a nested-SDFG read when ``name`` spans multiple states."""
        if sum(1 for st in holders if isinstance(st, SDFGState) and any(dn.data == name for dn in st.data_nodes())) < 2:
            return OrderedSet()
        return skips_first(cond)

    def iteration_stores(block: LoopRegion, written: OrderedSet[Store], guarded: dict) -> OrderedSet[Store]:
        """Elements every iteration of ``block`` stores when a branch skips the first trip."""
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
            if not isinstance(store, PossibleStore)
            and (isinstance(store, str) or store[2] is None and not {str(x) for x in store[1].free_symbols} & changed)
        )
        if stores:
            earlier.append((var, start, stores))
        return stores

    def first_trip_stores(
        region: ControlFlowRegion, block: ConditionalBlock, stored: OrderedSet[Store]
    ) -> OrderedSet[Store]:
        """Stores the first branch of ``block`` makes on a nested loop's first trip."""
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
            if not isinstance(store, PossibleStore)
            and (isinstance(store, str) or store[2] is None and not {str(x) for x in store[1].free_symbols} & changed)
        )

    def implied_stores(
        guarded: dict[str, tuple[OrderedSet[str], OrderedSet[Store]]], known: AbstractSet[str]
    ) -> OrderedSet[Store]:
        """Stores made under every recorded guard whose terms are all in ``known``."""
        stores: OrderedSet[Store] = OrderedSet()
        for key, (_, made) in guarded.items():
            if terms_imply(known, guard_terms(key)):
                stores |= made
        return stores

    def forget(guarded: dict[str, tuple[OrderedSet[str], OrderedSet[str]]], names: OrderedSet[str]) -> None:
        for key in [key for key, (reads, _) in guarded.items() if reads & names]:
            del guarded[key]

    def scan(
        region: ControlFlowRegion,
        written: OrderedSet[str],
        guarded: dict[str, tuple[OrderedSet[str], OrderedSet[str]]],
        flags: dict[str, OrderedSet[Store] | None] | None = None,
    ) -> None:
        """Walk one pass through ``region`` updating ``guarded`` and ``flags`` facts."""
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
                certain = [entry for entry in written if not isinstance(entry, PossibleStore)]
                carried.update(flow_reads(block) - {e[0] if isinstance(e, tuple) else e for e in certain})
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
                reached = {writer: OrderedSet(block.bfs_nodes(writer)) for writer in stores}
                for dn in accessed:
                    # An empty edge only orders ``dn`` before another node
                    reading = [edge for edge in block.out_edges(dn) if reads_through(edge)]
                    if not reading:
                        continue
                    # Read sees stores reaching it along state edges; unrelated ordering in-edges do not order it.
                    reaching = [s for writer, s in stores.items() if dn in reached[writer]]
                    seen = written.union(*reaching) if reaching else written  # Only read, so a copy is waste
                    for read in reading:
                        if read_covered(block, read, seen):
                            continue
                        known = nested_guards(block, [read], write=False)
                        if known:
                            # The stores under guards this read implies: ahead of the state, and of the read in it
                            held = keyed(" and ".join(f"({term})" for term in sorted(known)))
                            # A guard recorded under a name this state writes held for the old value
                            same = {k: v for k, v in guarded.items() if not v[0] & changed_by(block)}
                            implied = implied_stores(same, guard_terms(held)).union(
                                *(stored_by(block, writer, held) for writer in stores if dn in reached[writer])
                            )
                            if read_covered(block, read, seen | implied):
                                continue
                        if not any(read_covered(block, read, skips_first_stored(term, dn.data)) for term in known) and (
                            not nested_writes_first(block, read)
                        ):
                            carried.add(dn.data)
                for made in stores.values():
                    written |= made
                set_flags(block, written, flags)
                for dn in stores:
                    for held in store_guards(block, dn):
                        before = guarded[held][1] if held in guarded else written
                        reads = {str(x) for x in properties.CodeBlock(held).get_free_symbols()}
                        guarded[held] = (reads, before | stored_by(block, dn, held))
            elif isinstance(block, ConditionalBlock):
                per_branch = []
                per_branch_flags = []
                per_branch_guarded = []
                recorded = {}
                for position, (cond, body) in enumerate(block.branches):
                    key = None if cond is None else keyed(cond.as_string)
                    branch_written = OrderedSet(written)
                    if key is not None:
                        branch_written |= implied_stores(guarded, guard_terms(key))
                    if cond is not None and earlier:
                        branch_written |= skips_first(cond.as_string)
                    if cond is not None and position == 0:
                        # A flag the first branch needs true brings the stores made when it was set
                        for flag in true_flags(cond.as_string) & flags.keys():
                            branch_written |= flags[flag] or OrderedSet()
                    branch_flags = dict(flags)
                    branch_guarded = dict(guarded)
                    scan(body, branch_written, branch_guarded, branch_flags)
                    # A flag set in a branch is known only after the whole branch completes.
                    for flag, stores in branch_flags.items():
                        if stores is not None and stores is not flags.get(flag):
                            branch_flags[flag] = OrderedSet(branch_written)
                    per_branch.append(branch_written)
                    per_branch_flags.append(branch_flags)
                    per_branch_guarded.append(branch_guarded)
                    # An ``elif`` arm also requires earlier conditions to be false.
                    if key is not None and position == 0:
                        reads = {str(name) for name in properties.CodeBlock(key).get_free_symbols()}
                        recorded[key] = (reads, branch_written)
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
                ahead = OrderedSet(written)
                scan(block, written, inner, dict(flags))
                if not makes_a_whole_trip(block):
                    made = written - ahead
                    written -= made
                    written |= OrderedSet(e if isinstance(e, PossibleStore) else PossibleStore(e) for e in made)
                if pushed:
                    earlier.pop()
            elif isinstance(block, ControlFlowRegion):
                # Straight-line: its walk is part of this pass and forgets as it goes.
                scan(block, written, guarded, flags)
                continue
            if guarded:
                forget(guarded, changed_by(block))

    scan(loop, OrderedSet(), {})
    if not undecided:
        return carried
    outer = resolver.facts_at(loop) if isinstance(loop, LoopRegion) else symbolic.Facts.none()
    iteration = IterationStores(loop, guard_key, outer)
    same = functools.cache(lambda name: stores_same_elements(loop, name))
    settled = OrderedSet(carried)
    for state, dn, read in undecided:
        if dn.data in settled or (dn.data in carried and missed is None):
            continue
        facts = resolver.facts_at(state)
        boxes = iteration.stored_before(state, read, facts)
        subset = read.data.get_src_subset(read, state)
        if state.entry_node(dn) is not None:
            subset = subsets.Range.from_array(state.sdfg.arrays[dn.data])
        desc = dn.desc(state.sdfg)
        # Most reads lie in what one store wrote: the stores are joined only for the others
        if subset is not None and (
            covers_read(boxes, subset, desc, facts) or covers_read(boxes := joined(boxes), subset, desc, facts)
        ):
            continue
        # One run of a nested SDFG reads what was there before it, whoever stored that
        if isinstance(loop, LoopRegion) and stored_ahead(loop, state, dn) and same(dn.data):
            if from_outside is not None:
                from_outside.add(dn.data)
        else:
            carried.add(dn.data)
            if missed is not None:
                missed.append(MissedRead(dn.data, state, read, subset, boxes, facts))
    return carried


class MissedRead(NamedTuple):
    """A read of ``subset`` of ``name`` along ``edge`` of ``state`` that the ``boxes`` its iteration stored before are not
    proven to hold."""

    name: str
    state: SDFGState
    edge: gr.MultiConnectorEdge[memlet.Memlet]
    subset: subsets.Subset | None
    boxes: list[subsets.Range]
    facts: symbolic.Facts


FALSE_LITERALS = ("False", "false", "0", "0.0")


def true_flags(cond: str) -> OrderedSet[str]:
    """Names ``cond`` requires nonzero as a simple flag conjunction."""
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
    """Whether scalar flag ``dn`` is assigned a constant false from an input-free tasklet."""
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
    """Record each flag ``state`` writes in ``flags``."""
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
    """Merge guard facts across arms of an exhaustive conditional."""
    # Each condition some arm recorded anew, once, in arm order (a dict keeps the order deterministic)
    changed = dict.fromkeys(
        key for path in paths for key in path if key not in guarded or path[key] is not guarded[key]
    )
    for key in changed:
        reads = next(path[key][0] for path in paths if key in path)
        stores = [path[key][1] if key in path else arm for path, arm in zip(paths, written)]
        guarded[key] = (reads, stores[0].intersection(*stores[1:]))


def merge_flags(flags: dict[str, OrderedSet[Store] | None], paths: list[dict[str, OrderedSet[Store] | None]]) -> None:
    """Merge flag facts after paths meet: keep only values common to all paths."""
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


@lru_cache(maxsize=4096, typed=True)
def guard_terms(cond: str) -> frozenset[str]:
    """The terms of the conjunction ``cond``, each in one spelling."""

    def flat(term: ast.expr) -> Iterator[ast.expr]:
        parts = astutils.conjuncts(term)
        return iter(parts) if len(parts) == 1 else itertools.chain.from_iterable(map(flat, parts))

    return frozenset(ast.unparse(term) for term in flat(ast.parse(cond.strip(), mode="eval").body))


def alternatives(term: str) -> list[frozenset[str]]:
    """The alternatives of ``term`` as an ``or``, each as the terms of its conjunction; one for any other term."""
    body = ast.parse(term, mode="eval").body
    if not (isinstance(body, ast.BoolOp) and isinstance(body.op, ast.Or)):
        return [frozenset([term])]
    return [guard_terms(ast.unparse(value)) for value in body.values]


def terms_imply(known: AbstractSet[str], required: AbstractSet[str]) -> bool:
    """Whether the conjunction of the terms ``known`` implies each term of ``required``, reading ``or`` in either:
    ``a or (b and c)`` implies ``a or b``."""
    missing = required - known
    if not missing:
        return True
    for term in sorted(known):
        cases = alternatives(term)
        if len(cases) > 1:
            return all(terms_imply(known - {term} | case, missing) for case in cases)
    return all(any(len(alts) > 1 and terms_imply(known, alt) for alt in alts) for alts in map(alternatives, missing))


def stays_in_container(state: SDFGState, edge: gr.MultiConnectorEdge[memlet.Memlet], name: str) -> bool:
    """Whether ``edge``, out of a node of ``name``, moves nothing: a copy of the container onto itself, as lowering a map
    scope leaves one, or a node in a scope that hands its write on to the same container outside."""
    target = state.memlet_path(edge)[-1].dst if isinstance(edge.dst, nodes.ExitNode) else edge.dst
    return isinstance(target, nodes.AccessNode) and target.data == name and edge.data.other_subset is None


def nested_writes_first(state: SDFGState, read: gr.MultiConnectorEdge[memlet.Memlet]) -> bool:
    """Whether every use of the edge ``read`` ends in a NestedSDFG that overwrites the connector."""
    leaves = list(state.memlet_tree(read).leaves())
    return bool(leaves) and all(
        isinstance(leaf.dst, nodes.NestedSDFG)
        and leaf.dst_conn is not None
        and leaf.dst_conn not in read_before_written(leaf.dst.sdfg, {leaf.dst_conn})
        for leaf in leaves
    )


def nested_guards(state: SDFGState, edges: Iterable[gr.MultiConnectorEdge[memlet.Memlet]], write: bool) -> set[str]:
    """Outer-scope terms under which every nested SDFG ``edges`` lead to makes its access."""
    common: set[str] | None = None
    for edge in edges:
        for leaf in state.memlet_tree(edge).leaves():
            node, conn = (leaf.src, leaf.src_conn) if write else (leaf.dst, leaf.dst_conn)
            if not isinstance(node, nodes.NestedSDFG) or conn is None:
                return set()
            conds = connector_guards(state, node, conn)
            common = conds if common is None else common & conds
            if not common:
                return set()
    return common or set()


def scalar_behind(state: SDFGState, node: nodes.NestedSDFG, connector: str) -> str | None:
    """The scalar container of ``state`` that ``node`` reads through ``connector``, if it reads the value that ``state``
    leaves in it: ``state`` does not write it, or does so ahead of the read alone."""
    if connector not in node.in_connectors or connector in node.out_connectors:
        return None
    sources = [state.memlet_path(edge)[0].src for edge in state.in_edges_by_connector(node, connector)]
    if len({src.data if isinstance(src, nodes.AccessNode) else None for src in sources}) != 1:
        return None
    if not isinstance(sources[0], nodes.AccessNode):
        return None
    desc = sources[0].desc(state.sdfg)
    # A view changes with the container behind it
    if desc.total_size != 1 or isinstance(desc, dt.View):
        return None
    name = sources[0].data
    written = [dn for dn in state.data_nodes() if dn.data == name and is_written(state, dn)]
    ahead = all(dn is src or reaches(state, dn, src) for dn in written for src in sources)
    return name if ahead else None


def outer_condition(state: SDFGState, node: nodes.NestedSDFG) -> Callable[[str], str | None]:
    """The function that writes a condition of ``node`` in the names of ``state``, where they hold the same values. None
    if a name in it has no such counterpart."""
    rebound = {name for edge in node.sdfg.all_interstate_edges() for name in edge.data.assignments}
    rebound |= {r.loop_variable for r in node.sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)}
    params: set[str] = set()
    scope = state.entry_node(node)
    while scope is not None:
        params |= set(scope.map.params)
        scope = state.entry_node(scope)

    def outer(name: str) -> str | None:
        if name in rebound:
            return None
        found = name if str(node.symbol_mapping.get(name)) == name else scalar_behind(state, node, name)
        return None if found in params else found

    def written(condition: str) -> str | None:
        names = {str(s): outer(str(s)) for s in properties.CodeBlock(condition).get_free_symbols()}
        if None in names.values():
            return None
        tree = ast.parse(condition.strip(), mode="eval").body
        return ast.unparse(astutils.ASTFindReplace(names).visit(tree))

    return written


def connector_guards(state: SDFGState, node: nodes.NestedSDFG, conn: str) -> set[str]:
    """The conditions, in the names of ``state``, that guard every access of ``conn`` inside ``node``."""
    inner = node.sdfg
    outer = outer_condition(state, node)
    # A read on an edge or in a header sits under no branch checked below
    if conn in control_flow_reads(inner):
        return set()
    common: set[str] | None = None
    for st in inner.states():
        for an in st.data_nodes():
            if an.data != conn:
                continue
            # A guard one level further down holds here too
            sides = [
                nested_guards(st, edges, write)
                for edges, write in ((data_in_edges(st, an), True), (data_out_edges(st, an), False))
                if edges
            ]
            conds = set.intersection(*sides) if sides else set()
            block = st
            while block is not None and block is not inner:
                parent = block.parent_graph
                if isinstance(parent, ConditionalBlock) and len(parent.branches) == 1:
                    cond, body = parent.branches[0]
                    if body is block and cond is not None:
                        conds |= guard_terms(cond.as_string)
                block = parent
            conds = {text for cond in conds if (text := outer(cond)) is not None}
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
    """Names read by ``loop`` edges and headers of loops/conditionals."""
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
    """Loop-local transients among candidates whose value is observable outside."""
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


#: Whether a problem-sized buffer refilled by a loop gets a private heap copy per iteration.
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
    """Whether ``state`` writes dead initialization ``name`` never read."""
    if not all(all(e.data.is_empty() for e in state.out_edges(n)) for n in state.data_nodes() if n.data == name):
        return False
    return PRIVATE_LARGE_FILLS.get() or not problem_sized(state.sdfg, name)


def certain_sweep(box: subsets.Range, name: str, bounds: tuple, facts: symbolic.Facts) -> subsets.Range | None:
    """The union of ``box`` over ``name`` in ``bounds`` (first, last, step) if it is a box without gaps.

    None if a sweep of no trips would get a box that is not empty: ``box`` does not move with ``name``, or its moving
    axis spans more than one element and neither the sweep nor that axis is proven non-empty. A step other than 1 is
    taken for an axis as wide as the step, and the union is then cut to ``first``..``last``.
    """
    first, last, step = bounds
    if first is None or last is None or step is None:
        return None
    # A tile map's end is a ``SymExpr``, which ``subs`` does not take
    first, last = symbolic.as_basic(first), symbolic.as_basic(last)
    moved = [k for k, axis in enumerate(box.ranges) if name in subsets.Range([axis]).free_symbols]
    if len(moved) != 1:
        return None
    low, high, stride = map(sp.sympify, box.ranges[moved[0]])
    symbol = next((s for s in low.free_symbols if str(s) == name), None)
    if symbol is None or stride != 1:
        return None
    shift, shift_high = (symbolic.simplify(bound.subs(symbol, symbol + 1) - bound) for bound in (low, high))
    if shift != shift_high or symbol in shift.free_symbols:
        return None
    ranges = list(box.ranges)
    if step != 1:
        # Lanes of a tile map: the last one ends at ``last`` or beyond, and no trip leaves ``first``..``last`` empty
        if shift != 1 or symbolic.simplify(high - low + 1 - step) != 0:
            return None
        ranges[moved[0]] = (low.subs(symbol, first), low.subs(symbol, last), stride)
        return subsets.Range(ranges)
    if shift != 1:
        # Blocks side by side, each as wide as the step to the next one: ``x[i * n + j]`` for all ``j`` in ``0:n``
        if symbolic.simplify(high - low + 1 - shift) != 0 or not provably_nonnegative(shift, facts):
            return None
    elif symbolic.simplify(high - low) != 0 and not (
        provably_nonnegative(sp.sympify(last - first), facts) and provably_nonnegative(high - low, facts)
    ):
        return None
    ranges[moved[0]] = (low.subs(symbol, first), high.subs(symbol, last), stride)
    return subsets.Range(ranges)


def may_end(block: ControlFlowBlock, region: ControlFlowRegion) -> bool:
    """Whether a run of ``block``, one of the blocks of ``region``, can skip the blocks of ``region`` behind it: through a
    return, or a break or continue of ``region`` itself or a loop around it. One of a loop in ``block`` ends only that."""
    inside = [block, *block.all_control_flow_blocks()] if isinstance(block, AbstractControlFlowRegion) else [block]
    return any(
        isinstance(b, ReturnBlock) or (isinstance(b, (BreakBlock, ContinueBlock)) and innermost_loop(b) not in inside)
        for b in inside
    )


def chain(region: ControlFlowRegion) -> list[ControlFlowBlock] | None:
    """The blocks of ``region`` in the order every pass takes, up to a jump, or None if there is a choice between them."""
    if not array_facts.straight(region):
        return None
    return list(cfg_analysis.blockorder_topological_sort(region, recursive=False, ignore_nonstate_blocks=False))


def stored_by_nested(
    state: SDFGState,
    node: nodes.NestedSDFG,
    write: gr.MultiConnectorEdge[memlet.Memlet],
    facts: symbolic.Facts,
    holds: Callable[[str], bool],
) -> list[subsets.Range]:
    """Boxes every run of ``node`` stores through its output edge ``write``, in the names of ``state`` and the indices of
    the container that ``write`` reaches."""
    local = (node.sdfg.symbols.keys() | node.sdfg.arrays.keys()) - node.symbol_mapping.keys()
    outer = outer_condition(state, node)
    known = lambda condition: (text := outer(condition)) is not None and holds(text)
    found = stored_by_run(node.sdfg, write.src_conn, facts, known)
    boxes = [copy.deepcopy(box) for box in without_names(found, local)]
    for box in boxes:
        symbolic.safe_replace(node.symbol_mapping, box.replace)

    # The body indexes its connector: those are the container's indices only if both have one layout
    inner = node.sdfg.arrays[write.src_conn]
    container = state.sdfg.arrays[write.dst.data if isinstance(write.dst, nodes.AccessNode) else write.data.data]
    layout = subsets.Range([(extent, stride, 1) for extent, stride in zip(inner.shape, inner.strides)])
    symbolic.safe_replace(node.symbol_mapping, layout.replace)
    if len(inner.shape) != len(container.shape):
        return []
    axes = list(zip(layout.ranges, container.shape, container.strides))
    same = lambda a, b: symbolic.simplify(symbolic.equalize_symbol(a - b)) == 0
    # An axis of one element has no stride to agree on
    if not all(extent == 1 or same(stride, step) for (extent, stride, _), _, step in axes):
        return []
    if all(same(extent, size) for (extent, _, _), size, _ in axes):
        return boxes
    # A slice: the connector starts where the edge's subset does
    subset = write.data.get_dst_subset(write, state)
    if not isinstance(subset, subsets.Range) or any(step != 1 for _, _, step in subset.ranges):
        return []
    return [
        subsets.Range(
            [(low + start, high + start, step) for (low, high, step), (start, _, _) in zip(box.ranges, subset.ranges)]
        )
        for box in boxes
    ]


def stored_in_edge(
    state: SDFGState, edge: gr.MultiConnectorEdge[memlet.Memlet], facts: symbolic.Facts, holds: Callable[[str], bool]
) -> list[subsets.Range]:
    """Boxes that one run of the scope around ``edge`` certainly stores through it, without gaps, where the conditions
    that ``holds`` accepts are true."""
    boxes: list[subsets.Range] = []
    for leaf in state.memlet_tree(edge).leaves():
        source, subset = leaf.src, leaf.data.get_dst_subset(leaf, state)
        if subset is None or leaf.data.wcr is not None:
            continue
        if isinstance(edge.dst, nodes.AccessNode) and passes_through(state, leaf, edge.dst.data):
            continue
        # A store through an index array names all of the container and stores one element
        if isinstance(source, nodes.Tasklet) and not stores_whole_subset(leaf):
            continue
        if isinstance(source, nodes.LibraryNode) and (leaf.data.dynamic or source.folds_onto_output()):
            continue
        # Its edge names all of the view, whatever was stored into it
        if isinstance(source, nodes.AccessNode) and isinstance(view := source.desc(state.sdfg), dt.View):
            if not any(writes_whole_array(state, e, view) for e in data_in_edges(state, source)):
                continue
        found = [subset if isinstance(subset, subsets.Range) else subsets.Range.from_indices(subset)]
        if isinstance(source, nodes.NestedSDFG):
            # The edge names all of the connector, whatever the body stores
            found = stored_by_nested(state, source, leaf, facts, holds)
        # A copy out of a scope entry stores inside that scope
        entry = source if isinstance(source, nodes.EntryNode) else state.entry_node(source)
        scope = state.entry_node(edge.dst)
        while entry is not scope:
            if not isinstance(entry, nodes.MapEntry):
                found = []
                break
            for param, bounds in reversed(list(zip(entry.map.params, entry.map.range.ranges))):
                found = [box for old in found if (box := certain_sweep(old, param, bounds, facts)) is not None]
            found = without_names(found, set(entry.in_connectors))
            entry = state.entry_node(entry)
        boxes += found
    return boxes


def stored_by_run(
    block: ControlFlowBlock, name: str, facts: symbolic.Facts, holds: Callable[[str], bool]
) -> list[subsets.Range]:
    """Boxes of ``name`` that every run of ``block`` stores, without gaps, where the conditions ``holds`` accepts are
    true."""
    if isinstance(block, SDFGState):
        return [
            box
            for node in block.data_nodes()
            if node.data == name and block.entry_node(node) is None
            for edge in block.in_edges(node)
            if not edge.data.is_empty()
            for box in stored_in_edge(block, edge, facts, holds)
        ]
    if isinstance(block, ConditionalBlock):
        if block.branches and block.branches[0][0] is not None and holds(block.branches[0][0].as_string):
            return stored_by_run(block.branches[0][1], name, facts, holds)
        if not block.branches or block.branches[-1][0] is not None:
            return []
        first, *others = [stored_by_run(branch, name, facts, holds) for unused, branch in block.branches]
        return [box for box in first if all(box in boxes for boxes in others)]
    if not isinstance(block, ControlFlowRegion):
        return []
    # A block that may leave the region early still runs, with what it stores first. The trips of a loop may not
    blocks = chain(block)
    if blocks is None:
        return []
    jump = next((position for position, inner in enumerate(blocks) if may_end(inner, block)), None)
    if jump is not None:
        if isinstance(block, LoopRegion):
            return []
        blocks = blocks[: jump + 1]
    boxes = [box for inner in blocks for box in stored_by_run(inner, name, facts, holds)]
    if not boxes:
        return []
    if not isinstance(block, LoopRegion):
        return without_names(boxes, interstate_bound_names(block))
    boxes = without_names(boxes, interstate_bound_names(block, own_loop=block))
    swept = trips_before(block, boxes, loop_analysis.get_loop_end(block), facts)
    # The bounds of the loop may name what its body assigns
    return without_names(swept, interstate_bound_names(block))


def trips_before(loop: LoopRegion, boxes: list[subsets.Range], last: Any, facts: symbolic.Facts) -> list[subsets.Range]:
    """What ``boxes`` of one trip of ``loop`` add up to from its first trip through the one at ``last``."""
    if not loop.loop_variable or loop.inverted:
        return []
    first = loop_analysis.get_init_assignment(loop)
    if first is None or loop.loop_variable in symbolic.free_symbols_and_functions(first):
        return []  # ``j = j + 1`` reads the value ahead of the loop, which the name ``j`` has lost
    bounds = (first, last, loop_analysis.get_loop_stride(loop))
    return [swept for box in boxes if (swept := certain_sweep(box, loop.loop_variable, bounds, facts)) is not None]


@functools.lru_cache(maxsize=1 << 14, typed=True)
def bound_text(bound: Any, offset: int = 0) -> str:
    """``bound + offset`` simplified, as text: one text for the names of a loop body, whatever their declarations."""
    return str(symbolic.simplify(bound + offset))


def joined(boxes: list[subsets.Range]) -> list[subsets.Range]:
    """``boxes`` and the boxes that adjacent ones form, without those a joined box is known to contain. An empty one of
    a pair only makes the joined box smaller than what is stored."""
    known: dict[tuple[tuple[str, ...], ...], subsets.Range] = {}
    contained: set[tuple[tuple[str, ...], ...]] = set()
    # By axis, the other axes of a box and its first index, or the index behind its last
    starting: dict[tuple, list[tuple]] = defaultdict(list)
    ending: dict[tuple, list[tuple]] = defaultdict(list)
    waiting = list(boxes)
    for box in waiting:  # Grows by the joined boxes
        axes = tuple(tuple(map(bound_text, axis)) for axis in box.ranges)
        if axes in known:
            continue
        known[axes] = box
        for k, (low, high, step) in enumerate(box.ranges):
            if step != 1:
                continue
            others = (k, axes[:k], axes[k + 1 :])
            first, behind = axes[k][0], bound_text(high, 1)
            pairs = [(axes, after) for after in starting[(*others, behind)]]
            pairs += [(before, axes) for before in ending[(*others, first)]]
            starting[(*others, first)].append(axes)
            ending[(*others, behind)].append(axes)
            for before, after in pairs:
                (a, b, unused), (c, d, unused) = known[before].ranges[k], known[after].ranges[k]
                axis = (a, d, 1)
                wide = (*axes[:k], tuple(map(bound_text, axis)), *axes[k + 1 :])
                waiting.append(subsets.Range([axis if n == k else other for n, other in enumerate(box.ranges)]))
                # Each part lies in the joined box where the other one is no less than empty
                for part, low_other, high_other in ((before, c, d), (after, a, b)):
                    if part != wide and symbolic.simplify(high_other - low_other + 1).is_nonnegative:
                        contained.add(part)
    return [box for axes, box in known.items() if axes not in contained]


def covers_read(boxes: list[subsets.Range], read: subsets.Subset, desc: dt.Data, facts: symbolic.Facts) -> bool:
    """Whether ``boxes`` hold ``read`` of a container ``desc``. A read stays inside the container, so a box that starts at
    the first index of an axis, or before it, holds the start of every read there, and so at the end: ``t[j, 0:F]`` holds
    ``t[j, 1]`` whatever ``F`` is, and ``t[j, 0:n]`` holds ``t[j, m:n]`` whatever ``m`` is."""
    if subsets_cover(boxes, read, facts):
        return True
    whole = unclamped_whole(desc)
    if not isinstance(read, subsets.Range) or read.dims() != whole.dims():
        return False
    for box in boxes:
        if box.dims() != whole.dims():
            continue
        inside = []
        for (low, high, step), (first, last, stride), (start, end, unused) in zip(
            box.ranges, read.ranges, whole.ranges
        ):
            if step == 1:
                first = low if symbolic.provably_le(low, start, facts) else first
                last = high if symbolic.provably_le(end, high, facts) else last
            inside.append((first, last, stride))
        if subsets_cover([box], subsets.Range(inside), facts):
            return True
    return False


class IterationStores:
    """What the blocks of one iteration of ``loop`` store. The boxes of a block serve every read that asks, so they rest
    on ``facts``, those at ``loop``, alone."""

    def __init__(self, loop: ControlFlowRegion, guard_key: Callable[[str], str | None], facts: symbolic.Facts):
        self.loop = loop
        self.guard_key = guard_key
        self.facts = facts
        self.written = {n.data for state in loop.states() for n in state.data_nodes() if is_written(state, n)}
        self.runs: dict[tuple, list[subsets.Range]] = {}
        self.bound: dict[ControlFlowBlock, set[str]] = {}
        self.chains: dict[ControlFlowRegion, list[ControlFlowBlock] | None] = {}
        self.earlier_trips: dict[ControlFlowRegion, set[str] | None] = {}

    def stored_in(self, block: ControlFlowBlock, name: str, conditions: frozenset[str]) -> list[subsets.Range]:
        """Boxes of ``name`` that every run of ``block`` stores where ``conditions`` are true."""
        key = (block, name, conditions)
        if key not in self.runs:
            self.runs[key] = stored_by_run(block, name, self.facts, lambda text: self.holds(text, conditions))
        return self.runs[key]

    def holds(self, condition: str, terms: frozenset[str]) -> bool:
        """Whether ``condition`` is a conjunction of ``terms``, once its names are written by value."""
        keys = [self.guard_key(term) for term in guard_terms(condition)]
        return all(key is not None and terms_imply(terms, guard_terms(key)) for key in keys)

    def assigned_by(self, block: ControlFlowBlock) -> set[str]:
        """The symbols a run of ``block`` can give another value."""
        if isinstance(block, SDFGState):
            return set()
        if block not in self.bound:
            self.bound[block] = interstate_bound_names(block)
        return self.bound[block]

    def chain_of(self, region: ControlFlowRegion) -> list[ControlFlowBlock] | None:
        """:func:`chain` of ``region``."""
        if region not in self.chains:
            self.chains[region] = chain(region)
        return self.chains[region]

    def rebound_by_trip(self, region: ControlFlowRegion) -> set[str] | None:
        """The symbols a trip of the loop ``region`` gives another value, or None if the trips ahead of a read in it do
        not all run to their end, or it has no counter."""
        if region not in self.earlier_trips:
            counted = isinstance(region, LoopRegion) and region.loop_variable
            skipping = any(
                isinstance(b, ContinueBlock) and innermost_loop(b) is region for b in region.all_control_flow_blocks()
            )
            names = interstate_bound_names(region, own_loop=region) if counted and not skipping else None
            self.earlier_trips[region] = names
        return self.earlier_trips[region]

    def stored_before(
        self, state: SDFGState, read: gr.MultiConnectorEdge[memlet.Memlet], facts: symbolic.Facts
    ) -> list[subsets.Range]:
        """Boxes of the container the edge ``read`` of ``state`` reads that an iteration certainly stored before, in the
        values their names have at the read. ``facts`` hold at ``state``."""
        node, name = read.src, read.src.data
        texts = enclosing_conditions(self.loop, state) | nested_guards(state, [read], write=False)
        conditions = frozenset(
            term for text in texts if (key := self.guard_key(text)) is not None for term in guard_terms(key)
        )
        boxes = [
            box
            for other in state.data_nodes()
            if other.data == name and state.entry_node(other) is None and (other is node or reaches(state, other, node))
            for edge in state.in_edges(other)
            if not edge.data.is_empty()
            for box in stored_in_edge(state, edge, facts, lambda text: self.holds(text, conditions))
        ]
        # What the iteration assigns between a store and the read: a box over it names other elements at the read
        reassigned: set[str] = set()
        block: ControlFlowBlock = state
        while block is not self.loop:
            region = block.parent_graph
            if isinstance(region, ConditionalBlock):
                block = region
                continue
            # What is ahead of the read ran to its end: a jump taken there would have skipped the read
            blocks = self.chain_of(region)
            position = 0 if blocks is None else blocks.index(block)
            for later in range(position, 0, -1):
                for edge in region.in_edges(blocks[later]):
                    reassigned |= edge.data.assignments.keys()
                before = blocks[later - 1]
                boxes += without_names(self.stored_in(before, name, conditions), reassigned)
                reassigned |= self.assigned_by(before)
            if region is self.loop:
                break
            # So did the trips before this one, up to a continue
            body = self.rebound_by_trip(region)
            if blocks is not None and body is not None:
                trip = [box for inner in blocks for box in self.stored_in(inner, name, conditions)]
                counter = symbolic.pystr_to_symbolic(region.loop_variable)
                swept = trips_before(region, without_names(trip, body), counter - 1, facts)
                boxes += without_names(swept, body | reassigned)
            reassigned |= self.assigned_by(region)
            block = region
        return without_names(boxes, self.written)


def reaches(state: SDFGState, source: nodes.Node, target: nodes.Node) -> bool:
    """Whether a path of ``state`` leads from ``source`` to ``target``."""
    return any(node is target for node in state.bfs_nodes(source))


def enclosing_conditions(loop: ControlFlowRegion, state: SDFGState) -> set[str]:
    """The terms of the conditions of the first branches around ``state`` in ``loop``."""
    conditions: set[str] = set()
    block: ControlFlowBlock = state
    while block is not loop:
        parent = block.parent_graph
        if (
            isinstance(parent, ConditionalBlock)
            and parent.branches[0][1] is block
            and parent.branches[0][0] is not None
        ):
            conditions |= guard_terms(parent.branches[0][0].as_string)
        block = parent
    return conditions


class NameUses:
    """Where the names of ``loop`` get a value and where they are read, from one walk of its body."""

    def __init__(self, loop: ControlFlowRegion, ctx: Optional["LiftContext"]):
        self.edges: dict[str, list[gr.Edge[InterstateEdge]]] = defaultdict(list)
        self.writers: dict[str, list[SDFGState]] = defaultdict(list)
        self.readers: dict[str, list[ControlFlowBlock]] = defaultdict(list)
        self.header = {
            str(name)
            for code in (loop.get_meta_codeblocks() if isinstance(loop, LoopRegion) else ())
            for name in code.get_free_symbols()
        }
        for edge in loop.all_interstate_edges():
            for name in edge.data.assignments:
                self.edges[name].append(edge)
            for name in edge_read_symbols(edge.data, ctx):
                self.readers[str(name)].append(edge.src)
        for block in loop.all_control_flow_blocks():
            reads = OrderedSet(sorted(_own_reads(block, ctx)))
            if isinstance(block, SDFGState):
                accesses = block.data_nodes()
                reads.update(n.data for n in accesses if any(map(reads_through, block.out_edges(n))))
                for name in OrderedSet(n.data for n in accesses if is_written(block, n)):
                    self.writers[name].append(block)
            for name in reads:
                self.readers[name].append(block)


def assigned_ahead(loop: ControlFlowRegion, name: str, uses: NameUses) -> bool:
    """Whether each read of ``name`` in ``loop`` runs after its one assignment there, by an interstate edge or a store.
    A read ahead of it sees the value of the iteration before. ``uses`` are those of ``loop``."""
    edges, writers = uses.edges.get(name, []), uses.writers.get(name, [])
    if len(edges) + len(writers) != 1 or name in uses.header:
        return False
    readers = uses.readers.get(name, [])
    for block in OrderedSet(readers):
        before = array_facts.preceding_chain(block, stop=loop)[0]
        if writers:
            if block is not writers[0] and writers[0] not in before:
                return False
            continue
        source, target = edges[0].src, edges[0].dst
        entered = block is target or target in before
        if not entered and isinstance(target, AbstractControlFlowRegion):
            entered = in_region(block, target)
        if source not in before or not entered:
            return False
    return True


def fixed_guard_key(loop: ControlFlowRegion, ctx: Optional["LiftContext"] = None) -> Callable[[str], str | None]:
    """The function that writes a condition over names that keep their value while an iteration of ``loop`` reads them,
    with each symbol that a single edge assigns and each scalar that one plain copy fills replaced by its value. None
    for a condition over a name that has two values in an iteration: one assigned twice or in an inner loop, or read
    ahead of its assignment.

    ``if m: ...`` and ``if m2: ...`` with ``m = c[i]`` and ``m2 = c[i]`` get one key.
    """
    edges = {name: edge for edge in loop.all_interstate_edges() for name in edge.data.assignments}
    writers = {n.data: st for st in loop.states() for n in st.data_nodes() if is_written(st, n)}
    counters = {b.loop_variable for b in loop.all_control_flow_blocks() if isinstance(b, LoopRegion)}
    changed = writers.keys() | edges.keys() | counters
    values = {name: symbolic.pystr_to_symbolic(edge.data.assignments[name]) for name, edge in edges.items()}
    if isinstance(loop, LoopRegion):
        copies = array_facts.loop_copies(loop, loop.read_and_write_sets()[1])
        values |= {name: value for name, (unused, value) in copies.items()}
    # More than one assignment also fails in ``assigned_ahead``
    uses = NameUses(loop, ctx)
    one_value = functools.cache(lambda name: assigned_ahead(loop, name, uses))

    @functools.cache
    def fixed(name: str) -> bool:
        """Whether ``name`` has one value at every read in an iteration."""
        if name not in changed:
            return True
        if name in counters or not one_value(name):
            return False
        place = edges[name].src if name in edges else writers[name]
        return not array_facts.inner_iterators(place, loop)

    def substitutes(name: str) -> bool:
        if name not in values or not one_value(name):
            return False
        read = symbolic.free_symbols_and_functions(values[name]) | symbolic.arrays(values[name])
        return all(map(fixed, read))

    @functools.cache
    def key(condition: str) -> str | None:
        text = symbolic.pystr_to_symbolic(condition)
        for unused in range(len(values) + 1):
            known = {x: values[str(x)] for x in text.free_symbols if substitutes(str(x))}
            if not known:
                break
            text = text.subs(known)
        text = symbolic.symstr(text)
        return text if all(fixed(str(x)) for x in properties.CodeBlock(text).get_free_symbols()) else None

    return key


def stored_ahead(loop: LoopRegion, state: SDFGState, node: nodes.AccessNode) -> bool:
    """Whether each store of the container of ``node`` in an iteration of ``loop`` is over when ``state`` reads it."""
    above: list[ControlFlowBlock] = [state]
    while above[-1] is not loop:
        above.append(above[-1].parent_graph)
    for other in loop.states():
        writes = [n for n in other.data_nodes() if n.data == node.data and is_written(other, n)]
        if not writes:
            continue
        if other is state:
            if any(isinstance(b, LoopRegion) for b in above[:-1]) or not all(
                n is node or reaches(state, n, node) for n in writes
            ):
                return False
            continue
        block: ControlFlowBlock = other
        while block.parent_graph not in above:
            block = block.parent_graph
        region = block.parent_graph
        depth = above.index(region)
        if any(isinstance(b, LoopRegion) for b in above[depth:-1]):
            return False
        if isinstance(region, ConditionalBlock):
            continue  # The other branch of the read's own conditional: it did not run
        order = list(cfg_analysis.blockorder_topological_sort(region, recursive=False, ignore_nonstate_blocks=False))
        if order.index(block) > order.index(above[depth - 1]):
            return False
    return True


def names_moving_between_iterations(loop: LoopRegion) -> set[str]:
    """Names whose value can differ between iterations of ``loop``. A counter of an inner loop or map whose bounds are
    the same in every iteration takes the same values in each, so it is not one of them."""
    moving = iteration_varying_symbols(loop) | {loop.loop_variable}
    assigned = {name for edge in loop.all_interstate_edges() for name in edge.data.assignments}
    counters: dict[str, set[str]] = defaultdict(set)
    for block in loop.all_control_flow_blocks():
        if isinstance(block, LoopRegion) and block.loop_variable:
            counters[block.loop_variable] |= header_reads(block)
        if not isinstance(block, SDFGState):
            continue
        for node in block.nodes():
            if isinstance(node, nodes.AccessNode) and is_written(block, node):
                moving.add(node.data)
            elif isinstance(node, nodes.MapEntry):
                bounds = {str(x) for x in node.map.range.free_symbols}
                for param in node.map.params:
                    counters[param] |= bounds
    counters = {name: reads - {name} for name, reads in counters.items() if name in moving - assigned}
    # Two counters that bound each other keep each other moving
    while fixed := {name for name, reads in counters.items() if name in moving and not reads & moving}:
        moving -= fixed
    return moving


def stores_same_elements(loop: LoopRegion, name: str) -> bool:
    """Whether every iteration of ``loop`` stores the same elements of ``name``, so what one leaves out all leave out.

    That takes more than equal subsets: each store must also run in all iterations or in none.
    """
    if any(may_end(block, loop) for block in loop.nodes()):
        return False
    moving = names_moving_between_iterations(loop)
    counters = {b.loop_variable for b in loop.all_control_flow_blocks() if isinstance(b, LoopRegion)}
    if any(
        str(x) in moving
        for edge in loop.all_interstate_edges()
        if not edge.data.is_unconditional()
        for x in edge.data.condition.get_free_symbols()
    ):
        return False
    stored = {
        state: edges
        for state in loop.states()
        if (edges := [e for n in state.data_nodes() if n.data == name for e in data_in_edges(state, n)])
    }
    # A jump decides how often the stores in the loop it belongs to run
    jumps = [
        block
        for block in loop.all_control_flow_blocks()
        if isinstance(block, (BreakBlock, ContinueBlock))
        and any(state in stored for state in innermost_loop(block).states())
    ]
    for block in [*stored, *jumps]:
        region, around, named = block.parent_graph, set(), set()
        while region is not loop:
            if header_reads(region) & moving:
                return False
            if isinstance(region, LoopRegion):
                around.add(region.loop_variable)
            named |= header_reads(region)
            region = region.parent_graph
        # Outside its loop a counter holds what the iteration before left in it
        stale = counters - around
        if named & stale:
            return False
        if block in jumps:
            continue
        state = block
        for leaf in (leaf for edge in stored[state] for leaf in state.memlet_tree(edge).leaves()):
            subset = leaf.data.get_dst_subset(leaf, state)
            # A nested SDFG may skip elements its connector names
            if subset is None or leaf.data.dynamic or isinstance(leaf.src, nodes.NestedSDFG):
                return False
            if {str(x) for x in subset.free_symbols} & (moving | stale):
                return False
            entry = state.entry_node(leaf.src)
            while entry is not None:
                if not isinstance(entry, nodes.MapEntry) or moving.intersection(entry.map.params):
                    return False
                if {str(x) for x in entry.map.range.free_symbols} & (moving | stale | entry.in_connectors.keys()):
                    return False
                entry = state.entry_node(entry)
    return True


def split_loop_containers(sdfg: SDFG, loop_states: OrderedSet, ctx: "LiftContext") -> tuple[set[str], set[str]]:
    """Containers accessed by loop states, split into outside-live and loop-local."""
    shared: set[str] = set()
    local: set[str] = set()
    # Each container filled outside the loop is held against the same facts
    with memoize_facts(sdfg):
        for state in loop_states:
            for n in state.data_nodes():
                if not sdfg.arrays[n.data].transient:
                    shared.add(n.data)  # non-transients are shared by definition
                elif n.data not in shared and n.data not in local:
                    # ``access_states`` is a ``defaultdict``; use ``.get`` so probes do not insert entries.
                    holders = ctx.access_states.get(n.data)
                    if holders is not None and any(
                        st not in loop_states and not dead_fill(st, n.data) for st in holders
                    ):
                        shared.add(n.data)
                    else:
                        local.add(n.data)
    return shared, local


def observable_from(
    loop: LoopRegion, name: str, candidates: set[str], loop_states: OrderedSet, ctx: "LiftContext"
) -> bool:
    """Whether :func:`observable_locals` contains ``name``, walking only relevant states."""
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
    """Whether ``subset`` restricts a dimension to a moving slot at least its width."""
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
    """Symbols whose values can vary while ``loop`` runs besides its iterator."""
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
    """Assignments on sole unconditional edge from start, minus local constants."""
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
    """Symbols holding one value wherever ``loop`` uses them, with that value."""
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
    """Symbols varying across iterations: :func:`loop_varying_symbols` minus invariant heads."""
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
    """Whether ``block`` lies inside ``region``."""
    current = block.parent_graph
    while current is not None and not isinstance(current, SDFG):
        if current is region:
            return True
        current = current.parent_graph
    return current is region


def _read_write_dims_disjoint(
    read: subsets.Subset, write: subsets.Subset, itersym, step, start, varying: set[str]
) -> bool:
    """Whether two point indices are disjoint in some dimension under loop facts."""
    rnd = list(read.ndrange())
    wnd = list(write.ndrange())
    if len(rnd) != len(wnd) or len(rnd) == 0:
        return False
    for (rb, re_, _), (wb, we_, _) in zip(rnd, wnd):
        if rb != re_ or wb != we_:  # non-point dimension: cannot decide here
            continue
        # SOUNDNESS: non-itersym symbols must be loop-invariant; body-varying symbols can alias.
        # ``sympify`` gives plain ints uniform ``.free_symbols``.
        rw_syms = {s.name for s in sp.sympify(rb).free_symbols} | {s.name for s in sp.sympify(wb).free_symbols}
        if rw_syms & varying:
            continue
        if _dim_provably_disjoint(rb, wb, itersym, step, start):
            return True
    return False


def _read_write_same_iteration(read: subsets.Subset, write: subsets.Subset, itersym, varying: set[str]) -> bool:
    """Whether one point dimension indexes read and write by the same injective function."""
    rnd = list(read.ndrange())
    wnd = list(write.ndrange())
    if len(rnd) != len(wnd) or len(rnd) == 0:
        return False
    for (rb, re_, _), (wb, we_, _) in zip(rnd, wnd):
        if rb != re_ or wb != we_:  # only point dimensions carry an injective index
            continue
        # Reads and writes sharing an index expression can still collide across iterations.
        if varying & {s.name for s in sp.sympify(rb).free_symbols}:
            continue
        if _same_injective_index(rb, wb, itersym):
            return True
    return False


def _collision_forces_same_iteration(sub1: subsets.Subset, sub2: subsets.Subset, itersym, varying: set[str]) -> bool:
    """Prove two point subsets collide only within one iteration via a linear certificate."""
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
        # SOUNDNESS: only loop-invariant symbols may be shared across the two accesses; indexing a body-varying
        # symbol by different iterations can alias.
        if any(str(s) in varying for s in x1.free_symbols) or any(str(s) in varying for s in x2.free_symbols):
            return False
        indices.append((x1, x2))

    # Align all instances of a symbol (across dimensions too) into one group so coefficients can cancel.
    flat = symbolic.equalize_symbols_across(*[x for pair in indices for x in pair])
    indices = list(zip(flat[::2], flat[1::2]))

    eqs = [sp.expand(x1.subs(itersym, p) - x2.subs(itersym, q)) for x1, x2 in indices]
    params = {s for x1, x2 in indices for s in (set(x1.free_symbols) | set(x2.free_symbols)) if str(s) != str(itersym)}
    monomials = [p, q] + sorted(params, key=str)
    # Require affine equations (degree <= 1); bail conservatively on nonlinear terms.
    for eq in eqs:
        try:
            if sp.Poly(eq, *monomials).total_degree() > 1:
                return False
        except sp.PolynomialError:
            return False
    # Soundness certificate: rational combination ``sum(lam_d * eq_d) == p - q`` as a polynomial identity.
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
    """Conservatively decide whether two write memlets may overlap across iterations."""
    nd1 = list(m1.subset.ndrange())
    nd2 = list(m2.subset.ndrange())
    if len(nd1) != len(nd2):
        return True
    for (b1, e1, _), (b2, e2, _) in zip(nd1, nd2):
        if b1 != e1 or b2 != e2:  # non-point range dimension: cannot decide here
            continue
        # A body-varying symbol is not constant: ``A[i, j]`` and ``A[i+1, j+1]`` can meet next iteration.
        if varying & ({s.name for s in sp.sympify(b1).free_symbols} | {s.name for s in sp.sympify(b2).free_symbols}):
            continue
        # Same injective index in one dimension forces colliding iterations equal, so overlap is intra-iteration.
        if _same_injective_index(b1, b2, itersym):
            return False
        if _dim_provably_disjoint(b1, b2, itersym, step, start):
            return False
    # Fall back to whole-subset collision: transposed dimensions can still force a same-iteration collision.
    if _collision_forces_same_iteration(m1.subset, m2.subset, itersym, varying):
        return False
    # Range writes (no point certificate) fall back to SMT collision proof.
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
    #: Unanalyzable range or step, or missing/non-integer bounds, or a symbol the body assigns.
    UNANALYZABLE_RANGE = enum.auto()
    #: The range spans SMALL symbols only.
    SMALL = enum.auto()
    #: Body has a block a map cannot: return, loop break/continue, or StructureView.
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
    """Per-SDFG facts invariant across lifts; computed once per pass."""

    #: Name->type map of symbols and arrays for bound inference; lifts only add descriptors.
    sset: dict[str, Any]
    #: Whether any descriptor is a StructureView; when none, skip the per-loop data-node scan.
    has_structure_views: bool
    #: Memoized ``block.free_symbols`` for the pass, avoiding repeated recursive walks.
    block_free_symbols: dict[Any, set[str]]
    #: Cached SMT injective-write verdicts (keyed by all parsed inputs and loop facts).
    smt_injective: dict[SmtWriteKey, tuple[bool, tuple]] = field(default_factory=dict)
    #: Cached disjoint-box SMT verdicts keyed like injective-write verdicts.
    smt_disjoint_boxes: dict[tuple[Any, ...], tuple[bool, tuple]] = field(default_factory=dict)
    #: Cached ``_check_range`` verdicts keyed by subset bounds and loop iterator/step/span.
    check_range: dict[Any, bool] = field(default_factory=dict)
    #: Cached read names for interstate edges and loop/conditional headers; lifts do not edit them.
    control_flow_reads: dict[Any, set[str]] = field(default_factory=dict)
    #: Cached ``read_symbols()`` per interstate edge.
    edge_read_symbols: dict[Any, set[str]] = field(default_factory=dict)
    #: Whether this SDFG's nested parent references were already re-derived by a lift.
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
    """Read names of ``region``'s interstate edges and loop/conditional headers."""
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
    """``names & control_flow_reads_outside(...)``, using ``ctx`` index when present."""
    if ctx is None:
        return names & control_flow_reads_outside(sdfg, loop)
    if ctx.flow_readers is None:
        ctx.flow_readers, ctx.flow_reads_of = {}, {}
        for region in sdfg.all_control_flow_regions():
            index_flow_region(ctx, region)
    found = set()
    for name in names:
        for region in ctx.flow_readers.get(name, ()):
            # Outside unless ``loop`` encloses the region; the loop header lives in its parent region.
            while region is not None and region is not loop and not isinstance(region, SDFG):
                region = region.parent_graph
            if region is not loop:
                found.add(name)
                break
    return found


def control_flow_reads_outside(sdfg: sd.SDFG, loop: LoopRegion, ctx: Optional["LiftContext"] = None) -> set[str]:
    """Names read by ``sdfg`` edges and headers outside ``loop`` but within its region."""
    memo = None if ctx is None else ctx.invariants.control_flow_reads
    # Regions within the loop hold its body; its header is read outside.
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
    """Cached facts about one loop body, valid while unchanged."""

    #: ``loop.read_and_write_sets()``
    read_write: Any = UNCOMPUTED
    #: Topological block order of loop body, or ``None`` when no body edge has assignments.
    block_order: Any = UNCOMPUTED
    #: Memoized ``(candidates, carried_local_transients(loop, candidates))`` keyed by candidates.
    carried: Any = UNCOMPUTED
    #: Last refused ``(kind, container)`` witness, re-checked against current graph before use.
    refusal_witness: Any = None


def loop_facts_of(memo: dict[Any, LoopFacts], loop) -> LoopFacts:
    """The :class:`LoopFacts` entry for ``loop``, created empty on first ask."""
    facts = memo.get(loop)
    if facts is None:
        facts = memo[loop] = LoopFacts()
    return facts


@dataclass(slots=True)
class LiftContext:
    """Volatile per-SDFG facts reused across repeated LoopToMap probes."""

    #: the facts a lift cannot invalidate, built once by the caller
    invariants: LiftInvariants
    #: Data name -> states with an ``AccessNode`` (not ``FindAccessStates``, which counts edge/header reads too).
    access_states: dict[str, OrderedSet]
    #: Whole-SDFG block order and each block's position in it.
    block_order: list[Any]
    block_index: dict[Any, int]
    #: Loop -> body-derived :class:`LoopFacts`; caller-owned, so it survives context rebuilds.
    loop_facts: dict[Any, LoopFacts]
    #: ``sdfg.free_symbols`` snapshot used as the BEFORE value when ``apply`` lifts a loop.
    sdfg_free_symbols: set[str]
    #: Cached CFG -> ``cfg_list`` index to avoid repeated linear scans.
    cfg_ids: dict[Any, int]
    #: Post-lift ``sdfg.free_symbols`` handed to the next context; ``None`` if local arrays were removed.
    post_lift_free_symbols: set[str] | None = None
    #: Container names moved into a lift's nested SDFG, for patching ancestor cached sets.
    internalized_data: set[str] | None = None
    #: Counts of edges/loops binding each name, built for :func:`declare_lifted_symbols`.
    edge_assignments: Counter | None = None
    loop_variables: Counter | None = None
    #: Name -> assigning edges, for :func:`declare_lifted_symbols`.
    assigning_edges: dict[str, list[Any]] | None = None
    #: The names the descriptors read, for :func:`only_definitions_in`.
    extent_names: set[str] | None = None
    #: ``sdfg.facts()`` (:func:`lift_facts`); stale with ``extent_names`` and after every lift.
    facts: symbolic.Facts | None = None
    #: Current scope-bound names plus iterators lifted since, a superset.
    scope_bound: set[str] | None = None
    #: Per-name block read/assign-use index for the 'used after the loop' walk.
    symbol_uses: dict[str, list[Any]] | None = None
    symbol_kills: dict[str, list[Any]] | None = None
    #: Per-name region read counts and per-region read names for :func:`control_flow_reads_outside`.
    flow_readers: dict[str, Counter] | None = None
    flow_reads_of: dict[Any, list[set[str]]] | None = None
    #: Name -> loops of ``block_order`` binding it as iterator.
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
    """Whether ``block`` is a loop in or enclosing ``loop``'s region whose iterator is ``name``."""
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
    """Whether ``block`` lies in another non-enclosing loop binding ``name``."""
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
    """Names among ``names`` read after ``loop`` before redefinition."""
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
                # Next iteration entries unless killed in this prefix.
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
    """Collect volatile per-SDFG facts for :class:`LiftContext`."""
    if invariants is None:
        invariants = build_lift_invariants(sdfg)

    access_states: dict[str, OrderedSet] = defaultdict(OrderedSet)
    for state in sdfg.states():
        for anode in state.data_nodes():
            access_states[anode.data].add(state)

    block_order = list(cfg_analysis.blockorder_topological_sort(sdfg, recursive=True, ignore_nonstate_blocks=False))
    # Use a dict for block positions; scanning thousands of blocks per probe would be quadratic.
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
    """Infer ``loop`` iterator type when all other header names keep ``table`` types."""
    if not loop.init_statement:
        return None
    itervar = loop.loop_variable
    header = " ".join(c.as_string for c in (loop.init_statement, loop.loop_condition, loop.update_statement) if c)
    if any(rebound(name) for name in findall(r"[A-Za-z_]\w*", header) if name != itervar):
        return None
    return loop.new_symbols(table).get(itervar)


def lift_facts(ctx: LiftContext, sdfg: SDFG) -> symbolic.Facts:
    """``sdfg.facts()``, derived once per context, the names its interstate edges assign read off ``ctx``."""
    if ctx.facts is None:
        edge_assignments, _ = symbol_bindings(ctx, sdfg)
        ctx.facts = sdfg.facts({name for name, count in edge_assignments.items() if count > 0})
    return ctx.facts


def declare_or_retype(sdfg: SDFG, name: str, dtype: dtypes.typeclass) -> None:
    """Declares ``name`` in ``sdfg`` at ``dtype``, retyping an existing declaration."""
    if name in sdfg.symbols:
        sdfg.set_symbol_type(name, dtype)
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


def array_extent_names(sdfg: SDFG, ctx: LiftContext) -> set[str]:
    """The names that the descriptors of ``sdfg`` read (:attr:`LiftContext.extent_names`)."""
    if ctx.extent_names is None:
        ctx.extent_names = {str(s) for desc in sdfg.arrays.values() for s in desc.free_symbols}
    return ctx.extent_names


def declare_lifted_symbols(nsdfg: SDFG, sdfg: SDFG, loop: LoopRegion, ctx: LiftContext | None = None) -> None:
    """Declare lifted-body free symbols whose types the parent SDFG resolves."""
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

    table = sdfg.symbols
    itervar = loop.loop_variable
    for name in sorted(n for n in free - {itervar} if not rebound(n)):
        if name in table:
            declare_or_retype(nsdfg, name, table[name])
    if itervar in free and not rebound(itervar):
        itertype = iterator_type(loop, rebound, table)
        if itertype is not None:
            declare_or_retype(nsdfg, itervar, itertype)
    # Enclosing-loop iterator is retyped from its loop header.
    region = loop.parent_graph
    while region is not None and not isinstance(region, SDFG):
        name = region.loop_variable if isinstance(region, LoopRegion) else None
        if name in free and edge_assignments[name] == 0 and loop_variables[name] == 1:
            itertype = iterator_type(region, rebound, table)
            if itertype is not None:
                declare_or_retype(nsdfg, name, itertype)
        region = region.parent_graph
    # A single-edge-assigned symbol is typed from that edge.
    once = {name for name in free - nsdfg.symbols.keys() if edge_assignments[name] == 1 and loop_variables[name] == 0}
    if not once:
        return
    edges = assignments_in(sdfg, ctx)
    for name in sorted(once):
        for edge in edges.get(name, ()):
            # An edge moved into the body no longer assigns in this SDFG.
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
    """Whether ``loop`` edges are the only definitions in ``sdfg`` of all ``names``."""
    edge_assignments, loop_variables = symbol_bindings(ctx, sdfg)
    inside = Counter(k for e in loop.all_interstate_edges() for k in e.data.assignments)
    if ctx.scope_bound is None:
        ctx.scope_bound = scope_bound_names(sdfg)
    extents = array_extent_names(sdfg, ctx)
    assumed = {name for relation in sdfg.symbol_repo.runtime_premises for name in symbolic.relation_names(relation)}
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
    """Symbols ``block`` reads itself: dataflow or header reads."""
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
    """Yield ``(block, False)`` in order and ``(block, True)`` after nested contents complete."""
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
    """Symbols the body assigns plus iterator; ``None`` if read before assignment."""
    symbols_that_may_be_used: set[str] = {itervar}
    used_before_assignment: set[str] = set()
    assigned: set[str] = set()
    at_entry: dict[ControlFlowBlock, set[str]] = {}
    if blocks is None:
        blocks = cfg_analysis.blockorder_topological_sort(loop, recursive=True, ignore_nonstate_blocks=False)
    # Blocks are in order; unassigned names come from the previous iteration.
    for block, leaving in _blocks_then_exits(list(blocks)):
        if not leaving:
            # ``read_symbols()`` only sees edge reads; dataflow reads count too.
            try:
                block_reads = _own_reads(block, ctx)
            except Exception:
                block_reads = set()
            used_before_assignment |= block_reads - symbols_that_may_be_used - closed
            at_entry[block] = set(symbols_that_may_be_used)
            continue
        # An assignment in a branch or zero-trip loop defines nothing past it; all arms must assign.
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
    """Whether ``loop`` range spans only ``SMALL`` symbols."""
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if start is None or end is None:
        return False
    if facts is None:
        facts = SymbolResolver().facts_at(loop)
    return symbolic.is_small(end - start, facts)


def step_direction(step: Any, facts: symbolic.Facts) -> int | None:
    """Sign of step: ``1`` if provably nonnegative, ``-1`` if nonpositive, else ``None``."""
    zero = sp.Integer(0)
    if symbolic.holds(symbolic.Relation(symbolic.RelationKind.EQ, sp.sympify(step), zero), facts):
        return None
    if symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, zero, sp.sympify(step)), facts):
        return 1
    if symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, sp.sympify(step), zero), facts):
        return -1
    return None


def last_iteration(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """Last iteration value of the loop iterator."""
    end = loop_analysis.get_loop_end(loop)
    start, step = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_stride(loop)
    if end is None or start is None or step is None or step in (1, -1):
        return end
    if step == 0:
        return None
    return symbolic.simplify(start + symbolic.py_floor(end - start, step) * step)


def whole_container(sdfg: sd.SDFG, inner: memlet.Memlet) -> memlet.Memlet:
    """Dynamic whole-container memlet with WCR for ``inner``."""
    outer = memlet.Memlet.from_array(inner.data, sdfg.arrays[inner.data], wcr=inner.wcr)
    outer.wcr_nonatomic = inner.wcr_nonatomic
    outer.dynamic = True
    return outer


class LoopLift:
    """Probe/rewrite of one loop without transformation machinery."""

    #: The loop probed and rewritten.
    loop: LoopRegion | None = None
    #: Shared analysis supplied by a pass probing many loops (:class:`LiftContext`).
    lift_context: "LiftContext | None" = None
    #: The resolver probes of one pass share; unset on a plain match.
    symbol_resolver: "SymbolResolver | None" = None
    #: Arrays the caller vouches for (a contract), whose conflicts are waived.
    contract_arrays: frozenset = frozenset()
    #: Arrays whose reads the caller vouches never collide with another iteration's write.
    contract_reads: frozenset = frozenset()
    #: Containers made iteration-private by the caller; analysis ignores them.
    assume_private: frozenset = frozenset()
    #: Containers whose read-modify-writes the caller turns into WCR writes before lifting.
    assume_wcr: frozenset = frozenset()
    #: Symbol closed forms ``{name: expression}`` used by every check; body assignments are ignored.
    closed_forms: dict[str, Any] | None = None
    #: Probe without the pinned-sequential check (caller asks whether loop would parallelize).
    ignore_pin: bool = False
    #: What z3 may assume in this probe's dependence queries, set by ``can_be_applied``.
    solver_facts: SolverFacts | None = None
    #: Why the last probe refused, or ``None`` after an accept.
    last_refusal: LoopRefusal | None = None
    #: Whether the last probe had a Z3-proven pair (canonicalization stats level 3).
    used_solver: bool = False
    #: Leave SMALL-range-only loops sequential; specializations decide whether small maps get threads.
    keep_small_loops_sequential: bool = False
    #: Propagate memlets routed through the new map; callers may propagate the lifted state instead.
    propagate_edges: bool = True
    #: The map entry and state of the last rewrite.
    lifted_entry: nodes.MapEntry | None = None
    lifted_state: SDFGState | None = None

    def probe(self) -> bool:
        """Whether :attr:`loop` lifts as the graph stands; on a refusal, :attr:`last_refusal` says why."""
        return self.can_lift(self.loop.parent_graph, self.loop.sdfg)

    def rewrite(self) -> None:
        """Lift :attr:`loop`, which :meth:`probe` accepted on the current graph."""
        self.lift_in(self.loop.parent_graph, self.loop.sdfg)

    def swept_subset(
        self,
        state: SDFGState | None,
        data: str,
        subset: subsets.Subset | None,
        facts: symbolic.Facts | None = None,
    ) -> subsets.Subset | None:
        """:meth:`iteration_box` of a subset that does not name the loop's own iterator. One that does stays points:
        the guarded solver check wants them, with the inner counters free per side."""
        if subset is None or self.loop.loop_variable in {str(s) for s in subset.free_symbols}:
            return subset
        return self.iteration_box(state, data, subset, facts)

    def iteration_box(
        self,
        state: SDFGState | None,
        data: str,
        subset: subsets.Subset | None,
        facts: symbolic.Facts | None = None,
    ) -> subsets.Subset | None:
        """``subset`` widened over the inner loops of :attr:`loop` that enclose ``state``: all one iteration touches."""
        if subset is None or state is None:
            return subset
        ranges: list[tuple[str, subsets.Range | None]] = []
        region = state.parent_graph
        while region is not None and region is not self.loop:
            if isinstance(region, LoopRegion) and region.loop_variable:
                if facts is None:
                    facts = self.probe_resolver().facts_at(self.loop)
                bounds = [f(region) for f in (loop_analysis.get_init_assignment, loop_analysis.get_loop_end)]
                stride = loop_analysis.get_loop_stride(region)
                known = None not in bounds and stride is not None and step_direction(stride, facts) == 1
                ranges.append((region.loop_variable, subsets.Range([(*bounds, stride)]) if known else None))
            region = region.parent_graph
        if not ranges:
            return subset
        cur = subset
        for _ in range(len(ranges)):
            changed = False
            for name, rng in ranges:
                if rng is None or name not in {str(s) for s in cur.free_symbols}:
                    continue
                cur = propagate_subset(
                    [memlet.Memlet(data=data, subset=cur)], self.loop.sdfg.arrays[data], [name], rng, facts
                ).subset
                changed = True
            if not changed:
                break
        return cur

    def loop_box(self, data: str, subset: subsets.Subset, facts: symbolic.Facts) -> subsets.Subset:
        """``subset`` widened over the range of :attr:`loop`."""
        bounds = [f(self.loop) for f in (loop_analysis.get_init_assignment, loop_analysis.get_loop_end)]
        rng = subsets.Range([(*bounds, loop_analysis.get_loop_stride(self.loop))])
        moved = memlet.Memlet(data=data, subset=subset)
        return propagate_subset([moved], self.loop.sdfg.arrays[data], [self.loop.loop_variable], rng, facts).subset

    def waives(self, name: str, permissive: bool) -> bool:
        """Whether dependence test waives conflicts for ``name`` under probe options."""
        return permissive or name in self.contract_arrays

    def probe_resolver(self) -> SymbolResolver:
        """Resolver for probe facts, shared from pass or fresh."""
        resolver = self.symbol_resolver
        return SymbolResolver() if resolver is None else resolver

    def can_lift(self, graph: ControlFlowRegion, sdfg: SDFG, permissive: bool = False) -> bool:
        """:meth:`probe` of :attr:`loop` in ``graph`` of ``sdfg``."""
        # Share one symbol resolver across the checks of a probe.
        shared = self.symbol_resolver
        if shared is None:
            self.symbol_resolver = SymbolResolver()
        try:
            return self.lift_verdict(graph, sdfg, permissive)
        finally:
            self.symbol_resolver = shared

    def lift_verdict(self, graph: ControlFlowRegion, sdfg: SDFG, permissive: bool) -> bool:
        """:meth:`can_lift` under the probe's resolver."""
        # Exposed so companion passes can distinguish carried dependence from structural refusal.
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

        # A pinned-sequential loop is a deliberate fallback; never parallelize it.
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
        if self.keep_small_loops_sequential and spans_small_symbols(self.loop, facts):
            return refuse(Refusal.SMALL, f"loop range {start}..{end} spans SMALL symbols only")

        # Requires a step of known sign
        if step_direction(step, facts) is None:
            return refuse(Refusal.UNANALYZABLE_RANGE, f"the direction of step {step} is unknown")

        # Loops containing a return, or break/continue of their own, cannot become maps.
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

        # Refuse when range symbols are assigned by the body: they would stay outside the nested SDFG.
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

        # Refuse StructView bodies; skip the per-state scan when SDFG has no StructureView.
        if ctx is None or ctx.invariants.has_structure_views:
            for loop_state in loop_states:
                if any(isinstance(n.desc(sdfg), dt.StructureView) for n in loop_state.data_nodes()):
                    return refuse(Refusal.UNSUPPORTED_BODY, f"loop body contains a StructureView in state {loop_state}")

        # A loop running at most once is trivially DOALL; skip dependence analysis for its body.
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

        if loop_analysis.loop_provably_at_most_one_iteration(self.loop, self.probe_resolver().facts_at(graph)):
            return leaves_nothing_live(
                {k for e in self.loop.all_interstate_edges() for k in e.data.assignments} | {itervar}
            )

        # Topological symbol check is needed only when loop body edges carry assignments.
        facts = None if ctx is None or closed else loop_facts_of(ctx.loop_facts, self.loop)
        # If every earlier check accepted, re-check and return the recorded refusal witness from the current graph.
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

        # Only loop data nodes also live outside the loop matter to the analysis.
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
            # Resolve only the loop's own transients from the prebuilt index.
            other_access_nodes, local_transients = split_loop_containers(sdfg, loop_states, ctx)
        # A loop transient read by an outside header/edge is live outside and must not be privatized.
        if local_transients:
            read_outside = flow_read_outside(sdfg, self.loop, local_transients, ctx)
            local_transients -= read_outside
            other_access_nodes |= read_outside

        # Loop-local transients are exempt (privatized per iteration) only if written before read.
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

        # Compute ``read_and_write_sets`` lazily after cheaper refusals.
        if facts is None:
            _, write_set = self.loop.read_and_write_sets()
        else:
            if facts.read_write is UNCOMPUTED:
                facts.read_write = self.loop.read_and_write_sets()
            _, write_set = facts.read_write

        write_memlets: dict[str, list[memlet.Memlet]] = defaultdict(list)
        # The branch condition each plain write runs under, by ``id`` of its memlet in ``write_memlets``
        write_guards: dict[int, sp.Basic] = {}
        # The state of each write memlet, by identity
        write_states: dict[int, SDFGState] = {}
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
                        # Empty memlets are ordering edges, not reads/writes, and have no subset.
                        # View-defining edges rebind each iteration and carry no dependence; view traffic is analyzed.
                        if not counted_write(sdfg, state, dn, e):
                            continue
                        if id(e) in rmw_writes:
                            accumulated = copy.copy(destination_memlet(e, state, dn, closed_forms))
                            accumulated.wcr = update_wcr(state, e)
                            write_memlets[dn.data].append(accumulated)
                            write_states[id(accumulated)] = state
                            continue
                        # Nested-SDFG bounding box accesses are checked alone.
                        for access in exact_accesses(state, e, self.probe_resolver()) or [None]:
                            exact = None if access is None else access.subset
                            if access is not None and access.wcr is not None:
                                # A reduction combines any iterations; other writes are checked against it.
                                write_memlets[dn.data].append(
                                    memlet.Memlet(
                                        data=dn.data,
                                        subset=self.swept_subset(
                                            state,
                                            dn.data,
                                            in_closed_form(exact, closed_forms),
                                            self.solver_facts.symbols,
                                        ),
                                        wcr=access.wcr,
                                    )
                                )
                                write_states[id(write_memlets[dn.data][-1])] = state
                                continue
                            stored = in_closed_form(
                                e.data.get_dst_subset(e, state) if exact is None else exact, closed_forms
                            )
                            stored = self.swept_subset(state, dn.data, stored, self.solver_facts.symbols)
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
                                stored,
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
                                return refuse(*reason, dn.data, writes=[stored])

                            written = destination_memlet(e, state, dn, closed_forms)
                            if stored is not None and written.dst_subset != stored:
                                written = copy.copy(written)
                                written.dst_subset = stored
                            write_memlets[dn.data].append(written)
                            write_guards[id(written)] = write_guard(state, self.loop, itersym, set())
                            write_states[id(written)] = state

        # Carried reads must be loop-invariant or match the writes' ``a*i+b``; other offsets race across iterations.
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
                        src_subset = self.swept_subset(state, data, src_subset, self.solver_facts.symbols)
                        # Loop-invariant read (no itersym) -- safe, same input every iteration.
                        free = set()
                        for rb, re_, stride in src_subset.ndrange():
                            for expr in (rb, re_):
                                if isinstance(expr, (sp.Basic, symbolic.SymExpr)):
                                    free |= set(as_basic(expr).free_symbols)
                        if itersym not in free:
                            continue
                        # An itersym-dependent read must match the writes' ``a*i+b`` or it is a carried dependence.
                        ranges = None if ctx is None else ctx.invariants.check_range
                        boxes = None if ctx is None else ctx.invariants.smt_disjoint_boxes
                        if (
                            not _check_range(src_subset, a, itersym, b, step, memo=ranges)
                            and not self.waives(data, permissive)
                            and data not in self.contract_reads
                            # The element a write of this iteration stores, which no other iteration's write meets
                            and not any(src_subset == m.subset and m.wcr is None for m in write_memlets[data])
                            # A non-affine read no other iteration's write reaches (e.g. bitonic comparator pairs).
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

        # Two affine writes can collide across iterations; allow only if some dimension is provably disjoint.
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
            # WCR writes commute only under one operator.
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
            # A WCR write also races a plain write across iterations.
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
                        # Empty memlets order work and are not reads.
                        if e.data is None or e.data.is_empty() or id(e) in rmw_reads:
                            continue

                        if stays_in_container(state, e, data):
                            continue

                        # Container read and written: only safe if locations cannot race.
                        for src_subset in read_subsets(state, e, closed_forms, self.probe_resolver()):
                            src_subset = self.swept_subset(state, data, src_subset, self.solver_facts.symbols)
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
                                write_states,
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
                    sdfg,
                    None,
                    None,
                    itersym,
                    itervar,
                    start,
                    end,
                    step,
                    write_memlets,
                    mmlt,
                    mmlt.subset,
                    varying,
                    write_states=write_states,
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
        """Refusal witness re-validated against the current graph, or ``None`` if still valid."""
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
        # Only states in the access index can hold ``name``; other states defer to full analysis.
        varying = loop_varying_symbols(self.loop)
        writes: list[memlet.Memlet] = []
        write_states: dict[int, SDFGState] = {}
        holders = set(ctx.access_states.get(name, ()))
        accesses = [(st, dn) for st in loop_states if st in holders for dn in st.data_nodes() if dn.data == name]
        for st, dn in accesses:
            for w in st.in_edges(dn):
                if not counted_write(sdfg, st, dn, w):
                    continue
                stored = self.swept_subset(
                    st,
                    name,
                    in_closed_form(w.data.get_dst_subset(w, st), self.closed_forms),
                    self.solver_facts.symbols,
                )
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
                    self.closed_forms,
                    lift=self,
                    exact=stored,
                )
                if reason is not None:
                    return reason
                written = destination_memlet(w, st, dn, self.closed_forms)
                if stored is not None and written.dst_subset != stored:
                    written = copy.copy(written)
                    written.dst_subset = stored
                writes.append(written)
                write_states[id(written)] = st
        if kind == "write" or not writes:
            return None
        for st, dn in accesses:
            for e in st.out_edges(dn):
                if e.data is None or e.data.is_empty() or stays_in_container(st, e, name):
                    continue
                src_subset = e.data.get_src_subset(e, st)
                if not self.test_read_memlet(
                    sdfg,
                    st,
                    e,
                    itersym,
                    itervar,
                    start,
                    end,
                    step,
                    {name: writes},
                    e.data,
                    src_subset,
                    varying,
                    write_states=write_states,
                ):
                    return (
                        Refusal.CARRIED_DEPENDENCE,
                        f"read-after-write conflict on {name} within the loop body - src_subset={src_subset}",
                    )
        return None

    def carried_witness(self, sdfg: SDFG, name: str, loop_states: OrderedSet, ctx: "LiftContext") -> bool:
        """Whether the probe still analyzes loop-local transient ``name``."""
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
        write_states: dict[int, SDFGState] | None = None,
    ):
        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])
        lift_ctx = self.lift_context
        ranges = None if lift_ctx is None else lift_ctx.invariants.check_range
        data = mmlt.data
        # Use loop facts, not facts holding only at the read site.
        facts = self.probe_resolver().facts_at(self.loop)
        src_subset = self.swept_subset(state, data, src_subset, facts)

        if not _check_range(src_subset, a, itersym, b, step, memo=ranges):
            # An itersym read must move with the iteration (``a*i+b``); invariant reads conflict only on overlap.
            if itersym in src_subset.free_symbols:
                return False

        # Always use the source data container for the memlet test
        if state is not None and edge is not None:
            mmlt = memlet_in_closed_form(align_memlet(state, edge, dst=False), self.closed_forms)
            data = mmlt.data
            swept = self.swept_subset(state, data, mmlt.subset, facts)
            if swept is not None and swept is not mmlt.subset:
                mmlt = copy.copy(mmlt)
                mmlt.subset = swept

        # Propagated read over the whole loop, built lazily for last-resort overlap checks.
        pread = None
        for candidate in write_memlets[data]:
            # Simple case: read and write are in the same subset
            read = src_subset
            # One-sided copy memlets store their subset in ``.subset`` with ``.dst_subset`` None.
            write = candidate.dst_subset if candidate.dst_subset is not None else candidate.subset
            # A WCR write is read-modify-write; exempt only if loop never reads accumulator back.
            if (
                candidate.wcr is not None
                and not _check_range(write, a, itersym, b, step, memo=ranges)
                and subsets.intersects(read, write, facts) is not symbolic.Truth.FALSE
            ):
                return False
            if read == write:
                continue
            # Step-aware per-dimension disjointness avoids false RAW aliases better than propagate+intersect.
            if _read_write_dims_disjoint(read, write, itersym, step, start, varying):
                continue
            # Same injective index read and write forces collisions into one iteration (safe in map body).
            if _read_write_same_iteration(read, write, itersym, varying):
                continue
            # Whole-subset collision can prove distance 0; body order makes intra-iteration overlap safe.
            if _collision_forces_same_iteration(read, write, itersym, varying):
                continue
            # Range form of the collision certificate for triangular/mirrored reads and writes.
            ctx = self.lift_context
            boxes = None if ctx is None else ctx.invariants.smt_disjoint_boxes
            with canon_stats.timed("z3", self.loop):
                disjoint = smt_proves_disjoint_boxes(
                    read, write, itersym, start, end, step, varying, boxes, self.solver_facts
                )
            if disjoint:
                self.used_solver = True
                continue
            # SMT fallback: only proven no-alias admits a pair; WAR is not enough without snapshotting.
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
            # From here on, over all one iteration touches: an inner counter differs between the two sides
            read = self.iteration_box(state, data, read, facts)
            write = self.iteration_box((write_states or {}).get(id(candidate)), data, write, facts)
            read_names, write_names = ({str(s) for s in box.free_symbols} for box in (read, write))
            if read_names & write_names & (varying - {itervar}):
                return False
            indices = set(_dependent_indices(itervar, read)) | set(_dependent_indices(itervar, write))
            if not indices:
                indices = set(range(len(read)))
            if _sanitize_by_index(indices, read) == _sanitize_by_index(indices, write):
                continue
            # Propagated read does not overlap with propagated write
            if pread is None:
                pread = self.loop_box(data, read, facts)
            t_pread = _sanitize_by_index(indices, pread)
            pwrite = _sanitize_by_index(indices, self.loop_box(data, write, facts))
            if subsets.intersects(t_pread, pwrite, facts) is symbolic.Truth.FALSE:
                continue
            return False

        return True

    def _is_array_thread_local(self, name: str, itervar: str, sdfg: SDFG, states: list[SDFGState]) -> bool:
        """Whether array shape/strides depend on the loop iterator (thread-local)."""

        desc = sdfg.arrays[name]
        if not isinstance(desc, dt.Array):
            # Scalars are always thread-local.
            return True
        if itervar in (str(s) for s in desc.free_symbols):
            # If the shape or strides of the array depend on the iteration variable, then the array is thread-local.
            return True
        # Shared only if every access stays in its own iteration's slot; merely naming the iterator can still race.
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
        # Precomputed per-SDFG analysis from a pass's :class:`LiftContext`, if supplied.
        lift_ctx: LiftContext | None = self.lift_context

        canon_stats.lifted(self.loop, self.used_solver)

        # Obtain loop information
        itervar = self.loop.loop_variable
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        step = loop_analysis.get_loop_stride(self.loop)
        # Facts derived for this loop on the current graph (fresh resolver on plain match).
        negative_step = step_direction(step, self.probe_resolver().facts_at(self.loop)) == -1

        nsdfg = None

        # Nest loop-body states
        states = OrderedSet(self.loop.states())
        # Find read/write sets
        read_set, write_set = set(), set()
        for state in self.loop.states():
            # A container that only orders is in neither set, so the nest would not get it: hand its order on instead
            for node in state.data_nodes():
                if all(edge.data.is_empty() for edge in state.all_edges(node)):
                    state.remove_node(node)
            rset, wset = state.read_and_write_sets()
            read_set |= rset
            write_set |= wset
            # Include arrays read only by memlet subsets; no access node names them and the nest would lose them.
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

        # Include headers of nested loops and conditionals at every depth so their container reads are mapped.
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
        # Constant arrays are copied into nested SDFGs, never connectors; connector-bound constants stay arguments.
        constant_set = {name for name in rw_set if name in sdfg.constants_prop and sdfg.arrays[name].transient}
        unique_set = set()
        filled: set[str] = set()
        # Those the loop may read where it stores nothing: the private copy starts from what the fill left.
        seeded: set[str] = set()
        outside_reads: set[str] | None = None
        for name in rw_set - constant_set:
            if not sdfg.arrays[name].transient:
                continue
            # Do not privatize a loop container read by an outside header or interstate edge.
            if lift_ctx is not None:
                if flow_read_outside(sdfg, self.loop, {name}, lift_ctx):
                    continue
            else:
                if outside_reads is None:
                    outside_reads = control_flow_reads_outside(sdfg, self.loop)
                if name in outside_reads:
                    continue
            if lift_ctx is not None:
                # Answer the outside-access question from the prebuilt index instead of rescanning states.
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
            # Written outside but never read there: copy into nest if every iteration writes before it reads.
            if outside and not found:
                kept: set[str] = set()
                found = bool(carried_local_transients(self.loop, {name}, lift_ctx, from_outside=kept))
                if not found:
                    filled.add(name)
                    seeded |= kept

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

        # Keep connector order deterministic (sorted), so enclosing map IN_n/OUT_n numbering is stable.
        read_set = OrderedSet(sorted(read_set))
        write_set = OrderedSet(sorted(write_set))

        # Create NestedSDFG for loop contents and gather symbols defined inside it.
        fsymbols = set(lift_ctx.sdfg_free_symbols) if lift_ctx is not None else set(sdfg.free_symbols)
        # Only declarations of symbols assigned on the loop's edges can become free after lift.
        loop_defined: set[str] = set()
        for region in self.loop.all_control_flow_regions(recursive=True):
            for e in region.edges():
                loop_defined |= e.data.assignments.keys()
        freed = loop_defined & sdfg.symbols.keys()
        frees_nothing = not freed
        # Without a context, the loop's edges hold the only definitions of freed symbols; recheck uses witness.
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
        # Keep parent-declared types for symbols the body assigns instead of inferring from assigned expressions.
        for e in self.loop.all_interstate_edges():
            nsymbols.update({s: sdfg.symbols[s] for s in e.data.assignments.keys() if s in sdfg.symbols})

        # Add NestedSDFG arrays
        for name in read_set.union(write_set):
            if "." in name:
                root_data_name = name.split(".")[0]
                name = root_data_name
            nsdfg.arrays[name] = copy.deepcopy(sdfg.arrays[name])
            nsdfg.arrays[name].transient = False
        for name in sorted(unique_set | view_set | constant_set):
            if "." in name:
                root_data_name = name.split(".")[0]
                name = root_data_name
            nsdfg.arrays[name] = copy.deepcopy(sdfg.arrays[name])

        # The outside value enters through its own connector and is copied ahead of the body.
        outside_value: dict[str, str] = {}
        if seeded := sorted(seeded & unique_set):
            seed = nsdfg.add_state_before(nsdfg.start_block, "outside_value", is_start_block=True)
            for name in seeded:
                desc = copy.deepcopy(sdfg.arrays[name])
                desc.transient = False
                outside_value[name] = nsdfg.add_datadesc(f"{name}_outside", desc, find_new_name=True)
                seed.add_nedge(
                    seed.add_read(outside_value[name]), seed.add_write(name), memlet.Memlet.from_array(name, desc)
                )

        # Relaxed fill copies go to per-iteration heap, not pinned thread stack.
        if any(name in filled and problem_sized(sdfg, name) for name in unique_set):
            for name in unique_set:
                if type(nsdfg.arrays.get(name)) is dt.Array and problem_sized(sdfg, name):
                    nsdfg.arrays[name].storage = dtypes.StorageType.CPU_Heap
                    nsdfg.arrays[name].lifetime = dtypes.AllocationLifetime.State
            # The outside buffer the copies start from is as large as they are.
            for name in outside_value:
                if problem_sized(sdfg, name) and sdfg.arrays[name].storage is dtypes.StorageType.Default:
                    sdfg.arrays[name].storage = dtypes.StorageType.CPU_Heap

        # Add NestedSDFG node
        for sym, dtype in nsymbols.items():
            nsdfg.add_symbol(sym, dtype)
        declare_lifted_symbols(nsdfg, sdfg, self.loop, lift_ctx)
        read_set, write_set = dict.fromkeys(sorted(read_set)), dict.fromkeys(sorted(write_set))
        visible = None
        if self.loop.loop_variable in nsdfg.free_symbols and self.loop.loop_variable not in nsdfg.symbols:
            # Several loops bind the iterator, so its type is the one inside this loop
            visible = body.defined_symbols()
            visible.update(self.loop.new_symbols(visible))
        cnode = body.add_nested_sdfg(
            nsdfg, dict.fromkeys([*read_set, *outside_value.values()]), write_set, defined_symbols=visible
        )
        if sdfg.parent:
            # Only what the loop body uses: a mapped symbol it never reads is an unused mapping
            used = nsdfg.free_symbols
            for s in sdfg.parent_nsdfg_node.symbol_mapping.keys():
                if s in used and s not in cnode.symbol_mapping:
                    cnode.symbol_mapping[s] = symbolic.pystr_to_symbolic(s)
                    nsdfg.add_symbol(s, sdfg.symbols[s])
        for name in read_set:
            r = body.add_read(name)
            body.add_edge(r, None, cnode, name, memlet.Memlet.from_array(name, sdfg.arrays[name]))
        for name, connector in outside_value.items():
            r = body.add_read(name)
            body.add_edge(r, None, cnode, connector, memlet.Memlet.from_array(name, sdfg.arrays[name]))
        for name in write_set:
            w = body.add_write(name)
            body.add_edge(cnode, name, w, None, memlet.Memlet.from_array(name, sdfg.arrays[name]))

        # Fix SDFG symbols; skip the whole-SDFG walk when the loop declared nothing.
        freed_known = freed_known and not freed & nsdfg.free_symbols
        if not frees_nothing and not freed_known:
            for sym in sdfg.free_symbols - fsymbols:
                if sym in sdfg.symbols:
                    sdfg.remove_symbol(sym)

        # Keep nested-edge-assigned symbols off ``symbol_mapping`` so they stay internal.
        internally_defined = set()
        for e in nsdfg.all_interstate_edges():
            internally_defined.update(e.data.assignments.keys())

        # Add free symbols from nested arrays' shapes/strides/offsets to the node's symbol mapping.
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

        # Self-map leftover free symbols not fixed by ``add_nested_sdfg`` after registrations.
        nconnectors = cnode.in_connectors.keys() | cnode.out_connectors.keys()
        for sym in sorted(nsdfg.free_symbols):
            if sym in nconnectors or sym in cnode.symbol_mapping:
                continue
            cnode.symbol_mapping[sym] = symbolic.pystr_to_symbolic(sym)
            if sym not in nsdfg.symbols and sym in sdfg.symbols:
                nsdfg.add_symbol(sym, sdfg.symbols[sym])

        if negative_step:
            # Negative step: flip start/end so the map counts upward from its lower bound.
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

        # Handle direct source-sink access-node edges later via a tasklet; preserve list order for determinism.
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

        # Reroute memlets through map entry/exit, propagating each at the map's facts with one resolver.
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
                # Generic names must avoid connectors this pass did not choose.
                tname, _ = sdfg.add_transient(
                    sdutil.find_new_name_avoiding_connectors(sdfg, "tmp"),
                    e.data.src_subset.size(),
                    desc.dtype,
                    desc.storage,
                )
                t = body.add_access(tname)
                src_conn, dst_conn = None, None
            # Use endpoints from ``e``, not the leftover loop variables.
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

        # Remove symbols this lift turned free; snapshot once as ``remove_symbol`` moves no uses.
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
        # A declaration alone can make a symbol free; removing it can un-free it.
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
        # With a context only the lifted body can name these removed-local containers; remove_data rescans if needed.
        body_data = None if lift_ctx is None else {n.data for n in body.data_nodes()}
        for name in unique_set - filled:
            if name in sdfg.arrays:
                sdfg.remove_data(name, validate=body_data is None or name in body_data)
                internalized.add(name)
        if lift_ctx is not None:
            lift_ctx.internalized_data = internalized
            if internalized or direct_edges:
                lift_ctx.extent_names = None
                lift_ctx.facts = None
            if view_assignments:
                lift_ctx.assigning_edges = None
            if lift_ctx.scope_bound is not None:
                lift_ctx.scope_bound.add(itervar)

        # Hand post-lift free symbols to next context; skip if local arrays were removed.
        if lift_ctx is not None and (frees_nothing or freed_known or not unique_set):
            lift_ctx.post_lift_free_symbols = post_free_symbols

        # Nested SDFGs of the tree via ``all_nodes_recursive`` without scanning dataflow nodes.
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
class LoopToMap(LoopLift, xf.MultiStateTransformation):
    """Loop-to-map transformation."""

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
        if permissive:
            return self.can_lift(graph, sdfg, permissive)
        # avoid an import cycle
        from dace.transformation.passes.parallelization.parallelize_loops import probe

        # The question ParallelizeLoops asks, with its proof of stores the plain dependence test cannot separate
        return probe(self, self.loop, [])

    def apply(self, graph: ControlFlowRegion, sdfg: sd.SDFG):
        self.lift_in(graph, sdfg)
