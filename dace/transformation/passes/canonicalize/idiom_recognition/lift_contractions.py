# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lift contraction nests to library nodes, one family row at a time.

A loop or map nest computing ``C[out] (+)= prod(A_k[idx_k])`` over summed indices becomes one library node;
each row below is one property of that contraction (a predicate in
:mod:`dace.transformation.passes.canonicalize.idiom_recognition.contraction`).
The rewrite is one function over the row; a new kernel adds a row, never a pass.

| Row | Property | Emits |
|---|---|---|
| PERMUTATION | ``is_permutation``: one operand, a permuted index, no sum | ``Transpose`` / ``TensorTranspose`` |
| RANK_K_UPDATE | ``match_rank_k``: ``C += A A^T`` (syrk) or ``C += A B^T + B A^T`` (syr2k) into a triangle | ``Syrk`` / ``Syr2k`` |
| SYMMETRIC_OPERAND | ``match_symm``: exactly one square operand (the symmetric one) | ``Symm`` |
| FUSED_GEMV | elementwise producer feeding one operand: a matrix-vector product over a private elementwise matrix | an init map and a WCR accumulation map, for fusion with the producer |
| NESTED_LIBNODE | ``library_contraction``: nest around one contraction library node, index maps composed | ``Einsum`` |
| SCALAR_CONTRACTION | ``scalar_specs``: a tasklet-bodied nest (summands, prepared operands included), plus fused map products after fusion | ``Einsum`` (one per summand) / ``Transpose`` |
| GATHERED_PRODUCTS | guarded gathered ``MatMul``/``Gemm`` products in a compaction nest (GPU site only) | one ``BatchedMatMul`` over the gathered pairs |
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy
import sympy
from ordered_set import OrderedSet
from sympy.core.function import AppliedUndef

import dace
from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils
from dace.libraries.blas.nodes.batched_matmul import BATCH_INDEX, BatchedMatMul
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.blas.nodes.symm import Symm
from dace.libraries.blas.nodes.syr2k import Syr2k
from dace.libraries.blas.nodes.syrk import Syrk
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.facts_analysis import FactsAnalysis
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    is_written,
)
from dace.sdfg.utils import value_edges
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops
from dace.transformation.passes.canonicalize.annotate_loop_kinds import CONTRACTION_TYPES
from dace.transformation.passes.canonicalize.dependences import copied_side
from dace.transformation.passes.canonicalize.guard_values import scalar_loads
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops, index_loops
from dace.transformation.passes.canonicalize.idiom_recognition.contraction import (
    PART_CODES,
    Contraction,
    EinsumSpec,
    TransposeSpec,
    library_contraction,
    match_copy_chain,
    match_loop_nest,
    may_hold_map_contraction,
    nest_of_map,
    scalar_specs,
    widened,
)
from dace.transformation.passes.canonicalize.loop_iteration_value import (
    AxisKind,
    Domain,
    Refused,
    Scale,
    Summary,
    adjacent_scale,
    canonical,
    leaf,
    leaves,
    loop_range,
    own_indices,
    perfect_nest,
    plain,
    read_array,
    replace_loop_with_state,
    same,
    scale_of,
    shape_is,
    splice_blas_update,
    summarize,
    times,
    transients_dead_outside,
    unit_stride,
)
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import with_wcr
from dace.transformation.passes.canonicalize.zero_prior import fold_zero_beta, fold_zero_store, zero_before_scope
from dace.transformation.passes.scalar_fission import edge_subset
from dace.transformation.transformation import explicit_cf_compatible
from dace.utils import find_new_name

if TYPE_CHECKING:
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import NestLevel


def const_pos_int(value: symbolic.SymbolicType) -> int | None:
    """``value`` as a positive Python ``int`` if constant, else ``None``."""
    s = symbolic.simplify(symbolic.pystr_to_symbolic(str(as_basic(value))))
    return int(as_expr(s)) if as_basic(s).is_Integer and int(as_expr(s)) > 0 else None


def extract_permutation_copy(state: SDFGState) -> tuple[str, str, subsets.Subset, subsets.Subset] | None:
    """Match a pure copy chain from one ``d``-D array to a DISTINCT one, both at a single point."""
    m = match_copy_chain(state)
    if m is None:
        return None
    src, sink, read_subset, write_subset = m
    if src.data == sink.data:
        return None  # in-place -- LiftSymmetrize's domain
    if read_subset is None or write_subset is None:
        return None
    return src.data, sink.data, read_subset, write_subset


def axis_affine(
    idx: symbolic.SymbolicType, loop_var_syms: Sequence[sympy.Symbol]
) -> tuple[sympy.Symbol, int, symbolic.SymbolicType] | None:
    """Classify a single-point index expression ``idx``."""
    # Equalized first: membership, diff and the subtraction below all go through symbol IDENTITY, and the loop variable
    # reaches here as a different instance than the one inside idx.
    idx, *loop_var_syms = symbolic.equalize_symbols_across(idx, *loop_var_syms)
    used = [v for v in loop_var_syms if v in idx.free_symbols]
    if len(used) != 1:
        return None
    v = used[0]
    coeff = symbolic.simplify(sympy.diff(idx, v))
    off = symbolic.simplify(idx - coeff * v)
    if not (as_basic(coeff).is_Integer and int(as_expr(coeff)) > 0):
        return None
    if any(lv in as_basic(off).free_symbols for lv in loop_var_syms):
        return None
    return v, int(as_expr(coeff)), off


def classify_side(
    subset: subsets.Subset, loop_var_syms: Sequence[sympy.Symbol], ndims: int
) -> tuple[dict[sympy.Symbol, int], dict[sympy.Symbol, int], dict[sympy.Symbol, symbolic.SymbolicType]] | None:
    """Match every axis of ``subset`` (a point subset of ``ndims`` axes) to one loop variable."""
    ndr = list(subset.ndrange())
    if len(ndr) != ndims:
        return None
    axis_of_var: dict[sympy.Symbol, int] = {}
    coeff_of_var: dict[sympy.Symbol, int] = {}
    off_of_var: dict[sympy.Symbol, symbolic.SymbolicType] = {}
    for axis, (lo, hi, st) in enumerate(ndr):
        if symbolic.simplify(lo - hi) != 0 or symbolic.simplify(st - 1) != 0:
            return None  # not a single point
        res = axis_affine(symbolic.pystr_to_symbolic(str(lo)), loop_var_syms)
        if res is None:
            return None
        v, coeff, off = res
        if v in axis_of_var:
            return None  # variable used on two axes -- not a bijection
        axis_of_var[v] = axis
        coeff_of_var[v] = coeff
        off_of_var[v] = off
    if set(axis_of_var) != set(loop_var_syms):
        return None
    return axis_of_var, coeff_of_var, off_of_var


def unit_step(subset: subsets.Subset | None) -> bool:
    """Whether ``subset`` steps by one on every dimension (the row's whole-row and whole-column accesses)."""
    return isinstance(subset, subsets.Range) and all(bounds[2] == 1 for bounds in subset.ranges)


def offset_expr(subset: subsets.Range, params: list[str]) -> str:
    """``subset`` indexed by ``params`` along its non-unit dimensions, its begin elsewhere."""
    idx, it = [], iter(params)
    for bounds, size in zip(subset.ranges, subset.size()):
        idx.append(f"{bounds[0]} + {next(it)}" if size != 1 else str(bounds[0]))
    return ", ".join(idx)


def map_private_transient(
    sdfg: dace.SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet], access_count: dict[str, int]
) -> bool:
    """Whether ``edge`` reads the only access node of a transient array, written by one map and read once."""
    src = edge.src
    if not isinstance(src, nodes.AccessNode):
        return False
    desc = sdfg.arrays.get(edge.data.data)
    return (
        isinstance(desc, data.Array)
        and not isinstance(desc, data.View)
        and desc.transient
        and access_count.get(src.data, 0) == 1
        and state.out_degree(src) == 1
        and state.in_degree(src) == 1
        and isinstance(state.in_edges(src)[0].src, nodes.MapExit)
    )


def touched_elsewhere(
    sdfg: dace.SDFG, state: SDFGState, out_node: nodes.AccessNode, out_subset: subsets.Subset
) -> bool:
    """Whether another access node of ``out_node``'s container in ``state`` may touch ``out_subset``."""
    name = out_node.data
    return any(
        n.data == name
        and n is not out_node
        and any(
            subsets.intersects(copied_side(edge_subset(state, e, n), n, state), out_subset, sdfg.facts())
            is not symbolic.Truth.FALSE
            for e in state.all_edges(n)
            if not e.data.is_empty()
        )
        for n in state.data_nodes()
    )


class Plan:
    """Everything needed to emit the transpose libnode for a matched nest."""

    def __init__(
        self,
        in_array: str,
        out_array: str,
        axes: list[int],
        read_range: subsets.Range,
        write_range: subsets.Range,
    ) -> None:
        self.in_array = in_array
        self.out_array = out_array
        self.axes = axes
        self.read_range = read_range
        self.write_range = write_range


class RankKMatch(NamedTuple):
    """Operands, coefficients and orientation of a recognized rank-k / rank-2k nest."""

    c: str
    a: str
    b: str | None  #: ``None`` for syrk
    alpha: Scale
    beta: Scale | None  #: ``None``: the prior ``C`` is dropped (``beta = 0``)
    uplo: str
    trans: str


def triangle(summary: Summary) -> tuple[str, sympy.Expr, sympy.Expr] | None:
    """``(uplo, r, j)`` when the iteration stores exactly one row triangle of a square ``C``: ``C[r, 0:r+1]`` is
    ``'L'``, ``C[r, r:N]`` is ``'U'``; ``r`` is the row the iteration owns, ``j`` the query symbol of the column."""
    if len(summary.domains) != 1 or len(summary.domains[0].axes) != 2:
        return None
    (domain,) = summary.domains
    row, col = domain.axes
    if row.kind is not AxisKind.FIXED or col.kind is not AxisKind.RANGE:
        return None
    n = summary.extent
    for own in own_indices(summary):
        r = own.index
        if not same(row.lo, r):
            continue
        if same(col.lo, 0) and same(col.hi, r):
            return "L", r, domain.index[1]
        if same(col.lo, r) and same(col.hi, n - 1):
            return "U", r, domain.index[1]
    return None


class Pairing(NamedTuple):
    """One term ``alpha * Sum_k row[r, k] * col[j, k]`` (``[k, r]`` / ``[k, j]`` for ``trans='T'``)."""

    alpha: Scale
    row: str
    col: str
    extent: sympy.Expr
    trans: str


def pairing(sdfg: dace.SDFG, term: sympy.Expr, r: sympy.Expr, j: sympy.Expr) -> Pairing | None:
    factors = sympy.Mul.make_args(term)
    sums = [f for f in factors if isinstance(f, sympy.Sum)]
    alpha = scale_of(sdfg, sympy.Mul(*(f for f in factors if not isinstance(f, sympy.Sum))))
    if len(sums) != 1 or alpha is None:
        return None
    (k, lo, hi), inner = sums[0].limits[0], sympy.Mul.make_args(sums[0].function)
    if not same(lo, 0) or hi.has(*r.free_symbols) or hi.has(j) or len(inner) != 2:
        return None
    if not all(isinstance(read, AppliedUndef) and len(read.args) == 2 for read in inner):
        return None
    for trans, (outer_axis, k_axis) in (("N", (0, 1)), ("T", (1, 0))):
        if not all(read.args[k_axis] == k for read in inner):
            continue
        rows = [read for read in inner if same(read.args[outer_axis], r)]
        cols = [read for read in inner if read.args[outer_axis] == j]
        if len(rows) == 1 and len(cols) == 1:
            return Pairing(alpha, read_array(rows[0]), read_array(cols[0]), hi + 1, trans)
    return None


def rank_k_operands(terms: list[Pairing]) -> list[str] | None:
    """The operand of ``A A^T`` or the two of ``A B^T + B A^T``, when every term shares one scale, transpose and
    inner extent; ``None`` otherwise."""
    first = terms[0]
    if any(t.alpha != first.alpha or t.trans != first.trans or not same(t.extent, first.extent) for t in terms):
        return None
    pairs = sorted((t.row, t.col) for t in terms)
    if len(pairs) == 1 and pairs[0][0] == pairs[0][1]:
        return [pairs[0][0]]
    if len(pairs) == 2 and pairs[0] == pairs[1][::-1] and pairs[0][0] != pairs[0][1]:
        return list(pairs[0])
    return None


def reduction_outside(sdfg: dace.SDFG, loop: LoopRegion) -> tuple[Summary, sympy.Expr] | None:
    """``for k: <one triangle nest adding a term of k to C>``: the inner nest's summary and its value summed over ``k``."""
    body = loop.nodes()
    if len(body) != 1 or not isinstance(body[0], LoopRegion) or not unit_stride(loop):
        return None
    lo, hi = loop_range(loop, {})
    try:
        inner = summarize(sdfg, body[0])
    except Refused:
        return None
    shape = triangle(inner)
    k = sympy.Symbol(loop.loop_variable)
    if not same(lo, 0) or shape is None or inner.extent.has(k) or k in inner.written:
        return None
    uplo, r, j = shape
    prior = leaf(inner.output, (r, j))
    value = canonical(inner.domains[0].value)
    term = sympy.expand(value - prior)
    if value.coeff(prior) != 1 or any(read_array(read) == inner.output for read in leaves(term)):
        return None
    return inner, canonical(prior + sympy.Sum(term, (k, 0, hi)))


def match_rank_k(sdfg: dace.SDFG, loop: LoopRegion) -> RankKMatch | None:
    try:
        summary = summarize(sdfg, loop)
        value = canonical(summary.domains[0].value) if summary.domains else None
    except Refused:
        found = reduction_outside(sdfg, loop)
        if found is None:
            return None
        summary, value = found
    shape = triangle(summary)
    c, n = summary.output, summary.extent
    if shape is None or not shape_is(sdfg, c, n, n):
        return None
    uplo, r, j = shape
    prior = leaf(c, (r, j))
    beta_factor = value.coeff(prior)
    beta = None if beta_factor == 0 else scale_of(sdfg, beta_factor)
    if beta_factor != 0 and beta is None:
        return None
    update = sympy.expand(value - beta_factor * prior)
    if any(read_array(read) == c for read in leaves(update)):
        return None
    terms = [pairing(sdfg, t, r, j) for t in sympy.Add.make_args(update)]
    if not terms or any(t is None for t in terms):
        return None
    first = terms[0]
    operands = rank_k_operands(terms)
    if operands is None:
        return None
    extent = (n, first.extent) if first.trans == "N" else (first.extent, n)
    if c in operands or not all(shape_is(sdfg, name, *extent) for name in operands):
        return None
    runtime = [s.name for s in (first.alpha, beta) if s is not None and s.name is not None]
    if any(name in summary.written for name in (*operands, *runtime)):
        return None
    if not transients_dead_outside(sdfg, loop, summary):
        return None
    return RankKMatch(c, operands[0], operands[1] if len(operands) == 2 else None, first.alpha, beta, uplo, first.trans)


def stored_triangle(summary: Summary) -> tuple[str, sympy.Expr] | None:
    """The triangle and extent ``summary`` stores, comparable across two loops."""
    shape = triangle(summary)
    return None if shape is None else (shape[0], summary.extent)


def fold_scales(parent: ControlFlowRegion, loop: LoopRegion, match: RankKMatch) -> RankKMatch:
    """``match`` with the scale loops of its triangle next to ``loop`` folded in: one before it multiplies ``beta``,
    one after it ``alpha`` and ``beta``. Each folded loop becomes an empty state."""
    sdfg = parent.sdfg
    key = (match.uplo, plain(sdfg.arrays[match.c].shape[0]))
    before = adjacent_scale(sdfg, parent, loop, match.c, stored_triangle, key, after=False)
    if before is not None and match.beta is not None:
        beta = times(match.beta, before[1])
        if beta is not None:
            replace_loop_with_state(parent, before[0], before[0].label + "_folded")
            match = match._replace(beta=beta)
    after = adjacent_scale(sdfg, parent, loop, match.c, stored_triangle, key, after=True)
    if after is not None:
        alpha = times(match.alpha, after[1])
        beta = None if match.beta is None else times(match.beta, after[1])
        if alpha is not None and (match.beta is None or beta is not None):
            replace_loop_with_state(parent, after[0], after[0].label + "_folded")
            match = match._replace(alpha=alpha, beta=beta)
    return match


def replace_rank_k(parent: ControlFlowRegion, loop: LoopRegion, match: RankKMatch) -> None:
    node_class, suffix = (Syrk, "_syrk") if match.b is None else (Syr2k, "_syr2k")
    operands = {"_A": match.a} if match.b is None else {"_A": match.a, "_B": match.b}
    node = node_class(loop.label + suffix, uplo=match.uplo == "U", transA=match.trans == "T")
    splice_blas_update(parent, loop, node, operands, match.c, match.alpha, match.beta)


class SymmMatch(NamedTuple):
    """Operands, coefficients and orientation of a recognized ``symm`` nest."""

    c: str
    a: str
    b: str
    alpha: Scale
    beta: Scale | None  #: ``None``: the prior ``C`` is dropped (``beta = 0``)
    side: str
    uplo: str
    folded: LoopRegion | None = None  #: the second loop of a split nest, spliced out with the first


class Layout(NamedTuple):
    """Where the iteration's two domains sit: the axis of ``C`` the iteration owns, its index ``r``, and the side
    ``O`` of ``r`` the scatter covers."""

    axis: int  #: ``0`` for side L (rows), ``1`` for side R (columns)
    r: sympy.Expr
    rising: bool
    below: bool  #: ``O = 0 .. r-1``, else ``r+1 .. extent-1``
    own: Domain
    others: Domain


def layout(summary: Summary, axis: int, cross: sympy.Expr) -> Layout | None:
    """The two domains of a nest that owns index ``r`` on ``axis`` of ``C``, each spanning the other axis
    ``0 .. cross - 1``."""
    if len(summary.domains) != 2 or any(len(d.axes) != 2 for d in summary.domains):
        return None
    n = summary.extent
    for r, rising in own_indices(summary):
        own = others = None
        below = False
        for domain in summary.domains:
            mine, span = domain.axes[axis], domain.axes[1 - axis]
            if span.kind is not AxisKind.RANGE or not (same(span.lo, 0) and same(span.hi, cross - 1)):
                return None
            if mine.kind is AxisKind.FIXED and same(mine.lo, r):
                own = domain
            elif mine.kind is AxisKind.RANGE and same(mine.lo, 0) and same(mine.hi, r - 1):
                others, below = domain, True
            elif mine.kind is AxisKind.RANGE and same(mine.lo, r + 1) and same(mine.hi, n - 1):
                others, below = domain, False
        if own is not None and others is not None:
            return Layout(axis, r, rising, below, own, others)
    return None


def at(axis: int, owned: sympy.Expr, cross: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr]:
    """The ``C`` (and ``B``) index with ``owned`` on ``axis`` and ``cross`` on the other axis."""
    return (owned, cross) if axis == 0 else (cross, owned)


def match_side(sdfg: dace.SDFG, summary: Summary, place: Layout) -> SymmMatch | None:
    c, axis, r = summary.output, place.axis, place.r
    # The scatter: C[p, j] + alpha * B[r, j] * a(r, p) over the rows (columns) p beside r.
    p, j = place.others.index[axis], place.others.index[1 - axis]
    scattered = canonical(place.others.value)
    prior = leaf(c, at(axis, p, j))
    if scattered.coeff(prior) != 1:
        return None
    update = sympy.expand(scattered - prior)
    reads = [f for f in sympy.Mul.make_args(update) if isinstance(f, AppliedUndef) and len(f.args) == 2]
    alpha = scale_of(sdfg, sympy.Mul(*(f for f in sympy.Mul.make_args(update) if f not in reads)))
    b_reads = [f for f in reads if f.args == at(axis, r, j)]
    a_reads = [f for f in reads if f not in b_reads]
    if alpha is None or len(b_reads) != 1 or len(a_reads) != 1:
        return None
    a, b = read_array(a_reads[0]), read_array(b_reads[0])
    if a_reads[0].args == (r, p):
        row_form = True
    elif a_reads[0].args == (p, r):
        row_form = False
    else:
        return None
    names = [c, a, b] if alpha.name is None else [c, a, b, alpha.name]
    if len(set(names)) != len(names):
        return None

    # Row (column) r: whatever scales the prior C is beta; the rest is symm's diagonal and inner-product terms.
    q = place.own.index[1 - axis]
    finished = canonical(place.own.value)
    own_prior = leaf(c, at(axis, r, q))
    beta_factor = finished.coeff(own_prior)
    beta = None if beta_factor == 0 else scale_of(sdfg, beta_factor)
    if beta_factor != 0 and beta is None:
        return None
    k = sympy.Dummy("k")
    lo, hi = (0, r - 1) if place.below else (r + 1, summary.extent - 1)
    entry = leaf(a, (r, k) if row_form else (k, r))
    alpha_value = alpha.value * (leaf(alpha.name, (0,)) if alpha.name is not None else 1)
    expected = (
        beta_factor * own_prior
        + alpha_value * leaf(b, at(axis, r, q)) * leaf(a, (r, r))
        + alpha_value * sympy.Sum(entry * leaf(b, at(axis, k, q)), (k, lo, hi))
    )
    if sympy.expand(finished - canonical(expected)) != 0:
        return None
    # The scatters into r land after r is finished, or the finish only adds.
    if place.below != place.rising and not (beta is not None and beta.is_one()):
        return None
    uplo = "L" if row_form == place.below else "U"
    return SymmMatch(c, a, b, alpha, beta, "L" if axis == 0 else "R", uplo)


def renamed(domain: Domain, rename: dict[sympy.Symbol, sympy.Symbol]) -> Domain:
    """``domain`` with the loop variables of ``rename`` replaced, in its axes, query index and value."""
    axes = tuple(dataclasses.replace(a, lo=a.lo.xreplace(rename), hi=a.hi.xreplace(rename)) for a in domain.axes)
    return Domain(axes, tuple(x.xreplace(rename) for x in domain.index), domain.value.xreplace(rename))


def split_pair(
    sdfg: dace.SDFG, parent: ControlFlowRegion, loop: LoopRegion
) -> tuple[Summary, LoopRegion, Summary, Summary] | None:
    """The summary of ``loop`` and the next loop as one nest, that loop, and the two loops' own summaries, when each
    stores one domain of the same output over the same rows."""
    edges = parent.out_edges(loop)
    if len(edges) != 1 or edges[0].data.assignments or not edges[0].data.is_unconditional():
        return None
    other = edges[0].dst
    if not isinstance(other, LoopRegion) or parent.in_degree(other) != 1:
        return None
    try:
        first, second = summarize(sdfg, loop), summarize(sdfg, other)
    except Refused:
        return None
    if (
        first.output != second.output
        or len(first.domains) != 1
        or len(second.domains) != 1
        or first.ascending != second.ascending
        or not same(first.extent, second.extent)
    ):
        return None
    (domain,) = second.domains
    # Each summary mints its own query symbols (``__q0``): the second loop's get names of their own
    rename = {x: sympy.Symbol(f"{x.name}_next") for x in domain.index if isinstance(x, sympy.Symbol)}
    merged = [first.domains[0], renamed(domain, {**rename, second.var: first.var})]
    written = first.written | second.written
    return Summary(first.output, first.var, first.extent, first.ascending, merged, written), other, first, second


def match_symm(sdfg: dace.SDFG, loop: LoopRegion, parent: ControlFlowRegion | None = None) -> SymmMatch | None:
    """The symm ``loop`` computes; with ``parent``, also over ``loop`` and the next loop when split in two
    (:attr:`SymmMatch.folded` names that loop)."""
    folded = None
    try:
        summary = summarize(sdfg, loop)
    except Refused:
        return None
    own, theirs = summary, summary
    if len(summary.domains) == 1 and parent is not None:
        pair = split_pair(sdfg, parent, loop)
        if pair is None:
            return None
        summary, folded, own, theirs = pair
    c = summary.output
    shape = sdfg.arrays[c].shape
    if len(shape) != 2:
        return None
    rows, cols = plain(shape[0]), plain(shape[1])
    for axis, cross in ((0, cols), (1, rows)):
        place = layout(summary, axis, cross)
        match = None if place is None else match_side(sdfg, summary, place)
        if match is None:
            continue
        n = summary.extent
        if not same(n, rows if axis == 0 else cols):
            return None
        if not (shape_is(sdfg, match.a, n, n) and shape_is(sdfg, match.b, rows, cols)):
            return None
        runtime = [s.name for s in (match.alpha, match.beta) if s is not None and s.name is not None]
        if any(name in summary.written for name in (match.a, match.b, *runtime)):
            return None
        if not transients_dead_outside(sdfg, loop, own):
            return None
        if folded is None:
            return match
        # Split in two: every scatter lands after its row's finish, or the finish only adds
        if place.own is not summary.domains[0] and not (match.beta is not None and match.beta.is_one()):
            return None
        if not transients_dead_outside(sdfg, folded, theirs):
            return None
        return match._replace(folded=folded)
    return None


def replace_symm(parent: ControlFlowRegion, loop: LoopRegion, match: SymmMatch) -> None:
    """Splice the recognized nest out and emit the ``Symm`` node in its place."""
    if match.folded is not None:
        replace_loop_with_state(parent, match.folded, match.folded.label + "_folded")
    node = Symm(loop.label + "_symm", side=match.side == "R", uplo=match.uplo == "U")
    splice_blas_update(parent, loop, node, {"_A": match.a, "_B": match.b}, match.c, match.alpha, match.beta)


def wire_einsum(
    state: SDFGState,
    label: str,
    einsum_str: str,
    alpha: object,
    beta: object,
    inputs: list[tuple[str, object, nodes.Node, str | None, Memlet]],
    output: tuple[str, object, nodes.Node, str | None, Memlet],
) -> Einsum:
    """Create and wire one Einsum without changing its callers' access-node or memlet policy."""
    node = Einsum(label)
    node.einsum_str = einsum_str
    node.alpha = alpha
    node.beta = beta
    state.add_node(node)
    for conn, dtype, source, source_conn, memlet in inputs:
        node.add_in_connector(conn, dtype)
        state.add_edge(source, source_conn, node, conn, memlet)
    out_conn, out_dtype, destination, destination_conn, out_memlet = output
    node.add_out_connector(out_conn, out_dtype)
    state.add_edge(node, out_conn, destination, destination_conn, out_memlet)
    return node


def add_einsum(
    sdfg: dace.SDFG, state: SDFGState, label: str, contraction: Contraction, reuse: bool
) -> nodes.LibraryNode:
    """Wire ``contraction`` as one ``Einsum`` node: fresh accesses for a loop lift, in-nest roots for a map lift."""
    axes = contraction.axes
    reads: dict[str, nodes.AccessNode] = {}
    inputs = []
    for i, operand in enumerate(contraction.operands):
        if not reuse and operand.array not in reads:
            reads[operand.array] = state.add_read(operand.array)
        source = operand.root if reuse else reads[operand.array]
        memlet = Memlet(data=operand.array, subset=widened(sdfg, operand, axes))
        inputs.append((f"_ein{i:02d}", None, source, None, memlet))
    output = contraction.output
    destination = output.root if reuse else state.add_write(output.array)
    out_memlet = Memlet(data=output.array, subset=widened(sdfg, output, axes))
    return wire_einsum(
        state,
        label,
        contraction.einsum_str,
        contraction.alpha,
        contraction.beta,
        inputs,
        ("_out", None, destination, None, out_memlet),
    )


def operand_code(op: str, mask: str) -> str:
    """The tasklet that prepares one element of an operand read through ``op`` where ``mask`` holds, zero elsewhere."""
    value = {"conj": "conj(__in)", "real": "__in.real", "imag": "__in.imag"}.get(op, "__in")
    return f"__out = {value} if ({mask}) else 0" if mask else f"__out = {value}"


@explicit_cf_compatible
def prepared_copy(
    state: SDFGState,
    source: nodes.AccessNode,
    subset: subsets.Range,
    op: str,
    mask: str = "",
    mask_scalars: tuple[str, ...] = (),
) -> tuple[nodes.AccessNode, subsets.Range]:
    """A transient holding ``op`` (``conj``, ``real`` or ``imag``) of ``source[subset]``, written by one elementwise
    map in ``state``, and its whole range: the operand is prepared once, in ``O(size)``, before the contraction reads it."""
    sdfg = state.sdfg
    desc = sdfg.arrays[source.data]
    sizes = subset.size()
    # The part of a complex element is its real base type
    dtype = (
        desc.dtype
        if op not in PART_CODES
        else dtypes.dtype_to_typeclass(numpy.zeros(1, desc.dtype.type).real.dtype.type)
    )
    name, staged_desc = sdfg.add_transient(f"{source.data}_{op}", sizes, dtype, find_new_name=True)
    params = [f"__conj{d}" for d in range(len(sizes))]
    ranges = {p: f"0:{symbolic.symstr(size)}" for p, size in zip(params, sizes)}
    # A subset object, since a begin can hold a subscript (``ofsbeta[ityp]``) a memlet string cannot
    point = subsets.Range(
        [(begin + symbolic.pystr_to_symbolic(p),) * 2 + (1,) for p, (begin, end, step) in zip(params, subset.ranges)]
    )
    copy_node = state.add_access(name)
    state.add_mapped_tasklet(
        f"{name}_map",
        ranges,
        {"__in": Memlet(data=source.data, subset=point)}
        | {f"__in_{scalar}": Memlet(f"{scalar}[0]") for scalar in mask_scalars},
        operand_code(op, mask),
        {"__out": Memlet(f"{name}[{', '.join(params)}]")},
        external_edges=True,
        input_nodes={source.data: source},
        output_nodes={name: copy_node},
    )
    return copy_node, subsets.Range.from_array(sdfg.arrays[name])


class GatheredOperand(NamedTuple):
    """An operand pool or shared matrix, with the index expression one iteration reads it at (``None`` if shared)."""

    data: str
    index: Any


class Product(NamedTuple):
    """One guarded gathered matrix product of a nest: its loop, work state, operands, wired coefficient and guard
    bindings."""

    nest: LoopRegion
    branch: ControlFlowRegion
    state: SDFGState
    node: nodes.LibraryNode
    operands: dict[str, GatheredOperand]
    # The memlet of the scalar wired to ``_alpha``: one factor for every product of the nest.
    alpha: Memlet | None
    result: nodes.AccessNode
    # Guard bindings inlined before cloning, fully resolved: later scalar demotion cannot rewrite the guard.
    bindings: dict[str, str]
    # The scalars the nest's load states fill: each copy of the nest fills its own.
    loaded: OrderedSet[str]


def gathered_operand(state: SDFGState, node: nodes.LibraryNode, conn: str) -> GatheredOperand | None:
    """The pool read at one index, or the whole shared matrix, ``node`` reads on ``conn``."""
    edge = next((e for e in state.in_edges(node) if e.dst_conn == conn), None)
    if edge is None or not isinstance(edge.src, nodes.AccessNode) or edge.data.subset is None:
        return None
    desc = state.sdfg.arrays[edge.data.data]
    ranges = edge.data.subset.ranges
    full = [r == (0, extent - 1, 1) for r, extent in zip(ranges, desc.shape)]
    if len(ranges) == 2 and all(full):
        return GatheredOperand(edge.data.data, None)
    if len(ranges) == 3 and all(full[1:]) and ranges[0][0] == ranges[0][1]:
        return GatheredOperand(edge.data.data, ranges[0][0])
    return None


def same_in_every_iteration(expression: Any, nest: LoopRegion) -> bool:
    """Whether ``expression`` reads no symbol ``nest`` binds."""
    bound = {name for edge in nest.all_interstate_edges() for name in edge.data.assignments}
    bound |= {r.loop_variable for r in nest.all_control_flow_regions() if isinstance(r, LoopRegion)}
    return bound.isdisjoint(symbolic.free_symbols_and_functions(expression))


def bindings_only(blocks: Sequence[ControlFlowBlock]) -> bool:
    """Whether ``blocks`` only bind symbols: copies of them may run again without repeating any work."""
    return all(isinstance(b, SDFGState) and not b.number_of_nodes() for b in blocks)


def loads_only(blocks: Sequence[ControlFlowBlock], sdfg: dace.SDFG) -> bool:
    """Whether ``blocks`` only bind symbols or load transient scalars (trap-free): copies may run again."""
    return all(
        isinstance(b, SDFGState) and (not b.number_of_nodes() or scalar_loads(b, sdfg) is not None) for b in blocks
    )


def written_in(region: ControlFlowRegion) -> set[str]:
    """The containers written inside ``region``."""
    return {n.data for st in region.states() for n in st.data_nodes() if is_written(st, n)}


def safe_guard_bindings(
    nest: LoopRegion,
    levels: Sequence[NestLevel],
    guard: ConditionalBlock,
    branch: ControlFlowRegion,
    prefix: list[ControlFlowBlock],
    work: SDFGState,
) -> dict[str, str] | None:
    """Guard bindings safe to inline before cloning, fully resolved, or ``None`` when the nest is not safe to lift.

    A guard-read symbol bound in the nest may be inlined only when every binding of it sits on an edge into a level
    preamble (or into the guard/child) and its resolved RHS names no symbol the nest binds. Any other guard-read bound
    symbol, a chained RHS through an unsafe binding, a non-Python condition, or a bound symbol read before assignment
    on the dominating path (a carry-in the clones would leave uninitialized) declines the match.
    """
    condition = guard.branches[0][0]
    if condition is None or condition.language is not dtypes.Language.Python:
        return None
    sdfg = nest.sdfg
    loop_vars = {
        r.loop_variable
        for r in nest.all_control_flow_regions(recursive=True)
        if isinstance(r, LoopRegion) and r.loop_variable
    }
    dom_groups: list[list] = []
    dom_ids: set[int] = set()
    for level in levels:
        edges = []
        for blk in (*level.preamble, level.child):
            for e in level.loop.in_edges(blk):
                edges.append(e)
                dom_ids.add(id(e))
        dom_groups.append(edges)
    prefix_edges: list = []
    prefix_ids: set[int] = set()
    for blk in (*prefix, work):
        for e in branch.in_edges(blk):
            prefix_edges.append(e)
            prefix_ids.add(id(e))
    all_edges = list(nest.all_interstate_edges())
    bound = {
        name for e in all_edges for name in e.data.assignments if name not in loop_vars and name not in sdfg.arrays
    }

    def reads(edge: Edge[dace.InterstateEdge]) -> set[str]:
        out: set[str] = set()
        for value in edge.data.assignments.values():
            if value:
                out |= symbolic.free_symbols_and_functions(value)
        return out & bound

    def lhs(edge: Edge[dace.InterstateEdge]) -> set[str]:
        return set(edge.data.assignments) & bound

    def meta_reads(region: LoopRegion) -> set[str]:
        out: set[str] = set()
        for code in region.get_meta_codeblocks():
            out |= code.get_free_symbols()
        return out & bound

    # Dominating path first: level preambles in nest order, then the branch prefix up to (and into) the work state.
    # A bound symbol read before assignment on this path is a carry-in; clones would rename it uninitialized.
    cum: set[str] = set()
    for level, edges in zip(levels, dom_groups):
        if meta_reads(level.loop) - cum:
            return None
        for e in edges:
            if reads(e) - cum:
                return None
            cum |= lhs(e)
    for e in prefix_edges:
        if reads(e) - cum:
            return None
        cum |= lhs(e)
    pre_work = set(cum)
    other_edges = [e for e in all_edges if id(e) not in dom_ids and id(e) not in prefix_ids]
    for e in other_edges:
        if reads(e) - pre_work:
            return None
    skip = {id(b) for level in levels for b in level.preamble} | {id(b) for b in prefix}
    for region in nest.all_control_flow_regions():
        for st in region.states():
            if id(st) in skip:
                continue
            seen: set[str] = set()
            for node in st.nodes():
                if isinstance(node, nodes.Tasklet):
                    seen |= node.code.get_free_symbols()
                elif isinstance(node, nodes.LibraryNode):
                    seen |= {str(s) for s in node.free_symbols}
            for e in st.edges():
                for subset in (e.data.subset, e.data.other_subset):
                    if subset is not None:
                        seen |= {str(s) for s in subset.free_symbols}
            # A symbol assigned on every incoming edge is rebound before this state executes, in each clone too;
            # unlike a carry-in, its reads need no value or symbol mapping from outside the nest.
            incoming = list(st.parent_graph.in_edges(st))
            locally_bound = (
                set.intersection(*(lhs(e) for e in incoming))
                if incoming and not FactsAnalysis.starts(st.parent_graph, st)
                else set()
            )
            if seen & bound - pre_work - locally_bound:
                return None
    level_loops = {id(level.loop) for level in levels}
    for region in nest.all_control_flow_regions(recursive=True):
        if isinstance(region, LoopRegion) and id(region) not in level_loops:
            if meta_reads(region) - pre_work:
                return None
        elif isinstance(region, ConditionalBlock) and region is not guard:
            for cond, branch_region in region.branches:
                if cond is not None and cond.get_free_symbols() & bound - pre_work:
                    return None
    # Resolve guard bindings to a fixpoint through dominating edges only.
    dom_rhs: dict[str, str | None] = {}
    for edges in dom_groups:
        for e in edges:
            for name, value in e.data.assignments.items():
                if name in bound:
                    dom_rhs[name] = value if name not in dom_rhs or dom_rhs[name] == value else None
    non_dom = {name for e in (*prefix_edges, *other_edges) for name in e.data.assignments} & bound
    memo: dict[str, str] = {}

    def resolve(name: str, seen: set[str]) -> str | None:
        if name in memo:
            return memo[name]
        if name in seen:
            return None
        rhs = dom_rhs.get(name)
        if rhs is None or name in non_dom:
            return None
        frees = symbolic.free_symbols_and_functions(rhs) & bound
        if name in frees:
            return None
        out = rhs
        for free in frees:
            sub = resolve(free, seen | {name})
            if sub is None:
                return None
            tree = ast.parse(out, mode="eval").body
            out = astutils.unparse(astutils.ASTFindReplace({free: f"({sub})"}).visit(tree))
        memo[name] = out
        return out

    bindings: dict[str, str] = {}
    for name in condition.get_free_symbols() & bound:
        resolved = resolve(name, set())
        if resolved is None:
            return None
        bindings[name] = f"({resolved})"
    return bindings


def guarded_work_state(
    nest: LoopRegion,
) -> tuple[ControlFlowRegion, SDFGState, dict[str, str], list[SDFGState]] | None:
    """The one-branch guard of a compaction-shaped ``nest``, the first state of that branch doing work, its guard
    bindings and the scalar-load states before the guard, when everything else around it only binds symbols."""
    # Avoid import loop: lift_scans reaches this module through the codegen targets
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans

    scans = LiftScans()
    found = scans.match_nest(nest)
    if found is None:
        return None
    levels, guard = found
    if not all(loads_only(level.preamble, nest.sdfg) and bindings_only(level.tail) for level in levels):
        return None
    if len(guard.branches) != 1 or guard.branches[0][0] is None:
        return None
    branch = guard.branches[0][1]
    chain = scans.body_chain(branch)
    if chain is None:
        return None
    at = next((i for i, b in enumerate(chain) if isinstance(b, SDFGState) and b.number_of_nodes()), None)
    if at is None or not bindings_only(chain[:at]):
        return None
    bindings = safe_guard_bindings(nest, levels, guard, branch, chain[:at], chain[at])
    if bindings is None:
        return None
    loads = [b for level in levels for b in level.preamble if b.number_of_nodes()]
    return branch, chain[at], bindings, loads


def match_gathered_product(nest: LoopRegion) -> Product | None:
    """The guarded gathered matrix product ``nest`` computes, or ``None`` when it computes none."""
    found = guarded_work_state(nest)
    if found is None:
        return None
    branch, state, bindings, loads = found
    libs = [n for n in state.nodes() if not isinstance(n, nodes.AccessNode)]
    if len(libs) != 1 or not isinstance(libs[0], (MatMul, Gemm)):
        return None
    node = libs[0]
    if not symbolic.equal_valued(0, node.beta) or "_cin" in node.in_connectors:
        return None
    operands = {conn: gathered_operand(state, node, conn) for conn in ("_a", "_b")}
    if any(op is None for op in operands.values()) or all(op.index is None for op in operands.values()):
        return None
    # One batched node takes one coefficient: it must hold the same value in every iteration.
    wired = {edge.dst_conn: edge for edge in state.in_edges(node)}
    if wired.keys() - {"_a", "_b", "_alpha"}:
        return None
    alpha = wired["_alpha"].data if "_alpha" in wired else None
    if alpha is not None:
        source = wired["_alpha"].src
        if not isinstance(source, nodes.AccessNode) or alpha.data != source.data or alpha.data in written_in(nest):
            return None
        if any(not same_in_every_iteration(begin, nest) for begin, _, _ in alpha.subset.ranges):
            return None
    if not same_in_every_iteration(node.alpha, nest):
        return None
    if state.out_degree(node) != 1:
        return None  # an ordering edge leaves it too, which the lifted product would not keep
    (out,) = state.out_edges(node)
    result = out.dst
    sdfg = state.sdfg
    desc = sdfg.arrays[result.data]
    if not (isinstance(result, nodes.AccessNode) and desc.transient and len(desc.shape) == 2):
        return None
    if out.data.subset.ranges != [(0, extent - 1, 1) for extent in desc.shape]:
        return None
    if {op.data for op in operands.values()} & written_in(nest):
        return None
    # The count and fill copies evaluate the guards and bindings before the nest writes anything, so they pick
    # the iterations the nest picks only when nothing the nest writes is read there. The scalars its load states
    # fill are recomputed by the copies, so their sources count instead.
    loaded: OrderedSet[str] = OrderedSet()
    load_reads: OrderedSet[str] = OrderedSet()
    for st in loads:
        written, reads = scalar_loads(st, sdfg)
        loaded.update(written)
        load_reads.update(name for name, _ in reads)
    # A loaded scalar is fresh at the guard only if nothing else in the nest's control reads it or writes it.
    guard = branch.parent_graph
    other_reads: OrderedSet[str] = OrderedSet()
    for region in nest.all_control_flow_regions():
        if region is not guard:
            other_reads.update(loop_analysis.control_reads(region, nested=False))
    outside_loads = {n.data for st in nest.states() if st not in loads for n in st.data_nodes() if is_written(st, n)}
    if (
        (loop_analysis.control_reads(nest) - loaded) & written_in(nest)
        or load_reads & written_in(nest)
        or loaded & (outside_loads | other_reads)
    ):
        return None
    inside = set(branch.states())
    if any(n.data == result.data for st in sdfg.states() if st not in inside for n in st.data_nodes()):
        return None
    return Product(nest, branch, state, node, operands, alpha, result, bindings, loaded)


def append_into(branch: ControlFlowRegion, state: SDFGState, cursor: str) -> None:
    """Bump ``cursor`` on the way into ``state``, the one path through ``branch``."""
    edges = branch.in_edges(state)
    if not edges:
        branch.add_state_before(state, f"{state.label}_append", is_start_block=True)
        edges = branch.in_edges(state)
    (edge,) = edges
    edge.data.assignments[cursor] = f"{cursor} + 1"


def read_from(branch: ControlFlowRegion, result: str, products: str, cursor: str) -> None:
    """Every access to ``result`` in ``branch`` becomes one to the ``cursor``-th product of ``products``."""
    at = (symbolic.pystr_to_symbolic(cursor),) * 2 + (1,)
    for state in branch.states():
        for edge in state.edges():
            ends = (edge.src, edge.dst)
            if edge.data.data == result:
                edge.data.data = products
                edge.data.subset = subsets.Range([at, *edge.data.subset.ranges])
            elif edge.data.other_subset is not None and any(
                isinstance(n, nodes.AccessNode) and n.data == result for n in ends
            ):
                edge.data.other_subset = subsets.Range([at, *edge.data.other_subset.ranges])
        for access in state.data_nodes():
            if access.data == result:
                access.data = products


def drop_after(branch: ControlFlowRegion, state: SDFGState) -> None:
    """Remove every block of ``branch`` after ``state`` in BFS order."""
    after = list(branch.bfs_nodes(state))[1:]
    for block in after:
        branch.remove_node(block)


def clone(
    product: Product, parent: ControlFlowRegion, role: str
) -> tuple[LoopRegion, ControlFlowRegion, SDFGState, dict[str, str]]:
    """Deepcopy ``product.nest`` into ``parent`` with its loop iterators, binding symbols and loaded scalars freshened.

    The count and fill copies re-bind the nest's counters and refill its scalars under fresh names
    declared in the parent SDFG: with the originals shared, every copy assigns the same symbol or scalar.
    Symbols the nest only reads (bound outside it) keep their
    names. Returns the rename map so the fill copy's index stores read the fresh names.
    """
    # Avoid import cycle: scopes reaches this module through the codegen targets.
    from dace.transformation.passes.analysis.scopes import ScopedSymbolResolver

    sdfg = product.state.sdfg
    memo: dict[int, Any] = {}
    nest = copy.deepcopy(product.nest, memo)
    parent.add_node(nest, ensure_unique_name=True)
    loop_vars: dict[str, None] = {}
    for region in nest.all_control_flow_regions(recursive=True):
        if isinstance(region, LoopRegion) and region.loop_variable:
            loop_vars[region.loop_variable] = None
    bound: dict[str, None] = {}
    for edge in nest.all_interstate_edges():
        for name in edge.data.assignments:
            if name not in loop_vars and name not in sdfg.arrays:
                bound[name] = None
    repl: dict[str, str] = {}
    resolver = ScopedSymbolResolver()
    for name in [*loop_vars, *bound]:
        fresh = f"{name}_batched_{role}"
        while fresh in sdfg.symbols or fresh in sdfg.arrays or fresh in repl.values():
            fresh += "_"
        repl[name] = fresh
        if name in bound:
            # UndeterminedSymbolDType (raised, naming the symbol) is the safe answer: a default dtype here
            # would silently miscompile a float/bool scoped symbol, so the refusal is let through.
            dtype = resolver.resolve_dtype(name, sdfg)
            sdfg.add_symbol(fresh, dtype)
    for name in product.loaded:
        repl[name] = sdfg.add_datadesc(name, sdfg.arrays[name].clone(), find_new_name=True)
    if repl:
        for region in nest.all_control_flow_regions(recursive=True):
            region.replace_meta_accesses(repl)
            region.replace_dict(repl)
    return nest, memo[id(product.branch)], memo[id(product.state)], repl


def rewrite_gathered_product(product: Product) -> None:
    """Turn ``product`` into one ``BatchedMatMul`` over its gathered pairs, with counting and filling clones."""
    # Avoid import loop: lift_scans reaches this module through the codegen targets
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import COUNT_DTYPE

    sdfg = product.state.sdfg
    parent = product.nest.parent_graph
    node, result = product.node, product.result
    was_start = parent.start_block is product.nest
    names = {}
    for role in ("count", "fill", "use", "npairs"):
        names[role] = sdfg.find_new_symbol(f"batched_{role}")
        sdfg.add_symbol(names[role], COUNT_DTYPE)
    npairs = symbolic.pystr_to_symbolic(names["npairs"])

    # Count the guarded iterations
    counting, branch, state, count_repl = clone(product, parent, "count")
    drop_after(branch, state)
    state.remove_nodes_from(list(state.nodes()))
    append_into(branch, state, names["count"])

    # Gather the indices of each product's operands
    filling, branch, state, fill_repl = clone(product, parent, "fill")
    drop_after(branch, state)
    state.remove_nodes_from(list(state.nodes()))
    append_into(branch, state, names["fill"])
    indices = {}
    for conn, op in product.operands.items():
        if op.index is None:
            continue
        indices[conn], unused = sdfg.add_array(
            f"batched_index{conn}", [npairs], COUNT_DTYPE, transient=True, find_new_name=True
        )
        index_str = str(op.index)
        for original, fresh in fill_repl.items():
            index_str = re.sub(rf"\b{re.escape(original)}\b", fresh, index_str)
        store = state.add_tasklet(f"store{conn}", {}, {"__out"}, f"__out = {index_str}")
        state.add_edge(
            store, "__out", state.add_write(indices[conn]), None, Memlet(f"{indices[conn]}[{names['fill']}]")
        )

    # One batched product of them all
    desc = sdfg.arrays[result.data]
    products, unused = sdfg.add_array(
        f"batched_{result.data}", [npairs, *desc.shape], desc.dtype, transient=True, find_new_name=True
    )
    batched_state = parent.add_state(f"{node.label}_batched")
    batched = BatchedMatMul(f"{node.label}_batched")
    batched.transA, batched.transB, batched.alpha = node.transA, node.transB, node.alpha
    batched_state.add_node(batched)
    for conn, op in product.operands.items():
        src = sdfg.arrays[op.data]
        batched_state.add_edge(batched_state.add_read(op.data), None, batched, conn, Memlet.from_array(op.data, src))
        if conn in indices:
            batched.add_in_connector(BATCH_INDEX[conn])
            batched_state.add_edge(
                batched_state.add_read(indices[conn]),
                None,
                batched,
                BATCH_INDEX[conn],
                Memlet.from_array(indices[conn], sdfg.arrays[indices[conn]]),
            )
    if product.alpha is not None:
        batched.add_coefficient_connector("_alpha")
        alpha = copy.deepcopy(product.alpha)
        batched_state.add_edge(batched_state.add_read(alpha.data), None, batched, "_alpha", alpha)
    batched_state.add_edge(
        batched, "_c", batched_state.add_write(products), None, Memlet.from_array(products, sdfg.arrays[products])
    )

    # The original nest reads its product from the batch, in place of its own
    state = product.state
    for edge in state.in_edges(node):
        state.remove_edge(edge)
        if state.degree(edge.src) == 0:
            state.remove_node(edge.src)
    state.remove_node(node)
    if state.degree(result) == 0:
        state.remove_node(result)
    single = result.data  # read_from renames the node when the work state reads its product itself
    read_from(product.branch, single, products, names["use"])
    sdfg.remove_data(single, validate=False)
    append_into(product.branch, state, names["use"])

    # count -> fill -> batched product -> use, where the nest was
    entry = parent.add_state_before(product.nest, f"{node.label}_count", is_start_block=was_start)
    parent.remove_edge(next(iter(parent.edges_between(entry, product.nest))))
    parent.add_edge(entry, counting, dace.InterstateEdge(assignments={names["count"]: "-1"}))
    counted = {names["npairs"]: f"{names['count']} + 1", names["fill"]: "-1"}
    parent.add_edge(counting, filling, dace.InterstateEdge(assignments=counted))
    parent.add_edge(filling, batched_state, dace.InterstateEdge())
    parent.add_edge(batched_state, product.nest, dace.InterstateEdge(assignments={names["use"]: "-1"}))


def batch_gathered_products(sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
    """Turn each guarded gathered matrix product of a loop nest into one ``BatchedMatMul`` over the guarded pairs."""
    rewritten = 0
    # Outermost first: a rewritten nest is not revisited, its copies are new blocks
    for entry in candidate_loops(sdfg, pipeline_results):
        region = entry.loop
        if not isinstance(region, LoopRegion) or not region.loop_variable:
            continue
        if isinstance(entry.parent, LoopRegion):
            continue
        product = match_gathered_product(region)
        if product is not None:
            rewrite_gathered_product(product)
            rewritten += 1
    return rewritten or None


def nest_transient_escapes(
    sdfg: dace.SDFG, nest_states: list[SDFGState], nest_nodes: dict[nodes.Node, None], output_array: str
) -> bool:
    """Whether a transient written inside the nest (other than its output) is read after the nest.

    The scalar matcher stages values through transient scalars and reads them back inside the body; when such a
    staging scalar is also read after the nest (``t = A[j, i]; B[i, j] = t`` … ``out[0] = t``), splicing the nest
    out would strand that later read on a value nothing writes.
    """
    written: dict[str, None] = {}
    for state in nest_states:
        for node in state.data_nodes():
            if node in nest_nodes and is_written(state, node) and node.data != output_array:
                desc = sdfg.arrays.get(node.data)
                if desc is not None and desc.transient:
                    written[node.data] = None
    if not written:
        return False
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            for node in state.data_nodes():
                if node.data in written and node not in nest_nodes and value_edges(state.out_edges(node)):
                    return True
    return False


@explicit_cf_compatible
class LiftContractions(ppl.Pass):
    """Lift a contraction nest to its library node.

    PERMUTATION row: a pure tensor-permutation loop nest becomes a ``Transpose``
    (2-D) or ``TensorTranspose`` (N-D) library node.
    RANK_K_UPDATE row: a hand-written symmetric rank-k / rank-2k update nest
    becomes a ``Syrk`` / ``Syr2k`` node.
    SYMMETRIC_OPERAND row: a hand-written symmetric matrix-multiply nest becomes a
    ``Symm`` node.
    FUSED_GEMV row: a matrix-vector product over an elementwise map's
    private matrix becomes an init map and a WCR accumulation map, so fusion removes the matrix.
    NESTED_LIBNODE row: a perfect loop or map nest around one contraction library
    node becomes one ``Einsum`` with the index maps composed.
    SCALAR_CONTRACTION row: a tasklet-bodied contraction nest becomes one ``Einsum``
    per summand (prepared operands staged by a copy), a pure 2-D transpose nest a ``Transpose``.
    GATHERED_PRODUCTS row (``gathered=True``): each guarded product of
    rows gathered by index becomes one ``BatchedMatMul``; runs only at the GPU site in ``recognize``, after the
    guards merge into one per nest.
    """

    CATEGORY: str = "Canonicalization"

    def __init__(self, gathered: bool = False, scalar: bool = True, after_fusion: str | None = None) -> None:
        super().__init__()
        self.gathered = gathered
        self.scalar = scalar
        self.after_fusion = after_fusion

    def modifies(self) -> ppl.Modifies:
        if self.gathered:
            return ppl.Modifies.Everything
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # The rank-k and symmetric-operand rows fold neighboring scale / split loops into empty states, a CFG
        # change worth one more sweep; the permutation row alone never needed the rerun.
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        if self.gathered:
            return batch_gathered_products(sdfg, pipeline_results)
        if self.after_fusion is not None:
            count = self.lift_scalar_maps(sdfg, per_slice=self.after_fusion == "cpu", fused=True)
            return count or None
        count = 0
        lifted: dict[LoopRegion, None] = {}
        for entry in candidate_loops(sdfg, pipeline_results):
            # A lift of an enclosing nest removed this loop with it
            if any(outer in lifted for outer in enclosing_loops(entry.loop, across_nested=True)):
                continue
            if entry.loop in entry.parent.nodes() and self.try_lift(entry.parent, entry.loop, entry.owner):
                count += 1
                lifted[entry.loop] = None
        # NESTED_LIBNODE row: a nest around one contraction library node becomes one ``Einsum``.
        indexed = index_loops(sdfg)
        for sd in sdfg.all_sdfgs_recursive():
            if not any(isinstance(n, CONTRACTION_TYPES) for state in sd.states() for n in state.nodes()):
                continue
            lifted = self.lift_libnode_loops(sd, [entry.loop for entry in indexed if entry.owner is sd])
            lifted += self.lift_libnode_maps(sd)
            if lifted:
                count += lifted
                indexed = index_loops(sdfg)
        if self.scalar:
            count += self.lift_scalar_maps(sdfg)
        count += self.lower_fused_gemvs(sdfg)
        return count or None

    def try_lift(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        # One family pass, disjoint rows (copies vs triangle updates vs symmetric-operand products vs scalar
        # tasklet bodies): the permutation check is syntactic and runs first; symmetric-operand runs before
        # rank-k. The scalar row runs last.
        if (
            self.try_permutation(cfg, outer, sdfg)
            or self.try_symm(cfg, outer, sdfg)
            or self.try_rank_k(cfg, outer, sdfg)
        ):
            return True
        return self.scalar and self.try_scalar(cfg, outer, sdfg)

    def try_scalar(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        """The SCALAR_CONTRACTION row: a tasklet-bodied nest read as one product per summand, or a pure transpose."""
        specs = scalar_specs(sdfg, outer)
        if specs is None:
            return False
        output_array = specs[0].output[1] if isinstance(specs, list) else specs.dst
        nest_states = [st for region in outer.all_control_flow_regions() for st in region.states()]
        nest_nodes = {n: None for st in nest_states for n in st.nodes()}
        if nest_transient_escapes(sdfg, nest_states, nest_nodes, output_array):
            return False  # a staging transient the nest writes is read after it; splicing would strand that read
        if isinstance(specs, list):
            self.replace_scalar_with_einsum(cfg, outer, specs)
        else:
            self.replace_with_transpose_spec(cfg, outer, specs)
        return True

    @staticmethod
    def fused_map_memlets(state: SDFGState, entry: nodes.MapEntry, per_slice: bool) -> bool:
        """Whether one fused tasklet has exactly the point memlets the map lift can represent."""
        body = [n for n in state.scope_children()[entry] if not isinstance(n, nodes.MapExit)]
        if len(body) != 1 or not isinstance(body[0], nodes.Tasklet):
            return False
        tasklet = body[0]
        scoped = dict.fromkeys([*entry.map.params, *(c for c in entry.in_connectors if not c.startswith("IN_"))])
        for edge in state.all_edges(tasklet):
            memlet = edge.data
            if memlet.is_empty():
                continue
            if memlet.dynamic or memlet.volume != 1 or memlet.subset.num_elements() != 1:
                return False
            outer = state.memlet_path(edge)[-2 if edge.dst is tasklet else 1].data
            if outer.subset is None or len(memlet.subset) != len(outer.subset):
                return False
            for (begin, memlet_end, memlet_step), (first, last, outer_step) in zip(
                memlet.subset.ndrange(), outer.subset.ndrange()
            ):
                name = str(begin)
                if name not in entry.map.params:
                    if name != "0" and (not per_slice or scoped.keys() & {str(s) for s in begin.free_symbols}):
                        return False
                    if not str(first) == str(last) == name:
                        return False
        return True

    @staticmethod
    def output_covers_parent_maps(state: SDFGState, entry: nodes.MapEntry, spec: EinsumSpec) -> bool:
        """Whether every enclosing parallel iteration owns a distinct output slice."""
        written = {
            str(symbol)
            for begin, end, step in spec.output[2].ndrange()
            for expression in (begin, end, step)
            for symbol in expression.free_symbols
        }
        scope = state.entry_node(entry)
        while scope is not None:
            if not written.issuperset(scope.map.params):
                return False
            scope = state.entry_node(scope)
        return True

    def lift_scalar_maps(self, sdfg: dace.SDFG, per_slice: bool = False, fused: bool = False) -> int:
        """Lift map-rooted scalar nests to one ``Einsum`` each (the SCALAR_CONTRACTION row's map form)."""
        candidates: list[tuple[SDFGState, nodes.MapEntry, dace.SDFG]] = []
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                if not may_hold_map_contraction(state):
                    continue  # cheap screen: no map, or no product to contract (one node walk)
                children = state.scope_children()
                if fused and per_slice:
                    candidates.extend(
                        (state, node, sd)
                        for node in state.nodes()
                        if isinstance(node, nodes.MapEntry)
                        and not any(isinstance(child, nodes.MapEntry) for child in children[node])
                    )
                else:
                    candidates.extend((state, node, sd) for node in children[None] if isinstance(node, nodes.MapEntry))
        count = 0
        for state, entry, root in candidates:
            if entry not in state.nodes():
                continue  # swallowed by an earlier lift in the same state (defensive)
            if not fused and (
                any(e.data.is_empty() for e in state.in_edges(entry))
                or any(e.data.is_empty() for e in state.out_edges(state.exit_node(entry)))
            ):
                continue  # the ordinary scalar row refuses boundary ordering; the fused row rewires it below
            if fused and not self.fused_map_memlets(state, entry, per_slice):
                continue
            enclosing = set(enclosing_loops(state, across_nested=True))
            repeats = any(outer.sdfg is root for outer in enclosing)
            allow_outer = fused and not enclosing
            specs = match_loop_nest(nest_of_map(state, entry, fused and per_slice), root, repeats, allow_outer)
            if not isinstance(specs, list) or len(specs) != 1 or specs[0].prepared:
                continue  # map-form transposes stay maps: no loop scaffold to remove; prepared operands and sums:
                # loop form only
            if fused:
                inputs, output = specs[0].einsum_str.split("->")
                if set(inputs.replace(",", "")) - set(output) and not self.output_covers_parent_maps(
                    state, entry, specs[0]
                ):
                    continue
            nest_nodes = dict.fromkeys(state.scope_subgraph(entry, include_entry=True, include_exit=True).nodes())
            if nest_transient_escapes(root, [state], nest_nodes, specs[0].output[1]):
                continue  # a staging transient the scope writes is read after it; removing the scope strands that read
            self.replace_map_with_einsum(state, entry, specs[0])
            count += 1
        return count

    @staticmethod
    def replace_map_with_einsum(state: SDFGState, entry: nodes.MapEntry, spec: EinsumSpec) -> None:
        """Swap a map scope for an ``Einsum`` node, preserving its boundary memlets and ordering."""
        scope = state.scope_subgraph(entry, include_entry=True, include_exit=True)
        entry_edges = list(state.in_edges(entry))
        exit_node = state.exit_node(entry)
        exit_edges = list(state.out_edges(exit_node))
        out_edge = next(e for e in exit_edges if not e.data.is_empty() and e.data.data == spec.output[1])
        out_path = state.memlet_path(out_edge)
        out_terminal = out_path[-1]
        out_node = out_terminal.dst

        beta, dead, zeros = spec.beta, None, None
        if symbolic.equal_valued(1, beta) and isinstance(out_node, nodes.AccessNode):
            outermost = entry
            while state.entry_node(outermost) is not None:
                outermost = state.entry_node(outermost)
            zeros = zero_before_scope(state, out_node, outermost)
            beta, dead = fold_zero_store(zeros, spec.output[2], beta, state.sdfg.facts())

        # The operand order the spec fixes is authoritative; a shared boundary edge gets one copy per operand.
        boundary = [e for e in entry_edges if not e.data.is_empty()]
        unused = dict.fromkeys(boundary)
        inputs = []
        for conn, array, subset, dtype in spec.inputs:
            edge = next((e for e in boundary if e.data.data == array), None)
            if edge is None:
                source, source_conn = state.add_read(array), None
            else:
                source, source_conn = edge.src, edge.src_conn
                unused.pop(edge, None)
            inputs.append((conn, dtype, source, source_conn, Memlet(data=array, subset=copy.deepcopy(subset))))
        memlet = copy.deepcopy(out_edge.data)
        out_conn = out_path[0].src_conn
        out_dtype = spec.output[3]
        output = (out_conn, out_dtype, out_edge.dst, out_edge.dst_conn, memlet)

        # The accumulation is internal to the einsum. This includes WCRs propagated onto interior hops.
        if any(edge.data.wcr is not None for edge in out_path):
            for edge in dict.fromkeys([*out_path, *state.in_edges(entry), *state.out_edges(entry)]):
                if edge.data.data == spec.output[1]:
                    edge.data.wcr = None
            memlet.wcr = None
        node = wire_einsum(state, entry.map.label + "_einsum", spec.einsum_str, spec.alpha, beta, inputs, output)

        # Empty boundary edges, and an input not read by the einsum, preserve execution ordering.
        for edge in entry_edges:
            if edge.data.is_empty() or edge in unused:
                state.add_edge(edge.src, edge.src_conn, node, None, Memlet())
        for edge in exit_edges:
            if edge.data.is_empty():
                state.add_edge(node, None, edge.dst, edge.dst_conn, Memlet())
        state.remove_nodes_from(scope.nodes())

        # If a peek read the zeros, retain it but make it finish before this overwriting einsum. If the peek was
        # inside the removed scope, beta must stay one rather than silently losing that prior value.
        if zeros is not None and zeros.observed:
            live = dict.fromkeys(state.nodes())
            readers = {e.dst for e in state.out_edges(zeros.node) if not e.data.is_empty() and e.dst is not zeros.node}
            if any(reader not in live for reader in readers):
                dead = None
                node.beta = 1
            else:
                after = dict.fromkeys(state.bfs_nodes(node))
                for reader in readers:
                    if reader is node or not isinstance(reader, nodes.Node):
                        continue
                    done = state.exit_node(reader) if isinstance(reader, nodes.EntryNode) else reader
                    if (
                        done is None
                        or done is node
                        or done in after
                        or any(e.dst is node for e in state.out_edges(done))
                    ):
                        continue
                    state.add_nedge(done, node, Memlet())
        if dead is not None:
            dead.remove()

    def try_permutation(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        # PERMUTATION row: the loop-form spelling of ``is_permutation`` -- one copied operand under a permuted
        # index, no sum, no scaling. The checks below are that predicate, kept as named refusals.
        nest = perfect_nest(outer)
        if nest is None or len(nest[0]) < 2:
            return False
        loops, body = nest

        # Per-loop (init, last-inclusive, stride); stride must be a positive int constant.
        ranges: dict[sympy.Symbol, tuple[symbolic.SymbolicType, symbolic.SymbolicType, int]] = {}
        loop_var_syms: list[sympy.Symbol] = []
        for loop in loops:
            if not loop.loop_variable:
                return False
            lo = loop_analysis.get_init_assignment(loop)
            last = loop_analysis.get_loop_end(loop)
            inc = loop_analysis.get_loop_stride(loop)
            if lo is None or last is None or inc is None:
                return False
            inc_i = const_pos_int(inc)
            if inc_i is None:
                return False
            v = symbolic.pystr_to_symbolic(loop.loop_variable)
            if v in ranges:
                return False  # duplicated iterator name -- not a clean nest
            ranges[v] = (symbolic.pystr_to_symbolic(str(lo)), symbolic.pystr_to_symbolic(str(last)), inc_i)
            loop_var_syms.append(v)

        # A bound naming another iterator makes the nest triangular, and a triangular window is not a
        # transposable box: the lift would splice that iterator into the view subsets, stranding it as a
        # free symbol (`for j in range(i+1, M)` -> `B[..., _loop_it_0 + 1:M]`).
        nest_syms = set(loop_var_syms)
        for lo, last, _ in ranges.values():
            if (as_basic(lo).free_symbols | as_basic(last).free_symbols) & nest_syms:
                return False

        d = len(loops)
        extracted = extract_permutation_copy(body)
        if extracted is None:
            return False
        in_array, out_array, read_subset, write_subset = extracted

        in_desc = sdfg.arrays.get(in_array)
        out_desc = sdfg.arrays.get(out_array)
        if in_desc is None or out_desc is None:
            return False
        if len(in_desc.shape) != d or len(out_desc.shape) != d:
            return False
        if in_desc.dtype != out_desc.dtype or in_desc.storage != out_desc.storage:
            return False

        read_side = classify_side(read_subset, loop_var_syms, d)
        write_side = classify_side(write_subset, loop_var_syms, d)
        if read_side is None or write_side is None:
            return False
        in_axis, in_coeff, in_off = read_side
        out_axis, out_coeff, out_off = write_side

        # Permutation: output axis b is indexed by some loop var w; axes[b] is the INPUT axis that same w indexes.
        var_at_out = {b: v for v, b in out_axis.items()}
        axes = [in_axis[var_at_out[b]] for b in range(d)]
        if axes == list(range(d)):
            return False  # identity permutation -- a plain copy, not a transpose

        # The views and library calls below are sized by the loop counts: an empty loop must not size them negative.
        facts = SymbolResolver().facts_at(cfg)
        if not all(symbolic.provably_nonnegative(last - lo + 1, facts) for lo, last, _ in ranges.values()):
            return False

        # Per-axis accessed ranges (the exact lo:hi:inc sub-grid, incl. affine coeff/off).
        def side_ranges(
            axis_of_var: dict[sympy.Symbol, int],
            coeff_of_var: dict[sympy.Symbol, int],
            off_of_var: dict[sympy.Symbol, symbolic.SymbolicType],
            ndims: int,
        ) -> list[tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType]]:
            var_at_axis = {a: v for v, a in axis_of_var.items()}
            out: list[tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType]] = []
            for a in range(ndims):
                v = var_at_axis[a]
                c, off = coeff_of_var[v], off_of_var[v]
                lo_v, last_v, inc_v = ranges[v]
                out.append(
                    (
                        symbolic.simplify(c * lo_v + off),
                        symbolic.simplify(c * last_v + off),
                        symbolic.simplify(c * inc_v),
                    )
                )
            return out

        in_ranges = side_ranges(in_axis, in_coeff, in_off, d)
        out_ranges = side_ranges(out_axis, out_coeff, out_off, d)

        plan = Plan(
            in_array,
            out_array,
            axes,
            subsets.Range(in_ranges),
            subsets.Range(out_ranges),
        )
        self.replace_nest(cfg, outer, plan, in_desc, d)
        return True

    def try_rank_k(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        # RANK_K_UPDATE row: ``C += A A^T`` or ``C += A B^T + B A^T`` into one triangle.
        match = match_rank_k(sdfg, outer)
        if match is None:
            return False
        replace_rank_k(cfg, outer, fold_scales(cfg, outer, match))
        return True

    def try_symm(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        # SYMMETRIC_OPERAND row: exactly one square operand (the symmetric one).
        match = match_symm(sdfg, outer, cfg)
        if match is None:
            return False
        replace_symm(cfg, outer, match)
        return True

    def lower_fused_gemvs(self, sdfg: dace.SDFG) -> int:
        """Lower every matrix-vector product over a private elementwise matrix (the FUSED_GEMV row)."""
        count = 0
        for owner in sdfg.all_sdfgs_recursive():
            candidates = [
                (state, node)
                for state in owner.states()
                for node in state.nodes()
                if isinstance(node, MatMul) and state.entry_node(node) is None
            ]
            if not candidates:
                continue
            access_count: dict[str, int] = {}
            for state in owner.states():
                for access in state.data_nodes():
                    access_count[access.data] = access_count.get(access.data, 0) + 1
            for state, node in candidates:
                count += self.lower_gemv(owner, state, node, access_count)
        return count

    @staticmethod
    def lower_gemv(sdfg: dace.SDFG, state: SDFGState, node: MatMul, access_count: dict[str, int]) -> int:
        """Lower one matrix-vector product over a private elementwise matrix to an init map and a WCR map."""
        ins = {e.dst_conn: e for e in state.in_edges(node)}
        outs = state.out_edges(node)
        if set(ins) != {"_a", "_b"} or len(outs) != 1:
            return 0
        # The two maps compute ``y = M @ v`` and nothing else
        plain = symbolic.equal_valued(1, node.alpha) and symbolic.equal_valued(0, node.beta)
        if not plain or node.transA or node.transB:
            return 0
        a, b, out = ins["_a"], ins["_b"], outs[0]
        if not all(unit_step(e.data.subset) for e in (a, b, out)) or not isinstance(out.dst, nodes.AccessNode):
            return 0
        dims = [len([s for s in e.data.subset.size() if s != 1]) for e in (a, b)]
        if dims == [2, 1]:
            mat, vec, mat_params, vec_params, out_params = a, b, ["__gv_i", "__gv_j"], ["__gv_j"], ["__gv_i"]
        elif dims == [1, 2]:
            mat, vec, mat_params, vec_params, out_params = b, a, ["__gv_i", "__gv_j"], ["__gv_i"], ["__gv_j"]
        else:
            return 0
        src = mat.src
        if not map_private_transient(sdfg, state, mat, access_count):
            return 0
        sizes = [s for s in mat.data.subset.size() if s != 1]
        ranges = {p: f"0:{s}" for p, s in zip(mat_params, sizes)}
        out_sizes = [s for s in out.data.subset.size() if s != 1]
        if len(out_sizes) != 1:
            return 0
        out_name, out_subset = out.data.data, out.data.subset
        mat_name, mat_subset = mat.data.data, mat.data.subset
        vec_name, vec_subset = vec.data.data, vec.data.subset
        mat_node, vec_node, out_node = src, vec.src, out.dst
        if not isinstance(vec_node, nodes.AccessNode):
            return 0
        # ``y = (a * y) @ v``: the init below would zero ``y`` unordered with the read that builds the matrix.
        if touched_elsewhere(sdfg, state, out_node, out_subset):
            return 0
        state.remove_node(node)
        # A connector may not take the name of a container, symbol or constant of the SDFG
        taken = set(sdfg.arrays) | set(sdfg.symbols) | set(sdfg.constants)
        m, v, o = (find_new_name(name, taken) for name in ("__gv_m", "__gv_v", "__gv_o"))
        # y = 0, then y[i] += M[i, j] * v[j]; the zeroed node orders the init before the accumulation
        zeroed = state.add_access(out_name)
        out_param = out_params[0]
        state.add_mapped_tasklet(
            f"{node.label}_init",
            {out_param: ranges[out_param]},
            {},
            f"{o} = 0",
            {o: Memlet(f"{out_name}[{offset_expr(out_subset, out_params)}]")},
            external_edges=True,
            output_nodes={out_name: zeroed},
        )
        entry = state.add_mapped_tasklet(
            f"{node.label}_gemv",
            ranges,
            {
                m: Memlet(f"{mat_name}[{offset_expr(mat_subset, mat_params)}]"),
                v: Memlet(f"{vec_name}[{offset_expr(vec_subset, vec_params)}]"),
            },
            f"{o} = {m} * {v}",
            {o: with_wcr(Memlet(f"{out_name}[{offset_expr(out_subset, out_params)}]"), "+")},
            external_edges=True,
            input_nodes={mat_name: mat_node, vec_name: vec_node},
            output_nodes={out_name: out_node},
        )[1]
        state.add_nedge(zeroed, entry, Memlet())
        return 1

    def lift_libnode_loops(self, sdfg: dace.SDFG, candidates: list[LoopRegion]) -> int:
        """Lift loop nests around one contraction library node to one ``Einsum`` each."""
        gone: OrderedSet[LoopRegion] = OrderedSet()
        count = 0
        for loop in candidates:
            if loop in gone:
                continue
            contraction = library_contraction(sdfg, loop)
            if contraction is None:
                continue
            for region in loop.all_control_flow_regions():
                gone.add(region)
            new_state = replace_loop_with_state(loop.parent_graph, loop, loop.label + "_contraction")
            add_einsum(sdfg, new_state, loop.label + "_contraction", contraction, reuse=False)
            if contraction.dead_zeros is not None:
                contraction.dead_zeros.remove()
            count += 1
        return count

    def lift_libnode_maps(self, sdfg: dace.SDFG) -> int:
        """Lift map nests around one contraction library node to one ``Einsum`` each."""
        count = 0
        for state in list(sdfg.states()):
            if not any(isinstance(n, CONTRACTION_TYPES) for n in state.nodes()):
                continue
            for entry in [n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]:
                contraction = library_contraction(sdfg, entry, state)
                if contraction is None:
                    continue
                roots = [op.root for op in contraction.operands] + [contraction.output.root]
                sources = OrderedSet(e.src for e in state.in_edges(entry))
                outside = [*sources, *(e.dst for e in state.out_edges(state.exit_node(entry)))]
                state.remove_nodes_from(state.scope_subgraph(entry, include_entry=True, include_exit=True).nodes())
                einsum = add_einsum(sdfg, state, entry.map.label + "_contraction", contraction, reuse=True)
                state.remove_nodes_from(
                    [n for n in OrderedSet(outside) if n not in roots and n in state.nodes() and state.degree(n) == 0]
                )
                # A source the einsum does not read (the prior value of an accumulated ``X``) still orders the
                # nest after its producer: beta=1 reads ``X`` in place through the output edge.
                for n in sources:
                    if n not in roots and n in state.nodes():
                        state.add_nedge(n, einsum, Memlet())
                count += 1
        return count

    def replace_nest(
        self,
        cfg: ControlFlowRegion,
        outer: LoopRegion,
        plan: Plan,
        in_desc: dace.data.Data,
        d: int,
    ) -> None:
        """Splice ``outer`` out, replacing the nest with a state holding the
        transpose library node wired to the operand arrays' sub-regions."""
        was_start = cfg.start_block is outer
        in_edges = list(cfg.in_edges(outer))
        out_edges = list(cfg.out_edges(outer))
        state = cfg.add_state(outer.label + "_transpose", is_start_block=was_start)

        if d == 2:
            node = Transpose(outer.label + "_transpose", dtype=in_desc.dtype)
            in_conn, out_conn = "_inp", "_out"
        else:
            node = TensorTranspose(outer.label + "_transpose", axes=list(plan.axes))
            in_conn, out_conn = "_inp_tensor", "_out_tensor"
        state.add_node(node)

        state.add_edge(
            state.add_read(plan.in_array),
            None,
            node,
            in_conn,
            Memlet(data=plan.in_array, subset=subsets.Range(list(plan.read_range.ndrange()))),
        )
        state.add_edge(
            node,
            out_conn,
            state.add_write(plan.out_array),
            None,
            Memlet(data=plan.out_array, subset=subsets.Range(list(plan.write_range.ndrange()))),
        )

        for e in in_edges:
            cfg.add_edge(e.src, state, e.data)
        for e in out_edges:
            cfg.add_edge(state, e.dst, e.data)
        cfg.remove_node(outer)

    def replace_scalar_with_einsum(self, parent: ControlFlowRegion, loop: LoopRegion, specs: list[EinsumSpec]) -> None:
        """One state per summand's ``Einsum``, in order, where the loop was."""
        label = loop.label + "_einsum"
        state = replace_loop_with_state(parent, loop, label)
        for index, spec in enumerate(specs):
            if index:
                state = parent.add_state_after(state, f"{label}_{index}")
            self.emit_scalar_einsum(state, label, spec, fold_zeros=not index)

    def emit_scalar_einsum(self, state: SDFGState, label: str, spec: EinsumSpec, fold_zeros: bool) -> None:
        """Wire ``spec``'s one ``Einsum`` into ``state``, staging its prepared operands and folding zero betas."""
        inputs = []
        for conn, array, subset, dtype in spec.inputs:
            source, read = state.add_read(array), copy.deepcopy(subset)
            for prepared_conn, op, mask, mask_scalars in spec.prepared:
                if prepared_conn == conn:
                    source, read = prepared_copy(state, source, subset, op, mask, mask_scalars)
            inputs.append((conn, dtype, source, None, Memlet(data=source.data, subset=read)))
        out_conn, out_array, out_subset, out_dtype = spec.output
        output = (
            out_conn,
            out_dtype,
            state.add_write(out_array),
            None,
            Memlet(data=out_array, subset=copy.deepcopy(out_subset)),
        )
        node = wire_einsum(state, label, spec.einsum_str, spec.alpha, spec.beta, inputs, output)
        # Folding onto zeros stored just before the nest (``C[:] = 0``) is overwriting; covered, they are dead.
        if fold_zeros:
            node.beta, dead = fold_zero_beta(state, out_array, out_subset, node.beta)
            if dead is not None:
                dead.remove()

    def replace_with_transpose_spec(self, parent: ControlFlowRegion, loop: LoopRegion, spec: TransposeSpec) -> None:
        """Replace ``loop`` with one state holding ``spec``'s ``Transpose``, read from and written whole."""
        state = replace_loop_with_state(parent, loop, loop.label + "_transpose")
        node = Transpose(loop.label + "_transpose", dtype=spec.dtype)
        state.add_node(node)
        state.add_edge(
            state.add_read(spec.src), None, node, "_inp", Memlet(data=spec.src, subset=copy.deepcopy(spec.src_subset))
        )
        state.add_edge(
            node, "_out", state.add_write(spec.dst), None, Memlet(data=spec.dst, subset=copy.deepcopy(spec.dst_subset))
        )


__all__ = ["LiftContractions", "add_einsum"]
