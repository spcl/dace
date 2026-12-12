# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lift contraction nests to library nodes, one family row at a time.

A loop or map nest computing ``C[out] (+)= prod(A_k[idx_k])`` over summed indices becomes one library node;
each row below is one property of that contraction (a predicate in
:mod:`dace.transformation.passes.canonicalize.idiom_recognition.contraction`) with the member pass it replaces.
The rewrite is one function over the row; a new kernel adds a row, never a pass.

| Row | Property | Replaces | Emits |
|---|---|---|---|
| PERMUTATION | ``is_permutation``: one operand, a permuted index, no sum | ``LoopToTranspose`` | ``Transpose`` / ``TensorTranspose`` |
| RANK_K_UPDATE | ``rank_k_update``: ``C += A A^T`` (syrk) or ``C += A B^T + B A^T`` (syr2k) into a triangle | ``LoopToRankKUpdate`` | ``Syrk`` / ``Syr2k`` |
| SYMMETRIC_OPERAND | ``symmetric_operand``: exactly one square operand (the symmetric one) | ``LoopToSymm`` | ``Symm`` |
| FUSED_GEMV | elementwise producer feeding one operand: a matrix-vector product over a private elementwise matrix | ``FuseElementwiseIntoGemv`` | an init map and a WCR accumulation map, for fusion with the producer |
| NESTED_LIBNODE | ``library_contraction``: nest around one contraction library node, index maps composed | ``NestToContraction`` | ``Einsum`` |
"""

import dataclasses
from collections.abc import Sequence
from typing import Any, NamedTuple

import sympy
from sympy.core.function import AppliedUndef

import dace
from dace import data, subsets, symbolic
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.blas.nodes.symm import Symm
from dace.libraries.blas.nodes.syr2k import Syr2k
from dace.libraries.blas.nodes.syrk import Syrk
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.narrowing import as_basic, as_expr
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.annotate_loop_kinds import CONTRACTION_TYPES
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops, index_loops
from dace.transformation.passes.canonicalize.idiom_recognition.contraction import (
    Contraction,
    library_contraction,
    match_copy_chain,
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
from dace.transformation.transformation import explicit_cf_compatible
from dace.utils import find_new_name


def const_pos_int(value: symbolic.SymbolicType) -> int | None:
    """``value`` as a positive Python ``int`` if constant, else ``None``."""
    try:
        s = symbolic.simplify(symbolic.pystr_to_symbolic(str(value)))
    except Exception:
        return None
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
    try:
        coeff = symbolic.simplify(sympy.diff(idx, v))
        off = symbolic.simplify(idx - coeff * v)
    except Exception:
        return None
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
    if dict.fromkeys(axis_of_var) != dict.fromkeys(loop_var_syms):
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
            e.data.data == name
            and subsets.intersects(e.data.subset, out_subset, sdfg.facts()) is not symbolic.Truth.FALSE
            for e in state.all_edges(n)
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
    """``for k: <one triangle nest adding a term of k to C>`` (stride permutation moves the inner product loop out
    once distribution has split ``C *= beta`` away): the inner nest's summary and its value summed over ``k``."""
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
    stores one domain of the same output over the same rows: distribution splits symm's scatter from its row
    finish."""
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
    written = {**first.written, **second.written}
    return Summary(first.output, first.var, first.extent, first.ascending, merged, written), other, first, second


def match_symm(sdfg: dace.SDFG, loop: LoopRegion, parent: ControlFlowRegion | None = None) -> SymmMatch | None:
    """The symm ``loop`` computes; with ``parent``, also over ``loop`` and the next loop when distribution split the
    two (:attr:`SymmMatch.folded` names that loop)."""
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


def add_einsum(
    sdfg: dace.SDFG, state: SDFGState, label: str, contraction: Contraction, reuse: bool
) -> nodes.LibraryNode:
    """Wire ``contraction`` as one ``Einsum`` node: fresh accesses for a loop lift, in-nest roots for a map lift."""
    axes = contraction.axes
    node = Einsum(label)
    node.einsum_str = contraction.einsum_str
    node.alpha = contraction.alpha
    node.beta = contraction.beta
    state.add_node(node)
    reads: dict[str, nodes.AccessNode] = {}
    for i, operand in enumerate(contraction.operands):
        conn = f"_ein{i:02d}"
        node.add_in_connector(conn)
        if not reuse and operand.array not in reads:
            reads[operand.array] = state.add_read(operand.array)
        src = operand.root if reuse else reads[operand.array]
        state.add_edge(src, None, node, conn, Memlet(data=operand.array, subset=widened(sdfg, operand, axes)))
    output = contraction.output
    node.add_out_connector("_out")
    dst = output.root if reuse else state.add_write(output.array)
    state.add_edge(node, "_out", dst, None, Memlet(data=output.array, subset=widened(sdfg, output, axes)))
    return node


@explicit_cf_compatible
class LiftContractions(ppl.Pass):
    """Lift a contraction nest to its library node.

    PERMUTATION row (moved from ``LoopToTranspose``): a pure tensor-permutation loop nest becomes a ``Transpose``
    (2-D) or ``TensorTranspose`` (N-D) library node.
    RANK_K_UPDATE row (moved from ``LoopToRankKUpdate``): a hand-written symmetric rank-k / rank-2k update nest
    becomes a ``Syrk`` / ``Syr2k`` node.
    SYMMETRIC_OPERAND row (moved from ``LoopToSymm``): a hand-written symmetric matrix-multiply nest becomes a
    ``Symm`` node.
    FUSED_GEMV row (moved from ``FuseElementwiseIntoGemv``): a matrix-vector product over an elementwise map's
    private matrix becomes an init map and a WCR accumulation map, so fusion removes the matrix.
    NESTED_LIBNODE row (moved from ``NestToContraction``): a perfect loop or map nest around one contraction library
    node becomes one ``Einsum`` with the index maps composed.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # The rank-k and symmetric-operand rows fold neighboring scale / split loops into empty states, a CFG
        # change worth one more sweep; the permutation row alone never needed the rerun.
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        for entry in candidate_loops(sdfg, pipeline_results):
            # A lift of an enclosing nest removed this loop with it
            if entry.loop in entry.parent.nodes() and self.try_lift(entry.parent, entry.loop, entry.owner):
                count += 1
        # NESTED_LIBNODE row: a nest around one contraction library node becomes one ``Einsum``. Fresh index
        # after the permutation lifts above removed loops with them. This precedes the FUSED_GEMV row, matching
        # NestToContraction's earlier pipeline site.
        indexed = index_loops(sdfg)
        for sd in sdfg.all_sdfgs_recursive():
            if not any(isinstance(n, CONTRACTION_TYPES) for state in sd.states() for n in state.nodes()):
                continue
            lifted = self.lift_libnode_loops(sd, [entry.loop for entry in indexed if entry.owner is sd])
            lifted += self.lift_libnode_maps(sd)
            if lifted:
                count += lifted
                indexed = index_loops(sdfg)
        count += self.lower_fused_gemvs(sdfg)
        return count or None

    def try_lift(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        # One family pass, three disjoint rows (copies vs triangle updates vs symmetric-operand products): the
        # permutation check is syntactic and runs first; symmetric-operand runs before rank-k, preserving the old
        # :62 pass order in which ``LoopToSymm`` claimed a nest before ``LoopToRankKUpdate`` saw it.
        return (
            self.try_permutation(cfg, outer, sdfg)
            or self.try_symm(cfg, outer, sdfg)
            or self.try_rank_k(cfg, outer, sdfg)
        )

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
        self.replace_nest(cfg, outer, sdfg, plan, in_desc, out_desc, d)
        return True

    def try_rank_k(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        # RANK_K_UPDATE row: the loop-form spelling of ``rank_k_update`` -- ``C += A A^T`` or
        # ``C += A B^T + B A^T`` into one triangle. The checks below are that predicate, kept as named refusals.
        match = match_rank_k(sdfg, outer)
        if match is None:
            return False
        replace_rank_k(cfg, outer, fold_scales(cfg, outer, match))
        return True

    def try_symm(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        # SYMMETRIC_OPERAND row: the loop-form spelling of ``symmetric_operand`` -- exactly one square operand
        # (the symmetric one). The checks below are that predicate, kept as named refusals.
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
            {o: Memlet(f"{out_name}[{offset_expr(out_subset, out_params)}]", wcr="lambda x, y: x + y")},
            external_edges=True,
            input_nodes={mat_name: mat_node, vec_name: vec_node},
            output_nodes={out_name: out_node},
        )[1]
        state.add_nedge(zeroed, entry, Memlet())
        return 1

    def lift_libnode_loops(self, sdfg: dace.SDFG, candidates: list[LoopRegion]) -> int:
        """Lift loop nests around one contraction library node to one ``Einsum`` each."""
        gone: dict[LoopRegion, None] = {}
        count = 0
        for loop in candidates:
            if loop in gone:
                continue
            contraction = library_contraction(sdfg, loop)
            if contraction is None:
                continue
            for region in loop.all_control_flow_regions():
                gone[region] = None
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
                sources = dict.fromkeys(e.src for e in state.in_edges(entry))
                outside = [*sources, *(e.dst for e in state.out_edges(state.exit_node(entry)))]
                state.remove_nodes_from(state.scope_subgraph(entry, include_entry=True, include_exit=True).nodes())
                einsum = add_einsum(sdfg, state, entry.map.label + "_contraction", contraction, reuse=True)
                state.remove_nodes_from(
                    [
                        n
                        for n in dict.fromkeys(outside)
                        if n not in roots and n in state.nodes() and state.degree(n) == 0
                    ]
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
        sdfg: dace.SDFG,
        plan: Plan,
        in_desc: dace.data.Data,
        out_desc: dace.data.Data,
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


__all__ = ["LiftContractions", "add_einsum"]
