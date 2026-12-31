# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimize array access strides: give every map axis the direction and the nest the order that walk memory forwards
at unit stride innermost.

**Direction.** A map axis whose accesses all descend (``b[N-1-i] = a[N-1-i]``) is relabelled ``i -> lo + hi - i``
(:func:`reverse_descending_maps`), so they ascend: a map has no iteration order, and the substitution maps the range
onto itself one to one. Only unit-stride axes whose every access is affine in the parameter with a coefficient whose
sign is decided (a number, or a symbol the facts at the map prove negative) are flipped; one ascending access keeps
the axis as it is.

**Order.** Permute perfectly-nested map dimensions and loops to minimize array access strides.

This pass rewrites perfect map nests (a level may carry several parameters) so that the innermost map parameter
indexes the contiguous (smallest-stride) array axis with a unit coefficient.
The transformation is purely a reordering of the loop nest: it never changes
the iteration space, the body, or the memlets' data, so the resulting SDFG is
numerically identical to the input.

The deterministic ordering is a pure function of the body's access pattern,
which makes the pass idempotent (a second run finds the nest already
canonical and performs no further interchange):

1. For every array access reachable inside the innermost map scope, the
   linear coefficient of each map parameter is extracted per array axis
   using ``dace.symbolic``. An axis indexed by a parameter with unit
   coefficient is a candidate "stride home" for that parameter.
2. Each parameter receives a score equal to the smallest array stride it
   linearly indexes with a unit coefficient (``+inf`` if it never does). The
   parameter whose smallest indexed stride is smallest belongs innermost.
3. Equal minima are ordered by the total of the unit-coefficient strides a
   parameter indexes (larger outside); still equal (or not comparable)
   scores keep their current relative order (a stable sort).

The desired permutation is realized exclusively through a sequence of legal
adjacent :class:`~dace.transformation.dataflow.map_interchange.MapInterchange`
applications (an adjacent-transposition bubble sort). An interchange that is
not legal at its turn is skipped rather than raising, so the pass degrades
gracefully on nests it cannot fully reorder.

Perfect loop nests (``LoopRegion`` chains, slotted before every ``LoopTo*`` lifting pass: once a recurrence is lifted to
a ``Scan`` libnode no loop is left to interchange) move a unit-stride DOALL loop innermost. TSVC ``s231``::

    for i in 0:N:            # i indexes the UNIT-STRIDE column of aa[j, i]
        for j in 1:N:        # j carries the recurrence aa[j, i] = aa[j-1, i] + ...
            aa[j, i] = aa[j - 1, i] + bb[j, i]

With ``i`` outermost the parallel axis is the strided one. The interchange to ``for j: for i:`` makes the unit-stride
``i`` a contiguous map and leaves ``j`` a plain loop. Soundness takes no dependence analysis of its own: a loop that
carries no dependence at its own level may be swapped with the loop directly inside it, because every dependence is
then carried outside the pair or ``=`` at that level, and neither turns a lexicographically positive direction vector
negative. The judgement is taken on the loop at its ORIGINAL position (the ``LoopToMap`` oracle,
``loop_parallelizes``): "DOALL once innermost" does not imply the swap was legal (``a[j, i] = a[j + 1, i - 1]`` with
``i`` outermost is parallel innermost, and the swap reverses its dependence). The bubble also reverts when the moved
loop is not DOALL once innermost, or when it costs a parallel level. The interchange swaps the loop control of the two
regions (``loop_variable``, ``init_statement``, ``loop_condition``, ``update_statement``, ``inverted``): the body
names the variables, so no node moves. A trapezoid pair (an inner start affine in the outer variable, TSVC ``s1232``)
is rebuilt with a ``min`` bound. A nest is a chain of loops whose body is exactly the next loop.
"""

import functools
import re
from collections.abc import Iterator

import sympy
from ordered_set import OrderedSet

from dace import SDFG, dtypes, properties, symbolic
from dace import data as dt
from dace.optionals import required
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import LoopRegion, SDFGState, SymbolResolver
from dace.subsets import Range
from dace.symbolic import as_basic, as_expr, pystr_to_symbolic, symstr
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.dataflow.map_interchange import MapInterchange
from dace.transformation.passes import contract_facts
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession, loop_parallelizes

#: Sentinel score for a parameter that never indexes any axis with a unit
#: coefficient (it has no contiguous "home" and is sorted outermost).
NO_HOME_SCORE = sympy.oo


def score_to_float(value: object) -> float:
    """Best-effort conversion of a (possibly symbolic) score to a sortable float.

    Non-numeric symbolic values cannot be reliably ordered, so they map to
    ``+inf`` (treated as the worst/largest stride and sorted outermost).

    :param value: A number or ``sympy`` expression.
    :returns: A finite float, or ``+inf`` for non-numeric symbolic input.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def by_name(expr: object, outer: dict[str, object]) -> object:
    """``expr`` with every free symbol named in ``outer`` replaced by its value. By name: a symbol's identity also
    carries its dtype, which a nested SDFG's symbol need not share with the enclosing one."""
    repl = {free: outer[str(free)] for free in as_basic(expr).free_symbols if str(free) in outer}
    return as_basic(expr).subs(repl, simultaneous=True) if repl else expr


def access_begins(
    edges, sdfg: SDFG, nested_nodes=(), outer: dict[str, object] | None = None
) -> Iterator[tuple[dt.Array, object, list[object]]]:
    """Every array access of ``edges`` as ``(descriptor, memlet, per-axis start index)``, then the accesses inside
    each nested SDFG at an edge's end or in ``nested_nodes``, their symbols written in the enclosing names through
    the symbol mapping. A body the frontend left nested (indirect reads through index tables) shows its strides
    this way; its own boundary memlets often cover whole arrays and say nothing."""
    outer = outer or {}
    nested: OrderedSet[nodes.NestedSDFG] = OrderedSet(nested_nodes)
    for edge in edges:
        for node in (edge.src, edge.dst):
            if isinstance(node, nodes.NestedSDFG):
                nested.add(node)
        memlet = edge.data
        if memlet is None or memlet.data is None:
            continue
        desc = sdfg.arrays.get(memlet.data)
        if not isinstance(desc, dt.Array) or memlet.subset is None or len(memlet.subset) != len(desc.strides):
            continue
        # A subset bound may be a SymExpr (main and approximate expressions): its main one is the index
        begins = [by_name(as_expr(pystr_to_symbolic(rng[0])), outer) for rng in memlet.subset.ndrange()]
        yield desc, memlet, begins
    for node in nested:
        mapping = {name: by_name(pystr_to_symbolic(value), outer) for name, value in node.symbol_mapping.items()}
        inner_edges = [edge for state in node.sdfg.states() for edge in state.edges()]
        yield from access_begins(inner_edges, node.sdfg, (), mapping)


def score_indexed_strides(edges, sdfg, var_names) -> dict[str, tuple[object, object, object]]:
    """Score how each name in ``var_names`` indexes arrays across ``edges``.

    For every array memlet on an edge, each axis the variable indexes is
    examined. A variable "homes" on an axis when it appears there with unit
    absolute coefficient; that axis's absolute stride is then a contiguity
    score. Strides of other listed variables are zeroed out so the per-variable
    constant offset reflects only that variable's contribution.

    Shared by :class:`MinimizeAccessStrides` (map-nest reordering) and the
    loop<->map interchange gate, which both rank variables by indexed stride.

    :param edges: Iterable of graph edges to scan (each carrying a ``Memlet``).
    :param sdfg: The SDFG owning the arrays (for descriptor strides).
    :param var_names: The variable names to score.
    :returns: ``{name: (min_home_stride, total_home_stride, abs_offset_sum)}``.
              ``min_home_stride`` is :data:`NO_HOME_SCORE` when the variable
              never homes on any axis; ``total_home_stride`` sums home strides
              over all accesses (repeated contiguous accesses weigh more);
              ``abs_offset_sum`` accumulates the absolute constant offsets.
    """
    return score_accesses(access_begins(edges, sdfg), var_names)


def smallest_stride(strides: list[sympy.Expr]) -> object:
    """The ``Min`` of ``strides``, or ``NO_HOME_SCORE`` without any. Only the numbers are compared: SymPy compares every
    pair of arguments to evaluate a symbolic ``Min``, and :func:`score_to_float` takes a score that depends on a symbol
    for unknown."""
    numbers = [stride for stride in strides if stride.is_number]
    others = [stride for stride in strides if not stride.is_number]
    if numbers:
        others.append(min(numbers))
    if not others:
        return NO_HOME_SCORE
    return others[0] if len(others) == 1 else sympy.Min(*others, evaluate=False)


def score_accesses(accesses, var_names) -> dict[str, tuple[object, object, object]]:
    """:func:`score_indexed_strides` over ``(descriptor, memlet, begins)`` accesses (:func:`access_begins`). A test that
    compares two variables on ONE access scores the accesses one at a time: an edge into a nested SDFG stands for every
    access of its body."""
    var_set = set(var_names)
    min_candidates: dict[str, list[object]] = {v: [] for v in var_set}
    min_seen: dict[str, set[object]] = {v: set() for v in var_set}
    total_stride: dict[str, object] = dict.fromkeys(var_set, sympy.S.Zero)
    offset_sum: dict[str, object] = dict.fromkeys(var_set, sympy.S.Zero)
    for desc, memlet, begins in accesses:
        for index_expr, stride in zip(begins, desc.strides):
            # The expression may carry the map parameter as a plain sympy
            # ``Symbol`` while ``pystr_to_symbolic`` returns a DaCe ``symbol``.
            # Coefficient extraction is object-sensitive, so resolve each name to
            # the actual symbol instance present in the expression.
            symbols_by_name = {str(s): s for s in index_expr.free_symbols if str(s) in var_set}
            if not symbols_by_name:
                continue
            stride_expr = as_expr(pystr_to_symbolic(stride) if isinstance(stride, str) else stride)
            stride_val = stride_expr if symbolic.fast_nonnegative(stride_expr) else sympy.Abs(stride_expr)
            for vname, vsym in symbols_by_name.items():
                coeff = as_expr(index_expr).coeff(as_expr(vsym), 1)
                if coeff == 0:
                    continue
                others = {s: 0 for name, s in symbols_by_name.items() if name != vname}
                constant = index_expr.subs(others).subs({vsym: 0})
                offset_sum[vname] = offset_sum[vname] + sympy.Abs(constant)
                if sympy.Abs(coeff) == 1:
                    total_stride[vname] = total_stride[vname] + stride_val
                    if stride_val not in min_seen[vname]:
                        min_seen[vname].add(stride_val)
                        min_candidates[vname].append(stride_val)
    min_stride = {name: smallest_stride(strides) for name, strides in min_candidates.items()}
    return {v: (min_stride[v], total_stride[v], offset_sum[v]) for v in var_set}


def index_step(index: object, name: str) -> object | None:
    """How far ``index`` moves per step of the variable ``name``: its coefficient, seen through a clamp
    (``Min(N - 1, Max(0, i + j))`` moves by 1), or ``None`` for any other form (an indirect or modular index)."""
    expr = as_basic(index)
    if name not in {str(s) for s in expr.free_symbols}:
        return sympy.S.Zero
    if expr.is_Symbol:
        return sympy.S.One
    steps = [index_step(arg, name) for arg in expr.args]
    if None in steps:
        return None
    if expr.is_Add:
        return sympy.Add(*steps)
    moving = [step for step in steps if step != 0]
    if len(moving) != 1:
        return None
    if isinstance(expr, (sympy.Min, sympy.Max)):
        return moving[0]
    if expr.is_Mul:
        return sympy.Mul(moving[0], *(arg for arg, step in zip(expr.args, steps) if step == 0))
    return None


def strided_accesses(accesses, names: list[str]) -> dict[str, int]:
    """For each variable of ``names``, the number of ``accesses`` (``(descriptor, per-axis index)``) that move by more
    than one element per step of it. One that is not provably a step of 0 or 1 element counts."""
    count = dict.fromkeys(names, 0)
    for desc, indices in accesses:
        for name in names:
            steps = [index_step(index, name) for index in indices]
            if None in steps:
                count[name] += 1
                continue
            moved = sympy.Add(*(step * as_expr(pystr_to_symbolic(str(s))) for step, s in zip(steps, desc.strides)))
            count[name] += symbolic.simplify(moved) not in (-1, 0, 1)
    return count


class UndecidableStride(Exception):
    """Two stride scores whose relative magnitude does not follow from the shape contract."""


def cancel_common_positive_factors(left: sympy.Expr, right: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr]:
    """Cancel multiplicative factors shared by ``left`` and ``right`` when every cancelled factor is provably positive
    under positive array extents (e.g. ``C * D * H * W`` vs ``D * H * W`` -> ``C`` vs ``1``)."""
    # Z3 may not order products of several extents: what is left is linear in the common case
    if not (isinstance(left, sympy.Mul) or isinstance(right, sympy.Mul)):
        return left, right
    l_factors = list(sympy.Mul.make_args(left))
    r_factors = list(sympy.Mul.make_args(right))
    if len(l_factors) <= 1 and len(r_factors) <= 1:
        return left, right
    r_remaining = list(r_factors)
    l_kept: list[sympy.Expr] = []
    cancelled = False
    for factor in l_factors:
        if factor in r_remaining and (
            isinstance(factor, sympy.Symbol)
            or (factor.is_Number and factor.is_positive)
            or isinstance(factor, sympy.Abs)
            or symbolic.fast_positive(factor)
        ):
            r_remaining.remove(factor)
            cancelled = True
        else:
            l_kept.append(factor)
    if not cancelled:
        return left, right
    return sympy.Mul(*l_kept) if l_kept else sympy.S.One, sympy.Mul(*r_remaining) if r_remaining else sympy.S.One


def product_at_least_one(expr: sympy.Expr, extents) -> bool:
    """Whether a product ``expr`` is provably >= 1 under ``extents`` because each factor is provably >= 1."""
    # Asked factor by factor, as Z3 may not decide a product of several extents
    factors = sympy.Mul.make_args(expr)
    if len(factors) < 2:
        return False
    return all(symbolic.provably_le(sympy.S.One, factor, extents) for factor in factors)


def unit_minimum(score: sympy.Expr) -> sympy.Expr:
    """``1`` for a ``Min`` of strides that holds ``1``, else ``score``. A stride is an integer of at least one wherever
    its array is not empty, but no proof shows that of every extent expression (``IfExpr``), so comparing the ``Min``
    itself could call it strictly smaller than ``1``."""
    return sympy.S.One if isinstance(score, sympy.Min) and sympy.S.One in score.args else score


def stride_difference_sign(a, b) -> int:
    """``-1``/``0``/``1`` as ``a`` is less than / equal to / greater than ``b``.

    An array's strides are PRODUCTS OF ITS SHAPE EXTENTS, and an extent is at least one wherever the
    array exists at all, so a symbolic stride is not an undecidable one: ``1`` versus ``LEN_2D`` and
    ``M`` versus ``N*M`` both follow from that. The symbols are rebuilt ``positive`` here rather than
    read off the incoming expression because assumptions do not survive the string round trip a
    stride takes to reach this pass.

    A pair that genuinely does not follow (``N*M`` versus ``M + K``) raises
    :class:`UndecidableStride`, which leaves the nest untouched -- the behaviour this pass had for
    every symbolic shape before.
    """
    left = unit_minimum(as_expr(pystr_to_symbolic(a) if isinstance(a, str) else a))
    right = unit_minimum(as_expr(pystr_to_symbolic(b) if isinstance(b, str) else b))
    if left == right:
        return 0
    # A parameter without a home walks a stride the scores do not tell: only the unit stride is known to be no larger
    if NO_HOME_SCORE in (left, right):
        if sympy.S.One in (left, right):
            return -1 if left == sympy.S.One else 1
        raise UndecidableStride(f"{a} vs {b}")
    if left.is_number and right.is_number:
        return -1 if left < right else 1
    left, right = cancel_common_positive_factors(left, right)
    if left == right:
        return 0
    if left.is_number and right.is_number:
        return -1 if left < right else 1
    if not (left.atoms(sympy.Function) or right.atoms(sympy.Function)):
        diff = symbolic.simplify(left - right)
        if diff == 0:
            return 0
        if as_basic(diff).is_number:
            return -1 if diff < 0 else 1
    symbols = frozenset(sym.name for sym in (left.free_symbols | right.free_symbols))
    extents = contract_facts.contract_facts(as_basic(left - right), positive=symbols)
    # A multi-factor symbolic stride compared against 1 (e.g. ``C * D_out * H_out * W_out`` vs ``1``) is >= 1 whenever
    # every factor is >= 1, without expanding the product into a multivariate polynomial.
    if left == sympy.S.One and product_at_least_one(right, extents):
        return 0 if symbolic.provably_le(right, sympy.S.One, extents) else -1
    if right == sympy.S.One and product_at_least_one(left, extents):
        return 0 if symbolic.provably_le(left, sympy.S.One, extents) else 1
    # Non-STRICT: ``1`` vs ``LEN_2D`` orders, though the two coincide at ``LEN_2D == 1``. Both orders proven make the
    # scores equal (``1`` vs ``Min(1, M)``): a tie, which keeps the stable sort's current order, where answering
    # ``-1`` both ways let the sort's comparison order decide. A score is the ``Min`` of a parameter's home strides,
    # which :func:`~dace.symbolic.provably_at_most` takes apart.
    at_most, at_least = (symbolic.provably_le(x, y, extents) for x, y in ((left, right), (right, left)))
    if at_most != at_least:
        return -1 if at_most else 1
    if at_most:
        return 0
    raise UndecidableStride(f"{a} vs {b}")


def stride_score_sign(left: tuple[object, object, object], right: tuple[object, object, object]) -> int:
    """``-1``/``0``/``1`` as the parameter scored ``left`` belongs inside / tied with / outside the one scored
    ``right`` (scores of :func:`score_indexed_strides`): the smaller minimal home stride is inner, and equal minima
    go to the smaller total; an undecided total leaves the tie. Raises :class:`UndecidableStride` if the minima
    compare undecidably."""
    if sign := stride_difference_sign(left[0], right[0]):
        return sign
    try:
        return stride_difference_sign(left[1], right[1])
    except UndecidableStride:
        return 0


def min_stride_order(edges, sdfg: SDFG, params: list[str]) -> list[int] | None:
    """The outer-to-inner order of ``params`` by the strides they index in the memlets of ``edges``.

    Descending minimal unit-coefficient stride (the smallest belongs innermost). Equal minima: the parameter that
    strides over fewer accesses (:func:`strided_accesses`) goes inside (``o[i, j] = f[i*N + j] * c[j, i]`` keeps
    ``j`` innermost), then the one with the smaller total of those strides (``x[i, j, k, l] * y[l, i, j, k]`` puts
    ``k`` inside ``l``). Equal pairs, and minima that tie with an undecidable total, keep their order (a
    stable sort). No tie-break on the accesses' constant offsets: they say nothing about locality (lavamd's
    all-pairs nest).

    :returns: ``order[k]``, the index into ``params`` that belongs at depth ``k``; ``None`` if two scores compare
              undecidably (:func:`stride_difference_sign`).
    """
    accesses = list(access_begins(edges, sdfg))
    scores = score_accesses(accesses, params)
    strided = strided_accesses([(desc, begins) for desc, _, begins in accesses], params)

    def compare(i: int, j: int) -> int:
        first, second = params[i], params[j]
        if not stride_difference_sign(scores[first][0], scores[second][0]) and strided[first] != strided[second]:
            return -1 if strided[first] > strided[second] else 1
        return -stride_score_sign(scores[first], scores[second])

    try:
        return sorted(range(len(params)), key=functools.cmp_to_key(compare))
    except UndecidableStride:
        return None


def interchangeable_levels(outer: nodes.MapEntry, inner: nodes.MapEntry) -> bool:
    """Whether ``inner`` may trade places with ``outer``: not across a GPU schedule boundary, where the order is the
    offload's (a kernel's thread axes around each thread's loop over a SMALL axis). Host schedules interchange freely:
    ``MapExpansion`` leaves its inner levels ``Sequential`` without deciding anything."""
    schedules = {outer.map.schedule, inner.map.schedule}
    return len(schedules) == 1 or not schedules & set(dtypes.GPU_SCHEDULES)


def loop_meta(loop: LoopRegion) -> tuple:
    """The loop control of ``loop``: variable, init, condition, update, inverted."""
    return (loop.loop_variable, loop.init_statement, loop.loop_condition, loop.update_statement, loop.inverted)


def set_loop_meta(loop: LoopRegion, meta: tuple) -> None:
    """Restore what :func:`loop_meta` read."""
    loop.loop_variable, loop.init_statement, loop.loop_condition, loop.update_statement, loop.inverted = meta


def loop_tokens(text: str) -> set[str]:
    """Identifiers appearing in ``text``."""
    return set(re.findall(r"\b[A-Za-z_]\w*\b", text))


def loop_control_tokens(loop: LoopRegion) -> set[str]:
    """Identifiers appearing anywhere in ``loop``'s control."""
    tokens: set[str] = set()
    for block in (loop.init_statement, loop.loop_condition, loop.update_statement):
        if block is not None:
            tokens |= loop_tokens(block.as_string)
    return tokens


def bounds_independent(outer: LoopRegion, inner: LoopRegion) -> bool:
    """Whether neither loop's bounds name the other's variable (a rectangular iteration space)."""
    return inner.loop_variable not in loop_control_tokens(outer) and outer.loop_variable not in loop_control_tokens(
        inner
    )


def perfect_loop_nests(sdfg: SDFG) -> list[list[LoopRegion]]:
    """The maximal chains ``[L0, .., Ln-1]`` (outer to inner, ``n >= 2``) of plain forward loops whose body is exactly
    the next loop. Only chain tops seed a chain, so each nest is returned once."""
    inners: set[int] = set()
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            blocks = list(region.nodes())
            if len(blocks) == 1 and isinstance(blocks[0], LoopRegion):
                inners.add(id(blocks[0]))

    chains: list[list[LoopRegion]] = []
    for region in sdfg.all_control_flow_regions():
        if not isinstance(region, LoopRegion) or id(region) in inners:
            continue
        chain = [region]
        blocks = list(region.nodes())
        while len(blocks) == 1 and isinstance(blocks[0], LoopRegion):
            chain.append(blocks[0])
            blocks = list(blocks[0].nodes())
        if len(chain) >= 2 and all(loop.loop_variable and not loop.inverted for loop in chain):
            chains.append(chain)
    return chains


def swap_loop_trapezoid(outer: LoopRegion, inner: LoopRegion) -> bool:
    """Interchange a trapezoidal pair by rebuilding both loops' bounds.

    For an inner loop STARTING at an affine function of the outer variable (TSVC ``s1232``),
    ``{j0 <= j <= j1, c*j + d <= i <= i1}`` with ``c > 0`` is exactly
    ``{c*j0 + d <= i <= i1, j0 <= j <= min(j1, (i - d) // c)}``. Anything else is refused.

    :return: Whether the pair was interchanged.
    """
    ovar, ivar = outer.loop_variable, inner.loop_variable
    if ivar in loop_control_tokens(outer):
        return False
    for block in (inner.loop_condition, inner.update_statement):
        if block is not None and ovar in loop_tokens(block.as_string):
            return False
    if loop_analysis.get_loop_stride(outer) != 1 or loop_analysis.get_loop_stride(inner) != 1:
        return False

    j0 = loop_analysis.get_init_assignment(outer)
    j1 = loop_analysis.get_loop_end(outer)
    i0 = loop_analysis.get_init_assignment(inner)
    i1 = loop_analysis.get_loop_end(inner)
    if any(b is None for b in (j0, j1, i0, i1)):
        return False

    osym = pystr_to_symbolic(ovar)
    c = as_expr(i0).coeff(as_expr(osym), 1)
    d = symbolic.simplify(i0 - required(c) * osym)
    if osym in as_basic(d).free_symbols:
        return False
    # Integrality and signs of the bounds' symbols are facts of the SDFG, not of the expressions
    facts = SymbolResolver().facts_at(outer.parent_graph)
    positive = symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.POSITIVE, required(c)), facts)
    if not symbolic.provably_integer(required(c), facts) or positive is not symbolic.Truth.TRUE:
        return False
    # ``py_floor`` is a floor division, printed as C's ``/``, which rounds a negative numerator the wrong way: the
    # rewrite is only taken where the new outer loop starts at or above ``d``.
    if not symbolic.provably_nonnegative(required(c) * j0, facts):
        return False

    floor_expr = symstr(symbolic.py_floor(pystr_to_symbolic(ivar) - d, c))
    outer.loop_variable, inner.loop_variable = ivar, ovar
    outer.init_statement = CodeBlock(ivar + " = " + symstr(required(c) * j0 + d))
    outer.loop_condition = CodeBlock(ivar + " <= " + symstr(i1))
    outer.update_statement = CodeBlock(ivar + " = " + ivar + " + 1")
    inner.init_statement = CodeBlock(ovar + " = " + symstr(j0))
    inner.loop_condition = CodeBlock(ovar + " <= min(" + symstr(j1) + ", " + floor_expr + ")")
    inner.update_statement = CodeBlock(ovar + " = " + ovar + " + 1")
    return True


def swap_loop_control(a: LoopRegion, b: LoopRegion) -> None:
    """Swap the loop control of two regions: the interchange, as the body names the variables."""
    meta_a, meta_b = loop_meta(a), loop_meta(b)
    set_loop_meta(a, meta_b)
    set_loop_meta(b, meta_a)


def unit_stride_loop_vars(sdfg: SDFG, innermost: LoopRegion, loop_vars: set[str]) -> set[str]:
    """The ``loop_vars`` that index a stride-1 array axis with a unit coefficient in the innermost loop's body."""
    edges = [edge for state in innermost.states() for edge in state.edges()]
    scores = score_indexed_strides(edges, sdfg, loop_vars)
    unit = set()
    for name, score in scores.items():
        min_home_stride = score[0]
        if min_home_stride is NO_HOME_SCORE:
            continue
        try:
            if stride_difference_sign(min_home_stride, 1) == 0:
                unit.add(name)
        except UndecidableStride:
            continue
    return unit


def bubble_loop_to_inner(chain: list[LoopRegion], pos: int, session: ProbeSession) -> bool:
    """Bubble ``chain[pos]``'s loop variable to the innermost slot by adjacent control swaps, and revert the whole
    bubble on failure. Each swap keeps a rectangular iteration space or rebuilds a trapezoid. Legality comes from the
    moved loop being DOALL at its ORIGINAL level; the DOALL re-check after the move is the benefit guard.
    ``session`` shares the probes' analysis while the nest stands; every swap and revert makes it forget the SDFG."""
    sdfg = chain[0].sdfg

    def doall(loop: LoopRegion) -> bool:
        return loop_parallelizes(loop, session=session)

    if not doall(chain[pos]):
        return False
    doall_before = sum(1 for loop in chain if doall(loop))
    snapshot = [loop_meta(loop) for loop in chain]

    def revert() -> None:
        # Restore rather than re-swap: a trapezoid rewrite is not its own inverse.
        for loop, meta in zip(chain, snapshot):
            set_loop_meta(loop, meta)
        session.forget(sdfg)

    for k in range(pos, len(chain) - 1):
        if bounds_independent(chain[k], chain[k + 1]):
            swap_loop_control(chain[k], chain[k + 1])
        elif not swap_loop_trapezoid(chain[k], chain[k + 1]):
            revert()
            return False
    session.forget(sdfg)
    # The unit-stride loop carries a dependence once innermost (or the body is multi-statement before fission)
    if not doall(chain[-1]):
        revert()
        return False
    # A LEGAL interchange can still cost a parallel level: the trapezoid rewrite leaves the new outer loop a
    # ``min``/``py_floor`` bound that ``LoopToMap`` will not take, trading two maps for one map and a loop.
    if sum(1 for loop in chain if doall(loop)) < doall_before:
        revert()
        return False
    return True


def interchange_loop_nest(sdfg: SDFG, chain: list[LoopRegion], session: ProbeSession) -> int:
    """Bubble the unit-stride DOALL loop of ``chain`` nearest the inner slot to the innermost one.
    :return: 1 if an interchange was committed, else 0."""
    loop_vars = [loop.loop_variable for loop in chain]
    unit_vars = unit_stride_loop_vars(sdfg, chain[-1], set(loop_vars))
    # Interchange only helps by moving an OUTER unit-stride axis inward
    if not unit_vars or loop_vars[-1] in unit_vars:
        return 0
    for pos in range(len(chain) - 2, -1, -1):
        if loop_vars[pos] in unit_vars and bubble_loop_to_inner(chain, pos, session):
            return 1
    return 0


def access_coefficients(
    state: SDFGState, entry: nodes.MapEntry, param: str, symbols: SymbolResolver | None = None
) -> list[int | None] | None:
    """Sign of ``param``'s coefficient in every data access inside ``entry``'s scope."""
    sym = symbolic.pystr_to_symbolic(param)
    # Only a symbolic coefficient needs the facts at ``entry``; a number's sign is its own
    facts = None
    signs: list[int | None] = []
    for edge in state.scope_subgraph(entry).edges():
        if edge.data is None or edge.data.is_empty():
            continue
        for subset in (edge.data.subset, edge.data.other_subset):
            if not isinstance(subset, Range):
                continue
            for rng in subset.ranges:
                for expr in rng:
                    if not isinstance(expr, sympy.Basic) or sym not in expr.free_symbols:
                        continue
                    coeff = as_expr(expr).coeff(as_expr(sym), 1)
                    # Affine iff removing the linear term leaves the parameter behind entirely.
                    if (
                        sym in required(coeff).free_symbols
                        or sym in as_basic(symbolic.simplify(expr - coeff * sym)).free_symbols
                    ):
                        return None
                    if coeff.is_Number:
                        if coeff == 0:
                            return None
                        if coeff > 0:
                            return [1]  # one ascending access keeps the map as it is, whatever the rest reads
                        signs.append(-1)
                        continue
                    if facts is None:
                        facts = (SymbolResolver() if symbols is None else symbols).facts_at(state, entry)
                    if (
                        symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.NEGATIVE, required(coeff)), facts)
                        is symbolic.Truth.TRUE
                    ):
                        signs.append(-1)
                    elif (
                        symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.POSITIVE, required(coeff)), facts)
                        is symbolic.Truth.TRUE
                    ):
                        return [1]
                    else:
                        return None  # a sign we cannot decide is not a direction we may flip
    return signs


def reverse_descending_maps(sdfg: SDFG) -> int | None:
    """Flip every map parameter whose accesses all descend, in place."""
    flipped = 0
    for g in sdfg.all_sdfgs_recursive():
        for state in g.states():
            for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
                # The facts at ``entry`` hold around it
                symbols = SymbolResolver()
                for dim, param in enumerate(entry.map.params):
                    begin, end, step = entry.map.range[dim]
                    if not symbolic.provably_equal(step, 1):
                        continue  # lo + hi - p only re-covers the range at unit stride
                    signs = access_coefficients(state, entry, param, symbols)
                    if not signs or any(required(s) > 0 for s in signs):
                        continue
                    state.scope_subgraph(entry).replace(
                        param, f"({symbolic.symstr(begin)} + {symbolic.symstr(end)} - {param})"
                    )
                    flipped += 1
    return flipped or None


@properties.make_properties
class MinimizeAccessStrides(ppl.Pass):
    """Flip map axes whose accesses all descend, then reorder perfect map nests so the innermost parameter has minimal stride, and perfect loop nests so a unit-stride
    DOALL loop is innermost.

    See the module docstring for the full design and the deterministic ordering key. The pass only emits adjacent
    ``MapInterchange`` applications and loop interchanges that are legal, and therefore preserves the SDFG's
    numerical result.
    """

    CATEGORY: str = "Optimization Preparation"
    #: Whether this run split a map, so the SDFG's memlets need one propagation at the end.
    _expanded: bool = False

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Memlets | ppl.Modifies.Tasklets | ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.Memlets | ppl.Modifies.Nodes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, object]) -> int | None:
        """Apply the pass to ``sdfg``.

        :param sdfg: The SDFG to canonicalize.
        :returns: The number of map splits and interchanges applied, or ``None`` if nothing was modified.
        """
        applied = reverse_descending_maps(sdfg) or 0
        self._expanded = False
        # Nested SDFGs too: a nest inside one (a loop body nested in a map) is as free to reorder as a top-level one
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                applied += self._process_state(state, nested)
            # One analysis for the probes of every nest: rebuilding it per probe made each one rescan the loop bodies
            session = ProbeSession()
            for chain in perfect_loop_nests(nested):
                applied += interchange_loop_nest(nested, chain, session)
        if self._expanded:
            propagate_memlets_sdfg(sdfg)
        return applied or None

    def _process_state(self, state: SDFGState, sdfg: SDFG) -> int:
        """Find and reorder every top-level perfect map nest in one state.

        :param state: The state to scan.
        :param sdfg: The SDFG owning ``state`` (for data descriptors).
        :returns: The number of adjacent interchanges applied in this state.
        """
        scope_children = state.scope_children()
        applied = 0
        for node in [n for n in scope_children[None] if isinstance(n, nodes.MapEntry)]:
            nest = self._collect_perfect_nest(state, node, scope_children)
            if sum(len(me.map.params) for me in nest) < 2:
                continue
            swaps = self._reorder_nest(state, sdfg, nest)
            if swaps:
                applied += swaps
                scope_children = state.scope_children()
        return applied

    def _collect_perfect_nest(
        self, state: SDFGState, outer: nodes.MapEntry, scope_children: dict[nodes.Node | None, list[nodes.Node]]
    ) -> list[nodes.MapEntry]:
        """Collect the chain of perfectly-nested map entries.

        A level is part of the perfect nest only if its scope contains exactly
        one child node and that node is the next map entry, and the two do not
        straddle a GPU schedule boundary (:func:`interchangeable_levels`). A level
        may carry several parameters: :meth:`_reorder_nest` splits it into one
        map per parameter only when the permutation needs to.

        :param state: The containing state.
        :param outer: The outermost candidate map entry.
        :param scope_children: Precomputed scope-children mapping for ``state``.
        :returns: The list of map entries from outermost to innermost.
        """
        nest: list[nodes.MapEntry] = []
        current: nodes.MapEntry | None = outer
        while current is not None:
            nest.append(current)
            # ``scope_children`` always lists the scope's own MapExit; the nest
            # is perfect only if the sole remaining child is the next map.
            exit_node = state.exit_node(current)
            body = [c for c in scope_children.get(current, []) if c is not exit_node]
            inner_maps = [c for c in body if isinstance(c, nodes.MapEntry)]
            if len(body) == 1 and len(inner_maps) == 1 and interchangeable_levels(current, inner_maps[0]):
                current = inner_maps[0]
            else:
                current = None
        return nest

    def _reorder_nest(self, state: SDFGState, sdfg: SDFG, nest: list[nodes.MapEntry]) -> int:
        """Compute the canonical order for ``nest`` and realize it.

        :param state: The containing state.
        :param sdfg: The SDFG owning ``state``.
        :param nest: Map entries from outermost to innermost.
        :returns: The number of map splits and adjacent interchanges applied.
        """
        params = [param for me in nest for param in me.map.params]
        # The innermost entry and exit belong to the scan: the per-iteration memlets live on their edges
        body = state.scope_subgraph(nest[-1], include_entry=True, include_exit=True)
        order = min_stride_order(body.edges(), sdfg, params)
        # ``order[k]`` is the original index that should end up at depth ``k``.
        if order is None or order == list(range(len(params))):
            return 0
        # A multi-parameter level is split into one map per parameter, in its own order, so the permutation
        # below runs over single-parameter levels; the collapse stage that follows this pass joins the
        # reordered chain again. Each split counts as a rewrite even if no interchange then proves legal.
        applied = 0
        outer = nest[0]
        for entry in nest:
            if len(entry.map.params) > 1:
                # The expansion propagates its own scope; the whole-SDFG propagation ``apply_to`` would add per split
                # runs once, at the end of the pass.
                MapExpansion.apply_to(
                    sdfg,
                    options={"inner_schedule": None},
                    map_entry=entry,
                    verify=False,
                    save=False,
                    annotate=False,
                )
                self._expanded = True
                applied += 1
        if applied:
            nest = self._collect_perfect_nest(state, outer, state.scope_children())
            if [me.map.params for me in nest] != [[param] for param in params]:
                return applied

        # Bubble-sort the target depth of the map at each depth, using only adjacent transpositions, each realized by a
        # single MapInterchange (outer = depth k, inner = k+1). The target depths are the INVERSE of ``order``: sorting
        # ``order`` itself realizes its inverse, which differs for a cycle (k, i, j -> i, j, k would end as j, k, i).
        target = [0] * len(order)
        for depth, index in enumerate(order):
            target[index] = depth
        n = len(target)
        for end in range(n - 1, 0, -1):
            for k in range(end):
                if target[k] > target[k + 1]:
                    if self._swap_adjacent(sdfg, nest, k):
                        target[k], target[k + 1] = target[k + 1], target[k]
                        applied += 1
        return applied

    def _swap_adjacent(self, sdfg: SDFG, nest: list[nodes.MapEntry], depth: int) -> bool:
        """Interchange the maps at ``depth`` and ``depth + 1`` if legal.

        On success ``nest`` is updated in place to reflect the new ordering.

        :param sdfg: The SDFG owning the nest.
        :param nest: Map entries (mutated in place on success).
        :param depth: Zero-based depth of the outer of the adjacent pair.
        :returns: True if the interchange was applied, False if it was skipped.
        """
        outer_entry = nest[depth]
        inner_entry = nest[depth + 1]
        # ``transform_bounds``: a triangular / trapezoidal nest is exactly the shape whose traversal
        # order is worth fixing and the one a plain swap refuses, because the inner range mentions
        # the outer parameter. TSVC ``s1232`` (``for j: for i in range(j*VLEN, N): aa[i, j] = ...``)
        # keeps a stride-``N`` innermost loop without it -- the pass scores the nest correctly and
        # then cannot act on the score.
        options = {"transform_bounds": True}
        if not MapInterchange.can_be_applied_to(
            sdfg, options=options, outer_map_entry=outer_entry, inner_map_entry=inner_entry
        ):
            return False
        MapInterchange.apply_to(
            sdfg, options=options, outer_map_entry=outer_entry, inner_map_entry=inner_entry, verify=False, save=False
        )
        nest[depth], nest[depth + 1] = inner_entry, outer_entry
        return True
