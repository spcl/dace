# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SMT-backed dependence oracle for non-affine loop-carried dependences.

The oracle is a *conservative* fallback: it asks z3 to prove the absence of a
loop-carried dependence (or the direction of the only possible dependence).
When z3 is unavailable, every query returns ``None`` and callers fall back to
their existing safe refusal.
"""

from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple

import sympy as sp

from dace import symbolic
from dace.optionals import required
from dace.sdfg.analysis.cfg import collect_enclosing_conditions  # noqa: F401 -- re-exported

try:
    import z3

    _HAS_Z3 = True
    # A collector run on another thread (pytest-xdist's receiver) finalizes terms while this thread is inside z3 with
    # the GIL released; z3's reference counts are not thread-safe, so that aborted the process. Deferred instead.
    z3.Z3_enable_concurrent_dec_ref(z3.main_ctx().ref())
except Exception:
    z3 = None  # type: ignore
    _HAS_Z3 = False


def has_z3() -> bool:
    """Whether the solver may be asked: z3 is importable."""
    return _HAS_Z3


# Solver budget in z3 resource units, not milliseconds: a wall-clock limit lets machine load flip
# a verdict. 50M units is ~8 CPU seconds at the ~6M units/s measured here, above the old 5 s
# budget; the largest oracle query measured on CloudSC ParallelizeLoops used 505 units.
DEFAULT_RLIMIT = 50_000_000

# The witness search's units for one loop, over all its queries. A unit is no fixed time: the tiled GPU nests of QE
# cegterg spend 50M units in 40-200 s, and three such queries per loop stalled the render. Every decided witness
# query measured there and on CloudSC used under 100K units.
WITNESS_RLIMIT = 10_000_000


class QuerySolver:
    """A z3 solver for one query, limited to ``rlimit`` resource units, with no wall-clock limit.

    z3 numbers the terms of a context in the order they are made and its search follows the numbers, so in a shared
    context an answer near the budget depended on the queries asked before it. Each query runs in its own context;
    callers build terms and read models in the main one."""

    spent: ClassVar[int] = 0

    def __init__(self, rlimit: int) -> None:
        self.context = required(z3).Context()
        self.solver = required(z3).Solver(ctx=self.context)
        self.solver.set("rlimit", rlimit)

    def add(self, *terms: Any) -> None:
        self.solver.add(*(term if isinstance(term, bool) else term.translate(self.context) for term in terms))

    def units(self) -> int:
        return int(self.solver.statistics().get_key_value("rlimit count"))

    def check(self) -> Any:
        before = self.units()
        verdict = self.solver.check()
        QuerySolver.spent += self.units() - before
        return verdict

    def model(self) -> Any:
        return self.solver.model().translate(required(z3).main_ctx())


def bounded_solver(rlimit: int = DEFAULT_RLIMIT) -> QuerySolver:
    """A :class:`QuerySolver` limited to ``rlimit`` units."""
    return QuerySolver(rlimit)


def spent_units() -> int:
    """The resource units the queries of this process have spent so far."""
    return QuerySolver.spent


def _z3_int(expr):
    """Wrap an expression so z3 treats it as an integer."""
    if isinstance(expr, int):
        return required(z3).IntVal(expr)
    return expr


def _pow_to_mul(base, exp):
    """Turn an integer power into a product so z3's integer solver can see it."""
    if exp == 0:
        return required(z3).IntVal(1)
    if exp < 0:
        return None  # a fraction, not an integer term
    out = base
    for _ in range(exp - 1):
        out = out * base
    return out


def _power(base: Any, exp: Any) -> Any:
    """``base ** exp`` for a symbolic ``exp``: uninterpreted, but at least 1 for ``base >= 1`` and ``exp >= 0``."""
    if base is None or exp is None or not required(z3).is_int(_z3_int(exp)):
        return None
    base, exp = _z3_int(base), _z3_int(exp)
    value = required(z3).Function("fn_pow", *[required(z3).IntSort()] * 3)(base, exp)
    return required(z3).If(required(z3).And(base >= 1, exp >= 0, value < 1), 1, value)


def _array_rank(arr: Any) -> int:
    """How many indices ``arr`` must be given before it yields a scalar."""
    rank = 0
    sort = arr.sort()
    # ``z3.is_array_sort`` takes an EXPRESSION and reads its sort; handed a sort it raises
    # ``ast is not an expression``. The sort itself is what has to be classified here.
    while isinstance(sort, required(z3).ArraySortRef):
        rank += 1
        sort = sort.range()
    return rank


def _sympy_to_z3(expr: sp.Basic, sym_cache: dict[str, Any], arr_cache: dict[str, Any]) -> Any:
    """Translate a sympy expression into a z3 integer term.

    Symbols become integer variables; array subscripts ``A[i]`` become
    ``Select(A, i)``; common integer operations are mapped directly.  Anything
    that cannot be translated returns ``None``.
    """
    if expr is None:
        return None

    if isinstance(expr, (int, sp.Integer)):
        return required(z3).IntVal(int(expr))

    if isinstance(expr, sp.Symbol):
        name = str(expr)
        if name not in sym_cache:
            sym_cache[name] = required(z3).Int(name)
        return sym_cache[name]

    if isinstance(expr, sp.Indexed):
        base = expr.base
        if not isinstance(base, sp.Symbol):
            return None
        arr_name = str(base)
        if arr_name not in arr_cache:
            arr_cache[arr_name] = required(z3).Array(arr_name, required(z3).IntSort(), required(z3).IntSort())
        arr = arr_cache[arr_name]
        if len(expr.indices) != 1:
            return None
        idx = _sympy_to_z3(expr.indices[0], sym_cache, arr_cache)
        if idx is None:
            return None
        return required(z3).Select(arr, _z3_int(idx))

    if isinstance(expr, symbolic.Subscript):
        arr_name = str(expr.args[0])
        rank = len(expr.args) - 1
        if rank < 1:
            return None
        if arr_name not in arr_cache:
            # Build a nested array type of the right rank; rank 1 is the common case.
            range_sort = required(z3).IntSort()
            for _ in range(rank - 1):
                range_sort = required(z3).ArraySort(required(z3).IntSort(), range_sort)
            arr_cache[arr_name] = required(z3).Array(arr_name, required(z3).IntSort(), range_sort)
        arr = arr_cache[arr_name]
        # The cache is keyed by NAME, so the same array read at two different ranks would apply
        # this rank's Select chain to the other's sort. z3 does not reject the ill-sorted term --
        # it SEGFAULTS inside ``Z3_solver_assert``, taking the interpreter with it. Refuse instead:
        # the two reads cannot be related here anyway.
        if _array_rank(arr) != rank:
            return None
        # Nested Select for multi-dimensional subscripts.
        cur = arr
        for idx_expr in expr.args[1:]:
            idx = _sympy_to_z3(idx_expr, sym_cache, arr_cache)
            if idx is None:
                return None
            cur = required(z3).Select(cur, _z3_int(idx))
        return cur

    if isinstance(expr, sp.Pow):
        base = _sympy_to_z3(expr.base, sym_cache, arr_cache)
        if base is None:
            return None
        exp = expr.exp
        if isinstance(exp, (int, sp.Integer)):
            return _pow_to_mul(base, int(exp))
        return _power(base, _sympy_to_z3(exp, sym_cache, arr_cache))

    if isinstance(expr, sp.Add):
        terms = [_sympy_to_z3(a, sym_cache, arr_cache) for a in expr.args]
        if any(t is None for t in terms):
            return None
        total = terms[0]
        for t in terms[1:]:
            total = total + t
        return total

    if isinstance(expr, sp.Mul):
        factors = [_sympy_to_z3(a, sym_cache, arr_cache) for a in expr.args]
        if any(f is None for f in factors):
            return None
        total = factors[0]
        for f in factors[1:]:
            total = total * f
        return total

    if isinstance(expr, sp.Max):
        args = [_sympy_to_z3(a, sym_cache, arr_cache) for a in expr.args]
        if any(a is None for a in args):
            return None
        out = args[0]
        for a in args[1:]:
            out = required(z3).If(a > out, a, out)
        return out

    if isinstance(expr, sp.Min):
        args = [_sympy_to_z3(a, sym_cache, arr_cache) for a in expr.args]
        if any(a is None for a in args):
            return None
        out = args[0]
        for a in args[1:]:
            out = required(z3).If(a < out, a, out)
        return out

    if isinstance(expr, (sp.floor, sp.ceiling)):
        # ``i // 2`` arrives as ``floor(i / 2)``: an integer numerator over a positive integer denominator floors
        # with SMT-LIB ``div``; an argument that is already an integer term is its own floor and ceiling.
        num, den = sp.fraction(sp.together(expr.args[0]))
        if den != 1:
            a = _sympy_to_z3(num, sym_cache, arr_cache)
            if a is None or not den.is_Integer or den <= 0 or not required(z3).is_int(_z3_int(a)):
                return None
            a = _z3_int(a)
            return a / int(den) if isinstance(expr, sp.floor) else -((-a) / int(den))
        return _sympy_to_z3(expr.args[0], sym_cache, arr_cache)

    if isinstance(expr, (symbolic.IfExpr, symbolic.ITE)) and len(expr.args) == 3:
        cond = _bool_to_z3(expr.args[0], sym_cache, arr_cache)
        then, other = (_sympy_to_z3(a, sym_cache, arr_cache) for a in expr.args[1:])
        if cond is None or cond is True or then is None or other is None:
            return then if cond is True else None
        return required(z3).If(cond, _z3_int(then), _z3_int(other))

    if isinstance(expr, sp.Sum):
        return sum_term(expr, sym_cache, arr_cache)

    if not isinstance(expr, sp.Function):
        return None
    args = [_sympy_to_z3(a, sym_cache, arr_cache) for a in expr.args]
    if any(a is None or not required(z3).is_int(_z3_int(a)) for a in args):
        return None
    args = [_z3_int(a) for a in args]
    name = type(expr).__name__
    If = required(z3).If
    if isinstance(expr, sp.Abs):
        return If(args[0] < 0, -args[0], args[0])
    if len(args) == 2:
        a, b = args
        # SMT-LIB ``div``/``mod`` floor for a positive divisor only; the negative one goes through ``-a / -b``
        floor = If(b < 0, (-a) / (-b), a / b)
        if isinstance(expr, symbolic.py_floor):
            return floor
        if isinstance(expr, symbolic.int_floor):
            # C's truncation: the floor where the quotient is nonnegative, else the ceiling
            ceiling = -If(b < 0, a / (-b), (-a) / b)
            And, Or = required(z3).And, required(z3).Or
            return If(Or(And(a >= 0, b > 0), And(a <= 0, b < 0)), floor, ceiling)
        if isinstance(expr, symbolic.int_ceil):
            return -If(b < 0, a / (-b), (-a) / b)
        # Python's floored modulo (``py_mod`` is its spelling for the code generator): the sign of the divisor
        if isinstance(expr, sp.Mod) or name == "py_mod":
            return If(b < 0, -((-a) % (-b)), a % b)
        # C's truncated modulo: the sign of the dividend
        if isinstance(expr, symbolic.CMod):
            return If(a < 0, -((-a) % If(b < 0, -b, b)), a % If(b < 0, -b, b))
        if isinstance(expr, symbolic.ipow):
            return _power(a, b)
    # Any other function is uninterpreted: equal arguments give equal values, which is all a proof for every
    # interpretation may rely on
    return required(z3).Function(f"fn_{name}", *[required(z3).IntSort()] * (len(args) + 1))(*args)


def sum_term(expr: sp.Sum, sym_cache: dict[str, Any], arr_cache: dict[str, Any]) -> Any:
    """``expr`` as an uninterpreted function of its summand, a lambda over the bound variable, and its two limits: sums
    of one summand over one range are one value, and nothing else is known of a sum."""
    if len(expr.limits) != 1:
        return None
    z = required(z3)
    name, low, high = expr.limits[0]
    # The bound variable is no symbol of the program: it hides one of its name in the summand alone
    bound = z.Int(str(name))
    summand = _sympy_to_z3(expr.function, {**sym_cache, str(name): bound}, arr_cache)
    lo, hi = (_sympy_to_z3(end, sym_cache, arr_cache) for end in (low, high))
    if any(term is None or not z.is_int(_z3_int(term)) for term in (summand, lo, hi)):
        return None
    # One spelling per summand, whatever order its terms were written in
    body = z.Lambda([bound], z.simplify(_z3_int(summand), som=True, sort_sums=True))
    total = z.Function("sum", z.ArraySort(z.IntSort(), z.IntSort()), z.IntSort(), z.IntSort(), z.IntSort())
    return total(body, _z3_int(lo), _z3_int(hi))


def element_predicate(expr: sp.Rel, sym_cache: dict[str, Any], arr_cache: dict[str, Any]) -> Any:
    """A comparison of one array element with a floating-point constant (``c[i] > 0.0``) as an uninterpreted predicate
    of the element's index: two reads of one element agree on it, and nothing else is assumed of the value."""
    load, constant = (expr.lhs, expr.rhs) if isinstance(expr.lhs, symbolic.Subscript) else (expr.rhs, expr.lhs)
    if not isinstance(load, symbolic.Subscript) or not isinstance(constant, sp.Float) or len(load.args) != 2:
        return None
    index = _sympy_to_z3(load.args[1], sym_cache, arr_cache)
    if index is None or not required(z3).is_int(index):
        return None
    z = required(z3)
    side = "l" if load is expr.lhs else "r"
    name = f"{load.args[0]}_{type(expr).__name__}_{side}_{constant}"
    return z.Function(name, z.IntSort(), z.BoolSort())(index)


def _bool_to_z3(expr: sp.Basic, sym_cache: dict[str, Any], arr_cache: dict[str, Any]) -> Any:
    """Translate a sympy boolean into a z3 boolean."""
    if expr is None or expr is True:
        return True

    if isinstance(expr, sp.Rel):
        lhs = _sympy_to_z3(expr.lhs, sym_cache, arr_cache)
        rhs = _sympy_to_z3(expr.rhs, sym_cache, arr_cache)
        if lhs is None or rhs is None:
            return element_predicate(expr, sym_cache, arr_cache)
        if isinstance(expr, sp.StrictLessThan):
            return lhs < rhs
        if isinstance(expr, sp.LessThan):
            return lhs <= rhs
        if isinstance(expr, sp.StrictGreaterThan):
            return lhs > rhs
        if isinstance(expr, sp.GreaterThan):
            return lhs >= rhs
        if isinstance(expr, sp.Equality):
            return lhs == rhs
        if isinstance(expr, sp.Ne):
            return lhs != rhs
        return None

    # DaCe's own connectives, which a PARSED condition is built from: ``pystr_to_symbolic``
    # keeps ``AND`` / ``OR`` / ``NOT`` as function nodes rather than folding them to sympy's,
    # so a guard collected off a ConditionalBlock arrives in this form and used to fall through
    # to ``None`` here -- silently disarming every guard-dependent proof.
    func = str(expr.func) if isinstance(expr, sp.Basic) else ""
    if func in ("AND", "OR"):
        args = [_bool_to_z3(a, sym_cache, arr_cache) for a in expr.args]
        if any(a is None for a in args):
            return None
        joiner = required(z3).And if func == "AND" else required(z3).Or
        out = args[0]
        for a in args[1:]:
            out = joiner(out, a)
        return out

    if func == "NOT":
        arg = _bool_to_z3(expr.args[0], sym_cache, arr_cache)
        return None if arg is None else required(z3).Not(arg)

    if isinstance(expr, sp.And):
        args = [_bool_to_z3(a, sym_cache, arr_cache) for a in expr.args]
        if any(a is None for a in args):
            return None
        out = args[0]
        for a in args[1:]:
            out = required(z3).And(out, a)
        return out

    if isinstance(expr, sp.Or):
        args = [_bool_to_z3(a, sym_cache, arr_cache) for a in expr.args]
        if any(a is None for a in args):
            return None
        out = args[0]
        for a in args[1:]:
            out = required(z3).Or(out, a)
        return out

    if isinstance(expr, sp.Not):
        arg = _bool_to_z3(expr.args[0], sym_cache, arr_cache)
        if arg is None:
            return None
        return required(z3).Not(arg)

    return None


def iteration_copy(name: str, iteration: str) -> Any:
    """The z3 constant for the value ``name`` has in one of the iterations compared. Its quote keeps it apart from every
    symbol of the program: a program may well have an ``i_1`` next to the ``i`` it is asked about."""
    return required(z3).Int(f"{name}'{iteration}")


def _iter_bounds(i: Any, start: Any, end: Any, step: Any, widen: bool = False) -> list[Any]:
    """z3 constraints that put ``i`` inside the strided iteration domain.

    :param widen: Leave out a bound z3 cannot express (``32 * 2**b``) instead of giving up: for a caller proving a
                  property of EVERY pair of iterations, a larger domain only makes the proof harder, never wrong.
    """
    if isinstance(start, (int, sp.Integer)):
        start_z = required(z3).IntVal(int(start))
    else:
        start_z = _sympy_to_z3(start, {}, {})
    if isinstance(end, (int, sp.Integer)):
        end_z = required(z3).IntVal(int(end))
    else:
        end_z = _sympy_to_z3(end, {}, {})
    # Both bounds must be INTEGER terms. A bound that translated to an array read (or anything
    # else non-arithmetic) builds an ill-sorted ``i >= start``, and z3 answers that by aborting the
    # process inside ``Z3_solver_assert`` rather than raising -- so it has to be caught here.
    start_z, end_z = (None if b is None or not required(z3).is_int(b) else b for b in (start_z, end_z))
    if (start_z is None or end_z is None) and not (widen and (start_z is not None or end_z is not None)):
        return []
    try:
        step_v = int(symbolic.evaluate(step, {}))
    except Exception:
        step_v = 0
    if step_v == 0:
        # The direction is unknown, and guessing it is not safe in either direction: a
        # ``start <= i <= end`` box is EMPTY for a backward loop, an empty antecedent makes every
        # implication vacuously valid, and every caller here reads validity as "provably disjoint".
        # Refuse to bound instead -- callers treat the absence of bounds as inconclusive.
        return []
    # DaCe loop bounds are inclusive and stated in ITERATION order, so a negative step counts DOWN
    # from ``start`` to ``end`` and the interval is the other way round.
    lo, hi = (start_z, end_z) if step_v > 0 else (end_z, start_z)
    cons = [*([] if lo is None else [i >= lo]), *([] if hi is None else [i <= hi])]
    if abs(step_v) != 1 and start_z is not None:
        # (i - start) % |step| == 0, so the solver knows two distinct iterations are a whole
        # stride apart rather than adjacent. ``z3.SRem`` is bitvector-only and raises on an
        # Int term, so it silently lost this constraint and every strided loop was reasoned about
        # as if it stepped by one. ``%`` is SMT-LIB ``mod``; the magnitude is what is asked for
        # because divisibility does not care which way the loop travels.
        cons.append((i - start_z) % required(z3).IntVal(abs(step_v)) == 0)
    return cons


def prove_unsat(antecedent: Any, consequent: Any, rlimit: int = DEFAULT_RLIMIT) -> bool | None:
    """Return ``True`` if ``antecedent => consequent`` is valid (consequent holds
    for every model of antecedent), ``False`` if a counter-model exists, and
    ``None`` if the solver gives up or the encoding failed."""
    # An ill-sorted term reaches z3 as a process ABORT, not an exception, so every query is
    # sort-checked before the solver sees it. Callers build these from translated sympy, where a
    # single untranslatable subterm can leave a non-boolean behind.
    if not (required(z3).is_bool(antecedent) and required(z3).is_bool(consequent)):
        return None
    s = bounded_solver(rlimit)
    s.add(antecedent)
    s.add(required(z3).Not(consequent))
    try:
        r = s.check()
        if r == required(z3).unsat:
            return True
        if r == required(z3).sat:
            return False
        return None
    except Exception:
        return None


def assumed(antecedent: Any, domain_assumptions: sp.Basic | None, facts: Any, terms: list[Any]) -> Any:
    """``antecedent`` with the caller's ``domain_assumptions`` and what ``facts`` (a
    :class:`~dace.transformation.passes.parallelization.facts.SolverFacts`) let the solver assume about ``terms``."""
    extra = []
    if domain_assumptions is not None:
        dom = _bool_to_z3(domain_assumptions, {}, {})
        if dom is not None:
            extra.append(dom)
    if facts is not None:
        extra += facts.axioms(terms)
    return required(z3).And(antecedent, *extra) if extra else antecedent


def prove_assuming(
    antecedent: Any,
    consequent: Any,
    domain_assumptions: sp.Basic | None,
    facts: Any,
    terms: list[Any],
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None:
    """:func:`prove_unsat` under :func:`assumed`; a proof tells ``facts`` that the facts it was offered held."""
    result = prove_unsat(assumed(antecedent, domain_assumptions, facts, terms), consequent, rlimit)
    if result is True and facts is not None:
        facts.confirm()
    return result


def prove_injective_write(
    write_expr: sp.Basic,
    itervar: str,
    start: Any,
    end: Any,
    step: Any = 1,
    domain_assumptions: sp.Basic | None = None,
    rlimit: int = DEFAULT_RLIMIT,
    facts: Any = None,
    guard: sp.Basic = sp.true,
) -> bool | None:
    """Prove that distinct iterations write to distinct locations.

    :param write_expr: The write-index expression in terms of ``itervar``.
    :param guard: The condition the write runs under, over ``itervar`` and symbols the loop never changes: only
                  iterations that satisfy it write, so two of them must differ.
    :returns: ``True`` if z3 proves injectivity; ``False``/``None`` otherwise.
    """
    if not _HAS_Z3:
        return None

    sym_cache: dict[str, Any] = {}
    arr_cache: dict[str, Any] = {}

    i1 = iteration_copy(itervar, "1")
    i2 = iteration_copy(itervar, "2")
    sym_cache[itervar] = i1
    w1 = _sympy_to_z3(write_expr, sym_cache, arr_cache)
    sym_cache[itervar] = i2
    w2 = _sympy_to_z3(write_expr, sym_cache, arr_cache)
    if w1 is None or w2 is None:
        return None

    bounds = _iter_bounds(i1, start, end, step, widen=True) + _iter_bounds(i2, start, end, step, widen=True)
    if not bounds:
        return None

    runs = []
    for copy in (i1, i2):
        sym_cache[itervar] = copy
        held = _bool_to_z3(guard, sym_cache, arr_cache) if guard != sp.true else True
        if held is None:
            return None
        runs += [] if held is True else [held]
    antecedent = required(z3).And(i1 != i2, *bounds, *runs)
    return prove_assuming(antecedent, w1 != w2, domain_assumptions, facts, [w1, w2, *bounds], rlimit)


def prove_disjoint_write_ranges(
    lo_expr: sp.Basic,
    hi_expr: sp.Basic,
    itervar: str,
    start: Any,
    end: Any,
    step: Any = 1,
    domain_assumptions: sp.Basic | None = None,
    rlimit: int = DEFAULT_RLIMIT,
    facts: Any = None,
) -> bool | None:
    """Prove that distinct iterations write to non-overlapping RANGES.

    The range form of :func:`prove_injective_write`: an iteration writes the inclusive interval
    ``[lo(i), hi(i)]`` rather than the single element ``write_expr(i)``, and the property that
    makes the loop parallel is that two distinct iterations' intervals never intersect. Chunked
    rewrites produce exactly this shape -- anti-dependence chunking writes
    ``[i, Min(N - 2, i + 4095)]`` with ``step = 4096``, where the tail clamp defeats the affine
    ``a*i+b`` matcher even though the chunks are plainly disjoint.

    Two inclusive intervals intersect iff ``lo1 <= hi2 and lo2 <= hi1``; an empty interval
    (``lo > hi``) makes that conjunction false, so an iteration that writes nothing is handled by
    the same formula.

    :param lo_expr: Lower bound of the written interval, in terms of ``itervar``.
    :param hi_expr: Upper (inclusive) bound of the written interval, in terms of ``itervar``.
    :returns: ``True`` if z3 proves disjointness; ``False``/``None`` otherwise.
    """
    if not _HAS_Z3:
        return None

    sym_cache: dict[str, Any] = {}
    arr_cache: dict[str, Any] = {}

    i1 = iteration_copy(itervar, "1")
    i2 = iteration_copy(itervar, "2")
    sym_cache[itervar] = i1
    lo1 = _sympy_to_z3(lo_expr, sym_cache, arr_cache)
    hi1 = _sympy_to_z3(hi_expr, sym_cache, arr_cache)
    sym_cache[itervar] = i2
    lo2 = _sympy_to_z3(lo_expr, sym_cache, arr_cache)
    hi2 = _sympy_to_z3(hi_expr, sym_cache, arr_cache)
    if lo1 is None or hi1 is None or lo2 is None or hi2 is None:
        return None

    bounds = _iter_bounds(i1, start, end, step, widen=True) + _iter_bounds(i2, start, end, step, widen=True)
    if not bounds:
        return None

    antecedent = required(z3).And(i1 != i2, *bounds)
    consequent = required(z3).Not(required(z3).And(lo1 <= hi2, lo2 <= hi1))
    return prove_assuming(antecedent, consequent, domain_assumptions, facts, [lo1, hi1, lo2, hi2, *bounds], rlimit)


def prove_disjoint_access_boxes(
    box1: list[Any],
    box2: list[Any],
    itervar: str,
    start: Any,
    end: Any,
    step: Any = 1,
    domain_assumptions: sp.Basic | None = None,
    rlimit: int = DEFAULT_RLIMIT,
    facts: Any = None,
) -> bool | None:
    """Prove that two MULTI-DIMENSIONAL range accesses never touch the same element on
    two different iterations.

    The multi-dimensional generalization of :func:`prove_disjoint_write_ranges`, which compares one
    interval expression against itself. Here each access is its own box -- a list of one inclusive
    ``(lo, hi)`` interval per dimension, both in terms of ``itervar`` -- so the two can index the
    iteration variable in DIFFERENT dimensions. That is the shape a mirrored triangular access has:
    polybench covariance writes ``cov[i, i:M]`` and ``cov[i:M, i]`` and reads the first back, and
    those boxes intersect only on the diagonal of a single iteration. No dimension is disjoint on
    its own and neither box is a point, so the per-dimension and affine-certificate tests both
    abstain.

    A ``True`` verdict says the two accesses are independent ACROSS iterations, which serves both a
    write/write pair (neither ordering is observable) and a read/write pair (any alias has distance
    zero, so it lives inside one iteration whose body order is preserved).

    SOUNDNESS: every symbol but ``itervar`` becomes ONE z3 constant shared by both boxes, which
    describes the loop only while that symbol holds a single value for its whole execution. A symbol
    that varies INSIDE the body takes independent values in the two iterations and sharing it
    manufactures a bogus proof, so the caller must screen those out first (see
    ``loop_varying_symbols``).

    Two boxes intersect iff EVERY dimension's intervals intersect, and two inclusive intervals
    intersect iff ``lo1 <= hi2 and lo2 <= hi1``; an empty interval (``lo > hi``) falsifies its
    dimension, so an iteration that writes nothing is covered by the same formula. An inner stride
    only thins an interval, so proving the boxes disjoint proves the written sets disjoint whatever
    the strides are.

    :param box1: Inclusive ``(lo, hi)`` bounds of the first access, one pair per dimension.
    :param box2: The same for the second access; must have the same rank.
    :returns: ``True`` if z3 proves disjointness; ``False``/``None`` otherwise.
    """
    if not _HAS_Z3:
        return None
    if len(box1) != len(box2) or not box1:
        return None

    # One cache pair for both boxes, so every symbol and array read outside ``itervar`` is the SAME
    # z3 constant on both sides -- a per-call cache would compare two unrelated uninterpreted terms.
    sym_cache: dict[str, Any] = {}
    arr_cache: dict[str, Any] = {}
    i1 = iteration_copy(itervar, "1")
    i2 = iteration_copy(itervar, "2")
    intersects = []
    for (lo1, hi1), (lo2, hi2) in zip(box1, box2):
        sym_cache[itervar] = i1
        a1 = _sympy_to_z3(lo1, sym_cache, arr_cache)
        b1 = _sympy_to_z3(hi1, sym_cache, arr_cache)
        sym_cache[itervar] = i2
        a2 = _sympy_to_z3(lo2, sym_cache, arr_cache)
        b2 = _sympy_to_z3(hi2, sym_cache, arr_cache)
        # Every bound must be an INTEGER term. A partially-applied array read comes back as an
        # array, and comparing one with ``<=`` builds an ill-sorted term that segfaults z3 rather
        # than raising, so the check has to happen before the term is built, not inside the solver.
        if any(t is None or not required(z3).is_int(t) for t in (a1, b1, a2, b2)):
            return None
        intersects += [a1 <= b2, a2 <= b1]

    bounds = _iter_bounds(i1, start, end, step, widen=True) + _iter_bounds(i2, start, end, step, widen=True)
    if not bounds:
        return None

    antecedent = required(z3).And(i1 != i2, *bounds)
    consequent = required(z3).Not(required(z3).And(*intersects))
    return prove_assuming(antecedent, consequent, domain_assumptions, facts, [*intersects, *bounds], rlimit)


def _overlap_pair(
    write_expr: sp.Basic,
    read_expr: sp.Basic,
    read_guard: sp.Basic | None,
    itervar: str,
    start: Any,
    end: Any,
    step: Any,
    order: str,
    domain_assumptions: sp.Basic | None = None,
    facts: Any = None,
    write_guard: sp.Basic | None = None,
    private: tuple[str, ...] = (),
) -> bool | None:
    """Prove/disprove an overlap of the requested order.

    ``order`` is ``'raw'`` (a write iteration precedes a read iteration),
    ``'raw_le'`` (a write iteration precedes *or equals* it) or ``'war'`` (a write
    iteration follows a read iteration).  The read access is optionally guarded by
    ``read_guard``, the write by ``write_guard``. ``write_expr`` and ``read_expr`` may be tuples, one index per
    dimension. ``private`` are symbols each iteration sets on its own (inner loop counters): each side gets its own
    unconstrained copy, so a conflict at any two of their values counts.
    """
    sym_cache: dict[str, Any] = {}
    arr_cache: dict[str, Any] = {}

    def side(suffix: str, exprs: tuple[sp.Basic, ...], guard: sp.Basic | None) -> tuple[list[Any], Any] | None:
        for name in (itervar, *private):
            sym_cache[name] = iteration_copy(name, suffix)
        zs = [_sympy_to_z3(e, sym_cache, arr_cache) for e in exprs]
        gz = _bool_to_z3(guard, sym_cache, arr_cache) if guard is not None else True
        return None if gz is None or any(z is None for z in zs) else (zs, gz)

    write_side = side("w", write_expr if isinstance(write_expr, tuple) else (write_expr,), write_guard)
    i_w = sym_cache[itervar]
    read_side = side("r", read_expr if isinstance(read_expr, tuple) else (read_expr,), read_guard)
    i_r = sym_cache[itervar]
    if write_side is None or read_side is None or len(write_side[0]) != len(read_side[0]):
        return None
    (wzs, wg), (rzs, gz) = write_side, read_side

    bounds = _iter_bounds(i_w, start, end, step) + _iter_bounds(i_r, start, end, step)
    if not bounds:
        return None

    # Bounds exist only for a numeric step; a negative one runs the larger iterator first
    w, r = (i_w, i_r) if int(symbolic.evaluate(step, {})) > 0 else (-i_w, -i_r)
    if order == "raw":
        order_cons = w < r
    elif order == "raw_le":
        order_cons = w <= r
    else:
        order_cons = w > r
    guards = [g for g in (wg, gz) if g is not True]
    terms = [*wzs, *rzs, *bounds, *guards]
    antecedent = required(z3).And(order_cons, *bounds, *guards)
    differ = required(z3).Or(*[wd != rd for wd, rd in zip(wzs, rzs)])
    return prove_assuming(antecedent, differ, domain_assumptions, facts, terms)


def prove_read_ahead(
    read_expr: sp.Basic,
    write_expr: sp.Basic,
    itervar: str,
    start: Any,
    end: Any,
    step: Any = 1,
    read_guard: sp.Basic | None = None,
    domain_assumptions: sp.Basic | None = None,
    facts: Any = None,
) -> bool | None:
    """Prove that a read only ever touches elements no iteration up to and including its own
    has written -- the precondition for breaking an anti-dependence by snapshotting.

    Stricter than a ``'WAR'`` verdict from :func:`classify_read_write_pair`, which excludes only
    a STRICTLY earlier write. A same-iteration alias must be excluded too: redirecting such a
    read to a pre-loop snapshot would hand it the stale original instead of the value its own
    iteration just wrote.

    :returns: ``True`` when the solver proves it, ``False``/``None`` otherwise.
    """
    if not _HAS_Z3:
        return None
    return _overlap_pair(
        write_expr, read_expr, read_guard, itervar, start, end, step, "raw_le", domain_assumptions, facts
    )


def prove_no_write_after_read(
    read_expr: sp.Basic,
    write_expr: sp.Basic,
    itervar: str,
    start: Any,
    end: Any,
    step: Any = 1,
    read_guard: sp.Basic | None = None,
    domain_assumptions: sp.Basic | None = None,
    facts: Any = None,
) -> bool | None:
    """Prove that no iteration AFTER the reader's own writes the element it reads.

    The other half of :func:`prove_read_ahead`, which covers the iterations up to and including
    the reader's own. Both True means the read never aliases the write in any iteration at all --
    there is no dependence of either direction to break, so a snapshot-rename would buy nothing
    and only add a copy.

    :returns: ``True`` when the solver proves it, ``False``/``None`` otherwise.
    """
    if not _HAS_Z3:
        return None
    return _overlap_pair(write_expr, read_expr, read_guard, itervar, start, end, step, "war", domain_assumptions, facts)


def classify_read_write_pair(
    read_expr: sp.Basic,
    write_expr: sp.Basic,
    itervar: str,
    start: Any,
    end: Any,
    step: Any = 1,
    read_guard: sp.Basic | None = None,
    domain_assumptions: sp.Basic | None = None,
    facts: Any = None,
    write_guard: sp.Basic | None = None,
    private: tuple[str, ...] = (),
) -> str | None:
    """Classify a single read/write pair as ``'WAR'``, ``'RAW'``, ``'none'``,
    or ``None`` (inconclusive).

    The classification is *one* of:

    * ``'none'`` -- z3 proves the two accesses never alias across iterations;
    * ``'WAR'``  -- no RAW can occur, so any alias is a write-after-read that a
      snapshot-rename can break;
    * ``'RAW'``  -- a true read-after-write alias exists (must stay sequential);
    * ``None``   -- the solver gave up or the expressions could not be encoded.
    """
    if not _HAS_Z3:
        return None

    no_overlap_raw = _overlap_pair(
        write_expr,
        read_expr,
        read_guard,
        itervar,
        start,
        end,
        step,
        "raw",
        domain_assumptions,
        facts,
        write_guard,
        private,
    )
    no_overlap_war = _overlap_pair(
        write_expr,
        read_expr,
        read_guard,
        itervar,
        start,
        end,
        step,
        "war",
        domain_assumptions,
        facts,
        write_guard,
        private,
    )

    if no_overlap_raw is True and no_overlap_war is True:
        return "none"
    if no_overlap_raw is False:
        return "RAW"
    if no_overlap_raw is True:
        # No RAW can occur, so any remaining alias is at worst a WAR.
        return "WAR"
    return None


#: One iterator an access sits under: ``(name, start, end, step)``, bounds inclusive and in iteration order.
IterRange = tuple[str, Any, Any, Any]

#: The branch conditions an access runs under, all of which hold: ``(condition, holds)``, where ``holds`` is
#: ``False`` for an earlier branch's condition that must fail.
Guard = tuple[tuple[sp.Basic, bool], ...]


INTERPRETED_GUARD_FUNCTIONS = (
    sp.Min,
    sp.Max,
    sp.Mod,
    sp.Abs,
    sp.floor,
    sp.ceiling,
    sp.Piecewise,
    sp.ITE,
    symbolic.py_floor,
    symbolic.int_floor,
    symbolic.int_ceil,
    symbolic.CMod,
    symbolic.IfExpr,
    symbolic.Subscript,
)


def is_interpreted_guard(expr: sp.Basic) -> bool:
    """Whether ``expr`` uses only interpreted operations (no uninterpreted ``fn_*`` or symbolic power)."""
    for fn in expr.atoms(sp.Function):
        if isinstance(fn, INTERPRETED_GUARD_FUNCTIONS) or type(fn).__name__ == "py_mod":
            continue
        return False
    for power in expr.atoms(sp.Pow):
        if not (power.exp.is_Integer and int(power.exp) >= 0):
            return False
    return True


def is_plain_index(expr: sp.Basic) -> bool:
    """Whether ``expr`` is integer arithmetic over symbols: no array read, no opaque function. A rounding division by a
    positive number is arithmetic, which :func:`_sympy_to_z3` gives its exact value."""
    known = expr.atoms(sp.Min, sp.Max, sp.Mod)
    divisions = expr.atoms(symbolic.int_ceil, symbolic.int_floor, symbolic.py_floor)
    known |= {d for d in divisions if d.args[1].is_Integer and d.args[1] > 0}
    return not expr.atoms(sp.Indexed, symbolic.Subscript, sp.Function) - known


def admissible(exprs: list[sp.Basic], allowed: set[str]) -> bool:
    """Whether every expression is integer arithmetic over ``allowed`` names only."""
    return all(is_plain_index(e) and {s.name for s in e.free_symbols} <= allowed for e in exprs)


def encode_side(suffix: str, index: tuple[sp.Basic, ...], iters: tuple[IterRange, ...], sym_cache: dict[str, Any]):
    """``(bounds, terms)`` for one access with its own copy of every iterator (named with ``suffix``), else None."""
    names = {name for name, *_ in iters}

    def local(expr):
        expr = sp.sympify(expr)
        return expr.xreplace({s: sp.Symbol(s.name + suffix) for s in expr.free_symbols if s.name in names})

    bounds = []
    for name, start, end, step in iters:
        domain = _iter_bounds(required(z3).Int(name + suffix), local(start), local(end), step)
        if not domain:
            return None
        bounds += domain
    terms = [_sympy_to_z3(local(e), sym_cache, {}) for e in index]
    if any(t is None or not required(z3).is_int(t) for t in terms):
        return None
    return bounds, terms


class NeedsComputed(NamedTuple):
    """A conflict exists, but only for values of ``values`` (``iphase[1]=7``): elements of arrays the program computes
    before the loop, which the solver could not show are reachable."""

    values: str


def selects(term: Any, found: dict[str, list[Any]]) -> None:
    """Collect every ``Select(array, index)`` in ``term`` by array name, those under a binder (the summand of
    :func:`sum_term`) excepted: their index is no term of the query."""
    if required(z3).is_quantifier(term):
        return
    if required(z3).is_select(term):
        found.setdefault(str(term.arg(0)), []).append(term.arg(1))
    for child in term.children():
        selects(child, found)


def table_term(values: tuple[int, ...]) -> Any:
    """The array that holds ``values`` at ``0..len - 1``."""
    table = required(z3).K(required(z3).IntSort(), required(z3).IntVal(0))
    for index, value in enumerate(values):
        table = required(z3).Store(table, index, int(value))
    return table


def element_range(fact: Any, sym_cache: dict[str, Any]) -> tuple[Any, Any] | None:
    """``(low, high)`` z3 bounds (``None`` for an open end) every element of the array of ``fact`` lies in, else None
    for a fact that is not a range."""
    if fact.kind is not symbolic.FactKind.BOUND:
        return None
    bounds = [
        None if b is None else _sympy_to_z3(symbolic.pystr_to_symbolic(str(b)), sym_cache, {})
        for b in (fact.lo, fact.hi)
    ]
    if any(b is not None and not required(z3).is_int(b) for b in bounds):
        return None
    # An integer entry above a strict bound is at least one more
    return (bounds[0] + 1 if fact.strict and bounds[0] is not None else bounds[0]), bounds[1]


def declared_bound(bound: Any, sym_cache: dict[str, Any]) -> Any | None:
    """A declared fact's index or value bound as a z3 integer term, else ``None``."""
    if bound is None:
        return None
    term = _sympy_to_z3(symbolic.pystr_to_symbolic(str(bound)), sym_cache, {})
    return term if term is not None and required(z3).is_int(term) else None


def segment_width(fact: Any, at: Any, sym_cache: dict[str, Any], arrays: dict[str, Any]) -> Any | None:
    """The width of the ``ORDER`` segment of ``fact`` that starts at element ``at``, a z3 integer term: the fixed width,
    or the width at its element index (``fact.element``), else ``None``."""
    if fact.element is None:
        return declared_bound(fact.width, sym_cache)
    term = _sympy_to_z3(symbolic.pystr_to_symbolic(str(fact.width)), {**sym_cache, fact.element: at}, arrays)
    return term if term is not None and required(z3).is_int(term) else None


def declared_element_terms(facts: Any, array: Any, xs: list[Any], sym_cache: dict[str, Any]) -> list[Any] | None:
    """What the declared ``facts`` of a one-dimensional input ``array`` say of its elements at the indices ``xs`` the
    witness reads: a witness may choose only contents the program declares possible. ``None`` when a fact's kind is
    not stated here: admitting a model that may break it would name a counterexample no admissible input realizes,
    so the caller refuses the query instead."""
    z = required(z3)
    terms: list[Any] = []
    pairs = [(a, b) for k, a in enumerate(xs) for b in xs[k + 1 :]]
    for fact in facts:
        bounds = element_range(fact, sym_cache)
        if bounds is not None:
            for x in xs:
                element = z.Select(array, x)
                terms += [
                    c
                    for c in (bounds[0] is None or bounds[0] <= element, bounds[1] is None or element <= bounds[1])
                    if c is not True
                ]
        elif fact.kind is symbolic.FactKind.DISTINCT and fact.group is symbolic.DistinctGroup.ALL:
            low, high = declared_bound(fact.lo, sym_cache), declared_bound(fact.hi, sym_cache)
            for x in xs:
                element = z.Select(array, x)
                spared = [] if fact.sentinel is None else [element == fact.sentinel]
                inside = [c for c in (low is None or low <= element, high is None or element <= high) if c is not True]
                if inside:
                    terms.append(z.Or(*spared, z.And(*inside)))
            for a, b in pairs:
                left, right = z.Select(array, a), z.Select(array, b)
                spared = [] if fact.sentinel is None else [left == fact.sentinel]
                terms.append(z.Or(a == b, left != right, *spared))
        elif fact.is_distinct(symbolic.DistinctGroup.SPAN):
            low, high = declared_bound(fact.lo, sym_cache), declared_bound(fact.hi, sym_cache)
            if low is None or high is None:
                return None
            for a, b in pairs:
                covered = z.And(low <= a, a <= high, low <= b, b <= high, a != b)
                terms.append(z.Implies(covered, z.Select(array, a) != z.Select(array, b)))
        elif fact.kind is symbolic.FactKind.ORDER:
            low, high = (declared_bound(b, sym_cache) for b in (fact.lo, fact.hi))
            for a, b in pairs:
                for first, second in ((a, b), (b, a)):
                    width = segment_width(fact, first, sym_cache, {})
                    if width is None:
                        return None
                    inside = [c for c in (low is None or low <= first, high is None or second <= high) if c is not True]
                    terms.append(
                        z.Implies(
                            z.And(first < second, *inside), z.Select(array, first) + width <= z.Select(array, second)
                        )
                    )
        else:
            return None
    return terms


class BudgetExpired(NamedTuple):
    """The solver gave up within its resource budget: neither a conflict nor its absence is shown."""


def find_conflict_witness(
    first: tuple[sp.Basic, ...],
    second: tuple[sp.Basic, ...],
    first_iters: tuple[IterRange, ...],
    second_iters: tuple[IterRange, ...],
    sizes: set[str],
    rlimit: int = DEFAULT_RLIMIT,
    outer: tuple[IterRange, ...] = (),
    shape: tuple[sp.Basic | None, ...] = (),
    fixed: set[str] = frozenset(),
    kills: tuple[tuple[tuple[sp.Basic, ...], tuple[IterRange, ...], bool, Guard], ...] = (),
    guards: tuple[Guard, Guard] = ((), ()),
    assumptions: Guard = (),
    tables: Mapping[str, tuple[int, ...]] | None = None,
    computed: frozenset[str] = frozenset(),
    facts: Any = None,
    declared_arrays: Mapping[str, Any] | None = None,
) -> dict[str, int] | NeedsComputed | BudgetExpired | None:
    """Values under which ``first``, at an earlier iteration of the carrying loop, and ``second``, at a later one,
    touch the same element; ``None`` when there are none, the solver gives up, or something cannot be encoded.

    The iterator lists run outermost first, and both start with the carrying loop. Each side gets its own copy of
    every iterator. The only other symbols the witness may choose are ``sizes``, at least 1: a symbol outside
    them is a fixed value nobody knows, and a conflict for one chosen value of it proves nothing about the
    program, so its presence refuses the query, unless it is in ``fixed``. ``outer`` are the counters of the loops around the carrying one,
    outermost first: both accesses share one copy, an iteration of those loops in which the carrying loop runs.
    ``shape`` is the accessed array's extent per dimension (``None`` where it is not in ``sizes``): both accesses
    must lie inside it, so no witness rests on an index no valid input reaches. ``fixed`` are parameters the
    program never changes while the carrying loop runs but whose value nobody knows (a column index a caller
    passes in): one may appear only if, for EVERY value of it under which the loops run with both accesses inside
    ``shape``, some iterations conflict (:func:`conflicts_for_every`), so the witness rests on no chosen value of it. ``kills`` are the writes ``(index, iters,
    same, guard)`` of the array in one iteration: none of them, at the later iteration, may store the element ``second``
    reads, except the very instance of the read's own statement when ``same`` (it writes after it reads).
    ``guards`` are the branch conditions ``first`` and ``second`` run under, each at its own iteration; an array they
    read is input the witness may choose, and its chosen elements are part of the witness (``flag[1]``).
    ``assumptions`` are the conditions the program declares on its symbols (an entry ``abort()``, a nonnegative or
    ordered pair): a witness must satisfy them, so it is a run the program accepts. One that names a symbol the
    witness may not choose or fix is left out.
    ``tables`` are guard arrays whose every element is known (constants of the SDFG): the guard reads them as they
    are. ``computed`` are guard arrays the program fills before the loop: the witness may not choose their elements,
    so the conflict must hold for every content the ``facts`` (:class:`SolverFacts`: the ranges of those arrays and of
    the parameters) allow, else a :class:`NeedsComputed` names the values the one found rests on.
    ``declared_arrays`` are the facts the program declares of the guard arrays the witness chooses (a nondecreasing
    or injective input): the elements it chooses must satisfy them (:func:`declared_element_terms`), and a fact of a
    kind that encoding cannot state over the read elements refuses the query.
    """
    exprs = [sp.sympify(e) for e in first + second]
    exprs += [sp.sympify(b) for _, start, end, _ in outer + first_iters + second_iters for b in (start, end)]
    kill_iters = tuple(it for kill in kills for it in kill[1])
    exprs += [sp.sympify(e) for kill in kills for e in kill[0]]
    exprs += [sp.sympify(b) for it in kill_iters for b in it[1:3]]
    iterators = {it[0] for it in outer + first_iters + second_iters + kill_iters}
    allowed = iterators | sizes | set(fixed)
    conditions = [sp.sympify(term[0]) for guard in (*guards, *(kill[3] for kill in kills)) for term in guard]
    if not _HAS_Z3 or len(first) != len(second) or not admissible(exprs, allowed):
        return None
    if any({s.name for s in e.free_symbols} - allowed or not is_interpreted_guard(e) for e in conditions):
        return None
    params = sorted({s.name for e in exprs + conditions for s in e.free_symbols} - iterators - sizes)
    sym_cache: dict[str, Any] = {}
    arr_cache: dict[str, Any] = {}
    assumptions = tuple(
        (e, holds) for e, holds in assumptions if {s.name for s in sp.sympify(e).free_symbols} <= sizes | set(fixed)
    )
    declared = encode_guard("", assumptions, (), sym_cache, arr_cache)
    if declared is None:
        return None
    sides = [encode_side("__a", first, first_iters, sym_cache), encode_side("__b", second, second_iters, sym_cache)]
    shared = encode_side("", (), outer, sym_cache)
    held = [
        encode_guard("__a", guards[0], first_iters, sym_cache, arr_cache),
        encode_guard("__b", guards[1], second_iters, sym_cache, arr_cache),
    ]
    if None in sides or shared is None or None in held:
        return None
    carrier, _, _, step = first_iters[0]
    earlier, later = required(z3).Int(carrier + "__a"), required(z3).Int(carrier + "__b")
    # Two ordered iterations belong to the domain: a parameter value under which the loop runs once orders nothing
    domain = [*shared[0], *sides[0][0], *sides[1][0], *declared]
    domain.append(earlier < later if int(symbolic.evaluate(step, {})) > 0 else earlier > later)
    conflict = [*(a == b for a, b in zip(sides[0][1], sides[1][1])), *held[0], *held[1]]
    for number, (index, iters, same, guard) in enumerate(kills):
        suffix = f"__k{number}"
        side = encode_side(suffix, index, iters, sym_cache)
        runs = encode_guard(suffix, guard, iters, sym_cache, arr_cache)
        if side is None or runs is None or len(index) != len(second):
            return None
        hit = [*side[0], *runs, *(a == b for a, b in zip(side[1], sides[1][1]))]
        if same:
            hit.append(
                required(z3).Or(*(required(z3).Int(it[0] + suffix) != required(z3).Int(it[0] + "__b") for it in iters))
            )
        bound = [required(z3).Int(it[0] + suffix) for it in iters]
        hit = required(z3).And(required(z3).Int(carrier + suffix) == later, *hit)
        conflict.append(required(z3).Not(required(z3).Exists(bound, hit)))
    in_bounds = []
    for dim, extent in enumerate(shape):
        if extent is None or not admissible([sp.sympify(extent)], sizes):
            continue
        bound = _sympy_to_z3(sp.sympify(extent), sym_cache, {})
        if bound is None:
            continue
        in_bounds += [term >= 0 for term in (sides[0][1][dim], sides[1][1][dim])]
        in_bounds += [term < bound for term in (sides[0][1][dim], sides[1][1][dim])]
    tables = tables or {}
    reads: dict[str, list[Any]] = {}
    for term in (t for guard in held for t in guard):
        selects(term, reads)
    universal = []
    for name in sorted(tables.keys() & reads.keys()):
        table = table_term(tables[name])
        for x in reads[name]:
            conflict += [
                0 <= x,
                x < len(tables[name]),
                required(z3).Select(arr_cache[name], x) == required(z3).Select(table, x),
            ]
    # Chosen guard inputs hold only contents the program declares possible; a declared fact the encoding cannot
    # state over the read elements (an unhandled kind, or a multi-dimensional input whose flattened read indices do
    # not name its elements) refuses the query rather than naming a model that may break it.
    # shortcut: multi-dimensional range facts refuse instead of encoding over the full element terms, until a
    # kernel needs a witness through one.
    for name in sorted((declared_arrays or {}).keys() & reads.keys() - tables.keys() - set(computed)):
        if not declared_arrays[name]:
            continue
        if name not in arr_cache or arr_cache[name].range() != required(z3).IntSort():
            return None
        terms = declared_element_terms(declared_arrays[name], arr_cache[name], reads[name], sym_cache)
        if terms is None:
            return None
        conflict += terms
    for array, fact in facts.array_facts(set(computed) & reads.keys()) if facts is not None else ():
        bounds = element_range(fact, sym_cache)
        if bounds is None or array not in reads:
            continue
        everywhere = required(z3).Int("__element")
        for x in (*reads[array], everywhere):
            element = required(z3).Select(arr_cache[array], x)
            held_range = [
                c
                for c in (bounds[0] is None or bounds[0] <= element, bounds[1] is None or element <= bounds[1])
                if c is not True
            ]
            if x is everywhere:
                universal.append(required(z3).ForAll([everywhere], required(z3).And(*held_range)))
            else:
                conflict += held_range
    quantified = sorted(set(computed) & reads.keys())
    # What the caller knows of the parameters' values: a loop runs only under them
    # Only relations among symbols: one that names an array element would make the array another unknown of the query
    for axiom in facts.symbol_axioms(set(params)) if facts is not None and params else ():
        named: dict[str, list[Any]] = {}
        selects(axiom, named)
        if not named:
            domain.append(axiom)
    # ``rlimit`` covers this query and the checks of the witness it finds; z3 reads 0 as no limit
    if rlimit <= 0:
        return BudgetExpired()
    end = spent_units() + rlimit
    solver = bounded_solver(rlimit)
    domain += in_bounds
    solver.add(*domain, *conflict, *(required(z3).Int(name) >= 1 for name in sorted(sizes)))
    try:
        verdict = solver.check()
    except Exception:
        return None
    if verdict == required(z3).unknown:
        return BudgetExpired()
    if verdict != required(z3).sat:
        return None
    model = solver.model()
    if (params or quantified) and not conflicts_for_every(
        domain, conflict, model, params, sizes, end - spent_units(), quantified, universal
    ):
        if quantified and conflicts_for_every(domain, conflict, model, params, sizes, end - spent_units()):
            return NeedsComputed(
                ", ".join(
                    f"{k}={v}"
                    for k, v in guard_elements(
                        model, guards, first_iters, second_iters, sym_cache, arr_cache, computed
                    ).items()
                )
            )
        return None
    shown = [name for name, *_ in outer] + [carrier + "__a", carrier + "__b"]
    shown += sorted({s.name for e in exprs for s in e.free_symbols} & sizes)
    # A parameter that bounds a loop decides which iterations exist, so the example names the value it rests on
    bounds = [sp.sympify(b) for it in outer + first_iters + second_iters for b in it[1:3]]
    shown += sorted({s.name for e in bounds for s in e.free_symbols} & set(params))
    witness = {name: model.eval(required(z3).Int(name), model_completion=True).as_long() for name in shown}
    witness.update(
        guard_elements(model, guards, first_iters, second_iters, sym_cache, arr_cache, set(), computed | tables.keys())
    )
    return witness


def guard_elements(
    model: Any,
    guards: tuple[Guard, Guard],
    first_iters: tuple[IterRange, ...],
    second_iters: tuple[IterRange, ...],
    sym_cache: dict[str, Any],
    arr_cache: dict[str, Any],
    only: Any,
    skip: Any = (),
) -> dict[str, int]:
    """The elements of the arrays the guards read, as the ``model`` chose them (``flag[1]``): those named in ``only``
    when it is not empty, else all but those named in ``skip``."""
    found = {}
    for suffix, guard, iters in (("__a", guards[0], first_iters), ("__b", guards[1], second_iters)):
        for term in guard:
            for element in sorted(local_names(term[0], iters, suffix).atoms(symbolic.Subscript), key=str):
                array = str(element.args[0])
                if (array not in only) if only else (array in skip):
                    continue
                index = [
                    model.eval(_sympy_to_z3(i, sym_cache, arr_cache), model_completion=True) for i in element.args[1:]
                ]
                value = model.eval(_sympy_to_z3(element, sym_cache, arr_cache), model_completion=True)
                found[f"{array}[{', '.join(str(i) for i in index)}]"] = value.as_long()
    return found


def local_names(expr: sp.Basic, iters: tuple[IterRange, ...], suffix: str) -> sp.Basic:
    """``expr`` with every iterator of ``iters`` renamed to its copy ``name + suffix``."""
    names = {it[0] for it in iters}
    expr = sp.sympify(expr)
    return expr.xreplace({s: sp.Symbol(s.name + suffix) for s in expr.free_symbols if s.name in names})


def encode_guard(
    suffix: str, guard: Guard, iters: tuple[IterRange, ...], sym_cache: dict[str, Any], arr_cache: dict[str, Any]
) -> list[Any] | None:
    """z3 terms for ``guard`` at the iteration named by ``suffix``, else None when a condition cannot be encoded. A
    condition that is a number holds when it is not zero, as in C."""
    terms = []
    for expr, holds in guard:
        expr = local_names(expr, iters, suffix)
        if expr in (sp.true, sp.false):
            term = required(z3).BoolVal(bool(expr))
        elif isinstance(expr, (sp.logic.boolalg.Boolean, sp.Rel)) or str(expr.func) in ("AND", "OR", "NOT"):
            term = _bool_to_z3(expr, sym_cache, arr_cache)
            term = None if term is True else term
        else:
            value = _sympy_to_z3(expr, sym_cache, arr_cache)
            term = None if value is None or not required(z3).is_int(value) else value != 0
        if term is None:
            return None
        terms.append(term if holds else required(z3).Not(term))
    return terms


def conflicts_for_every(
    domain: list[Any],
    conflict: list[Any],
    model: Any,
    params: list[str],
    sizes: set[str],
    rlimit: int,
    arrays: list[str] = (),
    premises: list[Any] = (),
) -> bool:
    """Whether, with the sizes of ``model``, every value of ``params`` and every content of ``arrays`` that satisfies
    ``premises``, under which the loops run in bounds (``domain`` holds for some pair of iterations, the carrying loop
    running at least twice), also has iterations that ``conflict``. No units left (``rlimit`` at most 0, which z3
    would read as no limit) shows nothing."""
    if rlimit <= 0:
        return False
    z3m = required(z3)
    variables = {str(v): v for v in z3m.z3util.get_vars(z3m.And(*domain, *conflict))}
    names = set(variables)
    # Iterators and the input arrays a branch condition reads: chosen per value of the parameters
    iters = [variables[name] for name in sorted(names - set(params) - set(arrays) - sizes)]
    solver = bounded_solver(rlimit)
    for name in sorted(names & sizes):
        solver.add(z3m.Int(name) == model.eval(z3m.Int(name), model_completion=True))
    runs = z3m.Exists(iters, z3m.And(*domain)) if iters else z3m.And(*domain)
    meets = z3m.Exists(iters, z3m.And(*domain, *conflict)) if iters else z3m.And(*domain, *conflict)
    solver.add(runs, *premises, z3m.Not(meets))
    try:
        return solver.check() == z3m.unsat
    except Exception:
        return False


__all__ = [
    "find_conflict_witness",
    "has_z3",
    "prove_injective_write",
    "prove_disjoint_write_ranges",
    "prove_read_ahead",
    "prove_no_write_after_read",
    "classify_read_write_pair",
    # Re-exported from ``sdfg.analysis.cfg``: the branch guards a read executes under are a
    # plain control-flow fact, shared with the polyhedral engine in ``wavefront_skew``.
    "collect_enclosing_conditions",
]
