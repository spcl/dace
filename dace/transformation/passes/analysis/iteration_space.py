# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Iteration spaces of loops and maps, and the iterates on which conditions on their variables hold."""

import ast
from typing import Any, NamedTuple

import numpy as np
import sympy

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg.analysis.intervals import UNBOUNDED, Interval
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import loop_analysis

# Node types allowed in a symbolic bound and in a constant-evaluated atom, besides calls (checked separately)
_SYMBOLIC_BOUND_NODES = (
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.operator,
    ast.unaryop,
    ast.expr_context,
)
_CONSTANT_ATOM_NODES = (
    ast.Compare,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Name,
    ast.Constant,
    ast.Subscript,
    ast.Tuple,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
    ast.boolop,
    ast.expr_context,
)
_CONSTANT_FUNCTIONS = {"int", "float", "bool", "abs", "min", "max"}


class Repository(NamedTuple):
    """Where names resolve: compile-time constants, data containers, the types of symbols and the facts assumed about
    them. An SDFG has the same attributes and can be used in its place."""

    constants: dict[str, Any]
    arrays: dict[str, data.Data]
    symbols: dict[str, dtypes.typeclass]
    assumed: symbolic.Facts

    def facts(self) -> symbolic.Facts:
        return self.assumed


class IterationSpace(NamedTuple):
    """One iteration space: a loop, or one dimension of a map."""

    repository: Any  # A ``Repository`` or an SDFG
    itervar: str
    start: sympy.Expr
    end: sympy.Expr  # Inclusive last iterate under normal termination
    stride: int
    op: type[ast.cmpop]  # Comparison operator of the loop condition, with the iteration variable on the left
    body_defined: set[str]  # Symbols that vary while the iteration space runs (assigned in the body, other map params)

    @property
    def ascending(self) -> bool:
        return self.stride > 0

    @property
    def iteration_range(self) -> Interval:
        return Interval(self.start, self.end) if self.ascending else Interval(self.end, self.start)


def _constant_int(expr: symbolic.SymbolicType, repository: Any) -> int | None:
    """``expr`` as an integer if it is one up to the repository's scalar constants, else ``None``."""
    if symbolic.issymbolic(expr, repository.constants):
        return None
    value = symbolic.evaluate(expr, repository.constants)
    return int(value) if float(value) == int(value) else None


def _repository_symbol(name: str, repository: Any) -> symbolic.symbol:
    """The symbol that stands for ``name`` in bounds and conditions, with the type given by the repository."""
    if name in repository.symbols:
        return symbolic.symbol(name, repository.symbols[name])
    return symbolic.symbol(name)


def _with_repository_symbols(expr: symbolic.SymbolicType, repository: Any) -> sympy.Expr:
    """``expr`` in terms of the symbols of the repository. The bounds of a loop are parsed from strings, and those of a
    map may use symbols declared with assumptions (e.g., ``positive=True``). Symbols that differ in type or assumptions
    are not equal, so bounds and conditions could not be compared otherwise."""
    expr = symbolic.pystr_to_symbolic(expr.expr if isinstance(expr, symbolic.SymExpr) else expr)
    names = {s.name for s in expr.free_symbols}
    return symbolic.replace_symbols(expr, {name: _repository_symbol(name, repository) for name in names})


def loop_iteration_space(loop: LoopRegion, repository: Any, body_defined: set[str]) -> IterationSpace | None:
    """Iteration variable, bounds and (constant, non-zero) stride of a canonical for-loop header, or ``None``.

    :param loop: The loop whose header is parsed (its body is not inspected).
    :param repository: Where names resolve (see ``IterationSpace.repository``).
    :param body_defined: Symbols assigned inside the loop body.
    """
    if loop.inverted or not loop.loop_variable:
        return None
    if any(code.language != dtypes.Language.Python for code in loop.get_meta_codeblocks()):
        return None
    itervar = loop.loop_variable
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride_expr = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride_expr is None:
        return None
    stride = _constant_int(stride_expr, repository)
    if not stride:
        return None
    if any(s.name == itervar for s in start.free_symbols | end.free_symbols):
        return None

    # ``get_loop_end`` accepts ``i <cmp> bound`` for any of the four inequalities; the direction must match the stride.
    condition = loop.loop_condition.as_expression
    if not isinstance(condition, ast.Compare) or len(condition.ops) != 1:
        return None
    op = type(condition.ops[0])
    if not (isinstance(condition.left, ast.Name) and condition.left.id == itervar):
        op = astutils.MIRRORED_COMPARISONS.get(op, None)
    if op not in (ast.Lt, ast.LtE, ast.Gt, ast.GtE) or (stride > 0) != (op in (ast.Lt, ast.LtE)):
        return None

    if itervar in body_defined:
        return None
    # The reduced loops evaluate the original init expression again (and the guard bounds only once), so the
    # symbols they depend on must not change inside the loop.
    if any(s.name in body_defined for s in start.free_symbols | end.free_symbols):
        return None
    start, end = _with_repository_symbols(start, repository), _with_repository_symbols(end, repository)
    return IterationSpace(repository, itervar, start, end, stride, op, body_defined)


def map_iteration_space(map_node: nodes.Map, dim: int, repository: Any) -> IterationSpace | None:
    """Iteration space of one map dimension (ascending, constant step), or ``None``."""
    param = map_node.params[dim]
    begin, end, step = map_node.range.ranges[dim]
    stride = _constant_int(step, repository)
    if stride is None or stride <= 0:
        return None
    others = {p for p in map_node.params if p != param}
    if any(name in others or name == param for name in symbolic.symlist((begin, end))):
        return None
    begin, end = _with_repository_symbols(begin, repository), _with_repository_symbols(end, repository)
    return IterationSpace(repository, param, begin, end, stride, ast.LtE, others)


# ----------------------------------------------------------------------------------------------------------------------
# Atoms of conditions
# ----------------------------------------------------------------------------------------------------------------------


def _symbolic_bound(node: ast.expr, info: IterationSpace) -> sympy.Expr | None:
    """An integer expression that does not change while the iteration space runs, in terms of typed symbols and the
    values of scalar constants. ``None`` if the expression is not of that kind (e.g., if it reads data)."""
    for n in ast.walk(node):
        if not isinstance(n, _SYMBOLIC_BOUND_NODES):
            return None
        if astutils.is_constant(n) and (not isinstance(n.value, int) or isinstance(n.value, bool)):
            return None
    repository = info.repository
    names = symbolic.symbols_in_ast(node)
    if not info.body_defined.isdisjoint(names):
        return None  # Depends on a symbol that changes inside the loop
    values: dict[str, sympy.Basic] = {}
    for name in names:
        if name in repository.constants and not isinstance(repository.constants[name], np.ndarray):
            values[name] = symbolic.pystr_to_symbolic(repository.constants[name])
        elif name in repository.arrays or name in repository.constants:
            return None
        else:
            values[name] = _repository_symbol(name, repository)
    try:
        bound = symbolic.pystr_to_symbolic(ast.unparse(node))
    except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
        return None
    if not symbolic.free_symbols_and_functions(bound) <= set(names):
        return None  # Calls a function that has no symbolic counterpart
    bound = symbolic.replace_symbols(bound, values)
    return bound if isinstance(bound, sympy.Expr) and symbolic.integer_operand(bound) else None


def _symbolic_atom(atom: ast.expr, info: IterationSpace) -> list[Interval] | None:
    """Intervals of the iteration variable on which ``atom`` holds, for atoms of the shape ``i <cmp> C`` or
    ``C <cmp> i`` with a loop-invariant, integer, symbolic ``C``. ``None`` if the atom is not of that shape."""
    if not isinstance(atom, ast.Compare) or len(atom.ops) != 1:
        return None
    op = type(atom.ops[0])
    if op not in astutils.MIRRORED_COMPARISONS:
        return None
    left, right = atom.left, atom.comparators[0]
    itervar = info.itervar
    if isinstance(left, ast.Name) and left.id == itervar and itervar not in symbolic.symbols_in_ast(right):
        bound = _symbolic_bound(right, info)
    elif isinstance(right, ast.Name) and right.id == itervar and itervar not in symbolic.symbols_in_ast(left):
        bound = _symbolic_bound(left, info)
        op = astutils.MIRRORED_COMPARISONS[op]
    else:
        return None
    if bound is None:
        return None

    if op is ast.Lt:
        return [Interval(hi=bound - 1)]
    if op is ast.LtE:
        return [Interval(hi=bound)]
    if op is ast.Gt:
        return [Interval(lo=bound + 1)]
    if op is ast.GtE:
        return [Interval(lo=bound)]
    if op is ast.Eq:
        return [Interval(bound, bound)]
    return [Interval(hi=bound - 1), Interval(lo=bound + 1)]  # NotEq


def _index_domain(index: ast.expr, extent: int, info: IterationSpace) -> Interval | None:
    """Iterates for which the constant-array index expression ``index`` (``a * i + b``) is within ``[0, extent)``.
    ``None`` if the index is not affine in the iteration variable with integer coefficients."""
    constants = info.repository.constants
    variable = symbolic.symbol(info.itervar)
    try:
        expr = symbolic.pystr_to_symbolic(ast.unparse(index))
        scalars = {
            name: symbolic.pystr_to_symbolic(constants[name])
            for name in symbolic.symbols_in_ast(index)
            if name != info.itervar and not isinstance(constants[name], np.ndarray)
        }
        expr = symbolic.replace_symbols(expr, scalars)
        slope = symbolic.simplify(expr.diff(variable))
        offset = symbolic.simplify(expr - slope * variable)
    except (TypeError, ValueError, SyntaxError, AttributeError, sympy.SympifyError):
        return None
    if not (slope.is_number and slope.is_integer and slope != 0 and offset.is_number and offset.is_integer):
        return None
    first = sympy.Rational(-offset, slope)
    last = sympy.Rational(extent - 1 - offset, slope)
    if slope < 0:
        first, last = last, first
    return Interval(sympy.ceiling(first), sympy.floor(last))


def _constant_atom(atom: ast.expr, info: IterationSpace, max_enumeration: int) -> list[Interval] | None:
    """Intervals of the iteration variable on which ``atom`` holds, for atoms whose only inputs are the iteration
    variable and compile-time constants (``sdfg.constants``), e.g. ``cst[i] > 0``. The atom is evaluated for every
    iterate in its finite domain and consecutive true iterates form the intervals. ``None`` if the atom is not
    of that kind or its domain cannot be bounded."""
    constants = info.repository.constants
    itervar = info.itervar
    # Besides the operators, simple casts / builtins (``float(int(0))``) are allowed; ``eval`` provides them.
    for n in ast.walk(atom):
        if isinstance(n, ast.Call):
            if not (isinstance(n.func, ast.Name) and n.func.id in _CONSTANT_FUNCTIONS):
                return None
        elif not isinstance(n, _CONSTANT_ATOM_NODES):
            return None
    names = set(symbolic.symbols_in_ast(atom))
    if not names <= set(constants) | {itervar}:
        return None
    # The values below are indexed as stored: a table with an ``offset`` is read elsewhere than its index says
    if any(name in info.repository.arrays and any(info.repository.arrays[name].offset) for name in names):
        return None

    if itervar not in names:
        # Loop-invariant constant expression: a tautology or a contradiction.
        try:
            return [UNBOUNDED] if astutils.evalnode(atom, dict(constants)) else []
        except SyntaxError:
            return None

    # Bound the domain of the iteration variable from the constant arrays it indexes (an out-of-bounds index is
    # undefined behavior, so those iterates may be assumed never to be visited), and from a constant loop range.
    domain = UNBOUNDED
    for n in ast.walk(atom):
        if not isinstance(n, ast.Subscript):
            continue
        if not isinstance(n.value, ast.Name) or not isinstance(constants.get(n.value.id, None), np.ndarray):
            return None
        array = constants[n.value.id]
        indices = astutils.subscript_indices(n)
        if len(indices) != array.ndim or any(isinstance(index, ast.Slice) for index in indices):
            return None
        for dim, index in enumerate(indices):
            if itervar not in symbolic.symbols_in_ast(index):
                # Constant index: it must be in bounds (a negative index would silently wrap in Python).
                try:
                    value = int(astutils.evalnode(index, dict(constants)))
                except (SyntaxError, TypeError, ValueError):
                    return None
                if not (0 <= value < array.shape[dim]):
                    return None
                continue
            index_domain = _index_domain(index, array.shape[dim], info)
            if index_domain is None:
                return None
            domain = domain.intersect(index_domain)
    start_num, end_num = symbolic.as_number(info.start), symbolic.as_number(info.end)
    if start_num is not None and end_num is not None:
        domain = domain.intersect(Interval(min(start_num, end_num), max(start_num, end_num)))
    if domain == UNBOUNDED:
        return None
    lo, hi = int(domain.lo), int(domain.hi)
    if hi < lo:
        return []
    if hi - lo + 1 > max_enumeration:
        return None

    # Only iterates the loop actually visits when the alignment (i.e., the start) is known.
    step = abs(info.stride)
    if step > 1 and start_num is not None:
        candidates = [k for k in range(lo, hi + 1) if (k - int(start_num)) % step == 0]
    else:
        candidates = list(range(lo, hi + 1))

    # The atom as a function of the iteration variable, evaluated in a namespace holding only the constants.
    arguments = ast.arguments(posonlyargs=[], args=[ast.arg(arg=itervar)], kwonlyargs=[], kw_defaults=[], defaults=[])
    try:
        predicate = astutils.evalnode(ast.Lambda(args=arguments, body=atom), dict(constants))
    except SyntaxError:
        return None

    intervals: list[Interval] = []
    run_start: int | None = None
    previous: int | None = None
    for k in candidates:
        try:
            holds = bool(predicate(k))
        except Exception:
            return None
        if holds:
            if run_start is None:
                run_start = k
            previous = k
        elif run_start is not None:
            intervals.append(Interval(sympy.Integer(run_start), sympy.Integer(previous)))
            run_start = None
    if run_start is not None:
        intervals.append(Interval(sympy.Integer(run_start), sympy.Integer(previous)))
    return intervals


def atom_intervals(atom: ast.expr, info: IterationSpace, max_enumeration: int = 1 << 20) -> list[Interval] | None:
    """Disjoint, ascending intervals of the iteration variable of ``info`` on which the guard atom ``atom`` holds:
    either a comparison of the iteration variable with a loop-invariant integer expression, or an expression over
    the iteration variable and compile-time constants only. ``None`` if the atom is of neither kind.

    :param atom: A guard atom (a conjunct of a condition in disjunctive normal form).
    :param info: The iteration space whose variable the atom is analyzed in.
    :param max_enumeration: Upper bound on the iterates evaluated for an atom over compile-time constant data.
    """
    intervals = _symbolic_atom(atom, info)
    if intervals is None:
        intervals = _constant_atom(atom, info, max_enumeration)
    return intervals


# ----------------------------------------------------------------------------------------------------------------------
# Restricting iteration spaces
# ----------------------------------------------------------------------------------------------------------------------


def _first_iterate(info: IterationSpace, interval: Interval) -> sympy.Expr | None:
    """The first iterate of the iteration space that lies within ``interval``, or ``None`` if unchanged."""
    start, stride = info.start, info.stride
    if info.ascending:
        if interval.lo is None:
            return None
        if stride == 1:
            return sympy.Max(start, interval.lo)
        # First visited iterate at or above the lower bound. ``Max`` keeps the numerator non-negative, which the
        # C++ ``int_ceil`` requires.
        return start + stride * symbolic.int_ceil(sympy.Max(0, interval.lo - start), stride)
    if interval.hi is None:
        return None
    if stride == -1:
        return sympy.Min(start, interval.hi)
    return start + stride * symbolic.int_ceil(sympy.Max(0, start - interval.hi), -stride)


def reduced_loop_header(info: IterationSpace, interval: Interval) -> tuple[str | None, str | None]:
    """Init statement and condition of the loop restricted to ``interval`` (``None`` where unchanged)."""
    itervar, end = info.itervar, info.end
    init = condition = None
    first = _first_iterate(info, interval)
    if first is not None:
        init = f"{itervar} = {symbolic.symstr(first)}"
    if info.ascending:
        if interval.hi is not None:
            if info.op is ast.Lt:
                condition = f"{itervar} < {symbolic.symstr(sympy.Min(end + 1, interval.hi + 1))}"
            else:
                condition = f"{itervar} <= {symbolic.symstr(sympy.Min(end, interval.hi))}"
    else:
        if interval.lo is not None:
            if info.op is ast.Gt:
                condition = f"{itervar} > {symbolic.symstr(sympy.Max(end - 1, interval.lo - 1))}"
            else:
                condition = f"{itervar} >= {symbolic.symstr(sympy.Max(end, interval.lo))}"
    return init, condition


def reduced_map_range(map_range: subsets.Range, dim: int, info: IterationSpace, interval: Interval) -> subsets.Range:
    """``map_range`` with dimension ``dim`` (the iteration space ``info``) restricted to ``interval``. The new bounds use
    the symbols of the original ones, which may be declared with assumptions."""
    first = _first_iterate(info, interval)
    last = info.end if interval.hi is None else sympy.Min(info.end, interval.hi)
    new_ranges = [rng + (tile,) for rng, tile in zip(map_range.ranges, map_range.tile_sizes)]
    begin, end, step, tile = new_ranges[dim]
    declared = symbolic.symlist((begin, end))
    # The facts carry what the symbols are assumed to be (``size`` positive drops ``Max(0, size - 1)``'s ``0``)
    facts = info.repository.facts()
    if first is not None:
        begin = symbolic.replace_symbols(symbolic.fold_extrema(first, facts), declared)
    new_ranges[dim] = (begin, symbolic.replace_symbols(symbolic.fold_extrema(last, facts), declared), step, tile)
    return subsets.Range(new_ranges)
