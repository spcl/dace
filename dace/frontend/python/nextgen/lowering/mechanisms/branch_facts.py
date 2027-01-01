# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds out what the condition of a branch, or an ``assert`` statement, says about the signs of indices.

In ``if i > 0: a[i - 1]``, the index is never negative, so that it does not need a check at run time (see
:meth:`~dace.frontend.python.nextgen.semantics.context.ProgramContext.is_nonnegative`).
"""

import ast
from collections.abc import Callable, Iterator
from collections.abc import Set as AbstractSet
from contextlib import contextmanager

import sympy

from dace import data, dtypes, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.registry import LoweringState

#: The comparison that is true if another one is not
_OPPOSITES = {ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE, ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


@contextmanager
def assume(
    condition: ast.expr | None, false_conditions: list[ast.expr], body: list[ast.stmt], state: LoweringState
) -> Iterator[None]:
    """
    Adds what is known in a branch or loop while its statements are lowered.

    :param condition: The condition of the branch for generated code, or None for ``else``.
    :param false_conditions: The conditions of the branches before it.
    :param body: The statements. Conditions say nothing about scalars that they change.
    :param state: The lowering state.
    """
    bindings = (state.context.bindings.get(name) for name in name_flow(body).writes)
    changed = {binding.container for binding in bindings if binding is not None}
    unchanged = state.context.containers.keys() - changed
    previous = state.context.nonnegative_expressions
    for false_condition in false_conditions:
        _add(false_condition, False, unchanged, state)
    if condition is not None:
        _add(condition, True, unchanged, state)
    try:
        yield
    finally:
        state.context.nonnegative_expressions = previous


def assume_false_from_here(condition: ast.expr, state: LoweringState) -> None:
    """Adds what is known if a condition is not true for the remaining statements of the current body."""
    context = state.context
    unchanged = set()
    for name, binding in context.bindings.items():
        descriptor = context.containers.get(binding.container)
        # Names in ``foldable_scalar_names`` are assigned once, but arguments also have a value before that
        assigned_once = name in context.foldable_scalar_names and descriptor is not None and descriptor.transient
        if assigned_once or name not in context.assigned_source_names:
            unchanged.add(binding.container)
    _add(condition, False, unchanged & context.containers.keys(), state)


def record_value(name: str, value: ast.expr, state: LoweringState) -> None:
    """
    Adds what is known about the only value that the program assigns to a scalar: that it is not negative, or that
    ``min(a, b)`` is not larger than ``a`` and ``b``.
    """
    binding = state.context.resolve(name)
    if binding is None or binding.kind != "container" or binding.container in state.context.symbolic_scalar_values:
        return
    descriptor = state.context.containers[binding.container]
    if not isinstance(descriptor, data.Scalar) or descriptor.dtype not in dtypes.INTEGER_TYPES:
        return
    result, known = symbolic.symbol(binding.container), []
    try:
        if state.inference.is_never_negative(value):
            known.append(result)
        function = state.inference.calls.resolve_callee(value.func)[0] if isinstance(value, ast.Call) else None
        if function in ("min", "max"):
            limits = [each for each in map(_constant_integer(state), value.args) if each is not None]
            known += [limit - result if function == "min" else result - limit for limit in limits]
    except UnsupportedFeatureError:
        return
    state.context.nonnegative_expressions = [*state.context.nonnegative_expressions, *known]


def _constant_integer(state: LoweringState) -> Callable[[ast.expr], sympy.Expr | None]:
    """Returns a function that converts an integer to a symbolic expression, if its value cannot change later."""

    def convert(node: ast.expr) -> sympy.Expr | None:
        inferred = state.inference.infer(node)
        if state.inference.dtype_of(inferred) not in dtypes.INTEGER_TYPES:
            return None
        if inferred.kind in ("constant", "symbolic"):
            return symbolic.pystr_to_symbolic(inferred.value)
        if isinstance(node, ast.Name) and node.id not in state.context.assigned_source_names:
            return symbolic.symbol(state.context.container_of(node.id))
        return None

    return convert


def transfer(container: str, symbol: str, state: LoweringState) -> None:
    """Adds what is known about a scalar for a new symbol with its value."""
    replacements = {container: symbolic.pystr_to_symbolic(symbol)}
    state.context.nonnegative_expressions = [
        *state.context.nonnegative_expressions,
        *(
            symbolic.replace_symbols(expression, replacements)
            for expression in state.context.nonnegative_expressions
            if container in symbolic.symlist(expression)
        ),
    ]


def _add(condition: ast.expr, value: bool, scalars: AbstractSet[str], state: LoweringState) -> None:
    for expression in _nonnegative_expressions(condition, value, scalars, state):
        state.context.nonnegative_expressions = [*state.context.nonnegative_expressions, expression]


def _nonnegative_expressions(
    condition: ast.expr, value: bool, scalars: AbstractSet[str], state: LoweringState
) -> Iterator[sympy.Expr]:
    """
    Finds expressions that are not negative if a condition has the given value.

    :param scalars: The containers that do not change while the result is used.
    """
    if isinstance(condition, ast.UnaryOp) and isinstance(condition.op, ast.Not):
        yield from _nonnegative_expressions(condition.operand, not value, scalars, state)
    elif isinstance(condition, ast.BoolOp):
        # All operands of a true ``and``, or of a false ``or``, have the same value
        if isinstance(condition.op, ast.And) == value:
            for operand in condition.values:
                yield from _nonnegative_expressions(operand, value, scalars, state)
    elif isinstance(condition, ast.Compare) and len(condition.ops) == 1 and type(condition.ops[0]) in _OPPOSITES:
        left, right = (_integer_expression(each, scalars, state) for each in (condition.left, condition.comparators[0]))
        if left is None or right is None:
            return
        operator = type(condition.ops[0]) if value else _OPPOSITES[type(condition.ops[0])]
        if operator in (ast.Gt, ast.GtE, ast.Eq):
            yield left - right - (1 if operator is ast.Gt else 0)
        if operator in (ast.Lt, ast.LtE, ast.Eq):
            yield right - left - (1 if operator is ast.Lt else 0)
        if operator is ast.NotEq:
            for difference in (left - right, right - left):
                if state.context.is_nonnegative(difference, sympy.Integer(1)):
                    yield difference - 1


def _integer_expression(node: ast.expr, scalars: AbstractSet[str], state: LoweringState) -> sympy.Expr | None:
    """Converts an operand of a comparison, or returns None if it is not an integer expression of symbols and scalars."""
    try:
        expression = symbolic.pystr_to_symbolic(astutils.unparse(node))
    except Exception:  # Not symbolic, for example because it reads an array
        return None
    if not isinstance(expression, sympy.Expr) or expression.is_integer is False:
        return None
    for name in symbolic.free_symbols_and_functions(expression):
        source = state.context.containers.get(name) if name in scalars else state.context.symbols.get(name)
        if not isinstance(source, (data.Scalar, symbolic.symbol)) or source.dtype not in dtypes.INTEGER_TYPES:
            return None
        if name in state.context.containers and name not in scalars:
            return None
    return expression
