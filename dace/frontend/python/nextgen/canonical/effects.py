# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Which expressions canonicalization may move, repeat, or drop.

All passes follow one rule: An expression that may have effects is evaluated exactly once, in the order of the program
relative to all other expressions that may have effects or that read mutable state, such as elements and attributes.
:func:`may_have_effects` decides about the first kind of expression, and :func:`is_settled` about the second.
"""

import ast
import builtins
import inspect
import math
from functools import lru_cache
from typing import Any

import numpy

from dace import dtypes
from dace.frontend.python import astutils, iterators

#: Built-in functions that do not change anything, and return the same result if they are called again. Functions such as
#: ``sum`` are not among them, since they can advance an iterator.
_PURE_BUILTINS = (
    (abs, bool, complex, divmod, enumerate, float, int, isinstance, len, pow, range, reversed, round, slice, str)
    + (type, zip)
)

#: Functions of NumPy that modify an argument or call other functions
_IMPURE_FUNCTIONS = frozenset(
    {"copyto", "fill_diagonal", "place", "put", "put_along_axis", "putmask", "apply_along_axis", "apply_over_axes"}
    | {"fromfunction", "fromiter", "piecewise"}
)

#: Attributes that are views of an array, so that it does not matter when they are read
_VIEW_ATTRIBUTES = frozenset({"T", "real", "imag", "flat"})


class ShadowedName:
    """The value of the names in ``PipelineContext.global_vars`` that refer to a variable of the program instead."""

    def __repr__(self) -> str:
        return "<variable of the program>"


#: No pass finds this object if it looks for a function or a class
SHADOWED = ShadowedName()


def may_have_effects(node: ast.AST | None, global_vars: dict[str, Any]) -> bool:
    """
    Whether evaluating an expression can change something, including names, or whether its value can differ each time.

    :param node: The expression.
    :param global_vars: The global variables of the program, in which local names are :data:`SHADOWED`.
    """
    if node is None:
        return False
    for each in ast.walk(node):
        if isinstance(each, (ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(each, ast.Call) and not _is_pure_call(each, global_vars):
            return True
    return False


def _is_pure_call(call: ast.Call, global_vars: dict[str, Any]) -> bool:
    if any(keyword.arg in (None, "out", "key") for keyword in call.keywords):
        return False
    if any(isinstance(argument, ast.Starred) for argument in call.args):
        return False
    function = iterators.closure_value(call.func, global_vars)
    if function is iterators.UNRESOLVED:
        # Preprocessing replaces module aliases by the name of the module, which may not be in the globals
        module, _, name = astutils.rname(call.func).rpartition(".")
        if module == "numpy" and "numpy" not in global_vars:
            function = getattr(numpy, name, None)
    if (function is min or function is max) and len(call.args) > 1:
        return True
    if any(function is each for each in _PURE_BUILTINS) or isinstance(function, dtypes.typeclass):
        return True
    if isinstance(function, numpy.ufunc):
        return len(call.args) <= function.nin  # The others are outputs
    if isinstance(function, type) and issubclass(function, numpy.generic):
        return True
    module = getattr(function, "__module__", None)
    name = getattr(function, "__name__", None)
    if module == "math":
        return getattr(math, name, None) is function
    if module == "numpy":
        is_public = getattr(numpy, name, None) is function and name not in _IMPURE_FUNCTIONS
        return is_public and len(call.args) <= _output_position(function)
    return False


@lru_cache(maxsize=None)
def _output_position(function: Any) -> int:
    """The number of positional arguments that a function of NumPy can have before the ``out`` argument."""
    try:
        parameters = list(inspect.signature(function).parameters)
    except (TypeError, ValueError):  # Functions that are implemented in C
        return 3
    return parameters.index("out") if "out" in parameters else len(parameters)


def is_settled(node: ast.expr, global_vars: dict[str, Any]) -> bool:
    """
    Whether a side effect of another expression cannot change what an expression evaluates to: constants, names (only
    assignments change what they refer to), and attributes of objects outside of the program such as modules.
    """
    if isinstance(node, (ast.Constant, ast.Name, ast.Lambda)):
        return True
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.operand, ast.Constant)
    if isinstance(node, ast.Attribute):
        if node.attr in _VIEW_ATTRIBUTES and isinstance(node.value, ast.Name):
            return True
        root = node.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Constant):
            return True
        if isinstance(root, ast.Name):
            value = global_vars.get(root.id, getattr(builtins, root.id, None))
            return value is not SHADOWED and (value is not None or root.id in ("dace", "numpy", "math"))
    return False


def let_parts(node: ast.AST) -> tuple[list[ast.NamedExpr], ast.expr] | None:
    """Returns the bindings and the body of an expression that :func:`let` created, or None for others."""
    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Tuple) or not node.value.elts:
        return None
    if not isinstance(node.slice, ast.Constant) or node.slice.value != -1:
        return None
    *bindings, body = node.value.elts
    return (bindings, body) if bindings and all(isinstance(each, ast.NamedExpr) for each in bindings) else None


def let(bindings: list[tuple[str, ast.expr]], body: ast.expr, template: ast.AST) -> ast.expr:
    """
    Creates an expression that assigns values to new names in order, and then evaluates the body: ``(name := value,
    body)[-1]``, which Python can run as well.
    """
    if not bindings:
        return body
    named = [ast.NamedExpr(ast.Name(name, ast.Store()), value) for name, value in bindings]
    result = ast.Subscript(ast.Tuple([*named, body], ast.Load()), ast.Constant(-1), ast.Load())
    for node in (result, result.value, result.slice, *named, *(each.target for each in named)):
        ast.copy_location(node, template)
    return result
