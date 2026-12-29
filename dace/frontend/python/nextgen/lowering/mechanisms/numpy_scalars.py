# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds out which scalars of a program are NumPy scalars in Python, and not Python numbers.

A container has the same type for both, but the interpreter sees the difference: ``A[0]`` has methods such as ``item``,
and ``float(A[0])`` does not. Callbacks convert the scalars that this module finds. All others stay Python numbers. This
includes those that are not known, such as arguments, and variables with both kinds of values.
"""

import ast
import builtins
from collections.abc import Iterable
from typing import Any

import numpy

from dace import data, dtypes
from dace.frontend.python.nextgen.lowering.registry import LoweringState

#: Functions of ``numpy`` whose result is a Python object
_PYTHON_RESULTS = frozenset(
    "allclose array2string array_equal array_equiv array_repr array_str can_cast isscalar iscomplexobj isrealobj "
    "may_share_memory ndim shape shares_memory size".split()
)
#: Built-in functions that return one of their arguments, or apply an operator to them
_OPERATOR_FUNCTIONS = (abs, max, min, pow, sum)


def scalar_type(name: str, state: LoweringState) -> str | None:
    """
    Returns the name of the type in ``numpy`` that the value of a name has in Python, or None if the name does not refer
    to a scalar, or if it may be a Python number.
    """
    binding = state.context.resolve(name)
    descriptor = state.context.containers[binding.container] if binding is not None and binding.container else None
    if not isinstance(descriptor, data.Scalar) or type(descriptor.dtype) is not dtypes.typeclass:
        return None
    if not isinstance(descriptor.dtype.type, type) or not issubclass(descriptor.dtype.type, numpy.generic):
        return None
    if descriptor.dtype.type.__module__ != "numpy" or _name(name, state, ()) is not True:
        return None
    return "bool_" if descriptor.dtype == dtypes.bool_ else descriptor.dtype.type.__name__


def containers_in(containers: Iterable[str], state: LoweringState) -> set[str]:
    """The containers that the names of the current function refer to if their values are NumPy scalars."""
    bindings = state.context.bindings.items()
    given = {name for name, binding in bindings if binding.kind == "container" and binding.container in containers}
    return {state.context.bindings[name].container for name in given if scalar_type(name, state) is not None}


# The following functions return True for NumPy scalars, False for Python numbers and unknown values, and None for names
# whose definition depends on themselves (``x = x * 2``), which have the type that the other definitions define


def _name(name: str, state: LoweringState, active: tuple[str, ...]) -> bool | None:
    if name in active:
        return None
    context = state.context
    definitions = context.name_facts.definitions.get(name)
    if not definitions:  # For example, a parameter of an inlined function
        binding = context.resolve(name)
        if binding is None:
            return isinstance(context.globals.get(name), numpy.generic)
        return binding.container in context.numpy_scalars
    kinds = {
        False if each.value is None else _expression(each.value, state, (*active, name)) for each in definitions
    }
    return False if False in kinds else True if True in kinds else None


def _expression(node: ast.expr, state: LoweringState, active: tuple[str, ...]) -> bool | None:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, numpy.generic)
    if isinstance(node, ast.Name):
        return _name(node.id, state, active)
    if isinstance(node, ast.UnaryOp):
        return False if isinstance(node.op, ast.Not) else _expression(node.operand, state, active)
    if isinstance(node, ast.BinOp):
        return _operation((node.left, node.right), state, active)
    if isinstance(node, ast.Compare):
        if any(isinstance(each, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for each in node.ops):
            return False
        return _operation((node.left, *node.comparators), state, active)
    if isinstance(node, ast.Subscript):
        return _is_array(node.value, state)
    if isinstance(node, ast.Call):
        return _call(node, state, active)
    return False


def _operation(operands: tuple[ast.expr, ...], state: LoweringState, active: tuple[str, ...]) -> bool | None:
    """An operation on a NumPy scalar and any other number returns a NumPy scalar."""
    kinds = {_expression(each, state, active) for each in operands}
    return True if True in kinds else None if None in kinds else False


def _call(node: ast.Call, state: LoweringState, active: tuple[str, ...]) -> bool | None:
    function = node.func
    if isinstance(function, ast.Attribute) and function.attr not in ("item", "tolist"):
        if _is_array(function.value, state) or _expression(function.value, state, active):
            return True
    name, callee = state.inference.calls.resolve_callee(function)
    if callee is None and isinstance(function, ast.Name) and state.context.resolve(function.id) is None:
        callee = vars(builtins).get(function.id)
    return _result(name, callee, node, state, active)


def _result(name: str, callee: Any, node: ast.Call, state: LoweringState, active: tuple[str, ...]) -> bool | None:
    if isinstance(callee, (numpy.ufunc, dtypes.typeclass)):
        return True
    if isinstance(callee, type):
        return issubclass(callee, numpy.generic)
    if any(callee is each for each in _OPERATOR_FUNCTIONS):
        return any(_is_array(each, state) for each in node.args) or _operation(tuple(node.args), state, active)
    if callee is round:  # Without a number of digits, the result is an ``int``
        return len(node.args) == 2 and _expression(node.args[0], state, active)
    module, _, function = name.partition(".")
    return module == "numpy" and function not in _PYTHON_RESULTS


def _is_array(node: ast.expr, state: LoweringState) -> bool:
    """Whether an expression refers to an array whose elements are NumPy scalars, as opposed to a list of numbers."""
    if isinstance(node, ast.Subscript) or isinstance(node, ast.Attribute) and node.attr in ("T", "flat", "imag", "real"):
        return _is_array(node.value, state)
    binding = state.context.resolve(node.id) if isinstance(node, ast.Name) else None
    if binding is None or binding.kind != "container":
        return False
    descriptor = state.context.containers[binding.container]
    if not isinstance(descriptor, data.Array) or isinstance(descriptor.dtype, dtypes.pyobject):
        return False
    return state.context.number_lists.isdisjoint(state.context.aliases.roots(binding.container))
