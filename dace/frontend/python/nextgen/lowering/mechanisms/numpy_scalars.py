# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds out which scalars of a program are NumPy scalars in Python, and not Python numbers.

A container has the same type for both, but the interpreter sees the difference: ``A[0]`` has methods such as ``item``,
and ``float(A[0])`` does not. Callbacks convert the scalars that this module finds. All others stay Python numbers. This
includes those that are not known, such as arguments, and variables that had both kinds of values (``x = 0``, and
``x += A[i]`` in a loop that may not run).
"""

import ast
import builtins

import numpy

from dace import data, dtypes
from dace.frontend.python.nextgen.lowering.registry import LoweringState

#: Functions of ``numpy`` whose result is a Python object
_PYTHON_RESULTS = frozenset(
    "allclose array2string array_equal array_equiv array_repr array_str can_cast isscalar iscomplexobj isrealobj "
    "may_share_memory ndim shape shares_memory size".split()
)
#: Built-in functions that apply an operator to their arguments
_OPERATOR_FUNCTIONS = (abs, pow, sum)


def record_assignment(name: str, is_numpy: bool, state: LoweringState) -> None:
    """
    Records that the program assigned a value to a name.

    :param is_numpy: The result of :func:`is_numpy_scalar` for the value, before the assignment.
    """
    binding, scalars = state.context.bindings.get(name), state.context.numpy_scalars
    if binding is not None and binding.kind == "container":
        # Arguments already have a value
        is_new = state.context.containers[binding.container].transient
        scalars[binding.container] = is_numpy and scalars.get(binding.container, is_new)


def scalar_type(container: str, state: LoweringState) -> str | None:
    """
    Returns the name of the type in ``numpy`` that the value of a container has in Python, or None if it is not a
    scalar, or may be a Python number.
    """
    descriptor = state.context.containers[container]
    if not isinstance(descriptor, data.Scalar) or not state.context.numpy_scalars.get(container):
        return None
    if type(descriptor.dtype) is not dtypes.typeclass or getattr(descriptor.dtype.type, "__module__", "") != "numpy":
        return None  # For example, vectors
    return "bool_" if descriptor.dtype == dtypes.bool_ else descriptor.dtype.type.__name__


def is_numpy_scalar(value: ast.expr, state: LoweringState) -> bool:
    """Whether a flat expression with the type of a scalar is known to be a NumPy scalar in Python."""
    if isinstance(value, ast.Constant):
        return isinstance(value.value, numpy.generic)
    if isinstance(value, ast.Name):
        binding = state.context.resolve(value.id)
        if binding is None:
            return isinstance(state.context.globals.get(value.id), numpy.generic)
        if binding.kind == "constant":
            return isinstance(state.context.constant_values[value.id], numpy.generic)
        return state.context.numpy_scalars.get(binding.container, False)
    if isinstance(value, ast.UnaryOp):
        return not isinstance(value.op, ast.Not) and is_numpy_scalar(value.operand, state)
    if isinstance(value, ast.BinOp):  # The result of an operation on a NumPy scalar and a number is a NumPy scalar
        return is_numpy_scalar(value.left, state) or is_numpy_scalar(value.right, state)
    if isinstance(value, ast.Compare):
        if any(isinstance(each, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for each in value.ops):
            return False
        return any(is_numpy_scalar(each, state) for each in (value.left, *value.comparators))
    if isinstance(value, ast.Subscript):
        return _is_array(value.value, state)
    return isinstance(value, ast.Call) and _returns_numpy_scalar(value, state)


def _returns_numpy_scalar(call: ast.Call, state: LoweringState) -> bool:
    function = call.func
    if isinstance(function, ast.Attribute) and function.attr not in ("item", "tolist"):
        if _is_array(function.value, state) or is_numpy_scalar(function.value, state):
            return True
    name, callee = state.inference.calls.resolve_callee(function)
    if callee is None and isinstance(function, ast.Name) and state.context.resolve(function.id) is None:
        callee = vars(builtins).get(function.id)
    if isinstance(callee, (numpy.ufunc, dtypes.typeclass)):
        return True
    if isinstance(callee, type):
        return issubclass(callee, numpy.generic)
    if any(callee is each for each in _OPERATOR_FUNCTIONS):
        return any(_is_array(each, state) or is_numpy_scalar(each, state) for each in call.args)
    if callee is min or callee is max:
        operands = [_is_array(each, state) or is_numpy_scalar(each, state) for each in call.args]
        return bool(operands) and all(operands)
    if callee is round:  # Without a number of digits, the result is an ``int``
        return len(call.args) == 2 and is_numpy_scalar(call.args[0], state)
    module, _, attribute = name.partition(".")
    return module == "numpy" and attribute not in _PYTHON_RESULTS


def _is_array(node: ast.expr, state: LoweringState) -> bool:
    """Whether an expression refers to an array whose elements are NumPy scalars, as opposed to a list of numbers."""
    is_part = isinstance(node, ast.Attribute) and node.attr in ("T", "flat", "imag", "real")
    if is_part or isinstance(node, ast.Subscript):
        return _is_array(node.value, state)
    binding = state.context.resolve(node.id) if isinstance(node, ast.Name) else None
    if binding is None or binding.kind != "container":
        return False
    descriptor = state.context.containers[binding.container]
    if not isinstance(descriptor, data.Array) or isinstance(descriptor.dtype, dtypes.pyobject):
        return False
    return state.context.number_lists.isdisjoint(state.context.aliases.roots(binding.container))
