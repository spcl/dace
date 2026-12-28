# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of whether an operand is ``None``, which are decided at compile time if possible.
"""

import ast
from typing import TYPE_CHECKING

from dace import data, dtypes
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.semantics.inferred import Inferred, is_none_literal

if TYPE_CHECKING:  # Avoid import loop
    from dace.frontend.python.nextgen.semantics.inference import InferenceService


def fold_none_test(node: ast.Compare, inference: "InferenceService") -> Inferred | None:
    """
    Evaluates ``x is None`` or ``x is not None`` at compile time.

    :return: The result, or None if the expression is another comparison or its result is only known at run time.
    :raises UnsupportedFeatureError: If the operand is an array that can be null at run time.
    """
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    if not isinstance(node.ops[0], (ast.Is, ast.IsNot)):
        return None

    operands = [node.left, node.comparators[0]]
    nones = [operand for operand in operands if is_none_literal(operand)]
    if not nones:
        return None
    others = [operand for operand in operands if not is_none_literal(operand)]
    if not others:
        identical = True
    else:
        resolved = _resolves_to_data(others[0], inference)
        if resolved is None:
            _reject_undecidable_identity(node, others[0], inference)
            return None
        identical = not resolved
    return Inferred(kind="constant", value=identical is isinstance(node.ops[0], ast.Is))


def _reject_undecidable_identity(node: ast.Compare, operand: ast.expr, inference: "InferenceService") -> None:
    """
    Reports a test of an array that can be null at run time, so that the interpreter evaluates it.

    Generated code can only compare the pointer in the condition of a branch, or for the value of a name. In another
    expression, the comparison would apply to each element, and read the array that may not exist.
    """
    inferred = inference.infer(operand)
    if not inferred.is_data or inferred.is_pyobject:  # Python objects always make the statement a callback
        return
    raise inference.context.unsupported(
        f'"{astutils.unparse(node).strip()}" is only known while the program runs', node, "null-test"
    )


def _resolves_to_data(node: ast.expr, inference: "InferenceService") -> bool | None:
    """Whether an operand has a value other than ``None``, or None if this is not known at compile time."""
    try:
        inferred = inference.infer(node)
    except UnsupportedFeatureError:
        return None
    if inferred.is_data:
        return _container_cannot_be_none(node, inference)
    if inferred.kind == "constant":
        return inferred.value is not None
    return None


def _container_cannot_be_none(node: ast.expr, inference: "InferenceService") -> bool | None:
    """
    Whether an operand is a container that always exists, or None if this is not known at compile time. Array arguments
    can be null unless they are marked otherwise.
    """
    if not isinstance(node, ast.Name):
        return None
    binding = inference.context.resolve(node.id)
    if binding is None or binding.kind != "container":
        return None
    if binding.container in inference.context.closure_containers.values():
        return True
    descriptor = inference.context.containers.get(binding.container)
    if descriptor is not None and isinstance(descriptor.dtype, dtypes.pyobject):
        return None  # Any object, including None
    if isinstance(descriptor, data.Scalar):
        # Scalars are passed by value
        return True
    return True if getattr(descriptor, "optional", None) is False else None
