# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of whether an operand is ``None``, which are decided at compile time if possible.
"""

import ast
from typing import TYPE_CHECKING

from dace import data
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
)
from dace.frontend.python.nextgen.semantics.inferred import Inferred, is_none_literal

if TYPE_CHECKING:  # Avoid import loop
    from dace.frontend.python.nextgen.semantics.inference import InferenceService


def fold_none_test(node: ast.Compare, inference: "InferenceService") -> Inferred | None:
    """
    Evaluates ``x is None`` or ``x is not None`` at compile time.

    :return: The result, or None if the expression is another comparison or its result is only known at run time.
    :raises DaceSyntaxError: If the operand is an array that can be null at run time.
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
    Reports a test of an array that can be null at run time.

    Generated code can only compare the pointer in the condition of a branch. As a value, the comparison would apply to
    each element, and read the array that may not exist.
    """
    if not inference.infer(operand).is_data:
        return
    expression = astutils.unparse(node).strip()
    raise DaceSyntaxError(
        None,
        node,
        f'"{expression}" cannot be computed as a value: "{astutils.unparse(operand).strip()}" may be '
        "null while the program runs, so the test has to reach generated code as a branch. Use it directly as a "
        f'condition ("if {expression}: ...") instead of binding it to a name first.',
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
    if isinstance(descriptor, data.Scalar):
        # Scalars are passed by value
        return True
    return True if getattr(descriptor, "optional", None) is False else None
