# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of whether an operand is ``None``, or whether two arrays are the same object, which are decided at compile time if
possible.
"""

import ast
from typing import TYPE_CHECKING

from dace import data
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
)
from dace.frontend.python.nextgen.semantics.aliases import UNKNOWN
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


def identity_operands(node: ast.expr) -> tuple[ast.expr, ast.expr] | None:
    """The operands of ``a is b`` or ``a is not b``, or None if the expression is another one or tests for ``None``."""
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Is, ast.IsNot)):
        return None
    operands = node.left, node.comparators[0]
    return None if any(map(is_none_literal, operands)) else operands


def fold_identity(node: ast.Compare, inference: "InferenceService") -> Inferred | None:
    """
    Evaluates ``A is B`` or ``A is not B`` for arrays at compile time, from the containers that they refer to.

    :return: The result, or None if this is another expression, or if it depends on the memory that the operands refer
        to at run time (see :func:`~dace.frontend.python.nextgen.lowering.normalize.materialize_identity_tests`).
    """
    operands = identity_operands(node)
    if operands is None:
        return None
    if not all(is_array(operand, inference) for operand in operands):
        return None
    containers = [_container_of(operand, inference) for operand in operands]
    if None in containers:
        identical = False  # Slices and other expressions create a new object
    elif containers[0] == containers[1]:
        identical = True
    else:
        aliases = inference.context.aliases
        first, second = (aliases.objects(container) for container in containers)
        if len(first) == len(second) == 1:
            if first != second and all(_is_external(*each, inference) for each in (first, second)):
                return None  # The caller can pass the same array twice
            identical = first == second
        elif first.isdisjoint(second) and UNKNOWN not in first | second:
            identical = False
        else:
            return None
    return Inferred(kind="constant", value=identical is isinstance(node.ops[0], ast.Is))


def is_array(node: ast.expr, inference: "InferenceService") -> bool:
    """Whether an expression is an array, as opposed to a scalar or an object."""
    try:
        inferred = inference.infer(node)
    except UnsupportedFeatureError:
        return False
    return inferred.is_data and isinstance(inferred.descriptor, data.Array)


def _container_of(node: ast.expr, inference: "InferenceService") -> str | None:
    """The container of an array that has a name, or None."""
    context = inference.context
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        member = context.member_access_of(node.value.id, node.attr)
        return member[0] if member is not None else None
    binding = context.resolve(node.id) if isinstance(node, ast.Name) else None
    return binding.container if binding is not None else None


def _is_external(container: str, inference: "InferenceService") -> bool:
    """Whether the memory of a container belongs to the caller of the program."""
    context = inference.context
    return "." in container or not context.containers[container].transient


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
