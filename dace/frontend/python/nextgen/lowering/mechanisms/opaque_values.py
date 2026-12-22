# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Error messages for uses of opaque Python objects that cannot be lowered.

The result of a callback without a declared type is a Python object (``pyobject``), which only other callbacks can use.
They can read its elements (``a[0]``), but the shape of a slice (``a[:20]``) is part of the program. The frontend raises
an error that explains how to declare the type.
"""

import ast

from dace import dtypes
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.lowering.registry import LoweringState


def sliced_opaque_names(expression: ast.expr, state: LoweringState) -> list[str]:
    """Finds the names of opaque Python objects that an expression slices (``a[:20]``), in sorted order."""
    return sorted(
        {
            node.value.id
            for node in ast.walk(expression)
            if isinstance(node, ast.Subscript)
            and any(isinstance(part, ast.Slice) for part in ast.walk(node.slice))
            and isinstance(node.value, ast.Name)
            and _is_opaque(node.value.id, state)
        }
    )


def reject_opaque_slice(expression: ast.expr, statement: ast.stmt, state: LoweringState) -> None:
    """
    Raises an error if an expression contains a slice of an opaque Python object.

    :raises DaceSyntaxError: If the expression slices an opaque Python object.
    """
    names = sliced_opaque_names(expression, state)
    if not names:
        return
    offending = _listed([state.context.describe_expression(name) for name in names])
    raise DaceSyntaxError(
        None,
        statement,
        f"A callback result with an unknown return type cannot be sliced: {offending} in "
        f'"{state.context.describe_expression(expression)}". Slicing needs a shape, and none could be inferred. '
        f"{_REMEDY}",
    )


_REMEDY = (
    'Annotate the binding (for example "a: dace.float64[20] = callee(b)") or give the callee a return type '
    "hint, so the result has a type the compiled program can use."
)


def _is_opaque(source_name: str, state: LoweringState) -> bool:
    """
    Whether a name refers to the result of a call whose type is unknown.

    Other Python objects, such as dictionaries, are not included, because the user cannot declare their type and
    callbacks can use them.
    """
    binding = state.context.resolve(source_name)
    if binding is None or binding.kind != "container" or binding.container not in state.context.containers:
        return False
    if binding.container not in state.context.untyped_call_results:
        return False
    return isinstance(state.context.containers[binding.container].dtype, dtypes.pyobject)


def _listed(names: list[str]) -> str:
    """Formats names as a list for a message, such as ``"a" and "b"``."""
    quoted = [f'"{name}"' for name in names]
    if len(quoted) == 1:
        return quoted[0]
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"
