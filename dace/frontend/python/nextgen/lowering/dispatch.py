# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Selects the mechanism that computes an expression, from the types of its operands.

The lowering rules, of which there is one for each form of canonical statement, call this module for the values in the
statement. Expressions with operands of unknown type run in the interpreter (see :mod:`.fallback`), calls are handled by
:mod:`.call_dispatch`, and all others are computed for each element, after their operands were rewritten (see
:mod:`.normalize`).
"""

import ast
import contextlib

from dace import dtypes
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
)
from dace.frontend.python.nextgen.lowering import normalize, replacement_calls
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
)
from dace.frontend.python.nextgen.lowering.mechanisms import (
    advanced_indexing,
    elementwise,
    opaque_values,
    overlap,
    static_values,
)
from dace.frontend.python.nextgen.lowering.registry import LoweringState


def lower_computation(
    target: DataAccess, value: ast.expr, statement: ast.stmt, state: LoweringState, wcr: str | None = None
) -> None:
    """
    Lowers a canonical expression into a target access, or to a callback if this is not possible.

    :param wcr: Conflict-resolution lambda for the write, when the statement is an accumulation inside a dataflow scope.
    """
    # A ``return`` statement also has to end the program after the callback, so it becomes a callback as a whole
    with contextlib.nullcontext() if isinstance(statement, ast.Return) else state.attempt(statement):
        value = static_values.fold_static_subscripts(value, state)
        python_object = python_object_operand(value, state)
        if python_object is not None:
            opaque_values.reject_opaque_slice(value, statement, state)
            reason = f'the type of "{state.context.describe_expression(python_object)}" is not known'
            raise UnsupportedFeatureError(reason, category="pyobject-propagation")
        reversed_views = [] if target.is_scalar_access else _reversed_views_in(value, state)
        if not reversed_views:
            compute(target, value, statement, state, wcr)
            return
        with state.speculate() as native:
            compute(target, value, statement, state, wcr)
        if native.failed:
            with state.speculate() as copied:
                _compute_from_copies(target, value, reversed_views, statement, state, wcr)
            if copied.failed:
                raise native.reason


def _reversed_views_in(value: ast.expr, state: LoweringState) -> list[str]:
    """The names in an expression that refer to reversed views, which only exist in the frontend."""
    bindings = ((name, state.context.resolve(name)) for name in sorted(name_flow(value).reads))
    reversed_views = state.context.aliases.reversed
    return [name for name, binding in bindings if binding is not None and binding.container in reversed_views]


def _compute_from_copies(
    target: DataAccess,
    value: ast.expr,
    reversed_views: list[str],
    statement: ast.stmt,
    state: LoweringState,
    wcr: str | None,
) -> None:
    """
    Lowers an expression that reads reversed views in a form that needs a container, such as ``a[::-1][indices]``. The
    result does not refer to the memory of its operands, so that it can be computed from copies of them.

    :param reversed_views: The names that refer to the reversed views.
    :raises UnsupportedFeatureError: If the expression has no native form either way.
    """
    copies: dict[str, ast.expr] = {}
    for name in reversed_views:
        container = replacement_calls.copy_whole(state.context.container_of(name), statement, state)
        state.context.bind(container, container)
        state.context.live_names.add_temporary(container)
        copies[name] = ast.Name(container)
    compute(target, astutils.ASTFindReplace(copies).visit(astutils.copy_tree(value)), statement, state, wcr)


def compute(
    target: DataAccess, value: ast.expr, statement: ast.stmt, state: LoweringState, wcr: str | None = None
) -> None:
    """
    Lowers a canonical expression into a target access, dispatching on operand types. See :func:`lower_computation`.

    :raises UnsupportedFeatureError: If the expression has no native form.
    """
    # The index space of NumPy advanced indexing comes from the index arrays, so it uses its own map
    if _lower_advanced_index(target, value, statement, state):
        return
    value = normalize.materialize_advanced_indices(value, statement, state)
    # Operators that do not apply to each element, such as ``@``
    if isinstance(value, (ast.BinOp, ast.UnaryOp)) and state.inference.calls.resolve_replacement(value) is not None:
        inferred = state.inference.infer(value)
        if not replacement_calls.lower_replacement(target, value, inferred, statement, state):
            raise state.context.unsupported(
                f"Unsupported operator: {astutils.unparse(value)}", statement, "registry-operator"
            )
        return
    value = normalize.materialize_attribute_reads(value, state)
    value = normalize.materialize_process_grid_comparisons(value, state)
    value = normalize.fold_constant_operators(value, state)
    value = normalize.fold_known_comparisons(value, state)
    value = normalize.fold_compile_time_boolops(value, state)
    value = static_values.materialize_operands(value, state)
    elementwise.emit_computation(target, value, statement, state, wcr=wcr)


def _lower_advanced_index(target: DataAccess, value: ast.expr, statement: ast.stmt, state: LoweringState) -> bool:
    """
    Lowers an expression that is a subscript with array indices (``b = A[indices]``). Returns False for others, in which
    :func:`.normalize.materialize_advanced_indices` handles such subscripts.
    """
    access = normalize.advanced_index_access(value, state)
    if access is None:
        return False
    used = [access.container, *(memlet.data for memlet in access.index_memlets)]
    if any(overlap.may_overlap(DataAccess.whole(name, state.context.containers[name]), target, state) for name in used):
        # All elements must be read before the first one is written (``a[:] = a[indices]``)
        temporary = normalize.materialize_advanced_index_reads(value, statement, state)
        elementwise.emit_computation(target, temporary, statement, state)
    else:
        advanced_indexing.emit_gather(target, access, statement, state)
    return True


def python_object_operand(value: ast.expr, state: LoweringState) -> str | None:
    """The first operand of a flat expression that is a Python object of unknown type, or None if there is none."""
    for node in ast.walk(value):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            binding = state.context.resolve(node.id)
            if binding is not None and binding.kind == "container":
                descriptor = state.context.containers[binding.container]
                if isinstance(descriptor.dtype, dtypes.pyobject):
                    return node.id
    return None
