# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering rules for canonical assignments, declarations, and ``del``.

The rules decide what a name refers to after an assignment, following Python and NumPy: Compile-time sequences emit no
nodes, ``b = A`` binds another name to the same container, ``b = A[1:4]`` creates a view, and assignments to references
emit :class:`RefSetNode`. Computations are delegated to :mod:`~dace.frontend.python.nextgen.lowering.dispatch`.

Scalar names become scalar containers rather than symbols, so that updates in loops are correct.
"""

import ast
import builtins
import copy
import dataclasses
import numbers
import types
import typing
from collections.abc import Sequence
from typing import Any

import numpy
import sympy

from dace import data, dtypes, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError, DaceUsageError, InvalidOperandTypes
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import CallerVisibleError, UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering import dispatch, fallback, normalize, replacement_calls
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
    indirect_index_reads,
    lower_indirect_write,
    nondegenerate_shape,
    resolve_access,
    scalar_read_expression,
)
from dace.frontend.python.nextgen.lowering.mechanisms import (
    advanced_indexing,
    branch_facts,
    conflict,
    elementwise,
    numpy_scalars,
    overlap,
    runtime_checks,
    static_values,
)
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement, rule
from dace.frontend.python.nextgen.semantics import structures as structure_support
from dace.frontend.python.nextgen.semantics.indexing import index_slots
from dace.frontend.python.nextgen.semantics.inferred import Inferred, is_none_literal
from dace.frontend.python.nextgen.semantics.joins import promoted_scalar_type
from dace.frontend.python.nextgen.semantics.liveness import live_after
from dace.frontend.python.nextgen.semantics.type_hints import is_declaration
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _aliasing_required(statement: ast.stmt) -> bool:
    """Whether canonicalization hoisted this binding out of an assignment target, so that it must be a view."""
    return getattr(statement, "aliasing_required", False)


@rule(ast.Assign)
def lower_assign(statement: ast.Assign, state: LoweringState) -> None:
    target = statement.targets[0]
    is_numpy = isinstance(target, ast.Name) and numpy_scalars.is_numpy_scalar(statement.value, state)
    _lower_assign(statement, state)
    if isinstance(target, ast.Name):
        numpy_scalars.record_assignment(target.id, is_numpy, state)
        if _is_foldable(target.id, state):
            branch_facts.record_value(target.id, statement.value, state)


def _lower_assign(statement: ast.Assign, state: LoweringState) -> None:
    if hasattr(statement, "declared_result"):
        from dace.frontend.python.nextgen.lowering.rules.returns import lower_declared_result  # Avoid import loop

        lower_declared_result(statement, state)
        return
    if cpa.is_unpacking(statement):
        _lower_unpacking(statement, state)
        return
    statement = copy.copy(statement)  # The body of a loop may be lowered repeatedly
    target = statement.targets[0]
    value = statement.value

    # Declared types also apply to values that inference cannot type, such as the results of callbacks
    if isinstance(target, ast.Name):
        apply_annotation_hint(target.id, statement, state)
        if isinstance(value, ast.Subscript) and _lower_boolean_gather_assign(target, value, statement, state):
            return
        # Must precede inference, which would treat the null test as an elementwise comparison
        if _bind_as_null_test(target.id, value, state):
            return
    value = statement.value = normalize.materialize_identity_tests(value, state)

    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute):
        # Writes to a view of the array (``A.flat[idx] = ...``, ``A.T[idx] = ...``)
        original = ast.dump(astutils.as_load(target))
        target = normalize.rewrite_attribute_subscript_base(target, state, writable=True)
        value = statement.value = _replace_expression(value, original, astutils.as_load(target))

    # Any other read with a boolean mask, e.g., in a computation, is first stored in a container with a symbolic size
    value = statement.value = normalize.materialize_boolean_gathers(value, statement, state)

    # For data-dependent targets (``hist[bin] += 1``), the graph does not show whether iterations write to the same
    # element. ``ResolveWriteConflicts`` handles all other accumulations.
    wcr = conflict.accumulation_wcr(statement, state)
    if wcr is not None and _lower_indirect_accumulation(target, statement, wcr, state):
        return

    if isinstance(value, ast.Call):
        # Symbolic functions (``ceiling(N / 32)``) are compile-time values without an implementation at runtime
        if isinstance(target, ast.Name):
            intrinsic = state.inference.calls.symbolic_intrinsic_value(value)
            if intrinsic is not None:
                state.context.bind_constant(target.id, intrinsic)
                return
        from dace.frontend.python.nextgen.lowering.rules import calls

        statement.value = static_values.materialize_call_arguments(value, state)
        calls.lower_call_assign(statement, state)
        return

    # Properties of descriptors (``A.shape[0]``, ``A.ndim``) are compile-time values, but would be lowered as reads
    value = statement.value = static_values.fold_descriptor_properties(value, state)

    if isinstance(target, ast.Attribute) and _reshape_in_place(target, value, statement, state):
        return

    value = statement.value = static_values.selected_element(value, state)

    # Sequence literals and compile-time operations on them do not emit nodes
    try:
        value = statement.value = normalize.promote_slice_bounds(value, state)
        inferred = state.inference.infer(value)
    except UnsupportedFeatureError as reason:
        # The memlet parser does not support attributes (``b = A.flat[10:15]``), so the attribute needs its own
        # container. This happens only after a failure, to avoid unnecessary containers.
        rewritten = (
            normalize.rewrite_attribute_subscript_base(value, state, writable=_aliasing_required(statement))
            if isinstance(value, ast.Subscript)
            else value
        )
        if rewritten is value and isinstance(value, ast.Subscript):
            # The memlet parser only accepts array indices that are names, unlike ``A[ind[0, 0:3]]``
            rewritten = normalize.materialize_array_indices(value, state)
        if rewritten is value:
            raise reason
        # ``A.flat[10:15]`` is a copy, unlike a slice of an array. A write to a part of it does not change ``A``
        statement.copies_elements = isinstance(value.value, ast.Attribute) and value.value.attr == "flat"
        value = statement.value = rewritten
        inferred = state.inference.infer(value)
    if (
        isinstance(target, ast.Name)
        and _index_temporary(statement)
        and _bind_index_symbol(target.id, value, inferred, state)
    ):
        return

    if inferred.kind == "static":
        if isinstance(target, ast.Name) and _reference_binding(target.id, state) is None:
            if static_values.requires_interpreter(target.id, inferred.value, state):
                _create_list(target.id, statement, state)
                return
            state.context.bind_static(target.id, static_values.with_current_values(target.id, inferred.value, state))
            return
        # Static value written into a subset of a container
        access = static_values.materialize(inferred.value, state)
        value = ast.copy_location(ast.Name(id=access.container, ctx=ast.Load()), value)

    if isinstance(target, ast.Name):
        _lower_name_assign(target, value, inferred, statement, state)
    elif isinstance(target, ast.Attribute):
        _lower_member_assign(target, value, inferred, statement, state)
    elif isinstance(target, ast.Subscript):
        _lower_subscript_assign(target, value, statement, state)
    else:
        raise state.context.unsupported(
            f"Unsupported assignment target: {astutils.unparse(target)}", statement, "assign-target"
        )


def _create_list(name: str, statement: ast.Assign, state: LoweringState) -> None:
    """Creates a list in the interpreter, because the program modifies it or shares it with other code."""
    binding = state.context.resolve(name)
    if binding is not None and binding.kind == "container":
        descriptor = state.context.containers[binding.container]
        is_read = any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(statement.value))
        if not isinstance(descriptor.dtype, dtypes.pyobject) and not is_read:
            del state.context.bindings[name]  # The previous container cannot store a list
    fallback.fallback_to_callback(
        statement, state, "the program modifies the list, which must be a Python object", "interpreter-list"
    )


def _lower_unpacking(statement: ast.Assign, state: LoweringState) -> None:
    """
    Lowers ``a, b = value``. Arrays and compile-time sequences are read element by element, and the interpreter unpacks
    all other objects, since iterating over them can differ from reading elements (dictionaries, generators).
    """
    targets, value = statement.targets[0].elts, statement.value
    try:
        inferred = state.inference.infer(value)
    except UnsupportedFeatureError as reason:
        fallback.fallback_to_callback(statement, state, reason)
        return

    live = live_after(statement)

    def assign(name: str, element: ast.expr, remaining: Sequence[ast.expr] = ()) -> None:
        assignment = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=element)
        if live is not None:
            assignment.live_after = live | name_flow(remaining).reads
        lower_statement(ast.fix_missing_locations(ast.copy_location(assignment, statement)), state)

    length: Any = None
    if inferred.kind == "static":
        elements = [astutils.copy_tree(element) for element in inferred.value.elements]
        length = len(elements)
    elif inferred.kind == "constant" and isinstance(inferred.value, (tuple, list)):
        elements = [ast.Constant(value=element) for element in inferred.value]
        length = len(elements)
    elif inferred.is_data and isinstance(inferred.descriptor, data.Array) and not inferred.is_pyobject:
        length = inferred.descriptor.shape[0]
        if not cpa.is_dataref(value):
            name = state.context.fresh_name("__unpack")
            value = ast.Name(id=name, ctx=ast.Load())
            assign(name, statement.value, [value])
        elements = [
            ast.Subscript(value=astutils.copy_tree(value), slice=ast.Constant(value=index), ctx=ast.Load())
            for index in range(len(targets))
        ]
    if length is None:
        described = state.context.describe_expression(value)
        reason = f'only the interpreter can unpack "{described}", which is neither an array nor a tuple'
        fallback.fallback_to_callback(statement, state, reason, category="pyobject-propagation")
        return

    if symbolic.issymbolic(length):
        _check_unpacked_length(length, len(targets), statement, state)
    elif length != len(targets):
        if state.emitter.in_dataflow_scope or state.context.return_prefix:
            # The statements after this one are still lowered and need the names, which only the callback defines
            fallback.fallback_to_callback(statement, state, "wrong number of values to unpack", category="unpacking")
        else:
            _raise_unpacking_error(int(length), len(targets), statement, state)
        return

    names = [target.id for target in targets]
    if any(not name_flow(element).reads.isdisjoint(names) for element in elements):
        # Python reads all elements before it assigns the first name
        temporaries = [state.context.fresh_name("__unpack") for _ in names]
        loads = [ast.Name(id=name, ctx=ast.Load()) for name in temporaries]
        for i, (name, element) in enumerate(zip(temporaries, elements)):
            assign(name, element, [*elements[i + 1 :], *loads])
        elements = loads
    else:
        temporaries = []
    for i, (name, element) in enumerate(zip(names, elements)):
        assign(name, element, elements[i + 1 :])
    for name in temporaries:  # Otherwise, they would count as other names of the same arrays
        binding = state.context.bindings.get(name)
        if binding is not None and binding.kind == "container":
            del state.context.bindings[name]


def _check_unpacked_length(length: Any, count: int, statement: ast.Assign, state: LoweringState) -> None:
    """
    Raises an exception at run time if an array with a symbolic size does not have the right number of elements, in the
    strict Python mode.
    """
    size = astutils.unparse(astutils.symbolic_ast(length)).strip()
    for operator, problem in ((">", "too many"), ("<", "not enough")):
        message = f"{problem} values to unpack (expected {count})"
        runtime_checks.check(f"{size} {operator} {count}", "ValueError", message, statement, state)


def _raise_unpacking_error(length: int, count: int, statement: ast.Assign, state: LoweringState) -> None:
    """Raises the exception of Python for unpacking a sequence with another number of elements."""
    if length > count:
        message = f"too many values to unpack (expected {count})"
    else:
        message = f"not enough values to unpack (expected {count}, got {length})"
    runtime_checks.raise_error("ValueError", message, statement, state)


def _replace_expression(value: ast.expr, original: str, replacement: ast.expr) -> ast.expr:
    """Replaces all expressions with the given ``ast.dump`` value."""

    class _Replacer(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            if isinstance(node, ast.Subscript) and ast.dump(node) == original:
                return astutils.copy_tree(replacement)
            return self.generic_visit(node)

    return _Replacer().visit(astutils.copy_tree(value))


def _bind_as_null_test(name: str, value: ast.expr, state: LoweringState) -> bool:
    """
    Binds ``present = bias is not None`` to a symbol, which is defined by an interstate assignment.

    The test concerns the pointer (``bias != nullptr`` in generated code) and not the contents of the array, so it must
    not become an elementwise comparison.

    :return: True if the name was bound, in which case there is nothing else to lower.
    """
    if not isinstance(value, ast.Compare) or len(value.ops) != 1 or len(value.comparators) != 1:
        return False
    if not isinstance(value.ops[0], (ast.Is, ast.IsNot)):
        return False
    operands = [value.left, value.comparators[0]]
    others = [operand for operand in operands if not is_none_literal(operand)]
    if len(others) != 1 or not isinstance(others[0], ast.Name):
        return False  # ``None is None`` and non-name operands fold in inference
    binding = state.context.resolve(others[0].id)
    if binding is None or binding.kind != "container":
        return False
    descriptor = state.context.containers.get(binding.container)
    if not isinstance(descriptor, data.Array):
        # Only arrays are pointers that can be null. Inference evaluates the test for other containers.
        return False

    operator = "is not" if isinstance(value.ops[0], ast.IsNot) else "is"
    test = f"{binding.container} {operator} None"
    symbol_name = state.context.fresh_name(f"__null_{name.lstrip('_')}_")
    state.emitter.define_symbol(symbol_name, test, dtypes.bool_)
    state.context.bind_symbol(name, dtypes.bool_, symbol_name=symbol_name)
    return True


def _index_temporary(statement: ast.stmt) -> bool:
    """Whether canonicalization hoisted this binding out of the index of a subscript."""
    return getattr(statement, "index_temporary", False)


def _bind_index_symbol(name: str, value: ast.expr, inferred: Inferred, state: LoweringState) -> bool:
    """
    Binds a temporary from an index to a symbolic expression (``i + 1``), or to a new symbol if the value is read from
    data (``n = bounds[0]`` for ``A[:n]``), as memlets cannot contain data names.

    :return: True if the name was bound, in which case there is nothing else to lower.
    """
    if inferred.kind in ("symbolic", "constant") and (
        symbolic.issymbolic(inferred.value) or isinstance(inferred.value, numbers.Integral)
    ):
        state.context.bind_constant(name, inferred.value)
        return True
    if not inferred.is_data or not isinstance(inferred.descriptor.dtype, (dtypes.typeclass,)):
        return False
    if not numpy.issubdtype(inferred.descriptor.dtype.type, numpy.integer):
        return False  # The ordinary paths report the error
    try:
        access = resolve_access(value, state)
    except UnsupportedFeatureError:
        return False
    if access is None:
        return False
    read = scalar_read_expression(access, state)
    if read is None:
        return False
    symbol_name = state.context.fresh_name(f"__idx_{name.lstrip('_')}_")
    state.context.deferred_symbols[symbol_name] = f'the value of "{state.context.describe_expression(value)}"'
    state.emitter.define_symbol(symbol_name, read, access.descriptor.dtype)
    state.context.bind_symbol(name, access.descriptor.dtype, symbol_name=symbol_name)
    return True


def _lower_indirect_accumulation(target: ast.expr, statement: ast.Assign, wcr: str, state: LoweringState) -> bool:
    """
    Lowers an accumulation into a data-dependent target (``hist[bin] += 1``) to a write of the accumulated value with
    conflict resolution, without the read of the target.

    :return: False if the target is not data-dependent, as ``ResolveWriteConflicts`` handles other accumulations.
    """
    accumulated = conflict.accumulated_value(statement)
    if not isinstance(target, ast.Subscript) or accumulated is None:
        return False
    # ``resolve_access`` does not fail if a scalar container is used as an index, so check for indirection first
    if indirect_index_reads(target, state):
        return lower_indirect_write(target, accumulated, statement, state, wcr=wcr)
    try:
        resolve_access(target, state)
    except UnsupportedFeatureError:
        # Possibly an indirect access
        return lower_indirect_write(target, accumulated, statement, state, wcr=wcr)
    return False


def _lower_name_assign(
    target: ast.Name, value: ast.expr, inferred: Inferred, statement: ast.Assign, state: LoweringState
) -> None:
    # Assignments to references change what they point to
    reference = _reference_binding(target.id, state)
    if reference is not None and state.context.bindings[target.id].loop_carried:
        # The name got the reference for the arrays of a loop, and can refer to an array with another layout elsewhere
        if not _has_layout_of(value, reference[1], state):
            reference = None
    if reference is not None and not _updates_in_place(statement):
        _lower_reference_set(target.id, reference, value, inferred, statement, state)
        return

    # Attributes that contain data (``b = A.T``)
    if isinstance(value, ast.Attribute):
        access = replacement_calls.read_attribute(value, state)
        if access is not None:
            state.context.bind(target.id, access.container)
            return

    if isinstance(value, (ast.Name, ast.Attribute)):
        source_access = resolve_access(value, state)
        # The callee does not assign another object to the name after it returned
        if source_access is not None and getattr(statement, "is_result", False):
            source = source_access.descriptor
            if isinstance(source.dtype, dtypes.pyobject) or isinstance(source, data.Reference):
                state.context.bind(target.id, source_access.container)
                return
        # The source reference may be set again later, so copy the pointer instead of binding the name to its container
        if source_access is not None and state.context.can_be_set(source_access.container):
            reference_descriptor = copy.deepcopy(source_access.descriptor)
            container = state.context.add_container(target.id, reference_descriptor)
            state.context.bind(target.id, container)
            state.emitter.emit(
                tn.RefSetNode(
                    target=container,
                    memlet=Memlet(data=source_access.container, subset=source_access.subset),
                    src_desc=source_access.descriptor,
                    ref_desc=copy.deepcopy(reference_descriptor),
                )
            )
            return
        # Structure members are part of their structure, so the name can refer to their path (``outer.inner``)
        if source_access is not None and structure_support.supports_member_access(source_access.descriptor):
            state.context.bind(target.id, source_access.container)
            return
        # Arrays are mutable, so both names must refer to the same container
        if source_access is not None and isinstance(source_access.descriptor, data.Array):
            state.context.bind(target.id, source_access.container)
            return

    # As in Python, ``A @ dace.StorageType.GPU_Shared`` is the same array, whose storage changes. The storage of an
    # argument belongs to the caller, so that it is copied instead.
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.MatMult):
        storage = state.inference.infer(value.right).value
        source_access = resolve_access(value.left, state) if isinstance(storage, dtypes.StorageType) else None
        is_array = source_access is not None and type(source_access.descriptor) is data.Array
        if is_array and source_access.descriptor.transient:
            state.context.revision.record_attributes(source_access.descriptor, "storage")
            source_access.descriptor.storage = storage
            state.context.bind(target.id, source_access.container)
            return

    # Slices are views, so that writes through the new name reach the original container
    if isinstance(value, ast.Subscript):
        try:
            access = resolve_access(value, state)
        except UnsupportedFeatureError:
            # For example, an indirect index (``x[columns[j]]``), which the computation path supports
            access = None
        if access is not None and access.unmodeled_new_axes and access.subset.size():
            # The shape is a guess in this case, which can be wrong in combination with new axes
            raise state.context.unsupported(
                "Cannot determine the exact NumPy result shape of this subscript", value, "data-dependent-subscript"
            )
        if access is not None and access.numpy_shape and access.reversed_axes:
            state.context.bind(target.id, replacement_calls.create_reversed_view(target.id, access, state))
            return
        if access is not None and access.numpy_shape and not getattr(statement, "copies_elements", False):
            view = replacement_calls.create_view(target.id, access, state)
            state.context.bind(target.id, view.container)
            return

    if _aliasing_required(statement) and not getattr(statement, "copies_elements", False):
        # All paths below create a new container, so that the write to the original container would be lost
        raise state.context.unsupported(
            f'Assignment target base "{astutils.unparse(value)}" cannot bind a view', statement, "assign-target"
        )

    # Constants without a C representation (enumeration classes, types, etc.) are only used at compile time
    if inferred.kind == "constant" and not _representable_constant(inferred.value):
        state.context.bind_constant(target.id, inferred.value)
        return

    with replacement_calls.assigned_target(target, value, inferred, statement, state) as (target_access, value):
        statement.value = value
        # Record compile-time values for use in shapes and subsets (``C[k]`` after ``k = i * N + j``). This is only
        # correct for temporaries and names in ``foldable_scalar_names``, which are assigned once.
        compile_time_value = _compile_time_scalar_value(inferred) if _is_foldable(target.id, state) else None
        if target_access.descriptor.dtype in dtypes.INTEGER_TYPES:
            if state.inference.dtype_of(inferred) not in dtypes.INTEGER_TYPES:
                compile_time_value = None  # The declared type of the target converts the value
        state.context.record_value(target_access.container, compile_time_value)
        dispatch.lower_computation(target_access, value, statement, state)


def _is_foldable(name: str, state: LoweringState) -> bool:
    """Whether a name is a temporary that is assigned once, or in ``foldable_scalar_names``."""
    facts = state.context.name_facts
    is_temporary = name.startswith(("__anf", "__unpack")) and name not in facts.reassigned
    return is_temporary or name in facts.foldable


def _compile_time_scalar_value(inferred: Inferred) -> Any | None:
    """Returns the symbolic expression or integer (but not boolean value) of an inference result, or None."""
    if inferred.kind not in ("symbolic", "constant"):
        return None
    value = inferred.value
    if symbolic.issymbolic(value):
        return value
    if isinstance(value, numbers.Integral) and not isinstance(value, (bool, numpy.bool_)):
        return value
    return None


def _lower_boolean_gather_assign(
    target: ast.Name, value: ast.Subscript, statement: ast.Assign, state: LoweringState
) -> bool:
    """
    Lowers ``B = A[mask]`` with a boolean mask. Other uses of masks are lowered in :func:`lower_assign`.

    This must run before inference, which cannot determine the type of ``B`` until the number of elements is computed.

    :return: False if the value has another form.
    """
    if not isinstance(value.value, (ast.Name, ast.Attribute)):
        return False
    base = resolve_access(value.value, state)
    if base is None:
        return False
    expr = state.inference.accesses.parse_access(value)
    if not expr.arrdims or not advanced_indexing.has_boolean_index(expr, state.context):
        return False
    mask_container = advanced_indexing.resolve_single_boolean_mask(
        value, expr, base.container, state.context, state.inference
    )
    access = advanced_indexing.emit_boolean_gather(target.id, value, expr, base, mask_container, state)
    state.context.bind(target.id, access.container)
    return True


def _lower_member_assign(
    target: ast.Attribute, value: ast.expr, inferred: Inferred, statement: ast.Assign, state: LoweringState
) -> None:
    """
    Lowers an assignment to a structure member (``structure.member = ...``). If the member is a
    :class:`~dace.data.Reference`, the assignment changes what it points to. Otherwise, the value is written into it.
    """
    label = astutils.unparse(target)
    access = resolve_access(target, state)
    if access is not None:
        if not isinstance(access.descriptor, data.Reference):
            dispatch.lower_computation(access, value, statement, state)
            return
        _lower_reference_set(label, (access.container, access.descriptor), value, inferred, statement, state)
        return

    _reject_new_object_field(target, label, statement, state)
    raise state.context.unsupported(f'Assignment to unsupported attribute "{label}"', statement, "structure-member")


def _reshape_in_place(target: ast.Attribute, value: ast.expr, statement: ast.stmt, state: LoweringState) -> bool:
    """
    Lowers ``A.shape = value``. As shapes of containers cannot change, ``A`` receives a new value instead, as in
    ``A = A.reshape(value)``.

    :return: False if the target has another form.
    :raises CallerVisibleError: If other names or the caller refer to the same array, whose shape would change as well.
    """
    if target.attr != "shape" or not isinstance(target.value, ast.Name):
        return False
    name, context = target.value.id, state.context
    binding = context.resolve(name)
    if binding is None or binding.kind != "container":
        return False
    if not isinstance(context.containers[binding.container], data.Array):
        return False
    if context.is_visible_to_caller(name) or context.is_shared_array(name):
        raise CallerVisibleError(
            None,
            statement,
            f'Cannot change the shape of "{name}", since the caller or another name refers to the same array. '
            f'Use "{name} = {name}.reshape(...)" instead, which only affects "{name}".',
        )
    reshape = ast.Call(
        func=ast.Constant(value=numpy.reshape), args=[ast.Name(id=name, ctx=ast.Load()), value], keywords=[]
    )
    assignment = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=reshape)
    ast.copy_location(assignment, statement)
    lower_assign(ast.fix_missing_locations(assignment), state)
    return True


def _reject_new_object_field(target: ast.Attribute, label: str, statement: ast.stmt, state: LoweringState) -> None:
    """
    Raises an error for assignments that create a new attribute on a Python object (``self.new_field = B``), as the
    caller would not see it. Other attributes that cannot be lowered are reported by the caller of this function.

    :raises DaceSyntaxError: If the object does not have the attribute.
    """
    base = target.value
    if not isinstance(base, ast.Name):
        return
    if state.context.resolve(base.id) is not None:
        return  # The name refers to something in the program
    obj = state.context.globals.get(base.id)
    if obj is None or hasattr(obj, target.attr):
        return
    raise DaceSyntaxError(
        None,
        statement,
        f'Cannot create the new field "{label}" on object "{base.id}" from inside a dace program: '
        f'an object\'s fields are captured when the program is parsed, so "{target.attr}" has no '
        f"storage and the assignment would not be visible to the caller. Initialize the field "
        f"before calling (e.g. in __init__).",
    )


def _reject_unbound_target(target: ast.expr, statement: ast.stmt, state: LoweringState) -> None:
    """
    Raises an error for an indexed assignment to an undefined name (``A[...] = B``). Names of other values, such as
    compile-time lists, are valid but unsupported here.

    :raises DaceSyntaxError: If the name of the base is undefined.
    """
    base = target
    while isinstance(base, (ast.Subscript, ast.Attribute)):
        base = base.value
    if not isinstance(base, ast.Name):
        return
    name = base.id
    context = state.context
    if (
        context.resolve(name) is not None
        or name in context.symbols
        or name in context.constants
        or name in context.globals
        or hasattr(builtins, name)
    ):
        return
    raise DaceSyntaxError(
        None,
        statement,
        f'Assignment to "{astutils.unparse(target)}", but "{name}" is not defined anywhere in the '
        "program. Assign it before indexing into it, or pass it in as an argument.",
    )


def _lower_subscript_assign(
    target: ast.Subscript, value: ast.expr, statement: ast.Assign, state: LoweringState
) -> None:
    if isinstance(getattr(statement, "augmented_op", None), ast.Pow):
        base = resolve_access(target.value, state)
        if base is not None:
            _check_power_of_update(base.descriptor, statement, state)
    if _lower_advanced_index_write(target, value, statement, state):
        return
    # ``resolve_access`` treats a scalar container in an index as a symbol, so check for indirection first
    if indirect_index_reads(target, state) and lower_indirect_write(target, value, statement, state):
        return
    try:
        target_access = resolve_access(target, state)
    except UnsupportedFeatureError as reason:
        # Possibly an indirect access
        if lower_indirect_write(target, value, statement, state):
            return
        raise reason
    if target_access is None:
        _reject_unbound_target(target, statement, state)
        raise state.context.unsupported(
            f'Assignment to unknown container "{astutils.unparse(target)}"', statement, "undefined-name"
        )
    if _updates_in_place(statement) and target_access.numpy_shape:
        _check_type_of_update(target_access.descriptor, state.inference.infer(value), statement, state)
    if isinstance(target_access.descriptor.dtype, dtypes.pyobject):
        # The interpreter has to write into an opaque Python object, as only the interpreter knows what it refers to
        raise state.context.unsupported(
            f'Assignment into an opaque Python object "{astutils.unparse(target)}"', statement, "pyobject-propagation"
        )

    # Subset-to-subset copy
    if isinstance(value, ast.Attribute):
        value = normalize.materialize_attribute_reads(value, state)
    if isinstance(value, (ast.Name, ast.Subscript)):
        try:
            source_access = resolve_access(value, state)
        except UnsupportedFeatureError:
            # For example, a data-dependent index (``hist[bin]``), which the computation path supports
            source_access = None
        if (
            source_access is not None
            and not source_access.is_scalar_access
            and not target_access.is_scalar_access
            and source_access.descriptor.dtype == target_access.descriptor.dtype
            and nondegenerate_shape(source_access.subset) == nondegenerate_shape(target_access.subset)
        ):
            if overlap.may_overlap(source_access, target_access, state):
                source_access = overlap.copy_to_temporary(source_access, state)
            elementwise.emit_copy(target_access, source_access, statement, state)
            return

    dispatch.lower_computation(target_access, value, statement, state)


def _lower_advanced_index_write(
    target: ast.Subscript, value: ast.expr, statement: ast.Assign, state: LoweringState
) -> bool:
    """
    Lowers a write through NumPy advanced indexing (``A[indices] = B``).

    :return: False if the target does not use an array as an index.
    """
    if not isinstance(target.value, (ast.Name, ast.Attribute)):
        return False
    try:
        base = resolve_access(target.value, state)
        if base is None or isinstance(base.descriptor.dtype, dtypes.pyobject):
            return False
        # The parser only recognizes index arrays that are names, unlike in ``A[2:4, ind[1], 3]``
        target = normalize.materialize_array_indices(target, state)
        expr = state.inference.accesses.parse_access(target)
    except UnsupportedFeatureError:
        # Not an advanced index, but the caller may support the target, e.g., as an indirect access
        return False
    if not expr.arrdims:
        return False
    operator = getattr(statement, "augmented_op", None)
    # An accumulation has the form ``t = t op v`` here
    is_accumulation = type(operator) in advanced_indexing.UPDATE_OPERATORS and isinstance(value, ast.BinOp)
    other = value
    if is_accumulation:
        other = value.left if getattr(statement, "accumulator_side", "left") == "right" else value.right
    if is_accumulation and _updates_in_place(statement):
        _check_type_of_update(base.descriptor, state.inference.infer(value), statement, state)

    if advanced_indexing.has_boolean_index(expr, state.context):
        # Every element is written at most once. The function applies the operator to ``v`` itself
        other = normalize.materialize_advanced_index_reads(other, statement, state)
        advanced_indexing.emit_masked_write(target, expr, base.container, base.descriptor, other, statement, state)
        return True
    wcr = None
    if type(operator) in conflict.WCR_OPERATORS and is_accumulation:
        # An index array can contain an element more than once, and other iterations of a map can write the same
        # elements. Every occurrence updates the element, as in ``numpy.add.at``. NumPy only applies the last update
        value, wcr = other, f"lambda x, y: x {conflict.WCR_OPERATORS[type(operator)]} y"
    # For other writes, all but the last value of an element are lost. The elements are written one after the other if the
    # values can differ, or if they are computed from the elements that are written (``A[[0, 0]] //= 2``). Updates with
    # an array are ordered as well: its elements are all computed before the first update
    is_ordered = _is_array(other, state) or (is_accumulation and wcr is None)

    # In ``A[i1] = A[i2]``, the map iterates over the target, so the value has to be read into a container first
    value = normalize.materialize_advanced_index_reads(value, statement, state)
    access = advanced_indexing.analyze(target, base, state)
    advanced_indexing.emit_scatter(access, value, statement, state, wcr=wcr, is_ordered=is_ordered)
    return True


#: NumPy functions for which the order of updates does not matter, and their conflict resolution
_UPDATES = {
    numpy.add: "x + y",
    numpy.multiply: "x * y",
    numpy.minimum: "min(x, y)",
    numpy.maximum: "max(x, y)",
    numpy.bitwise_and: "x & y",
    numpy.bitwise_or: "x | y",
    numpy.bitwise_xor: "x ^ y",
    numpy.logical_and: "1 if x != 0 and y != 0 else 0",
    numpy.logical_or: "1 if x != 0 or y != 0 else 0",
}
#: The operators of these functions, which update a single element or slice
_UPDATE_OPERATORS = {
    numpy.add: ast.Add,
    numpy.multiply: ast.Mult,
    numpy.bitwise_and: ast.BitAnd,
    numpy.bitwise_or: ast.BitOr,
    numpy.bitwise_xor: ast.BitXor,
}


def lower_ufunc_at(call: ast.Call, statement: ast.stmt, state: LoweringState) -> bool:
    """
    Lowers ``numpy.add.at(A, indices, v)``, which updates an element once for each time that the indices contain it, as
    opposed to ``A[indices] += v``. The updates run in parallel with conflict resolution.

    :return: False if this is another call, or has no native form.
    """
    if not isinstance(call.func, ast.Attribute) or call.func.attr != "at" or call.keywords or len(call.args) != 3:
        return False
    _, function = state.inference.calls.resolve_callee(call.func.value)
    if not isinstance(function, numpy.ufunc) or function not in _UPDATES:
        return False
    array, indices, value = call.args
    if not isinstance(array, (ast.Name, ast.Attribute)):
        return False
    target = ast.Subscript(value=array, slice=indices, ctx=ast.Store())
    update = ast.Assign(targets=[target], value=value)
    update = state.inference.accesses.replace_index_objects(ast.fix_missing_locations(ast.copy_location(update, call)))
    target = normalize.materialize_array_indices(update.targets[0], state)
    base = resolve_access(array, state)
    if base is None or isinstance(base.descriptor.dtype, dtypes.pyobject):
        return False

    # The function computes in the common type of the operands. NumPy converts the result of every update to another kind
    element = ast.Subscript(value=array, slice=target.slice, ctx=ast.Load())
    dtype = state.inference.binary_operation_dtype(ast.BinOp(left=element, op=ast.Add(), right=value))
    if dtype is None or not numpy.can_cast(dtype.type, base.descriptor.dtype.type, casting="same_kind"):
        return False
    if function in (numpy.bitwise_and, numpy.bitwise_or, numpy.bitwise_xor) and dtype not in dtypes.INTEGER_TYPES:
        return False
    # Conflict resolution converts the values first, which changes the results of comparisons if it loses digits. Rounding
    # does not change the order of floating-point numbers
    is_order = function in (numpy.minimum, numpy.maximum) and dtype in dtypes.INTEGER_TYPES
    is_comparison = is_order or function in (numpy.logical_and, numpy.logical_or)
    if is_comparison and not numpy.can_cast(dtype.type, base.descriptor.dtype.type, casting="safe"):
        return False

    if not state.inference.accesses.parse_access(target).arrdims:
        if function not in _UPDATE_OPERATORS:
            return False
        operator = _UPDATE_OPERATORS[function]()
        update = ast.Assign(targets=[target], value=ast.BinOp(left=element, op=operator, right=value))
        update.augmented_op = operator
        lower_statement(ast.fix_missing_locations(ast.copy_location(update, call)), state)
        return True
    for each in (value, *index_slots(target.slice)):  # NumPy reads such operands again after each update
        operand = resolve_access(each, state) if isinstance(each, (ast.Name, ast.Subscript, ast.Attribute)) else None
        if operand is not None and overlap.may_overlap(operand, base, state):
            return False
    access = advanced_indexing.analyze(target, base, state)  # Not for masks, which contain an element only once
    value = normalize.materialize_advanced_index_reads(value, statement, state)
    advanced_indexing.emit_scatter(access, value, statement, state, wcr=f"lambda x, y: {_UPDATES[function]}")
    return True


def _is_array(value: ast.expr, state: LoweringState) -> bool:
    """Whether a value has several elements, which can differ."""
    inferred = state.inference.infer(value)
    return inferred.kind == "static" or inferred.is_data and isinstance(inferred.descriptor, data.Array)


@rule(ast.AnnAssign)
def lower_declaration(statement: ast.AnnAssign, state: LoweringState) -> None:
    """Registers the type of a declaration (``x: T`` without a value), which the first assignment to the name uses."""
    apply_annotation_hint(statement.target.id, statement, state)


@rule(ast.Delete)
def lower_delete(statement: ast.Delete, state: LoweringState) -> None:
    """Forgets a name. Its container is not released, as other names can refer to it."""
    state.context.bindings.pop(statement.targets[0].id, None)


def _reference_binding(name: str, state: LoweringState) -> tuple[str, data.Data] | None:
    """
    Returns the container and descriptor of a name whose assignments set a reference, or None. The other references are
    values like any other array: they were created to refer to the array of one of several branches.
    """
    binding = state.context.resolve(name)
    if binding is None or binding.kind != "container":
        return None
    descriptor = state.context.containers[binding.container]
    return (binding.container, descriptor) if state.context.can_be_set(binding.container) else None


def _has_layout_of(value: ast.expr, reference: data.Data, state: LoweringState) -> bool:
    """Whether a reference can be set to a value: its strides cannot change, and must not be negative."""
    if not isinstance(value, (ast.Name, ast.Attribute, ast.Subscript)):
        return True  # A new array
    try:
        access = resolve_access(value, state)
    except UnsupportedFeatureError:
        return True
    if access is None:
        return True
    if access.reversed_axes or access.container in state.context.aliases.reversed:
        return False
    if not isinstance(access.descriptor, data.Array):
        return False
    ranges = zip(access.descriptor.strides, access.subset.ranges, access.subset.size())
    strides = [stride * step for stride, (_, _, step), size in ranges if size != 1]
    expected = [stride for stride, size in zip(reference.strides, reference.shape) if size != 1]
    return strides == expected


def _lower_reference_set(
    label: str,
    reference: tuple[str, data.Data],
    value: ast.expr,
    inferred: Inferred,
    statement: ast.Assign,
    state: LoweringState,
) -> None:
    """
    Emits a :class:`RefSetNode` that makes a reference point to a value. Computed values are stored in a new container.

    :param label: The name of the reference in the program, for error messages and names.
    :param reference: The container and descriptor of the reference.
    """
    container, reference_descriptor = reference
    hint = f"__{label.replace('.', '_')}_value"

    access = None
    if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript)):
        access = resolve_access(value, state)
    if access is None:
        if inferred.kind == "static":
            access = static_values.materialize(inferred.value, state, name_hint=hint)
        elif inferred.is_data:
            descriptor = _result_descriptor(inferred, state, statement)
            if not isinstance(descriptor, data.Array):
                raise state.context.unsupported(
                    f'Cannot set reference "{label}" to a scalar value', statement, "reference-set"
                )
            value_container = state.context.add_container(hint, descriptor)
            value_access = DataAccess.whole(value_container, descriptor)
            dispatch.lower_computation(value_access, value, statement, state)
            access = value_access
        else:
            raise state.context.unsupported(
                f'Cannot set reference "{label}" to non-data value "{astutils.unparse(value)}"',
                statement,
                "reference-set",
            )

    if not _has_layout_of(value, reference_descriptor, state):
        raise state.context.unsupported(
            f'Reference "{label}" cannot be set to an array with other strides', statement, "reference-set"
        )
    if access.is_scalar_access:
        raise state.context.unsupported(
            f'Cannot set reference "{label}" to a scalar element', statement, "reference-set"
        )
    if list(nondegenerate_shape(access.subset)) != [s for s in reference_descriptor.shape if s != 1]:
        raise state.context.unsupported(
            f'Reference "{label}" of shape {tuple(reference_descriptor.shape)} cannot be set '
            f"to source of shape {tuple(nondegenerate_shape(access.subset))}",
            statement,
            "reference-set",
        )

    state.emitter.emit(
        tn.RefSetNode(
            target=container,
            memlet=Memlet(data=access.container, subset=access.subset),
            src_desc=access.descriptor,
            ref_desc=copy.deepcopy(reference_descriptor),
        )
    )


def apply_annotation_hint(target_name: str, statement: ast.stmt, state: LoweringState) -> None:
    """
    Registers the target of an annotated assignment with its declared type, if the name does not refer to a container.

    Only types of DaCe (``dace.float32``, ``dace.float64[20]``) are declarations. Python ignores other annotations
    (``int``, ``numpy.ndarray``), so the assigned values determine the type, also for the results of callbacks.
    """
    annotation = getattr(statement, "annotation", None)
    descriptor = annotation_descriptor(annotation, state)
    if descriptor is None or is_none_literal(getattr(statement, "value", None)):
        return
    if not is_declaration(_annotation_value(annotation, state)):
        if isinstance(statement, ast.Assign):
            _warn_about_mismatch(target_name, descriptor, statement, state, is_declared=False)
        return
    binding = state.context.resolve(target_name)
    if binding is not None and binding.kind == "container":
        return
    if isinstance(statement, ast.Assign):
        _warn_about_mismatch(target_name, descriptor, statement, state, is_declared=True)
    container = state.context.add_container(target_name, descriptor)
    state.context.bind(target_name, container, declared=True)


def _warn_about_mismatch(
    name: str, declared: data.Data, statement: ast.Assign, state: LoweringState, is_declared: bool
) -> None:
    """
    Warns if an annotation does not fit the value of a variable (``x: int = 2.5``).

    :param is_declared: Whether the value is converted to the type of the annotation. Otherwise, it is ignored.
    """
    try:
        dtype = state.inference.dtype_of(state.inference.infer(statement.value))
    except UnsupportedFeatureError:  # The type is only known to the interpreter
        return
    kinds = "biufc"  # From booleans to complex numbers
    if not isinstance(dtype, dtypes.typeclass) or not isinstance(declared.dtype, dtypes.typeclass):
        return
    given, target = (numpy.dtype(each.type).kind if each.type is not None else "" for each in (dtype, declared.dtype))
    if given in ("f", "c") and target in kinds and kinds.index(target) < kinds.index(given):
        effect = (
            f"converts a value of type {dtype} to {declared.dtype}. Python ignores the type hint."
            if is_declared
            else f"is ignored, as in Python. The value has the type {dtype}."
        )
        state.emitter.warn(f'{state.context.filename}:{statement.lineno}: The type hint of "{name}" {effect}')


def _annotation_value(annotation: ast.expr | None, state: LoweringState) -> Any | None:
    """
    The object that an annotation refers to, or None if there is none or it cannot be evaluated. An optional type is the
    type itself, and other unions do not define a type.
    """
    if annotation is None or isinstance(annotation, ast.Constant):
        return getattr(annotation, "value", None)
    try:
        hint = astutils.evalnode(annotation, _annotation_environment(state))
    except Exception:
        return None
    if typing.get_origin(hint) not in (typing.Union, types.UnionType):
        return hint
    alternatives = [each for each in typing.get_args(hint) if each is not types.NoneType]
    return alternatives[0] if len(alternatives) == 1 else None


def annotation_descriptor(
    annotation: ast.expr | None, state: LoweringState, declarations_only: bool = False
) -> data.Data | None:
    """
    Returns the data descriptor of an annotation, or None if it does not define one.

    :param annotation: The annotation, if any.
    :param state: The active lowering state.
    :param declarations_only: If True, ignores hints that are not DaCe types, such as ``int``.
    """
    value = _annotation_value(annotation, state)
    if value is None or (declarations_only and not is_declaration(value)):
        return None
    try:
        descriptor = data.create_datadescriptor(value)
    except Exception:
        return None
    if not isinstance(descriptor, data.Data) or descriptor.dtype is None or descriptor.dtype.type is None:
        return None
    if isinstance(descriptor.dtype, dtypes.pyobject):
        return None
    descriptor = copy.deepcopy(descriptor)
    descriptor.transient = True
    return descriptor


def _annotation_environment(state: LoweringState) -> dict:
    """Returns the environment for type annotations, which can use arguments (``ArrayReference(A.dtype, A.shape)``)."""
    environment = dict(state.context.globals)
    for name, binding in state.context.bindings.items():
        if binding.kind == "container" and binding.container in state.context.containers:
            environment[name] = state.context.containers[binding.container]
    return environment


def prepare_name_target(
    target: ast.Name, inferred: Inferred, state: LoweringState, statement: ast.Assign
) -> DataAccess:
    """Returns the container to write for an assignment to a name: the current one if it is compatible, or a new one."""
    binding = state.context.resolve(target.id)
    result_descriptor = _result_descriptor(inferred, state, statement)
    if any(isinstance(symbol, symbolic.UndefinedSymbol) for symbol in result_descriptor.free_symbols):
        raise state.context.unsupported(
            f'The size of "{state.context.describe_expression(statement.value)}" is only known while the program runs',
            statement,
            "data-dependent-subscript",
        )

    # A declared type takes precedence over the types of assigned values: ``total: float32 = 0`` is not an integer
    if binding is not None and binding.kind == "container" and binding.declared:
        declared = state.context.containers[binding.container]
        _check_power_of_update(declared, statement, state)
        if _writable_as(declared, result_descriptor) and not _is_scalar_for_array(declared, inferred, statement):
            if _can_overwrite(target.id, statement, state):
                return DataAccess.whole(binding.container, declared)
            container = state.context.add_container(target.id, copy.deepcopy(declared))
            state.context.bind(target.id, container, declared=True)
            return DataAccess.whole(container, state.context.containers[container])

    # Python creates a new object. Writing to the memory of the previous value avoids an allocation, and the copy that a
    # loop needs otherwise, but it is only correct if nothing else can use this memory.
    if binding is not None and binding.kind == "container":
        existing = state.context.containers[binding.container]
        if (
            _compatible(existing, result_descriptor)
            and not _is_scalar_for_array(existing, inferred, statement)
            and _can_overwrite(target.id, statement, state)
        ):
            if binding.literal and inferred.kind != "constant":
                state.context.bindings[target.id] = dataclasses.replace(binding, literal=False)
            return DataAccess.whole(binding.container, existing)
        if isinstance(existing, data.Scalar) and isinstance(result_descriptor, data.Scalar):
            literals = [binding.literal, _is_literal(inferred)]
            if binding.loop_carried:
                if existing.dtype == promoted_scalar_type([existing, result_descriptor], literals):
                    return DataAccess.whole(binding.container, existing)

    if binding is not None and binding.kind == "container" and _updates_in_place(statement):
        existing = state.context.containers[binding.container]
        if isinstance(existing, data.Array):
            if inferred.is_pyobject:
                raise state.context.unsupported(
                    f'the type of "{state.context.describe_expression(statement.value)}" is not known',
                    statement,
                    "pyobject-propagation",
                )
            _check_type_of_update(existing, inferred, statement, state)
        # A result with another shape is an error in NumPy. One element can also be a scalar, which Python replaces
        if isinstance(existing, data.Array) and (_fits(existing, result_descriptor) or _element_count(existing) != 1):
            # Python defines ``B **= A`` as an update in place that keeps the type of ``B``. The name also cannot refer
            # to a new container, as the statement still reads the previous one.
            return DataAccess.whole(binding.container, existing)

    container_name = state.context.add_container(target.id, result_descriptor)
    state.context.bind(target.id, container_name)
    state.context.bindings[target.id].literal = _is_literal(inferred)
    return DataAccess.whole(container_name, result_descriptor)


def _updates_in_place(statement: ast.Assign) -> bool:
    """Whether an assignment to a name was an augmented assignment, as opposed to ``x = x + 1``."""
    if getattr(statement, "separate_update", None) is not None:  # Read the previous value in a separate statement
        return True
    return getattr(statement, "augmented_op", None) is not None and not hasattr(statement, "accumulator_side")


def _check_type_of_update(existing: data.Data, inferred: Inferred, statement: ast.Assign, state: LoweringState) -> None:
    """
    Checks that an array can contain the result of an augmented assignment, which does not change its type in NumPy.

    :raises InvalidOperandTypes: If it cannot, for example in ``indices += 0.5``.
    """
    _check_power_of_update(existing, statement, state)
    if inferred.descriptor is None or not isinstance(inferred.descriptor.dtype, dtypes.typeclass):
        return
    result, target = inferred.descriptor.dtype, existing.dtype
    if isinstance(result, dtypes.pyobject):
        return  # NumPy checks the type when the callback runs
    if not all(issubclass(each.type, numpy.generic) for each in (result, target)):
        return
    if not numpy.can_cast(result.type, target.type, casting="same_kind"):
        raise InvalidOperandTypes(
            f'Cannot store the result of "{astutils.unparse(statement.value)}" ({result}) in an array of type {target}. '
            "Use an array of another type, or convert the result."
        )


def _check_power_of_update(existing: data.Data, statement: ast.Assign, state: LoweringState) -> None:
    """
    Checks that a container of integers can store the result of ``a **= b``, which is a floating-point number if the sign
    of ``b`` is not known.

    :raises DaceUsageError: If it cannot.
    """
    value = statement.value
    if not isinstance(getattr(statement, "augmented_op", None), ast.Pow) or existing.dtype not in dtypes.INTEGER_TYPES:
        return
    if not state.inference.is_integer_power(value) or state.inference.has_nonnegative_exponent(value):
        return
    target, exponent = (state.context.describe_expression(each) for each in (value.left, value.right))
    dtype = existing.dtype.to_string()
    raise DaceUsageError(
        None,
        statement,
        f'Cannot store "{target} ** {exponent}" as {dtype}: it is a floating-point number, as "{exponent}" may be '
        "negative.\nDeclare the exponent as nonnegative (assumption of a symbol, unsigned type, or assertion), use a "
        f"floating-point type, or convert the result (dace.{dtype}(...), or .astype(dace.{dtype}) for arrays).",
    )


def _is_scalar_for_array(existing: data.Data, inferred: Inferred, statement: ast.Assign) -> bool:
    """
    Whether a statement assigns a scalar to the name of an array (``b = 0``). The name then refers to the scalar, and only
    ``b[:] = 0`` fills the array. Computed scalars can still use an array with one element, see :func:`_compatible`.
    """
    if not isinstance(existing, data.Array) or _updates_in_place(statement):
        return False
    if inferred.kind in ("constant", "symbolic"):
        return True
    return inferred.is_data and isinstance(inferred.descriptor, data.Scalar) and _element_count(existing) != 1


def _can_overwrite(name: str, statement: ast.Assign, state: LoweringState) -> bool:
    """
    Whether an assignment to a name may write to the container of its previous value: an augmented assignment always
    does, and any other one only if nothing else refers to the array.
    """
    if _updates_in_place(statement):
        return True
    if state.context.is_captured(name):
        from dace.frontend.python.nextgen.lowering.rules.callbacks import report_new_array  # Avoid import loop

        report_new_array(name, statement, set(), state)
        return False
    binding = state.context.bindings[name]
    if isinstance(state.context.containers[binding.container], data.Array):
        state.context.record_reuse(name, binding.container, state.context.live_names.current())
    return True


def _is_literal(inferred: Inferred) -> bool:
    """Whether a value is the value of a Python literal, as opposed to an instance of a NumPy type."""
    return inferred.kind == "constant" and type(inferred.value) in (bool, int, float, complex)


def _result_descriptor(inferred: Inferred, state: LoweringState, statement: ast.Assign) -> data.Data:
    if inferred.kind == "static":
        return state.inference.sequence_descriptor(inferred.value)
    if inferred.is_data:
        descriptor = inferred.descriptor
        if isinstance(descriptor, data.Stream):
            # Streams keep their full descriptor (buffer size etc.)
            return copy.deepcopy(descriptor)
        if not isinstance(descriptor, (data.Array, data.Scalar)):
            # The descriptor of a process grid, structure, etc. determines which methods the name has
            # (``pgrid.Bcast(A)``)
            return copy.deepcopy(descriptor)
        if isinstance(descriptor, data.Array):
            # Creates new storage rather than a view, but keeps the layout, as strides may be given explicitly
            return data.Array(
                descriptor.dtype,
                list(descriptor.shape),
                strides=list(descriptor.strides),
                storage=descriptor.storage,
                lifetime=descriptor.lifetime,
            )
        return data.Scalar(descriptor.dtype, storage=descriptor.storage, lifetime=descriptor.lifetime)
    dtype = state.inference.dtype_of(inferred)
    if dtype is None:
        if inferred.kind == "symbolic":
            is_boolean = isinstance(inferred.value, (bool, sympy.logic.boolalg.Boolean))
            dtype = dtypes.bool if is_boolean else dtypes.int64
        else:
            try:
                dtype = dtypes.typeclass(type(inferred.value))
            except (KeyError, TypeError):
                # Types without a C representation, such as enumeration classes
                raise UnsupportedFeatureError(
                    f"Cannot represent constant of type {type(inferred.value).__name__} in a container",
                    node=statement,
                    category="type-inference",
                )
    return data.Scalar(dtype)


def _representable_constant(value) -> bool:
    """Whether the type of a constant value has a C representation."""
    if value is None:
        return False
    try:
        dtypes.typeclass(type(value))
        return True
    except (KeyError, TypeError):
        return False


def _writable_as(declared: data.Data, new: data.Data) -> bool:
    """Whether a value fits into a declared container if its type is converted. Scalars can fill any shape."""
    if isinstance(declared, (data.View, data.Reference, data.Stream)) or isinstance(new, data.Stream):
        return False
    return _fits(declared, new)


def _fits(existing: data.Data, new: data.Data) -> bool:
    """Whether a container has the shape of a value, or the value is a scalar."""
    return isinstance(new, data.Scalar) or not new.shape or tuple(existing.shape) == tuple(new.shape)


def _compatible(existing: data.Data, new: data.Data) -> bool:
    """
    Whether a value can replace the contents of a container without a conversion.

    This includes views, because an update of a view (``y = a[0:10]; y += 1``) has to change the original container.
    """
    if existing.dtype != new.dtype:
        return False
    if isinstance(existing, data.Scalar) and isinstance(new, data.Scalar):
        return True
    if isinstance(existing, data.Array) and isinstance(new, data.Array):
        return tuple(existing.shape) == tuple(new.shape)
    # A scalar and an array with one element can hold the same values. A new container would require a callback in
    # loops.
    if isinstance(existing, (data.Scalar, data.Array)) and isinstance(new, (data.Scalar, data.Array)):
        return _element_count(existing) == 1 and _element_count(new) == 1
    return False


def _element_count(descriptor: data.Data) -> Any:
    """Returns the number of elements of a scalar or array."""
    return data._prod(descriptor.shape) if isinstance(descriptor, data.Array) else 1
