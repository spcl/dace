# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering of library functions through the replacement registry (:class:`~dace.frontend.common.op_repository.Replacements`).

Calls, operators, and attributes that refer to a replacement become a
:class:`~dace.sdfg.analysis.schedule_tree.treenodes.ReplacementCallNode`, which is expanded when the schedule tree is
converted to an SDFG. What a call returns is known beforehand, see :mod:`~..semantics.replacement_results`. Results that
are views of an argument (``numpy.reshape``) become views in the schedule tree instead.
"""

import ast
import copy

import numpy

from dace import data, dtypes, subsets
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.nextgen.lowering.access import DataAccess, nondegenerate_shape, resolve_access
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.inference import Inferred
from dace.frontend.python.nextgen.semantics.replacement_results import ReplacementResult, ResolvedCall
from dace.frontend.python.nextgen.semantics.values import StaticSequence
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import frontend_nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def lower_replacement(
    target: ast.expr | DataAccess | None,
    value: ast.expr,
    inferred: Inferred,
    statement: ast.stmt,
    state: LoweringState,
) -> bool:
    """
    Lowers a call or operator that refers to a replacement.

    :param target: The target that the result is assigned to, if any.
    :param value: The canonical call or operator.
    :param inferred: The inferred result.
    :param statement: The statement that contains the call.
    :param state: The lowering state.
    :return: False if there is no replacement for the call or its arguments.
    """
    call = state.inference.resolve_replacement(value)
    result = _prepare(call, statement, state) if call is not None else None
    if result is None:
        return False
    if inferred.is_data_tuple and target is not None:
        return _lower_multiple_results(target, call, inferred, statement, state)
    if result.is_view:
        return _lower_view(target, call, result, statement, state)

    node = call.node
    source = result.value if isinstance(result.value, str) and result.value in node.data_arguments else None
    if target is None or source is not None:
        # The arguments are what the call modifies. The node must refer to a container even if there is no result.
        if result.has_dataflow or result.retyped:
            node.target = source or min(node.data_arguments, default="")
            node.target_is_standin = True
            if source is None and inferred.is_data:
                node.target = state.context.add_container("__unused", copy.deepcopy(inferred.descriptor))
                node.target_is_standin = False
            if not node.target:
                return False
            _emit(node, result, state)
        if isinstance(target, ast.Name):
            state.context.bind(target.id, source)
        elif target is not None:
            _copy_result(source, target_access(target, inferred, statement, state), statement, state)
        return True

    access = target_access(target, inferred, statement, state)
    whole = str(access.subset) == str(subsets.Range.from_array(state.context.containers[access.container]))
    converts = inferred.descriptor is not None and inferred.descriptor.dtype != access.descriptor.dtype
    if whole and not converts and _fills(inferred.descriptor, access.subset):
        node.target = access.container
        node.target_preexisting = isinstance(target, (ast.Subscript, ast.Attribute))
        _emit(node, result, state)
    else:  # Replacements write entire containers of the type of the result
        node.target = state.context.add_container("__replacement", copy.deepcopy(inferred.descriptor))
        _emit(node, result, state)
        _copy_result(node.target, access, statement, state)
    return True


def read_attribute(value: ast.Attribute, state: LoweringState, writable: bool = False) -> DataAccess | None:
    """
    Reads an attribute of a container that contains data, such as ``A.T``.

    :param value: The attribute.
    :param state: The lowering state.
    :param writable: Whether the result is written, which requires a view of the original container.
    :return: The container with the value of the attribute, or None if this is not such an attribute.
    """
    if writable and value.attr == "T":
        return _create_transposed_view(value.value, state)
    call = state.inference.resolve_replacement(value)
    result = _prepare(call, None, state) if call is not None else None
    if result is None or len(result.descriptors) != 1 or (writable and not result.is_view):
        return None
    name = f"__attribute_{value.attr}"
    if result.is_view:
        container = _create_result_view(name, result, state)
    else:
        inferred = state.inference.replacement_type(call)
        container = call.node.target = state.context.add_container(name, inferred.descriptor)
        _emit(call.node, result, state)
    if container is None:
        return None
    state.context.bind(container, container)
    descriptor = state.context.containers[container]
    return DataAccess(container, subsets.Range.from_array(descriptor), descriptor)


def _prepare(call: ResolvedCall, statement: ast.stmt | None, state: LoweringState) -> ReplacementResult | None:
    """
    Finds out what a replacement does, and stores the arguments that are expressions in containers.

    :return: The result, or None if the replacement does not support its arguments.
    """
    results, containers = state.context.replacement_results, state.context.containers
    implementation = frontend_nodes.find_replacement(call.node, call.descriptors)
    if oprepo.result_inference(implementation) is not None and call.node.ufunc_name is None:
        # The replacement uses other parts of the program, so it only runs once they exist
        inferred = state.inference.replacement_type(call)
        if inferred is None:
            return None
        outputs = [inferred.descriptor] if inferred.is_data else list(inferred.descriptors or ())
        result = ReplacementResult(None, outputs, has_dataflow=True)
    else:
        result = results.run(call.node, call.descriptors)
        if result is None or result.is_compile_time_value:
            return None
    if not call.expressions:
        return result

    for name, expression in call.expressions.items():
        aliased = name in result.written or name in result.retyped or result.is_view
        access = _resolve_operand(expression, state)
        if access is None and not aliased:
            access = _compute_operand(expression, call.descriptors[name], statement, state)
        if access is None:
            return None
        if str(access.subset) != str(subsets.Range.from_array(containers[access.container])):
            access = create_view("__operand", access, state) if aliased else _copy_operand(access, state)
        call.substitute(name, access.container)
        call.descriptors[access.container] = containers[access.container]
    call.expressions.clear()
    return _prepare(call, statement, state)  # The result refers to the new containers


def _resolve_operand(expression: ast.expr, state: LoweringState) -> DataAccess | None:
    """Returns the access that an operand refers to, or None if it has to be computed."""
    access = None
    if isinstance(expression, (ast.Name, ast.Attribute, ast.Subscript)):
        access = resolve_access(expression, state)
    if access is None and isinstance(expression, ast.Attribute):
        access = read_attribute(expression, state)
    return access


def _compute_operand(
    expression: ast.expr, descriptor: data.Data, statement: ast.stmt, state: LoweringState
) -> DataAccess:
    """Computes an operand in a new container."""
    from dace.frontend.python.nextgen.lowering import dispatch  # Avoid import loop

    container = state.context.add_container("__operand", copy.deepcopy(descriptor))
    descriptor = state.context.containers[container]
    access = DataAccess(container, subsets.Range.from_array(descriptor), descriptor)
    dispatch.compute(access, expression, statement, state)
    return access


def _copy_operand(access: DataAccess, state: LoweringState) -> DataAccess:
    """Copies a part of a container to a new container."""
    descriptor = data.Array(access.descriptor.dtype, nondegenerate_shape(access.subset) or [1])
    container = state.context.add_container("__operand", descriptor)
    subset = subsets.Range.from_array(descriptor)
    memlet = Memlet(data=access.container, subset=access.subset, other_subset=subset)
    state.emitter.emit(tn.CopyNode(target=container, memlet=memlet))
    return DataAccess(container, subset, descriptor)


def create_view(name: str, access: DataAccess, state: LoweringState) -> DataAccess:
    """
    Creates a view of a part of a container, with the shape that NumPy gives to it.

    :param name: The name of the view, which is changed if it is in use.
    :param access: The part of the container.
    :param state: The lowering state.
    :return: An access to the entire view.
    """
    strides = None
    if isinstance(access.descriptor, data.Array):
        strides = [stride * step for stride, (_, _, step) in zip(access.descriptor.strides, access.subset.ranges)]
        if access.plan is None:
            strides = [stride for stride, size in zip(strides, access.subset.size()) if size != 1]
        else:
            strides = access.plan.place(strides, newaxis=0)  # A new axis has a single index, so its stride is not used
    descriptor = data.ArrayView(access.descriptor.dtype, access.numpy_shape or [1], strides=strides or None)
    container = state.context.add_container(name, descriptor)
    memlet = Memlet(data=access.container, subset=access.subset)
    _emit_view(container, access.container, memlet, state)
    return DataAccess(container, subsets.Range.from_array(descriptor), descriptor)


def _create_transposed_view(value: ast.expr, state: LoweringState) -> DataAccess | None:
    """Creates a view of an array with its dimensions in reverse order, or returns None if it is not an array."""
    source = resolve_access(value, state)
    if source is None or type(source.descriptor) not in (data.Array, data.ArrayView, data.ArrayReference):
        return None
    shape, strides = source.descriptor.shape[::-1], source.descriptor.strides[::-1]
    return _create_whole_view(
        "__attribute_T", source, data.ArrayView(source.descriptor.dtype, shape, strides=strides), state
    )


def create_component_view(value: ast.expr, state: LoweringState) -> DataAccess | None:
    """
    Creates a view of a complex array as real numbers, with a last dimension for the real and imaginary parts.

    :param value: The array.
    :param state: The lowering state.
    :return: An access to the view, or None if the value is not a complex array.
    """
    source = resolve_access(value, state)
    if source is None or type(source.descriptor) not in (data.Array, data.ArrayView, data.ArrayReference):
        return None
    if not numpy.issubdtype(source.descriptor.dtype.type, numpy.complexfloating):
        return None
    dtype = dtypes.dtype_to_typeclass(source.descriptor.dtype.type(0).real.dtype.type)
    strides = [*(2 * stride for stride in source.descriptor.strides), 1]
    return _create_whole_view(
        "__components", source, data.ArrayView(dtype, [*source.descriptor.shape, 2], strides=strides), state
    )


def _create_whole_view(name: str, source: DataAccess, view: data.ArrayView, state: LoweringState) -> DataAccess:
    """Defines a view of an entire array."""
    container = state.context.add_container(name, view)
    _emit_view(container, source.container, Memlet(data=source.container, subset=source.subset), state)
    state.context.bind(container, container)
    return DataAccess(container, subsets.Range.from_array(view), view)


def _emit_view(container: str, source: str, memlet: Memlet, state: LoweringState) -> None:
    """Emits the definition of a view."""
    containers = state.context.containers
    state.emitter.emit(
        tn.ViewNode(
            target=container,
            source=source,
            memlet=memlet,
            src_desc=containers[source],
            view_desc=containers[container],
        )
    )


def _create_result_view(name: str, result: ReplacementResult, state: LoweringState) -> str | None:
    """Creates the view that a replacement returned, or returns None if the replacement did more than that."""
    if result.has_dataflow or len(result.views) != 1 or len(result.descriptors) != 1:
        return None
    ((source, memlet),) = result.views.values()
    container = state.context.add_container(name, copy.deepcopy(result.descriptors[0]))
    _emit_view(container, source, copy.deepcopy(memlet), state)
    return container


def _lower_view(
    target: ast.expr | DataAccess | None,
    call: ResolvedCall,
    result: ReplacementResult,
    statement: ast.stmt,
    state: LoweringState,
) -> bool:
    """Lowers a call that returns a view of an argument. See :func:`lower_replacement`."""
    if target is None:
        return True
    container = _create_result_view(target.id if isinstance(target, ast.Name) else "__view", result, state)
    if container is None:
        return False
    if isinstance(target, ast.Name):
        state.context.bind(target.id, container)
    else:
        access = target if isinstance(target, DataAccess) else resolve_access(target, state)
        if access is None:
            return False
        _copy_result(container, access, statement, state)
    return True


def _lower_multiple_results(
    target: ast.expr | DataAccess | None,
    call: ResolvedCall,
    inferred: Inferred,
    statement: ast.stmt,
    state: LoweringState,
) -> bool:
    """
    Lowers a call that returns several containers, such as ``numpy.split``. The target becomes a sequence that is known
    at compile time, so that its elements refer to the containers directly.
    """
    if not isinstance(target, ast.Name):
        return False
    containers = []
    for descriptor in inferred.descriptors:
        container = state.context.add_container(f"{target.id}_out", copy.deepcopy(descriptor))
        state.context.bind(container, container)
        containers.append(container)
    call.node.target, *call.node.extra_targets = containers
    state.emitter.emit(call.node)
    elements = [ast.copy_location(ast.Name(id=container, ctx=ast.Load()), statement) for container in containers]
    state.context.bind_static(target.id, StaticSequence(elements=elements, kind="tuple"))
    return True


def _emit(node: tn.ReplacementCallNode, result: ReplacementResult, state: LoweringState) -> None:
    """Emits a call, and records its effects on containers."""
    state.emitter.emit(node)
    for name, descriptor in result.retyped.items():
        state.context.retype_container(name, copy.deepcopy(descriptor))
    target = state.context.containers[node.target]
    is_handle = isinstance(target, data.DistributedDescriptor) or isinstance(target.dtype, dtypes.pyobject)
    if is_handle and not node.target_is_standin:
        state.context.replacement_results.handles[node.target] = node


def target_access(
    target: ast.expr | DataAccess, inferred: Inferred, statement: ast.stmt, state: LoweringState
) -> DataAccess:
    """Returns the access that writes the target, and creates a container for a new name."""
    from dace.frontend.python.nextgen.lowering.rules.assign import prepare_name_target  # Avoid import loop

    if isinstance(target, DataAccess):
        return target
    if isinstance(target, ast.Name):
        return prepare_name_target(target, inferred, state, statement)
    access = resolve_access(target, state)
    if access is None:
        raise state.context.unsupported("Unsupported call assignment target", statement, "assign-target")
    return access


def _fills(descriptor: data.Data | None, subset: subsets.Range) -> bool:
    """Returns True if a result has as many elements as the subset it is written to, i.e., it is not broadcast."""
    if descriptor is None:
        return True
    shape = [str(size) for size in descriptor.shape if size != 1]
    return shape == [str(size) for size in nondegenerate_shape(subset)]


def _copy_result(container: str, target: DataAccess, statement: ast.stmt, state: LoweringState) -> None:
    """Copies a result to a part of another container, or to every element if the result is a scalar."""
    descriptor = state.context.containers[container]
    access = DataAccess(container, subsets.Range.from_array(descriptor), descriptor)
    if _fills(descriptor, target.subset) and descriptor.dtype == target.descriptor.dtype:
        memlet = Memlet(data=container, subset=access.subset, other_subset=target.subset)
        state.emitter.emit(tn.CopyNode(target=target.container, memlet=memlet))
    else:
        elementwise.emit_elementwise(target, "__in", [("__in", access)], statement, state)
