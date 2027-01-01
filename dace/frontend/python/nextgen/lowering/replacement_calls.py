# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering of library functions through the replacement registry
(:class:`~dace.frontend.common.op_repository.Replacements`).

Calls, operators, and attributes that refer to a replacement become a
:class:`~dace.sdfg.analysis.schedule_tree.treenodes.ReplacementCallNode`, which is expanded when the schedule tree is
converted to an SDFG. What a call returns is known beforehand, see :mod:`~..semantics.replacement_results`. Results that
are views of an argument (``numpy.reshape``) become views in the schedule tree instead.
"""

import ast
import copy
import dataclasses
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import numpy

from dace import data, dtypes, subsets
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.lowering.access import DataAccess, nondegenerate_shape, resolve_access, translate
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.indexing import AxisKind
from dace.frontend.python.nextgen.semantics.inferred import Inferred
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
    if isinstance(target, ast.Name):
        view = create_transposed_view(target.id, value, state)
        if view is not None:
            state.context.bind(target.id, view.container)
            return True

    call = state.inference.calls.resolve_replacement(value)
    result = _prepare(call, statement, state) if call is not None else None
    if result is None:
        return False
    if inferred.is_data_tuple and target is not None:
        return _lower_multiple_results(target, call, inferred, statement, state)
    if result.is_view:
        return _lower_view(target, result, statement, state)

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
            state.context.bind(target.id, viewed_container(source, state))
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
    if value.attr == "T":
        return _create_transposed_view("__attribute_T", value.value, None, state)
    call = state.inference.calls.resolve_replacement(value)
    result = _prepare(call, None, state) if call is not None else None
    if result is None or len(result.descriptors) != 1 or (writable and not result.is_view):
        return None
    name = f"__attribute_{value.attr}"
    if result.is_view:
        container = _create_result_view(name, result, state)
    else:
        inferred = state.inference.calls.replacement_type(call)
        container = call.node.target = state.context.add_container(name, inferred.descriptor)
        _emit(call.node, result, state)
    if container is None:
        return None
    state.context.bind(container, container)
    state.context.live_names.add_temporary(container)
    descriptor = state.context.containers[container]
    return DataAccess.whole(container, descriptor)


def _prepare(call: ResolvedCall, statement: ast.stmt | None, state: LoweringState) -> ReplacementResult | None:
    """
    Finds out what a replacement does, and stores the arguments that are expressions in containers.

    :return: The result, or None if the replacement does not support its arguments.
    """
    results, containers = state.context.replacement_results, state.context.containers
    implementation = frontend_nodes.find_replacement(call.node, call.descriptors)
    if oprepo.result_inference(implementation) is not None and call.node.ufunc_name is None:
        # The replacement uses other parts of the program, so it only runs once they exist
        inferred = state.inference.calls.replacement_type(call)
        if inferred is None:
            return None
        outputs = [inferred.descriptor] if inferred.is_data else list(inferred.descriptors or ())
        result = ReplacementResult(None, outputs, has_dataflow=True)
    else:
        result = results.run(call.node, call.descriptors)
        if result is None or result.is_compile_time_value:
            return None
    reversed_views = call.node.data_arguments & state.context.aliases.reversed.keys()
    for name in sorted(reversed_views):  # Replacements need a container with the elements in this order
        if name in result.written or name in result.retyped or result.is_view or result.value == name:
            return None
        copied = copy_whole(name, statement, state)
        call.substitute(name, copied)
        call.descriptors[copied] = containers[copied]
    if reversed_views:
        return _prepare(call, statement, state)
    if not call.expressions:
        return result

    for name, expression in call.expressions.items():
        aliased = name in result.written or name in result.retyped or result.is_view or result.value == name
        access = _resolve_operand(expression, state)
        if access is None and not aliased:
            access = _compute_operand(expression, call.descriptors[name], statement, state)
        if access is None:
            return None
        if access.container in state.context.aliases.reversed:
            access = translate(access, state)
        if access.reversed_axes or str(access.subset) != str(subsets.Range.from_array(containers[access.container])):
            if aliased and access.reversed_axes:
                return None  # A container for these elements would be a copy
            aliased = aliased or not _is_written_by(statement, access.container, state)
            use_view = aliased and not access.reversed_axes and isinstance(access.descriptor, data.Array)
            access = create_view("__operand", access, state) if use_view else _copy_operand(access, statement, state)
        call.substitute(name, access.container)
        call.descriptors[access.container] = containers[access.container]
    call.expressions.clear()
    return _prepare(call, statement, state)  # The result refers to the new containers


def _is_written_by(statement: ast.stmt | None, container: str, state: LoweringState) -> bool:
    """Returns True if a statement writes to a part of a container, which its operands must not refer to then."""
    if isinstance(statement, ast.Assign):
        targets = statement.targets
    elif isinstance(statement, ast.AugAssign):
        targets = [statement.target]
    else:
        return False
    accesses = [
        resolve_access(target, state) for target in targets if isinstance(target, (ast.Subscript, ast.Attribute))
    ]
    return any(access is None or access.container == container for access in accesses)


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
    access = DataAccess.whole(container, descriptor)
    dispatch.compute(access, expression, statement, state)
    return access


def _copy_operand(access: DataAccess, statement: ast.stmt | None, state: LoweringState) -> DataAccess:
    """Copies a part of a container to a new container."""
    descriptor = data.Array(access.descriptor.dtype, access.numpy_shape or [1])
    result = DataAccess.whole(state.context.add_container("__operand", descriptor), descriptor)
    elementwise.emit_copy(result, access, statement, state)
    return result


def create_reversed_view(name: str, access: DataAccess, state: LoweringState) -> str:
    """
    Creates the name of a view with the opposite direction (``a[::-1]``), which only exists in the frontend.

    :param name: The name of the view, which is changed if it is in use.
    :param access: The part of the container.
    :param state: The lowering state.
    :return: The container that stands for the view.
    """
    access = dataclasses.replace(access, container=viewed_container(access.container, state))
    descriptor = data.ArrayView(access.descriptor.dtype, access.numpy_shape)
    container = state.context.add_container(name, descriptor)
    memlet = Memlet(data=access.container, subset=access.subset)
    state.context.aliases.record_reversed_view(container, memlet, access)
    return container


def viewed_container(container: str, state: LoweringState) -> str:
    """
    Returns the container that a new view of a container has to refer to. Views are evaluated where they are used, so a
    view of a reference that can be set again needs a reference that keeps its current array.
    """
    if not state.context.can_be_set(container):
        return container
    descriptor = state.context.containers[container]
    result = state.context.add_container(container, copy.deepcopy(descriptor))
    state.emitter.emit(
        tn.RefSetNode(
            target=result,
            memlet=Memlet.from_array(container, descriptor),
            src_desc=descriptor,
            ref_desc=copy.deepcopy(descriptor),
        )
    )
    return result


def copy_whole(container: str, statement: ast.stmt | None, state: LoweringState) -> str:
    """Copies a container, which can be a reversed view, to a new one."""
    return _copy_operand(DataAccess.whole(container, state.context.containers[container]), statement, state).container


def create_view(name: str, access: DataAccess, state: LoweringState) -> DataAccess:
    """
    Creates a view of a part of a container, with the shape that NumPy gives to it.

    :param name: The name of the view, which is changed if it is in use.
    :param access: The part of the container.
    :param state: The lowering state.
    :return: An access to the entire view.
    """
    access = dataclasses.replace(access, container=viewed_container(access.container, state))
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
    state.emitter.emit_view(container, access.container, memlet)
    return DataAccess.whole(container, descriptor)


def create_transposed_view(name: str, value: ast.expr, state: LoweringState) -> DataAccess | None:
    """
    Creates a view for ``A.T``, ``A.transpose(...)``, or ``numpy.transpose(A, ...)``, which refer to the elements of the
    array in NumPy.

    :param name: The variable that will refer to the view.
    :param value: The expression.
    :param state: The lowering state.
    :return: An access to the view, or None if this is another expression, or if the axes are not known.
    """
    call = state.inference.calls.resolve_replacement(value) if isinstance(value, (ast.Attribute, ast.Call)) else None
    if call is None or call.node.qualname.split("@")[-1] not in ("T", "transpose", "numpy.transpose"):
        return None
    array, *axes = call.node.arguments
    axes = call.node.keyword_arguments.get("axes", axes)
    if len(axes or ()) == 1 and not isinstance(axes[0], int):
        axes = axes[0]
    source = call.expressions.get(array, ast.Name(id=array, ctx=ast.Load()))
    return _create_transposed_view(name, source, axes, state)


def _create_transposed_view(
    name: str, value: ast.expr, axes: Sequence[int] | None, state: LoweringState
) -> DataAccess | None:
    """
    Creates a view of an array with another order of dimensions.

    :param name: The name of the view, which is changed if it is in use.
    :param value: The array.
    :param axes: The dimensions of the array in the order of the view, or nothing to reverse the order.
    :param state: The lowering state.
    :return: An access to the view, or None if the value is not an entire array or has other dimensions.
    """
    source = create_transposed_view(name, value, state) or resolve_access(value, state)
    if source is None or type(source.descriptor) not in (data.Array, data.ArrayView, data.ArrayReference):
        return None
    dimensions = len(source.descriptor.shape)
    axes = axes or range(dimensions)[::-1]
    if sorted(axes) != list(range(dimensions)):
        return None
    if source.container in state.context.aliases.reversed:
        source = translate(source, state)
        kept = [slot for slot in source.plan.slots if slot.kind is not AxisKind.DROP]
        dropped = [slot for slot in source.plan.slots if slot.kind is AxisKind.DROP]
        plan = dataclasses.replace(source.plan, slots=[*(kept[i] for i in axes), *dropped])
        container = create_reversed_view(name, dataclasses.replace(source, plan=plan), state)
        state.context.bind(container, container)
        state.context.live_names.add_temporary(container)
        return DataAccess.whole(container, state.context.containers[container])
    shape, strides = [source.descriptor.shape[i] for i in axes], [source.descriptor.strides[i] for i in axes]
    view = _create_whole_view(name, source, data.ArrayView(source.descriptor.dtype, shape, strides=strides), state)
    state.emitter.transposed_views[view.container] = (state.emitter.views[view.container].data, list(axes))
    return view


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
    viewed = viewed_container(source.container, state)
    state.emitter.emit_view(container, viewed, Memlet(data=viewed, subset=source.subset))
    state.context.bind(container, container)
    state.context.live_names.add_temporary(container)
    return DataAccess.whole(container, view)


def _create_result_view(name: str, result: ReplacementResult, state: LoweringState) -> str | None:
    """Creates the view that a replacement returned, or returns None if the replacement did more than that."""
    if result.has_dataflow or len(result.views) != 1 or len(result.descriptors) != 1:
        return None
    ((source, memlet),) = result.views.values()
    container = state.context.add_container(name, copy.deepcopy(result.descriptors[0]))
    memlet = copy.deepcopy(memlet)
    memlet.data = viewed_container(source, state)
    state.emitter.emit_view(container, memlet.data, memlet)
    return container


def _lower_view(
    target: ast.expr | DataAccess | None,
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
    if call.node.qualname in _SPLIT_AXES:
        containers = _create_split_views(target.id, call, inferred.descriptors, statement, state)
        if containers is None:
            return False
    else:
        containers = [
            state.context.add_container(f"{target.id}_out", copy.deepcopy(descriptor))
            for descriptor in inferred.descriptors
        ]
        call.node.target, *call.node.extra_targets = containers
        state.emitter.emit(call.node)
    for container in containers:
        state.context.bind(container, container)
    elements = [ast.copy_location(ast.Name(id=container, ctx=ast.Load()), statement) for container in containers]
    kind = "list" if call.node.qualname in _SPLIT_AXES else "tuple"
    state.context.bind_static(target.id, StaticSequence(elements=elements, kind=kind))
    return True


#: Functions that divide an array into views, and the axis that they divide if it is not an argument
_SPLIT_AXES = {"numpy.split": None, "numpy.array_split": None, "numpy.vsplit": 0, "numpy.hsplit": 1, "numpy.dsplit": 2}


def _create_split_views(
    name: str, call: ResolvedCall, parts: Sequence[data.Data], statement: ast.stmt, state: LoweringState
) -> list[str] | None:
    """
    Creates the views that ``numpy.split`` and similar functions return.

    :param name: A prefix for the names of the views.
    :param call: The call.
    :param parts: The descriptors of the results.
    :param statement: The statement that contains the call.
    :param state: The lowering state.
    :return: The containers of the views, or None if DaCe has no view of the array.
    """
    array, *arguments = call.node.arguments
    expression = call.expressions.get(array, ast.Name(id=array, ctx=ast.Load()))
    source = _resolve_operand(expression, state)
    if source is None:
        source = _compute_operand(expression, call.descriptors[array], statement, state)
    if source.reversed_axes or source.container in state.context.aliases.reversed:
        return None
    source = create_view(f"__{name}_source", source, state)
    axis = _SPLIT_AXES[call.node.qualname]
    if axis is None:
        axis = call.node.keyword_arguments.get("axis", arguments[1] if len(arguments) > 1 else 0)
    axis %= len(source.descriptor.shape)  # ``numpy.hsplit`` divides the only axis of a vector

    containers, start = [], 0
    for part in parts:
        subset = subsets.Range.from_array(source.descriptor)
        subset[axis] = (start, start + part.shape[axis] - 1, 1)
        start += part.shape[axis]
        view = create_view(f"{name}_out", DataAccess(source.container, subset, source.descriptor), state)
        containers.append(view.container)
    return containers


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
        access = prepare_name_target(target, inferred, state, statement)
        state.typed_targets[target.id] = access.container
        return access
    access = resolve_access(target, state)
    if access is None:
        raise state.context.unsupported("Unsupported call assignment target", statement, "assign-target")
    return access


@contextmanager
def assigned_target(
    target: ast.expr, value: ast.expr, inferred: Inferred, statement: ast.stmt, state: LoweringState
) -> Iterator[tuple[DataAccess, ast.expr]]:
    """
    Prepares the target of an assignment whose value is lowered afterwards. If the target is a name that gets another
    container, the value may still read what the name referred to before (``x = x + 0.5`` with an integer x, or
    ``n = max(n, y)`` with ``n = len(x)``).

    :return: The access that writes the target, and the value, in which another name replaces the target.
    """
    context, name = state.context, target.id if isinstance(target, ast.Name) else None
    previous, previous_name = context.resolve(name) if name is not None else None, None
    access = target_access(target, inferred, statement, state)
    if (
        previous is not None
        and (previous.kind != "container" or previous.container != access.container)
        and any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(value))
    ):
        previous_name = context.fresh_name(f"__previous_{name}")
        context.bindings[previous_name] = previous
        for values in (context.static_values, context.constant_values):
            if name in values:
                values[previous_name] = values[name]
        value = astutils.ASTFindReplace({name: ast.Name(previous_name)}).visit(astutils.copy_tree(value))
    yield access, value
    if previous_name is not None:  # Only this statement uses the name, so it must not count as another one of the array
        context.bindings.pop(previous_name, None)


def _fills(descriptor: data.Data | None, subset: subsets.Range) -> bool:
    """Returns True if a result has as many elements as the subset it is written to, i.e., it is not broadcast."""
    if descriptor is None:
        return True
    shape = [str(size) for size in descriptor.shape if size != 1]
    return shape == [str(size) for size in nondegenerate_shape(subset)]


def _copy_result(container: str, target: DataAccess, statement: ast.stmt, state: LoweringState) -> None:
    """Copies a result to a part of another container, or to every element if the result is a scalar."""
    descriptor = state.context.containers[container]
    access = DataAccess.whole(container, descriptor)
    if _fills(descriptor, target.subset) and descriptor.dtype == target.descriptor.dtype:
        elementwise.emit_copy(target, access, statement, state)
    else:
        elementwise.emit_elementwise(target, "__in", [("__in", access)], statement, state)
