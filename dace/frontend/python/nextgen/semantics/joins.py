# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Merges the meaning of names after an ``if``/``elif``/``else`` chain, whose branches can bind them differently:

- Names with the same meaning on all paths do not change. This includes scalars, which are updated in place.
- Different containers of the same shape are merged into a new one, which each branch assigns at its end. Arrays use a
  :class:`~dace.data.Reference`, so that later writes reach the original array. Scalars are copied.
- Different symbols and numbers that are known at compile time are stored in a scalar, which each branch assigns.
- Names that nothing reads after the branches do not have to be merged.
- Names that are only bound on some paths keep that meaning. Reading them after another path is an error of the user.
- Compile-time sequences that differ are stored in constant containers, and then merged like other containers.

Other differences raise :class:`UnsupportedFeatureError`, and the control flow rule turns the chain into a callback.
"""

import ast
import copy
import numbers
from typing import Any

import numpy

from dace import data, dtypes, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.semantics.context import Binding, BindingSnapshot
from dace.frontend.python.nextgen.semantics.values import value_expression
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.subsets import Range


def merge_branches(
    before: BindingSnapshot,
    branch_ends: list[BindingSnapshot],
    branch_scopes: list[tn.ScheduleTreeScope | None],
    statement,
    state,
) -> None:
    """
    Merges the meaning of names at the ends of all branches into the context.

    :param before: The names before the branches, which the caller has restored in the context.
    :param branch_ends: The names at the end of each path. If there is no ``else`` branch, ``before`` represents its
        path.
    :param branch_scopes: The scope of each path, or None for a missing ``else`` branch, which is created if it is
        needed.
    :param statement: The statement, for error messages.
    :param state: The active lowering state.
    :raises UnsupportedFeatureError: If the names cannot be merged.
    """
    # Paths that end in a ``return``, ``break`` or ``continue`` do not reach the code after the branches, so their names
    # must not prevent the merge. A callback for the chain would not support these statements.
    returning = [_path_returns(scope) for scope in branch_scopes]
    if all(returning):
        return  # The restored names of the caller apply
    branch_ends = [end for end, ends_in_return in zip(branch_ends, returning) if not ends_in_return]
    branch_scopes = [scope for scope, ends_in_return in zip(branch_scopes, returning) if not ends_in_return]

    names = set(before.bindings)
    for end in branch_ends:
        names.update(end.bindings)

    for name in sorted(names):
        before_binding = before.bindings.get(name)
        # Paths that do not bind the name keep its previous meaning
        effective = []
        definitions = [end if name in end.bindings else before for end in branch_ends]
        for end in branch_ends:
            binding = end.bindings.get(name, before_binding)
            static = None
            if binding is not None and binding.kind == "static":
                static = end.static_values.get(name, before.static_values.get(name))
            effective.append((binding, static))
        defined = [(binding, static) for binding, static in effective if binding is not None]
        if not defined:
            continue

        definitions = [snapshot for snapshot in definitions if name in snapshot.bindings]
        if all(definitions[0].same_meaning(name, snapshot) for snapshot in definitions):
            _reinstate(name, definitions[0], state)
            continue

        # In a loop, another branch of the next iteration can read the value
        is_carried = before_binding is not None and state.loop_exits
        if not is_carried and not state.context.name_facts.is_read_outside(name, statement):
            continue  # The restored meaning applies

        # Find the container of each path. Sequences become constants, which fails if their elements are not constant.
        path_containers: list[str | None] = []
        literals: list[bool] = []
        for index, (binding, static) in enumerate(effective):
            if binding is not None:
                value = branch_ends[index].constant_values.get(name, before.constant_values.get(name))
                is_literal = binding.kind == "constant" and type(value) in (bool, int, float, complex)
                literals.append(binding.literal or is_literal)
            if binding is None:
                path_containers.append(None)
            elif binding.kind == "container":
                path_containers.append(binding.container)
            elif binding.kind in ("symbol", "constant"):
                if branch_scopes[index] is None:
                    _implicit_else(branch_scopes, index, state)
                container, node = store_value(name, binding, value, statement, state)
                branch_scopes[index].add_child(node)
                path_containers.append(container)
            else:
                # Avoid import loop
                from dace.frontend.python.nextgen.lowering.mechanisms import static_values

                # The elements can be values that only exist in the branch
                scope = branch_scopes[index] or _implicit_else(branch_scopes, index, state)
                with state.emitter.continued_scope(scope):
                    access = static_values.materialize(static, state, name_hint=f"__const_{name}")
                path_containers.append(access.container)

        if any(container in state.context.aliases.reversed for container in path_containers):
            raise state.context.unsupported(f'Cannot merge "{name}", which is a reversed view', statement, "join-merge")
        descriptors = [state.context.containers[container] for container in path_containers if container is not None]
        merged_descriptor = _merged_descriptor(name, descriptors, literals, statement, state)
        # Arrays are mutable, so later writes have to reach the container of the branch. Scalars can be copied.
        reference_merge = isinstance(merged_descriptor, data.Array)
        if reference_merge:
            merged_descriptor = data.Reference.view(merged_descriptor)
        merged = state.context.add_container(name, merged_descriptor)
        scalars = state.context.numpy_scalars
        scalars[merged] = all(scalars.get(container, False) for container in path_containers if container is not None)

        for index, container in enumerate(path_containers):
            if container is None or container == merged:
                continue  # Undefined on this path, or already the same container
            scope = branch_scopes[index]
            if scope is None:
                scope = _implicit_else(branch_scopes, index, state)
            scope.add_child(assignment_node(merged, container, state.context.containers))
            if reference_merge:
                state.context.aliases.record_reference(merged, container)
        state.context.bind(name, merged)


def store_value(
    name: str, binding: Binding, value: Any, statement: ast.stmt, state
) -> tuple[str, tn.ScheduleTreeNode]:
    """
    Creates a scalar for the value of a name that refers to a symbol or compile-time number.

    :param value: The value of a name with a ``'constant'`` binding.
    :return: The name of the scalar, and a node that assigns the value to it, which the caller has to add to the tree.
    :raises UnsupportedFeatureError: If generated code cannot represent the value.
    """
    if binding.kind == "symbol":
        value = state.context.symbols[binding.symbol]
        dtype = getattr(value, "dtype", value)
    elif symbolic.issymbolic(value):
        dtype = state.inference.symbolic_dtype(value)
    elif isinstance(value, (numbers.Number, numpy.bool_)):
        dtype = dtypes.dtype_to_typeclass(type(value))
    else:
        dtype = None
    code = None if dtype is None else value_expression(value)
    if code is None:
        raise state.context.unsupported(
            f'Cannot store the value of "{name}" in generated code: {value!r} only exists in Python',
            statement,
            "join-merge",
        )
    descriptor = data.Scalar(dtype)
    container = state.context.add_container(name, descriptor)
    tasklet = nodes.Tasklet(f"set_{container}", set(), {"__result"}, f"__result = {astutils.unparse(code)}")
    result = Memlet(data=container, subset=Range.from_array(descriptor))
    return container, tn.TaskletNode(tasklet, {}, {"__result": result})


def _path_returns(scope: tn.ScheduleTreeScope | None) -> bool:
    """
    Whether a path ends with a ``return``, ``break`` or ``continue`` and thus does not reach the code after the
    branches. Such statements inside the control flow of the path do not count, as other cases still reach its end. None
    represents a missing ``else`` branch.
    """
    if scope is None or not scope.children:
        return False
    return isinstance(scope.children[-1], (tn.ReturnNode, tn.BreakNode, tn.ContinueNode))


def _reinstate(name: str, names: BindingSnapshot, state) -> None:
    """Adds a name to the context with the meaning from a snapshot."""
    state.context.bindings[name] = names.bindings[name]
    if name in names.static_values:
        state.context.static_values[name] = names.static_values[name]
    if name in names.constant_values:
        state.context.constant_values[name] = names.constant_values[name]


def assignment_node(target: str, source: str, containers: dict[str, data.Data]) -> tn.ScheduleTreeNode:
    """
    Creates a node that assigns one container to another.

    :param target: The name of the container to write. If it is a reference, the node changes what it refers to.
    :param source: The name of the container to read.
    :param containers: The descriptors of all containers.
    """
    descriptor, source_descriptor = containers[target], containers[source]
    memlet = Memlet(data=source, subset=Range.from_array(source_descriptor))
    if isinstance(descriptor, data.Reference):
        return tn.RefSetNode(target, memlet, source_descriptor, copy.deepcopy(descriptor))
    if descriptor.dtype != source_descriptor.dtype:  # Copies do not convert values
        tasklet = nodes.Tasklet(f"convert_{source}", {"__value"}, {"__result"}, "__result = __value")
        result = Memlet(data=target, subset=Range.from_array(descriptor))
        return tn.TaskletNode(tasklet, {"__value": memlet}, {"__result": result})
    memlet.other_subset = Range.from_array(descriptor)
    return tn.CopyNode(target=target, memlet=memlet)


def promoted_scalar_type(descriptors: list[data.Data], literals: list[bool]) -> dtypes.typeclass | None:
    """
    The type that can hold the values of several scalars, or None if there is none.

    :param descriptors: Descriptors of the scalars.
    :param literals: For each descriptor, whether it contains the value of a Python literal. As in NumPy, the kind of
                     a literal matters, but not its size.
    """
    dtype = descriptors[0].dtype
    if all(descriptor.dtype == dtype for descriptor in descriptors):
        return dtype
    if any(
        isinstance(descriptor.dtype, (dtypes.pyobject, dtypes.vector, dtypes.pointer)) for descriptor in descriptors
    ):
        return None
    operands = [
        descriptor.dtype.type(0).item() if literal else descriptor.dtype.type
        for descriptor, literal in zip(descriptors, literals)
    ]
    try:
        return dtypes.dtype_to_typeclass(numpy.result_type(*operands).type)
    except (AttributeError, KeyError, TypeError):
        return None


def _merged_descriptor(name: str, descriptors: list[data.Data], literals: list[bool], statement, state) -> data.Data:
    """
    A fresh descriptor for the merged container, requiring dtype and shape agreement across all paths. Scalars of
    different types are promoted instead.

    :param literals: For each descriptor, whether it contains the value of a Python literal.
    """
    first = descriptors[0]
    if all(isinstance(descriptor, data.Scalar) for descriptor in descriptors):
        dtype = promoted_scalar_type(descriptors, literals)
        if dtype is None:
            raise state.context.unsupported(
                f'Cannot merge conditional rebinding of "{name}": dtype mismatch', statement, "join-merge"
            )
        return data.Scalar(dtype)
    for descriptor in descriptors[1:]:
        if descriptor.dtype != first.dtype:
            raise state.context.unsupported(
                f'Cannot merge conditional rebinding of "{name}": dtype mismatch', statement, "join-merge"
            )
        if tuple(descriptor.shape) != tuple(first.shape):
            raise state.context.unsupported(
                f'Cannot merge conditional rebinding of "{name}": shape mismatch', statement, "join-merge"
            )
        # A reference has the same strides on every path, and a copy would not be the same array
        if tuple(descriptor.strides) != tuple(first.strides):
            raise state.context.unsupported(
                f'Cannot merge conditional rebinding of "{name}": memory layout mismatch', statement, "join-merge"
            )
    return data.Array(first.dtype, list(first.shape), strides=list(first.strides))


def _implicit_else(branch_scopes: list[tn.ScheduleTreeScope | None], index: int, state) -> tn.ScheduleTreeScope:
    """Creates the missing ``else`` scope, to which merged names can be assigned."""
    scope = tn.ElseScope(children=[])
    state.emitter.emit(scope)
    branch_scopes[index] = scope
    return scope
