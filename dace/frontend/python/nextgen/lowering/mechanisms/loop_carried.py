# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Names that a loop assigns for its next iterations, or for the code after it.

Generated code can only read a name after a loop iteration if the name always refers to the same container. Most
assignments write to the existing container of a name, but some bind the name to another container, for example
because the value has a different type (``x = 0`` before the loop, ``x = x + 0.5`` in it). Such a name gets a container
that fits all of its values before the loop starts:

- a scalar of the promoted type, or an array, that is written before each point at which an iteration can end;
- a reference, if the loop only exchanges arrays that existed before (``a, b = b, a``).
"""

import ast
from collections.abc import Callable
from dataclasses import dataclass

from dace import data, dtypes
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement
from dace.frontend.python.nextgen.semantics.context import Binding, BindingSnapshot
from dace.frontend.python.nextgen.semantics.joins import assignment_node, promoted_scalar_type, store_value
from dace.sdfg.analysis.schedule_tree import treenodes as tn


@dataclass
class LoopExit:
    """
    A point at which a loop iteration ends.

    :param scope: The scope that contains the point.
    :param node: The ``break`` or ``continue`` node, or None for the end of the scope.
    :param names: The meaning of all names at this point.
    """

    scope: tn.ScheduleTreeScope
    node: tn.ScheduleTreeNode | None
    names: BindingSnapshot


def lower_loop(
    statement: ast.stmt, emit_loop: Callable[[LoweringState], None], state: LoweringState, owned_names: set[str]
) -> None:
    """
    Lowers a loop such that all names have a valid meaning in each iteration and after the loop.

    :param statement: The loop, for error locations.
    :param emit_loop: A function that emits the loop, and lowers its body with ``lower_loop_body``.
    :param state: The lowering state.
    :param owned_names: Names that the loop itself defines in each iteration.
    :raises UnsupportedFeatureError: If no container fits all values of a name. The caller has to remove the emitted
                                     nodes.
    """
    while True:
        mark = state.emitter.checkpoint()
        before = state.context.snapshot()
        state.loop_exits.append([])
        try:
            emit_loop(state)
        finally:
            exits = state.loop_exits.pop()
        names = [name for name in _rebound_names(before, exits, state.context.loop_results) if name not in owned_names]
        containers = {name: _container_for(name, before, exits, statement, state) for name in names}
        missing = [name for name, container in containers.items() if container is not None]
        if not missing:
            _check_references(state.emitter.current_scope.children[mark.position :], before, statement, state)
            _write_back(names, before, exits, statement, state)
            return
        state.emitter.rollback(mark)
        state.forget_index_symbols_after(mark)
        state.context.restore(before)
        for name in missing:
            _define_before_loop(name, containers[name], before, statement, state)


def lower_loop_body(body: list[ast.stmt], state: LoweringState) -> None:
    """Lowers the body of a loop into the current scope."""
    state.lower_body(body)
    scope = state.emitter.current_scope
    if not scope.children or not isinstance(scope.children[-1], (tn.BreakNode, tn.ContinueNode, tn.ReturnNode)):
        state.loop_exits[-1].append(LoopExit(scope, None, state.context.snapshot()))


def emit_loop_exit(node: tn.BreakNode | tn.ContinueNode, state: LoweringState) -> None:
    """Emits a ``break`` or ``continue`` node."""
    state.emitter.emit(node)
    if state.loop_exits:
        state.loop_exits[-1].append(LoopExit(state.emitter.current_scope, node, state.context.snapshot()))


def _rebound_names(before: BindingSnapshot, exits: list[LoopExit], loop_results: set[str]) -> list[str]:
    """
    Names that do not have the same meaning before the loop and wherever an iteration ends.

    :param loop_results: Names that are also included if they are not defined before the loop, and only at some ends.
    """
    result = []
    ends = [point.names for point in exits]
    for name in sorted(set(before.bindings).union(*(end.bindings for end in ends))):
        defined = [names for names in (before, *ends) if name in names.bindings]
        is_unbound = (name in before.bindings or name in loop_results) and len(defined) <= len(ends)
        if is_unbound or not all(defined[0].same_meaning(name, names) for names in defined):
            result.append(name)
    return result


def _container_for(
    name: str, before: BindingSnapshot, exits: list[LoopExit], statement: ast.stmt, state: LoweringState
) -> data.Data | None:
    """
    Finds a container that fits all values of a name.

    :return: A descriptor, or None if the name already has such a container.
    """
    start = before.bindings.get(name)
    ends = [point.names.bindings.get(name) for point in exits]
    values = [_value_descriptor(name, before, state)] if start is not None else []
    values += [_value_descriptor(name, point.names, state) for point, end in zip(exits, ends) if end is not None]
    bindings = [binding for binding in (start, *ends) if binding is not None]
    is_object = any(value is not None and isinstance(value.dtype, dtypes.pyobject) for value in values)
    if (start is not None and None in ends) or None in values or is_object:
        raise state.context.unsupported(
            f'The value of "{name}" in the next iteration of a loop is only known in Python',
            statement,
            "loop-stability",
        )

    if all(isinstance(value, data.Scalar) for value in values):
        dtype = promoted_scalar_type(values, [binding.literal for binding in bindings])
        if dtype is not None:
            if start is not None and start.loop_carried and values[0].dtype == dtype:
                return None
            return data.Scalar(dtype)
    elif all(isinstance(value, data.Array) for value in values):
        first = values[0]
        if all(value.dtype == first.dtype and tuple(value.shape) == tuple(first.shape) for value in values):
            if start is not None and start.loop_carried:
                return None
            existing = {binding.container for binding in before.bindings.values()}
            has_views = any(isinstance(value, data.View) for value in values)
            if start is not None and (has_views or all(end.container in existing for end in ends)):
                if all(tuple(value.strides) == tuple(first.strides) for value in values):
                    return data.Reference.view(data.Array(first.dtype, list(first.shape), strides=first.strides))
            elif not has_views:
                return data.Array(first.dtype, list(first.shape))
    raise state.context.unsupported(
        f'The type or shape of "{name}" is different in the next iteration of a loop', statement, "loop-stability"
    )


def _value_descriptor(name: str, names: BindingSnapshot, state: LoweringState) -> data.Data | None:
    """The descriptor of a container that can hold the value of a name, or None if it is not known."""
    binding = names.bindings[name]
    if binding.kind == "container":
        return state.context.containers[binding.container]
    if binding.kind == "symbol":
        return data.Scalar(state.context.symbols[binding.symbol].dtype)
    if binding.kind == "constant":
        value = names.constant_values[name]
        if value is None:
            return None
        try:
            return data.Scalar(dtypes.typeclass(type(value)))
        except (KeyError, TypeError):
            return None
    return None


def _check_references(
    loop: list[tn.ScheduleTreeNode], before: BindingSnapshot, statement: ast.stmt, state: LoweringState
) -> None:
    """Checks that the references of a loop never refer to an array that the next iteration may overwrite."""
    existing = {binding.container for binding in before.bindings.values()}
    references = {binding.container for binding in before.bindings.values() if binding.loop_carried}
    for node in (node for root in loop for node in root.preorder_traversal()):
        if isinstance(node, tn.RefSetNode) and node.target in references:
            source = node.memlet.data
            if source not in existing and not isinstance(state.context.containers[source], data.Reference):
                raise state.context.unsupported(
                    "A loop both exchanges arrays and creates new ones", statement, "loop-stability"
                )


def _define_before_loop(
    name: str, descriptor: data.Data, before: BindingSnapshot, statement: ast.stmt, state: LoweringState
) -> None:
    """Binds a name to a new container that contains its current value."""
    binding = before.bindings.get(name)
    if binding is not None and binding.kind != "container":
        value = ast.Constant(before.constant_values[name]) if binding.kind == "constant" else ast.Name(name, ast.Load())
        assignment = ast.Assign(targets=[ast.Name(name, ast.Store())], value=value)
        lower_statement(ast.fix_missing_locations(ast.copy_location(assignment, statement)), state)
        binding = state.context.bindings[name]
        if binding.kind != "container":
            raise state.context.unsupported(f'Cannot store the value of "{name}"', statement, "loop-stability")
    container = state.context.add_container(name, descriptor)
    if binding is not None:
        state.emitter.emit(assignment_node(container, binding.container, state.context.containers))
    state.context.bindings[name] = Binding("container", container, loop_carried=True)


def _write_back(
    names: list[str], before: BindingSnapshot, exits: list[LoopExit], statement: ast.stmt, state: LoweringState
) -> None:
    """Writes the values of names to their containers wherever an iteration ends."""
    targets = {name: before.bindings[name].container for name in names}
    for point in exits:
        changed = {name: point.names.bindings[name] for name in names}
        changed = {name: binding for name, binding in changed.items() if binding.container != targets[name]}
        if any(binding.kind == "static" or binding.container in targets.values() for binding in changed.values()):
            raise state.context.unsupported(
                f"Cannot store the values of {sorted(changed)} at the end of a loop iteration",
                statement,
                "loop-stability",
            )
        for name, binding in changed.items():
            new_nodes = []
            source = binding.container
            if source is None:
                value = point.names.constant_values.get(name)
                source, definition = store_value(name, binding, value, statement, state)
                new_nodes.append(definition)
            new_nodes.append(assignment_node(targets[name], source, state.context.containers))
            position = len(point.scope.children)
            if point.node is not None:
                position = next(i for i, child in enumerate(point.scope.children) if child is point.node)
            for node in new_nodes:
                node.parent = point.scope
            point.scope.children[position:position] = new_nodes
    for name in names:
        state.context.bindings[name] = before.bindings[name]
