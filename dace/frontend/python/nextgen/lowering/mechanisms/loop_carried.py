# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Names that a loop assigns for its next iterations, or for the code after it.

Generated code can only read a name after a loop iteration if the name always refers to the same container. Most
assignments write to the existing container of a name, but some bind the name to another container, for example
because the value has a different type (``x = 0`` before the loop, ``x = x + 0.5`` in it). Such a name gets a container
that fits all of its values before the loop starts:

- a scalar of the promoted type, or an array, that is written before each point at which an iteration can end;
- a reference, if the loop only exchanges arrays that existed before (``a, b = b, a``).

These containers are only known after lowering the loop once, which is then discarded and lowered again. As inner loops do
the same, this would take exponential time in the depth of a loop nest. For this reason, the containers of a loop are
remembered, and created before the first try if a surrounding loop is lowered again (see :class:`LoopTypes`).

An iteration can also use memory of the previous one through other names (``b = a[1:3]`` after ``a = a + 1``). The loop
is lowered again if this shows that an assignment must not overwrite an array, or that a reference can refer to another
one. It becomes a callback if every iteration would have to create a new array, also because a function in Python may keep
the one of the previous iteration (see :mod:`.kept_arrays`).
"""

import ast
import copy
import dataclasses
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dace import data, dtypes
from dace.config import Config
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.lowering.mechanisms.kept_arrays import KeptArrayError
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement
from dace.frontend.python.nextgen.semantics.aliases import UNKNOWN, AliasRegistry
from dace.frontend.python.nextgen.semantics.context import Binding, BindingSnapshot, ProgramContext
from dace.frontend.python.nextgen.semantics.joins import assignment_node, promoted_scalar_type, store_value
from dace.frontend.python.nextgen.semantics.liveness import live_after, live_in_next_iteration
from dace.memlet import Memlet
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


@dataclass
class LoopTypes:
    """
    The containers that a loop needed when it was lowered before.

    :param statement: The loop, which is stored so that its ``id`` stays unique.
    :param types: The types of all names that the loop uses, at its start.
    :param containers: The descriptors of the containers by the name that they belong to, in order of creation.
    :param values: The containers that the loop assigned to these names.
    :param exchanges: Whether the loop exchanges references, which has to be found out again each time.
    """

    statement: ast.stmt
    types: dict[str, tuple[Any, ...]]
    containers: dict[str, data.Data]
    values: dict[str, set[str | None]]
    exchanges: bool


@dataclass
class LoopAliases:
    """
    Relations between containers that an iteration of a loop leaves to the next one. The loop is discarded before it is
    lowered again, which also discards all relations, so these have to be recorded again.
    """

    references: dict[str, set[str]] = field(default_factory=dict)  #: Further sources of existing references
    views: dict[str, Memlet] = field(default_factory=dict)  #: The views of the previous iteration among them
    pinned: set[str] = field(default_factory=set)  #: Arrays that a name must not overwrite
    escaped: set[str] = field(default_factory=set)  #: Arrays that Python objects may keep

    def add_source(self, reference: str, source: str, existing: set[str], state: LoweringState) -> None:
        """
        Adds a container that a reference was set to.

        :param existing: The containers before the loop, which are still there after it was discarded.
        """
        self.references.setdefault(reference, set()).update(self._sources(source, existing, state, frozenset()))

    def _sources(self, source: str, existing: set[str], state: LoweringState, visited: frozenset[str]) -> set[str]:
        """The containers that stand for a source once the loop is discarded."""
        aliases = state.context.aliases
        source = aliases.same_object.get(source, source)
        if source in existing or source == UNKNOWN or source in visited:
            return {source} - visited
        visited |= {source}
        if source in aliases.views:
            result = set()
            for base in self._sources(aliases.views[source].data, existing, state, visited):
                view = copy.deepcopy(aliases.views[source])
                view.data = base
                name = state.context.fresh_name(f"__previous_{source}")
                self.views[name] = view
                result.add(name)
            return result
        if aliases.references.get(source):
            return set().union(*(self._sources(each, existing, state, visited) for each in aliases.references[source]))
        return {UNKNOWN}  # Each iteration creates a new array

    def record(self, aliases: AliasRegistry) -> None:
        """Adds the relations to the registry."""
        for name, memlet in self.views.items():
            aliases.record_view(name, memlet)
        for name, sources in self.references.items():
            aliases.record_reference(name, *sorted(sources))
        for container in self.pinned:
            aliases.pinned.add(container)
        for container in self.escaped:
            aliases.record_escape(container)


def lower_loop(
    statement: ast.stmt,
    emit_loop: Callable[[LoweringState], None],
    state: LoweringState,
    owned_names: set[str],
    original: ast.stmt | None = None,
) -> None:
    """
    Lowers a loop such that all names have a valid meaning in each iteration and after the loop.

    :param statement: The loop, for error locations.
    :param emit_loop: A function that emits the loop, and lowers its body with ``lower_loop_body``.
    :param state: The lowering state.
    :param owned_names: Names that the loop itself defines in each iteration.
    :param original: The statement in the program, if the loop was generated from another one.
    :raises UnsupportedFeatureError: If no container fits all values of a name. The caller has to remove the emitted
                                     nodes.
    """
    original = original or statement
    flow = name_flow(original)  # Generated loops use other names each time
    types = _types_of(flow.reads | flow.bound, state)
    known = state.loop_types.get(id(original))
    containers: dict[str, data.Data] = {}
    values: dict[str, set[str | None]] = {}  # The containers that the loop assigns to each name
    if (
        known is not None
        and _still_needed(known, types)
        and _can_define_early(known, flow.reads | flow.modified, state)
    ):
        containers = {name: known.containers[name] for name in known.containers if name in flow.bound}
        values = {name: known.values[name] for name in containers}
        before = state.context.snapshot()
        for name, descriptor in containers.items():
            _define_before_loop(name, descriptor, values[name], before, statement, state)
    aliases = state.context.aliases
    exchanged: list[list[str]] = []  # References that this loop only exchanges with each other
    distinct = aliases.distinct
    while True:
        before = state.context.snapshot()
        with state.transaction() as transaction:
            known_references = dict(aliases.references)
            known_roots = {name: aliases.roots(name) for name in known_references}
            known_escaped = frozenset(aliases.escaped)
            known_received = frozenset(aliases.received)
            existing, first_reuse = set(state.context.containers), len(aliases.reuses)
            aliases.distinct = distinct
            for references in exchanged:
                aliases.record_distinct(references)
            at_start = aliases.distinct
            state.loop_exits.append([])
            try:
                emit_loop(state)
            finally:
                exits = state.loop_exits.pop()
            names = _rebound_names(before, exits, state.context.loop_results)
            names = [name for name in names if name not in owned_names]
            missing = {name: _container_for(name, before, exits, statement, state) for name in names}
            missing = {name: container for name, container in missing.items() if container is not None}
            learned = LoopAliases()
            if not missing:
                changed = _changed_aliases(
                    names,
                    before,
                    existing,
                    known_references,
                    known_roots,
                    known_escaped,
                    first_reuse,
                    exits,
                    learned,
                    statement,
                    state,
                )
                # An iteration must not rely on a difference between references that the previous one may have changed
                changed_references = distinct - aliases.distinct
                if not changed and not changed_references:
                    _check_references(transaction.emitted, before, statement, state)
                    _write_back(names, before, exits, statement, state)
                    _check_views(existing, owned_names, statement, state)
                    _check_kept_arrays(existing, first_reuse, transaction.emitted, statement, state)
                    aliases.distinct = at_start  # Zero or more exchanges lead to different arrays again
                    return
                distinct = distinct - changed_references
            only_exchanges = _only_exchanges(missing, before, exits, state)
            # Callbacks in the loop will receive the copies, and only those before it could keep the original arrays
            aliases.received = set(known_received)
            copied = _check_initial_copies(missing, before, transaction.emitted, exits, statement, state)
            transaction.rollback()
        for receiver in copied:
            state.emitter.report_kept(
                receiver, f'"{receiver.array}" is copied before the loop at line {getattr(original, "lineno", 0)}'
            )
        learned.record(aliases)
        containers.update(missing)
        for name in missing:
            values[name] = {point.names.bindings[name].container for point in exits if name in point.names.bindings}
        for name, descriptor in missing.items():
            _define_before_loop(name, descriptor, values[name], before, statement, state)
        if only_exchanges:
            exchanged.append([state.context.bindings[name].container for name in missing])
        state.loop_types[id(original)] = LoopTypes(original, types, dict(containers), dict(values), bool(exchanged))


def _types_of(names: set[str], state: LoweringState) -> dict[str, tuple[Any, ...]]:
    """Describes the current values of names such that loops can compare them (see :func:`_still_needed`)."""
    context, result = state.context, {}
    for name in names & context.bindings.keys():
        binding = context.bindings[name]
        descriptor = context.containers.get(binding.container)
        if binding.kind == "constant":
            scalar = _value_descriptor(name, context, state)
            result[name] = ("constant",) if scalar is None else ("scalar", scalar.dtype, True)
        elif binding.kind == "symbol":
            result[name] = ("scalar", context.symbols[binding.symbol].dtype, False)
        elif type(descriptor) is data.Scalar:
            result[name] = ("scalar", descriptor.dtype, binding.literal)
        elif isinstance(descriptor, data.Array):
            result[name] = (type(descriptor), descriptor.dtype, tuple(descriptor.shape), tuple(descriptor.strides))
        else:
            result[name] = (binding.kind, type(descriptor))
    return result


def _still_needed(known: LoopTypes, types: dict[str, tuple[Any, ...]]) -> bool:
    """
    Whether a loop needs the same containers as before. The types of other scalars may now be more general, as a
    surrounding loop changed them, but not less.
    """
    if known.types.keys() != types.keys():
        return False
    for name, current in types.items():
        previous = known.types[name]
        if current == previous:
            continue
        if name in known.containers or previous[0] != "scalar" or current[0] != "scalar":
            return False
        values = [data.Scalar(previous[1]), data.Scalar(current[1])]
        if promoted_scalar_type(values, [False, False]) != current[1]:
            return False
    return True


def _can_define_early(known: LoopTypes, used: set[str], state: LoweringState) -> bool:
    """
    Whether the containers of a loop are also valid for the arrays that its names refer to now.

    :param used: The names that the loop uses.
    """
    if known.exchanges:
        return False
    # Copies of arrays that something else refers to need a check, for which the loop must be lowered without them
    return not any(
        type(descriptor) is data.Array and name in state.context.bindings and state.context.is_captured(name, used)
        for name, descriptor in known.containers.items()
    )


def _changed_aliases(
    names: list[str],
    before: BindingSnapshot,
    existing: set[str],
    known_references: dict[str, frozenset[str]],
    known_roots: dict[str, frozenset[str]],
    known_escaped: frozenset[str],
    first_reuse: int,
    exits: list[LoopExit],
    learned: LoopAliases,
    statement: ast.stmt,
    state: LoweringState,
) -> bool:
    """
    Finds relations between containers that an iteration of a loop leaves to the next one.

    :param names: The names whose value is written to their container at the end of an iteration.
    :param before: The names before the loop.
    :param existing: The containers before the loop.
    :param known_references: The containers that each reference could be set to when the lowering of the loop started.
    :param known_roots: The arrays that each reference could refer to at that time.
    :param known_escaped: The arrays that Python objects could refer to at that time.
    :param first_reuse: The position of the first entry of ``AliasRegistry.reuses`` that belongs to the loop.
    :param learned: Receives the relations.
    :return: True if there are new ones, so that the loop has to be lowered again.
    :raises UnsupportedFeatureError: If an iteration would overwrite an array that it created in the previous one and
        that is still in use.
    """
    aliases, changed = state.context.aliases, False
    for name in [name for name in aliases.references if name in existing]:
        roots = known_roots.get(name, frozenset((name,)))  # A reference that had no value before the loop
        added = aliases.roots(name) - roots
        if added:
            for source in sorted(aliases.references[name] - known_references.get(name, frozenset())):
                learned.add_source(name, source, existing, state)
        if added - existing:  # Each iteration creates a new array for the reference
            learned.references.setdefault(name, set()).add(UNKNOWN)
            aliases.record_reference(name, UNKNOWN)
        changed |= bool(added & existing) or (bool(added) and UNKNOWN not in roots)

    escaped = aliases.escaped - known_escaped
    if not escaped <= existing:
        raise KeptArrayError(
            "Each iteration of a loop stores a new array in a Python object",
            state.context.filename,
            statement,
            "loop-stability",
            [each for name in sorted(escaped - existing) for each in aliases.receivers.get(name, ())],
            "each iteration stores a new array in a Python object",
        )
    # Only assignments that ran before the array was stored are wrong, as later ones do not overwrite it
    learned.escaped |= escaped & {reuse.container for reuse in aliases.reuses[first_reuse:]}
    changed |= bool(learned.escaped)

    written = {name: before.bindings[name] for name in names}
    ends = [
        dataclasses.replace(point.names, bindings={**point.names.bindings, **written})
        for point in exits
        if not isinstance(point.node, tn.BreakNode)
    ]
    for reuse in dict.fromkeys(aliases.reuses[first_reuse:]):
        if reuse.container in aliases.pinned or reuse.container in learned.pinned:
            continue
        live = live_in_next_iteration(statement)
        if live is not None and reuse.live is not None and reuse.function == len(state.context.inline_stack):
            live &= reuse.live  # Other names are assigned before the array is overwritten, or not used after it
        if not any(state.context.is_reachable(reuse.container, reuse.name, names, live) for names in ends):
            continue
        if reuse.container not in existing:
            raise state.context.unsupported(
                f'An iteration of a loop uses the array of "{reuse.name}" from the previous one',
                statement,
                "loop-stability",
            )
        learned.pinned.add(reuse.container)
        changed = True
    is_new = any(sources - known_references.get(name, frozenset()) for name, sources in learned.references.items())
    if changed and not learned.pinned and not learned.escaped and not is_new:  # The loop would be lowered again forever
        raise state.context.unsupported("The arrays of a loop are not known", statement, "loop-stability")
    return changed


def _only_exchanges(
    names: dict[str, data.Data], before: BindingSnapshot, exits: list[LoopExit], state: LoweringState
) -> bool:
    """
    Whether references for the given names always refer to different arrays at the start of an iteration, because each
    iteration assigns their arrays to each other.

    :param names: The descriptors of the new containers for the names.
    """
    context = state.context
    if len(names) < 2 or not all(name in before.bindings for name in names):
        return False
    if not all(isinstance(descriptor, data.Reference) for descriptor in names.values()):
        return False
    containers = [before.bindings[name].container for name in names]
    if any(context.aliases.may_alias(*pair) for pair in itertools.combinations(containers, 2)):
        return False
    return all({point.names.bindings[name].container for name in names} == set(containers) for point in exits)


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

    if any(binding.container in state.context.aliases.reversed for binding in bindings):
        raise state.context.unsupported(f'"{name}" is a reversed view in a loop', statement, "loop-stability")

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
            if (start is not None and has_views) or all(end is None or end.container in existing for end in ends):
                if all(tuple(value.strides) == tuple(first.strides) for value in values):
                    return data.Reference.view(data.Array(first.dtype, list(first.shape), strides=first.strides))
            elif not has_views:
                return data.Array(first.dtype, list(first.shape))
    raise state.context.unsupported(
        f'The type or shape of "{name}" is different in the next iteration of a loop', statement, "loop-stability"
    )


def _value_descriptor(name: str, names: BindingSnapshot | ProgramContext, state: LoweringState) -> data.Data | None:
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
    name: str,
    descriptor: data.Data,
    values: set[str],
    before: BindingSnapshot,
    statement: ast.stmt,
    state: LoweringState,
) -> None:
    """
    Binds a name to a new container that contains its current value.

    :param values: The containers that the loop assigns to the name.
    """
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
    if isinstance(descriptor, data.Reference):  # Statements at the start of the loop depend on assignments at its end
        state.context.aliases.record_reference(container, *(values & state.context.containers.keys()))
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
            _check_copy(name, targets[name], source, point, statement, state)
            scalars = state.context.numpy_scalars
            scalars[targets[name]] = scalars.get(targets[name], False) and scalars.get(source, False)
            new_nodes.append(assignment_node(targets[name], source, state.context.containers))
            position = len(point.scope.children)
            if point.node is not None:
                position = next(i for i, child in enumerate(point.scope.children) if child is point.node)
            for node in new_nodes:
                node.parent = point.scope
            point.scope.children[position:position] = new_nodes
            if isinstance(new_nodes[-1], tn.RefSetNode):
                state.context.aliases.record_reference(targets[name], source)
    for name in names:
        state.context.bindings[name] = before.bindings[name]


def _check_copy(
    name: str, target: str, source: str, point: LoopExit, statement: ast.stmt, state: LoweringState
) -> None:
    """
    Checks that the copy of an array to the container of a name, at the end of an iteration, has the same effect as
    assigning the array to the name.

    :raises UnsupportedFeatureError: If something else refers to the previous array, which the copy overwrites, or to the
        new one, which would not be the array that the name refers to.
    """
    context = state.context
    if not isinstance(context.containers[target], data.Array) or isinstance(context.containers[target], data.Reference):
        return
    live = live_after(statement)
    if not isinstance(point.node, tn.BreakNode):
        next_iteration = live_in_next_iteration(statement)
        live = None if live is None or next_iteration is None else live | next_iteration
    if not context.owns_private_memory(source) or any(
        context.is_reachable(container, name, point.names, live) for container in (source, target)
    ):
        raise context.unsupported(
            f'Another name refers to an array of "{name}" at the end of a loop iteration', statement, "loop-stability"
        )
    context.record_reuse(name, target, live)


def _check_views(existing: set[str], owned_names: set[str], statement: ast.stmt, state: LoweringState) -> None:
    """
    Checks that no view depends on the variables of a loop that has ended, as views are evaluated where they are used.

    :param existing: The containers before the loop.
    :param owned_names: The variables of the loop.
    :raises UnsupportedFeatureError: If a name still refers to such a view.
    """
    context = state.context
    variables = {context.bindings[name].symbol for name in owned_names if name in context.bindings}
    for name, binding in context.bindings.items():
        container = binding.container
        if container in existing or not context.live_names.contains(name, live_after(statement)):
            continue
        while container in context.aliases.views:
            view = context.aliases.views[container]
            if not variables.isdisjoint(view.free_symbols):
                raise context.unsupported(
                    f'"{name}" is a part of an array that depends on the variable of a loop which has ended',
                    statement,
                    "loop-stability",
                )
            container = view.data


def _check_kept_arrays(
    existing: set[str], first_reuse: int, loop: list[tn.ScheduleTreeNode], statement: ast.stmt, state: LoweringState
) -> None:
    """
    Checks that no function in Python may keep an array whose memory the next iteration uses for another value.

    :param existing: The containers before the loop.
    :param first_reuse: The position of the first entry of ``AliasRegistry.reuses`` that belongs to the loop.
    :param loop: The nodes of the loop.
    :raises KeptArrayError: If a function may keep such an array.
    """
    aliases, containers = state.context.aliases, state.context.containers
    if not any(isinstance(node, tn.LoopScope) for node in loop):  # Each iteration of a map has its own arrays
        return
    overwritten = {reuse.container for reuse in aliases.reuses[first_reuse:]}
    variables = {
        node.loop.loop_variable for root in loop for node in root.preorder_traversal() if isinstance(node, tn.LoopScope)
    }
    for name in sorted(aliases.received):
        if name in state.emitter.created_in or (name in existing and name not in overwritten):
            continue
        # The program allocates an array in each iteration if its size depends on the variable of the loop
        if name in containers and variables & {str(symbol) for symbol in containers[name].free_symbols}:
            continue
        receivers = aliases.receivers.get(name, ())
        array = receivers[0].array if receivers else name
        raise KeptArrayError(
            f'Python may keep the array "{array}", for which each iteration of a loop needs new memory',
            state.context.filename,
            statement,
            "loop-stability",
            receivers,
            f'each iteration creates a new array for "{array}", and Python may still use the previous one',
        )


def _check_initial_copies(
    missing: dict[str, data.Data],
    before: BindingSnapshot,
    loop: list[tn.ScheduleTreeNode],
    exits: list[LoopExit],
    statement: ast.stmt,
    state: LoweringState,
) -> list[Any]:
    """
    Runs :func:`_check_initial_copy` for all names that get a new array before a loop. This needs the relations between
    the containers of the loop, so the loop has to be discarded afterwards.

    :return: The calls that may keep an array, if this is the only reason why the loop needs a copy of it.
    """
    state.context.restore(before)
    receivers: list[Any] = []
    flow = name_flow(statement)
    for name, descriptor in missing.items():
        if type(descriptor) is data.Array and name in before.bindings:
            _check_initial_copy(name, loop, exits, statement, state)
            if state.context.bindings[name].container is not None:
                receivers += state.context.receivers_capturing(name, flow.reads | flow.modified)
            del state.context.bindings[name]  # The name will refer to a copy, so the next ones can ignore it
    return receivers


def _check_initial_copy(
    name: str, loop: list[tn.ScheduleTreeNode], exits: list[LoopExit], statement: ast.stmt, state: LoweringState
) -> None:
    """
    Checks that the loop does not notice that a name gets a copy of its array before the loop.

    :param loop: The nodes of the loop, in which the name still refers to the original array at first.
    :param exits: The points at which an iteration of this loop ends.
    :raises UnsupportedFeatureError: If something else can access the array, and the loop may modify it before it
        assigns another one to the name.
    """
    context, aliases = state.context, state.context.aliases
    container = context.bindings[name].container
    flow = name_flow(statement)
    if container is None or not context.is_captured(name, flow.reads | flow.modified):
        return
    assigned = {point.names.bindings[name].container for point in exits}
    roots = aliases.roots(container)
    # Functions in Python can also modify the arrays that they received before the loop
    kept = aliases.received | aliases.escaped if Config.get_bool("frontend", "conservative_callbacks") else set()
    live = live_in_next_iteration(statement)
    is_read = live is None or name in live

    def written(node: tn.ScheduleTreeNode, include_kept: bool = True) -> set[str]:
        nodes = [each for each in node.preorder_traversal() if not isinstance(each, tn.ScheduleTreeScope)]
        result = {memlet.data for each in nodes for memlet in each.output_memlets(state.emitter.root)}
        if (
            include_kept
            and is_read
            and any(isinstance(each, tn.PythonCallbackNode) and each.modifies_arrays for each in nodes)
        ):
            result |= kept
        return result

    for scope in (node for node in loop if isinstance(node, tn.LoopScope | tn.MapScope)):
        for node in scope.children:
            names = written(node)
            if any(not roots.isdisjoint(aliases.roots(each)) for each in names):
                if not any(not roots.isdisjoint(aliases.roots(each)) for each in written(node, False)):
                    receivers = [each for root in sorted(roots) for each in aliases.receivers.get(root, ())]
                    raise KeptArrayError(
                        f'A function may keep the array of "{name}" and modify it in a loop',
                        context.filename,
                        statement,
                        "loop-stability",
                        receivers,
                        f'a function in it may modify the kept array while the loop assigns new values to "{name}"',
                    )
                message = f'A loop modifies the array of "{name}" and assigns another one to it'
                receivers = context.receivers_capturing(name, flow.reads | flow.modified)
                if receivers:  # Otherwise, nothing would notice that the loop uses a copy
                    detail = (
                        f'Python may still use "{name}", which the loop modifies before it assigns a new array to it'
                    )
                    raise KeptArrayError(message, context.filename, statement, "loop-stability", receivers, detail)
                raise context.unsupported(message, statement, "loop-stability")
            if not assigned.isdisjoint(names) and not isinstance(
                node, tn.LoopScope | tn.IfScope | tn.ElifScope | tn.ElseScope
            ):
                break  # The name always refers to a new array from here on
