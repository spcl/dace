# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Join merging for branch-scoped name bindings.

After lowering an ``if``/``elif``/``else`` chain, each branch may have rebound
names independently. This module reconciles the branch-end binding states into
a single post-join state:

1. **Identical bindings** across all paths are kept as-is. This is the
   dominant case: scalar names are containers updated in place, so plain
   conditional assignments never diverge.
2. **Shape- and dtype-compatible container divergence** (each path bound the
   name to a different repository container) merges — the φ node of the
   SSA-lite binding design, materialized only when needed. Array bindings
   merge through a :class:`~dace.data.Reference` container that each branch
   re-points with a :class:`RefSetNode` (a pointer set, preserving Python
   aliasing semantics for writes after the join); scalar bindings, which are
   immutable in Python, merge through a plain container with a full-range
   copy at each branch tail.
3. **Conditional definitions** (a name bound on some paths only) keep the
   binding of the paths that define it; reading the name after the join when
   an undefined path was taken is a user error, matching the stable frontend.
4. **Diverging compile-time sequences** (differing static values, or a static
   value on one path and a container on another) materialize the static
   paths as constant containers and join the container merge of rule 2.
5. Anything else (kind divergence, shape/dtype divergence, non-constant
   sequence elements) raises :class:`UnsupportedFeatureError`; the
   control-flow rule rolls the whole chain back and re-lowers it as a single
   Python callback, preserving totality.
"""

import copy

import numpy

from dace import data, dtypes
from dace.frontend.python.nextgen.semantics.context import BindingSnapshot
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
    Reconcile the binding states at the ends of a branch chain and update the
    context to the merged post-join state.

    :param before: Binding state before the chain (the caller must have
                   restored the context to it already).
    :param branch_ends: Binding state at the end of each path. A path that
                        does not execute any branch body (the implicit
                        fall-through of a chain without ``else``) is
                        represented by ``before`` itself.
    :param branch_scopes: The emitted scope of each path, aligned with
                          ``branch_ends``; None for the implicit fall-through
                          (an ``ElseScope`` is created lazily if that path
                          needs a merge copy).
    :param statement: The source statement, for error locations.
    :param state: The active lowering state.
    :raises UnsupportedFeatureError: If the bindings cannot be merged soundly.
    """
    # A path that ends in a ``return`` never reaches the join, so what it bound
    # cannot be read afterwards and must not constrain the merge. Without this,
    # ``if c: tmp = <20 elements>; return tmp`` against ``else: tmp = <30
    # elements>; return tmp[0:20]`` refused on a shape mismatch for a name
    # nothing can observe, and the control-flow rule re-lowered the whole chain
    # -- its ``return`` statements included -- as one Python callback. A
    # ``return`` cannot execute in a callback, so the program's result was
    # simply never written.
    returning = [_path_returns(scope) for scope in branch_scopes]
    if all(returning):
        return  # No path reaches the join; the caller's restored state stands
    branch_ends = [end for end, ends_in_return in zip(branch_ends, returning) if not ends_in_return]
    branch_scopes = [scope for scope, ends_in_return in zip(branch_scopes, returning) if not ends_in_return]

    names = set(before.bindings)
    for end in branch_ends:
        names.update(end.bindings)

    for name in sorted(names):
        before_binding = before.bindings.get(name)
        # Per-path effective (binding, static value): paths that never rebound
        # the name keep its pre-chain binding.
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

        kinds = {binding.kind for binding, _ in defined}
        if not kinds <= {"container", "static"}:
            raise state.context.unsupported(
                f'Cannot merge conditional rebinding of "{name}" across branches '
                f"(diverging binding kinds: {sorted(kinds)})",
                statement,
                "join-merge",
            )

        # Per-path container names; compile-time sequences materialize as
        # constant containers so they can join the container merge. Sequences
        # with non-constant elements raise, which the control-flow rule turns
        # into a whole-chain callback.
        path_containers: list[str | None] = []
        for binding, static in effective:
            if binding is None:
                path_containers.append(None)
            elif binding.kind == "container":
                path_containers.append(binding.container)
            else:
                # Deferred import: the mechanism layer imports semantics
                from dace.frontend.python.nextgen.lowering.mechanisms import static_values

                access = static_values.materialize(static, state, name_hint=f"__const_{name}")
                path_containers.append(access.container)

        descriptors = [state.context.containers[container] for container in path_containers if container is not None]
        literals = [binding.literal for binding, _ in defined]
        merged_descriptor = _merged_descriptor(name, descriptors, literals, statement, state)
        # Arrays are mutable: the merged name must alias the branch's actual
        # container so post-join writes reach it — a runtime reference set,
        # not a copy. Scalars are immutable, so a value copy is exact.
        reference_merge = isinstance(merged_descriptor, data.Array)
        if reference_merge:
            merged_descriptor = data.Reference.view(merged_descriptor)
        merged = state.context.add_container(name, merged_descriptor)

        for index, container in enumerate(path_containers):
            if container is None or container == merged:
                continue  # Undefined on this path: nothing to merge
            scope = branch_scopes[index]
            if scope is None:
                scope = _implicit_else(branch_scopes, index, state)
            scope.add_child(assignment_node(merged, container, state.context.containers))
        state.context.bind(name, merged)


def _path_returns(scope: tn.ScheduleTreeScope | None) -> bool:
    """
    Whether control leaves a branch path through a ``return`` rather than
    falling out of its scope.

    Only an unconditional tail return counts: a ``return`` nested inside the
    path's own control flow leaves the fall-through alive, and that path does
    reach the join. ``None`` is the implicit fall-through of a chain without
    ``else``, which by construction returns nothing.
    """
    if scope is None or not scope.children:
        return False
    return isinstance(scope.children[-1], (tn.ReturnNode, tn.BreakNode, tn.ContinueNode))


def _reinstate(name: str, names: BindingSnapshot, state) -> None:
    """Adopt an agreed-upon binding (e.g., a conditional definition) into the
    restored post-chain context."""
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
        tasklet = nodes.Tasklet(f"convert_{source}", {"value"}, {"result"}, "result = value")
        result = Memlet(data=target, subset=Range.from_array(descriptor))
        return tn.TaskletNode(tasklet, {"value": memlet}, {"result": result})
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
        if isinstance(descriptor, data.View) or isinstance(first, data.View):
            raise state.context.unsupported(
                f'Cannot merge conditional rebinding of "{name}" through views', statement, "join-merge"
            )
    return data.Array(first.dtype, list(first.shape))


def _implicit_else(branch_scopes: list[tn.ScheduleTreeScope | None], index: int, state) -> tn.ScheduleTreeScope:
    """Lazily create the ElseScope of the implicit fall-through path, so merge
    copies for the not-taken case have a home."""
    scope = tn.ElseScope(children=[])
    state.emitter.emit(scope)
    branch_scopes[index] = scope
    return scope
