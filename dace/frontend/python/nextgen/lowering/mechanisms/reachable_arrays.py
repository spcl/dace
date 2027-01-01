# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The memory that Python callbacks access, apart from their arguments.

The functions that a callback calls can access arrays that are visible outside of the program, for example as attributes
of an object. Preprocessing finds these arrays in the source code of the functions. If this is not possible, the callback
may access all of them.

Functions can also keep arrays that they received in an earlier call, and an exception in a callback ends the program, so
that the caller sees the contents of all arrays at this point. For these reasons, every callback accesses all arrays that
are visible outside of the program or that any callback receives, unless the configuration entry
``frontend.conservative_callbacks`` is disabled.
"""

from typing import Any

import numpy

from dace import data, dtypes
from dace.frontend.python.common import SDFGClosure
from dace.sdfg import SDFG
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def connect_accessed_arrays(
    root: tn.ScheduleTreeRoot,
    accesses: list[tuple[tn.PythonCallbackNode, list[tuple[Any, ...] | None]]],
    closure: SDFGClosure,
    identities: dict[int, str],
) -> None:
    """
    Marks the arrays that the functions in callbacks access as accessed by the callbacks.

    :param root: The complete schedule tree, which is modified in place.
    :param accesses: Callbacks and the arrays that their functions access, or None if a function may access any array.
    :param closure: The closure of the program, which contains the arrays.
    :param identities: The names of containers by the ``id`` of the array.
    """
    if not accesses:
        return
    arrays: list[tuple[str, Any]] = []
    for name, (_, _, evaluate, _) in closure.closure_arrays.items():
        value = evaluate()
        container = identities.get(id(value), name)
        if container in root.containers and type(root.containers[container]) is data.Array:
            arrays.append((container, value))
    visible = _visible_arrays(root)
    for node, functions in accesses:
        for used in functions:
            if used is None:
                names = visible
            else:
                names = [name for name, array in arrays if any(_may_share_memory(array, each) for each in used)]
            node.reachable_arrays += [name for name in names if name not in node.reachable_arrays]


def _may_share_memory(first: Any, second: Any) -> bool:
    if first is second:
        return True
    if isinstance(first, numpy.ndarray) and isinstance(second, numpy.ndarray):
        return numpy.may_share_memory(first, second)
    return False


def _visible_arrays(root: tn.ScheduleTreeRoot) -> list[str]:
    """The arrays that exist outside of the program."""
    return [
        name
        for name, descriptor in root.containers.items()
        if type(descriptor) is data.Array and not descriptor.transient and not name.startswith("__return")
    ]


def connect_reachable_arrays(root: tn.ScheduleTreeRoot) -> None:
    """
    Marks every array that is an argument or a global of the program, and every array that is passed to or created by
    any callback, as accessed by all callbacks of the program.

    :param root: The complete schedule tree, which is modified in place.
    """
    viewed: dict[str, str] = {}
    defined: set[str] = set()  # Symbols that the program computes
    #: Callbacks and calls of nested SDFGs that contain callbacks, with their arguments and the scopes around them
    callbacks: list[tuple[tn.PythonCallbackNode | tn.SDFGCallNode, list[str], list[tn.DataflowScope]]] = []
    for node in root.preorder_traversal():
        if isinstance(node, tn.ViewNode):
            viewed[node.target] = node.source
        elif isinstance(node, tn.AssignNode):
            defined.add(node.name)
        elif isinstance(node, tn.PythonCallbackNode):
            callbacks.append((node, node.input_names + node.output_names, _dataflow_scopes(node)))
        elif isinstance(node, tn.SDFGCallNode) and _has_callbacks(node.sdfg):
            arguments = [name for name in node.call.arguments.values() if name in root.containers]
            callbacks.append((node, arguments, _dataflow_scopes(node)))

    visible = _visible_arrays(root)
    # Local arrays exist in the innermost map that contains all callbacks that use them
    scopes_of: dict[str, list[tn.DataflowScope]] = {}
    for node, names, scopes in callbacks:
        for name in names:
            while name in viewed:
                name = viewed[name]
            descriptor = root.containers[name] if name in root.containers else None
            if type(descriptor) is data.Array and descriptor.transient:
                scopes_of[name] = [a for a, b in zip(scopes_of.get(name, scopes), scopes) if a is b]

    seen: set[str] = set()
    for node, names, scopes in callbacks:
        # The first callback that an array belongs to cannot access its contents before it creates them
        created = set() if isinstance(node, tn.SDFGCallNode) or _in_loop(node) else set(node.output_names)
        created -= seen.union(node.input_names if created else ())
        seen.update(names)
        if isinstance(node, tn.SDFGCallNode):
            continue  # Its own callbacks were connected when it was parsed
        for name, needed in scopes_of.items():
            # The size of an array may be computed after this callback
            is_allocated = name in seen or not defined & {str(s) for s in root.containers[name].free_symbols}
            if (
                is_allocated
                and name not in created
                and all(any(scope is other for other in scopes) for scope in needed)
            ):
                node.reachable_arrays.append(name)
        node.reachable_arrays = list(dict.fromkeys(node.reachable_arrays + visible))


def _has_callbacks(sdfg: SDFG) -> bool:
    return any(
        isinstance(symbol_type, dtypes.callback)
        for each in sdfg.all_sdfgs_recursive()
        for symbol_type in each.symbols.values()
    )


def _in_loop(node: tn.ScheduleTreeNode) -> bool:
    scope = node.parent
    while scope is not None and not isinstance(scope, tn.LoopScope):
        scope = scope.parent
    return scope is not None


def _dataflow_scopes(node: tn.ScheduleTreeNode) -> list[tn.DataflowScope]:
    """The maps and consume scopes around a node, from the outermost to the innermost."""
    result: list[tn.DataflowScope] = []
    scope = node.parent
    while scope is not None:
        if isinstance(scope, tn.DataflowScope):
            result.insert(0, scope)
        scope = scope.parent
    return result
