# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Conservative assumptions about the memory that Python callbacks access (``frontend.conservative_callbacks``).

By default, a callback accesses the arrays that it uses by name. The functions that it calls can access more: arrays
that are visible outside of the program, and arrays that they received in an earlier call and kept.
"""

from dace import data
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def connect_reachable_arrays(root: tn.ScheduleTreeRoot) -> None:
    """
    Marks every array that is an argument or a global of the program, and every array that is passed to or created by
    any callback, as accessed by all callbacks of the program.

    :param root: The complete schedule tree, which is modified in place.
    """
    viewed: dict[str, str] = {}
    defined: set[str] = set()  # Symbols that the program computes
    callbacks: list[tuple[tn.PythonCallbackNode, list[tn.DataflowScope]]] = []
    for node in root.preorder_traversal():
        if isinstance(node, tn.ViewNode):
            viewed[node.target] = node.source
        elif isinstance(node, tn.AssignNode):
            defined.add(node.name)
        elif isinstance(node, tn.PythonCallbackNode):
            callbacks.append((node, _dataflow_scopes(node)))

    visible = [
        name
        for name, descriptor in root.containers.items()
        if type(descriptor) is data.Array and not descriptor.transient and not name.startswith("__return")
    ]
    # Local arrays exist in the innermost map that contains all callbacks that use them
    scopes_of: dict[str, list[tn.DataflowScope]] = {}
    for node, scopes in callbacks:
        for name in node.input_names + node.output_names:
            while name in viewed:
                name = viewed[name]
            descriptor = root.containers[name] if name in root.containers else None
            if type(descriptor) is data.Array and descriptor.transient:
                scopes_of[name] = [a for a, b in zip(scopes_of.get(name, scopes), scopes) if a is b]

    seen: set[str] = set()
    for node, scopes in callbacks:
        seen.update(node.input_names + node.output_names)
        for name, needed in scopes_of.items():
            # The size of an array may be computed after this callback
            is_allocated = name in seen or not defined & {str(s) for s in root.containers[name].free_symbols}
            if is_allocated and all(any(scope is other for other in scopes) for scope in needed):
                node.reachable_arrays.append(name)
        node.reachable_arrays += visible


def _dataflow_scopes(node: tn.ScheduleTreeNode) -> list[tn.DataflowScope]:
    """The maps and consume scopes around a node, from the outermost to the innermost."""
    result: list[tn.DataflowScope] = []
    scope = node.parent
    while scope is not None:
        if isinstance(scope, tn.DataflowScope):
            result.insert(0, scope)
        scope = scope.parent
    return result
