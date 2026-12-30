# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Removes checks around compiled code that cannot call the interpreter.

Preprocessing adds checks around a call if it cannot find out which attributes the function assigns (see
:mod:`dace.frontend.python.rebound_values`). After lowering, it is known whether any Python code runs during the call.
"""

from typing import Any

from dace.frontend.python import rebound_values
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Why a check is a callback
REASON = "checks that a function call does not replace values that the program uses"


def remove_needless_checks(root: tn.ScheduleTreeRoot, callables: dict[str, Any]) -> None:
    """
    Removes the two parts of a check if no Python code can run between them.

    :param root: The schedule tree, modified in place.
    :param callables: The functions that callbacks call by name.
    """
    scopes = [node for node in root.preorder_traversal() if isinstance(node, tn.ScheduleTreeScope)]
    for scope in scopes:
        _remove_in_scope(scope, root, callables)


def _remove_in_scope(scope: tn.ScheduleTreeScope, root: tn.ScheduleTreeRoot, callables: dict[str, Any]) -> None:
    # The checks that start in this scope, without other Python code since then
    started: dict[int, tuple[tn.PythonCallbackNode, Any]] = {}
    removed: list[tuple[tn.PythonCallbackNode, Any]] = []
    for node in scope.children:
        if not isinstance(node, tn.PythonCallbackNode):
            # Only Python code can assign an attribute or global variable, and such nodes have side effects
            if node.has_side_effects(root):
                started.clear()
            continue
        for statement in node.code.code:
            function = rebound_values.called_function(statement, callables)
            guard = rebound_values.guard_of(function)
            if guard is None:
                started.clear()
            elif rebound_values.is_start_of_check(function):
                started[id(guard)] = node, statement
            elif id(guard) in started:
                removed += [started.pop(id(guard)), (node, statement)]

    for node, statement in removed:
        remaining = [each for each in node.code.code if each is not statement]
        if remaining:
            node.code = CodeBlock(remaining)
            is_check = (rebound_values.guard_of(rebound_values.called_function(each, callables)) for each in remaining)
            if not any(is_check):
                reasons = node.reason.split("; ")
                node.reason = "; ".join(each for each in reasons if each != f"[rebound-value] {REASON}")
        else:
            scope.children = [each for each in scope.children if each is not node]
            root.callback_mapping.pop(node.outlined_function_name, None)
