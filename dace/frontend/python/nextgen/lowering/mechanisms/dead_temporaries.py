# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Removes tasklets that compute a compile-time scalar that nothing reads.

Temporaries with a symbolic value are stored in a scalar, but subsets and loops can use the value directly
(``range(2 * N)``). Simplification would remove the remaining tasklets as well, but an analysis of the original SDFG
would count them as work.
"""

from typing import Any

from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import names_in_subtrees, names_read, names_written


def drop_unread_symbolic_temporaries(root: tn.ScheduleTreeRoot, symbolic_values: dict[str, Any]) -> None:
    """
    Removes the writes to compile-time scalars that no node reads.

    :param root: The schedule tree, modified in place.
    :param symbolic_values: The compile-time value of each container (``ProgramContext.symbolic_scalar_values``). Other
        containers are not removed.
    """
    candidates = {name for name in symbolic_values if name in root.containers}
    candidates -= set(root.arg_names)
    candidates = {name for name in candidates if root.containers[name].transient}
    if not candidates:
        return

    # Repeat, because a temporary may only be read by the computation of another unused one
    while candidates:
        read = names_in_subtrees([root], names_read)
        removed = set()
        for name in candidates - read:
            writers = _sole_writers(root, name)
            if writers is None:
                continue
            for scope, node in writers:
                scope.children.remove(node)
            del root.containers[name]
            removed.add(name)
        if not removed:
            return
        candidates -= removed


def _sole_writers(root: tn.ScheduleTreeRoot, name: str) -> list[tuple[tn.ScheduleTreeScope, tn.TaskletNode]] | None:
    """
    Finds the (parent scope, node) pairs that write a container, or returns None if one of the nodes has other effects.
    """
    writers = []
    for node in root.preorder_traversal():
        written = names_written(node)
        if name not in written:
            continue
        if not isinstance(node, tn.TaskletNode) or written != {name} or node.has_side_effects(root):
            return None
        if any(code.as_string for code in (node.node.code_global, node.node.code_init, node.node.code_exit)):
            return None
        writers.append((node.parent, node))
    return writers or None
