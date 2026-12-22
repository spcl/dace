# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Removal of the tasklets that materialize a compile-time scalar nothing reads.

A temporary holding a symbolic value is both *recorded* and *materialized*: the
record lets a consumer's subset carry the arithmetic, while the scalar is there
for a consumer that reads the value back as data (see
:func:`~..rules.assign.lower_name_assignment` for why both). When every
consumer took the record instead -- ``range(2 * N)`` folds its bound
symbolically into the loop header -- what is left is a tasklet computing a
number no one looks at.

Simplification removes such a tasklet, but an SDFG is also analyzed and
compiled unsimplified, and there it counts as real work: the work/depth
analysis charged ``3 * N**2 + 1`` for a program that does ``3 * N**2``.
"""

from typing import Any

from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import names_in_subtrees, names_read, names_written


def drop_unread_symbolic_temporaries(root: tn.ScheduleTreeRoot, symbolic_values: dict[str, Any]) -> None:
    """
    Delete the materialization of every recorded compile-time scalar that no
    node in the tree reads.

    :param root: The lowered tree, modified in place.
    :param symbolic_values: The compile-time value recorded per container name
                            (``ProgramContext.symbolic_scalar_values``); only
                            these containers are considered, since only they
                            have a record a consumer could have used instead.
    """
    candidates = {name for name in symbolic_values if name in root.containers}
    candidates -= set(root.arg_names)
    candidates = {name for name in candidates if root.containers[name].transient}
    if not candidates:
        return

    # To a fixed point: one temporary is often read only by the materialization of
    # the next (``__unpack2`` holds the 1 that ``stride`` copies out of), so the
    # first pass sees it as read and the second, once that copy is gone, does not.
    # Stopping after one pass left a write to a container nothing else mentioned,
    # which code generation emitted where the container was not even in scope.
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
    The (scope, node) pairs writing ``name``, or None when removing them would
    not be safe.

    Only a tasklet that writes nothing else qualifies: anything with another
    output, or a node whose meaning is not "compute this value" (a callback, a
    library call, a nested SDFG call), has to stay.

    :param root: The lowered tree.
    :param name: The container to find the writers of.
    :return: A list of (parent scope, node) pairs, or None.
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
