# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Records which dataflow scope (e.g., map) allocates each transient, i.e., in which scope every iteration has its own copy.

A Python variable that is created in the body of a map belongs to one iteration. As containers do not tell where they were
created, the conversion to an SDFG cannot know this: an array that is only partially written in the body, for example,
looks the same as one whose contents come from outside. Thus, the tree contains an
:class:`~dace.sdfg.analysis.schedule_tree.treenodes.AllocNode` at the beginning of the body.
"""

import os
from collections import defaultdict
from collections.abc import Iterator, Mapping
from typing import NamedTuple

from dace import data
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import names_read, names_written


class _Access(NamedTuple):
    """An access of a container by a node."""

    scopes: tuple[tn.DataflowScope, ...]  #: The dataflow scopes around the node, starting with the outermost
    is_read: bool


def insert_allocations(root: tn.ScheduleTreeRoot, created_in: Mapping[str, tn.DataflowScope]) -> None:
    """
    Inserts an allocation at the beginning of every dataflow scope whose iterations have their own copy of a transient.
    The other transients are created once, when the program starts.

    :param root: The complete schedule tree, modified in place.
    :param created_in: The innermost dataflow scope in which each container was created, if any.
    """
    accesses: dict[str, list[_Access]] = defaultdict(list)
    transients = {
        name
        for name, descriptor in root.containers.items()
        if descriptor.transient and not isinstance(descriptor, (data.View, data.Reference))
    }
    has_dataflow_scopes = False
    pending: list[tuple[tn.ScheduleTreeNode, tuple[tn.DataflowScope, ...]]] = [(root, ())]
    while pending:
        node, scopes = pending.pop()
        read = names_read(node) & transients
        for name in read | (names_written(node) & transients):
            accesses[name].append(_Access(scopes, name in read))
        if isinstance(node, tn.ScheduleTreeScope):
            if isinstance(node, tn.DataflowScope):
                scopes = (*scopes, node)
                has_dataflow_scopes = True
            pending.extend((child, scopes) for child in reversed(node.children))
    if not has_dataflow_scopes:
        return

    names_by_scope: dict[int, tuple[tn.DataflowScope, list[str]]] = {}
    for name in root.containers:
        if name in accesses:
            is_scalar = isinstance(root.containers[name], data.Scalar)
            for scope in _allocating_scopes(accesses[name], 0, created_in.get(name), is_scalar):
                names_by_scope.setdefault(id(scope), (scope, []))[1].append(name)
    for scope, names in names_by_scope.values():
        allocations = [tn.AllocNode(target=name) for name in names]
        for allocation in allocations:
            allocation.parent = scope
        scope.children[:0] = allocations


def _allocating_scopes(
    accesses: list[_Access], depth: int, created_in: tn.DataflowScope | None, is_scalar: bool
) -> Iterator[tn.DataflowScope]:
    """
    Finds the innermost scopes whose iterations do not exchange values through a container. An iteration does not need
    values from outside of it if it creates the container, or if its first access is a write.

    :param accesses: Accesses of the container in the order of the program, which share their first ``depth`` scopes.
    :param depth: The number of scopes that are known to surround the allocation.
    :param created_in: The scope that creates the container, if any.
    :param is_scalar: Whether several scopes can have their own copies, as one write defines all of the contents. This is
                      the case for a variable that several maps use for their temporary values.
    """
    common = os.path.commonprefix([[id(scope) for scope in access.scopes] for access in accesses])
    if created_in is not None and id(created_in) in common:
        depth = max(depth, common.index(id(created_in)) + 1)
    if not accesses[0].is_read:
        depth = len(common)

    groups: dict[int, list[_Access]] = defaultdict(list)
    for access in accesses:
        if len(access.scopes) == depth:
            break  # Used directly in the scope
        groups[id(access.scopes[depth])].append(access)
    else:
        if is_scalar and len(groups) > 1 and not any(group[0].is_read for group in groups.values()):
            for group in groups.values():
                yield from _allocating_scopes(group, depth + 1, created_in, is_scalar)
            return
    if depth > 0:
        yield accesses[0].scopes[depth - 1]
