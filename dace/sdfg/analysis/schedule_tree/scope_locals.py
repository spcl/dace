# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Analysis of the data containers that belong to a single iteration of a dataflow scope in a schedule tree."""

import os
from collections import defaultdict

from dace import data
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _own_accesses(node: tn.ScheduleTreeNode) -> tuple[set[str], set[str]]:
    """Returns the containers that a node itself reads and writes, i.e., without the accesses of its children."""
    if isinstance(node, (tn.IfScope, tn.ElifScope)):
        return node.condition.get_free_symbols(), set()
    if isinstance(node, tn.LoopScope):
        statements = (node.loop.loop_condition, node.loop.init_statement, node.loop.update_statement)
        return set().union(*(code.get_free_symbols() for code in statements if code is not None)), set()
    if isinstance(node, tn.ScheduleTreeScope):
        return set(), set()
    reads = {memlet.data for memlet in node.input_memlets()}
    writes = {memlet.data for memlet in node.output_memlets()}
    if isinstance(node, (tn.ViewNode, tn.RefSetNode)):
        # The name is bound to other storage, which its users access
        writes.add(node.target)
        if isinstance(node, tn.ViewNode):
            reads.add(node.source)
    return reads, writes


def scope_local_containers(stree: tn.ScheduleTreeRoot) -> dict[int, set[str]]:
    """
    Finds the transients that carry no value into or out of an iteration of a dataflow scope, i.e., each iteration
    needs its own instance.

    A transient is local to a scope if it is only accessed within the scope and written before it is read there. A
    scalar may also be local to several scopes that all use it this way, e.g., a temporary variable with the same name
    in the bodies of two maps.

    :param stree: The schedule tree to analyze.
    :return: A mapping from ``id(scope)`` to the names of its local containers. Containers that are local to a scope are
             also local to the dataflow scopes around it.
    """
    # Accessing scopes of every container, by outermost scope: (common path of dataflow scopes, is first access a write)
    accesses: dict[str, dict[int | None, tuple[tuple[int, ...], bool]]] = defaultdict(dict)

    def visit(node: tn.ScheduleTreeNode, path: tuple[int, ...]) -> None:
        reads, writes = _own_accesses(node)
        outermost = path[0] if path else None
        for name in reads | writes:
            if outermost in accesses[name]:
                common, is_written_first = accesses[name][outermost]
                accesses[name][outermost] = (tuple(os.path.commonprefix([common, path])), is_written_first)
            else:
                accesses[name][outermost] = (path, name not in reads)
        if isinstance(node, tn.ScheduleTreeScope):
            inner_path = (*path, id(node)) if isinstance(node, tn.DataflowScope) else path
            for child in node.children:
                visit(child, inner_path)

    visit(stree, ())

    result: dict[int, set[str]] = defaultdict(set)
    for name, by_scope in accesses.items():
        descriptor = stree.containers.get(name)
        if descriptor is None or not descriptor.transient or isinstance(descriptor, (data.View, data.Reference)):
            continue
        if None in by_scope or not all(is_written_first for _, is_written_first in by_scope.values()):
            continue
        if len(by_scope) > 1 and not isinstance(descriptor, data.Scalar):
            continue
        for common, _ in by_scope.values():
            for scope in common:
                result[scope].add(name)
    return result
