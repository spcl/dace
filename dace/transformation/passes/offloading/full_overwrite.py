# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Checks whether a state overwrites a whole container. The old contents then need no copy."""

import sympy

from dace import data, subsets, symbolic
from dace.sdfg import SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge


def overwrites_all_elements(state: SDFGState, node: nodes.AccessNode) -> bool:
    """
    Checks whether a single write sets all elements of a container. Follows writes through views.

    :param state: The state that contains the access node.
    :param node: The access node of the written container.
    :return: True if one of the writes surely sets all elements, else False.
    """
    full_subset = subsets.Range.from_array(node.desc(state.sdfg))
    for edge in state.in_edges(node):
        if edge.data.is_empty() or edge.data.get_dst_subset(edge, state) != full_subset:
            continue
        writes = list(state.memlet_tree(edge))
        if sum(not isinstance(write.src, nodes.ExitNode) for write in writes) != 1:
            continue  # several writes may leave a gap between them
        for write in writes:
            if write.data.dynamic or write.data.wcr is not None:
                break
            if isinstance(write.src, (nodes.NestedSDFG, nodes.LibraryNode)):
                break  # it may write less than its memlet says
            if isinstance(write.src, (nodes.Tasklet, nodes.AccessNode)) and not writes_without_gaps(state, write, node):
                break
            volume, size = write.data.volume, write.data.get_dst_subset(write, state).num_elements()
            if volume / size != sympy.floor(volume / size):
                break
            if isinstance(write.src, nodes.AccessNode) and isinstance(write.src.desc(state.sdfg), data.View):
                # The memlet only describes the elements of the view. The writes to the view must cover it too.
                view_edge = sdutil.get_view_edge(state, write.src)
                writes_view = view_edge is not None and view_edge.src is write.src
                if writes_view and not overwrites_all_elements(state, write.src):
                    break
        else:
            return True
    return False


def writes_without_gaps(state: SDFGState, write: MultiConnectorEdge, target: nodes.AccessNode) -> bool:
    """Checks that the maps around ``write`` skip no element of ``target``. Each index uses at most one map parameter,
    and each parameter moves at most one index. No step is longer than what one iteration writes.
    A parameter that moves no index needs at least one iteration."""
    scopes = state.scope_dict()
    steps: dict[str, symbolic.SymbolicType] = {}
    iterations: dict[str, symbolic.SymbolicType] = {}
    scope = scopes[write.src]
    while scope is not scopes[target]:
        steps.update({param: step for param, (_, _, step) in zip(scope.map.params, scope.map.range.ndrange())})
        iterations.update(zip(scope.map.params, scope.map.range.size()))
        scope = scopes[scope]
    moved: list[str] = []
    written = write.data.get_dst_subset(write, state)
    if written is None:
        return False
    for (begin, _, stride), length in zip(written.ndrange(), written.size()):
        if stride != 1:
            return False
        begin = symbolic.pystr_to_symbolic(begin)
        used = [symbol for symbol in begin.free_symbols if str(symbol) in steps]
        if len(used) > 1:
            return False
        if used:
            slope = sympy.diff(begin, used[0])
            if slope.has(used[0]) or (abs(slope * steps[str(used[0])]) <= length) != True:
                return False
            moved.append(str(used[0]))
    if any((count > 0) != True for param, count in iterations.items() if param not in moved):
        return False
    return len(set(moved)) == len(moved)
