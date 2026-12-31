# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Whether a kernel overwrites a container completely, so that nothing needs its old contents."""

import sympy

from dace import data, subsets, symbolic
from dace.sdfg import SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge


def overwrites_all_elements(state: SDFGState, node: nodes.AccessNode) -> bool:
    """
    Checks whether a state overwrites a data container completely, such that its previous contents are not necessary.
    Writes through views are followed to the nodes that write the view.

    :param state: The state that contains the access node.
    :param node: The access node of the container that is written.
    :return: True if one of the writes to the access node sets all elements, or False if this is not certain.
    """
    full_subset = subsets.Range.from_array(node.desc(state.sdfg))
    for edge in state.in_edges(node):
        if edge.data.is_empty() or edge.data.get_dst_subset(edge, state) != full_subset:
            continue
        writes = list(state.memlet_tree(edge))
        if sum(not isinstance(write.src, nodes.ExitNode) for write in writes) != 1:
            continue  # the union of several writes may have a gap between them
        for write in writes:
            if write.data.dynamic or write.data.wcr is not None:
                break
            if isinstance(write.src, (nodes.NestedSDFG, nodes.LibraryNode)):
                break  # its memlet is what it may write, and it may keep old values
            if isinstance(write.src, (nodes.Tasklet, nodes.AccessNode)) and not writes_without_gaps(state, write, node):
                break
            volume, size = write.data.volume, write.data.get_dst_subset(write, state).num_elements()
            if volume / size != sympy.floor(volume / size):
                break
            if isinstance(write.src, nodes.AccessNode) and isinstance(write.src.desc(state.sdfg), data.View):
                # If the view is of the written container, the memlet only describes the viewed elements
                view_edge = sdutil.get_view_edge(state, write.src)
                writes_view = view_edge is not None and view_edge.src is write.src
                if writes_view and not overwrites_all_elements(state, write.src):
                    break
        else:
            return True
    return False


def writes_without_gaps(state: SDFGState, write: MultiConnectorEdge, target: nodes.AccessNode) -> bool:
    """The maps between ``write`` and ``target`` skip no element: each index follows one parameter at most, in steps no
    longer than what one iteration writes, and each parameter moves one index at most."""
    scopes = state.scope_dict()
    steps: dict[str, symbolic.SymbolicType] = {}
    scope = scopes[write.src]
    while scope is not scopes[target]:
        steps.update({param: step for param, (_, _, step) in zip(scope.map.params, scope.map.range.ndrange())})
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
    return len(set(moved)) == len(moved)
