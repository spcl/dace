# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the states of a program.

:func:`merge_states` makes one state of two that always run one after the other.
"""

from dace import SDFGState, data
from dace.sdfg import nodes
from dace.transformation.refusal import Refusal
from dace.transformation.safe.composition import transactional


def accesses_by_container(state: SDFGState) -> dict[str, list[nodes.AccessNode]]:
    """
    Groups the access nodes of a state by the container they stand for. A member of a structure counts for the
    structure.

    :param state: The state.
    :return: The access nodes of every container that the state uses.
    """
    result: dict[str, list[nodes.AccessNode]] = {}
    for node in state.data_nodes():
        result.setdefault(node.data.split(".")[0], []).append(node)
    return result


def has_side_effects(state: SDFGState) -> bool:
    """
    Tells whether running a state may do more than write its containers.

    :param state: The state.
    :return: True if a node of the state may have side effects.
    """
    return any(isinstance(node, nodes.CodeNode) and node.has_side_effects(state.sdfg) for node in state.nodes())


@transactional
def merge_states(first: SDFGState, second: SDFGState) -> bool | Refusal:
    """
    Makes one state of two states that always run one after the other. The first state takes over the content and
    the outgoing edges of the second.

    In one state, two nodes run in a fixed order only if data flows from one to the other. The states are merged
    only where the order between them is either kept by such a flow or does not matter:

    * a container that both states only read needs no order;
    * a container that the first state writes through its only access node of it, and that the second state reads
      through its only access node of it, both outside of any scope: the two access nodes become one, so every
      reader of the second state comes after every writer of the first;
    * every other container that both states use is a reason to refuse.

    :param first: The state that runs first.
    :param second: The state that runs second.
    :return: True, or the reason for which the states cannot be merged.
    """
    graph = first.parent_graph
    if first is second or second.parent_graph is not graph:
        return Refusal("The two states are not different states of one control flow region", first, second)
    between = graph.edges_between(first, second)
    if len(between) != 1 or graph.out_degree(first) != 1 or graph.in_degree(second) != 1:
        return Refusal("The second state is not the only state after the first, reached by one edge", first, second)
    edge = between[0]
    if not edge.data.is_unconditional():
        return Refusal("The edge between the states has a condition", edge.data)
    if edge.data.assignments:
        return Refusal("The edge between the states assigns symbols", edge.data)
    if has_side_effects(first) and has_side_effects(second):
        return Refusal("Both states have nodes with side effects, which one state would not keep in order")

    sdfg = first.sdfg
    first_accesses = accesses_by_container(first)
    second_accesses = accesses_by_container(second)
    for name in sorted(set(first_accesses) | set(second_accesses)):
        if isinstance(sdfg.arrays[name], (data.View, data.Reference)):
            return Refusal("A state uses a view or a reference, which may share memory with a container", name)

    identified: list[tuple[nodes.AccessNode, nodes.AccessNode]] = []
    for name in sorted(set(first_accesses) & set(second_accesses)):
        first_nodes = first_accesses[name]
        second_nodes = second_accesses[name]
        written_first = any(first.in_degree(node) > 0 for node in first_nodes)
        written_second = any(second.in_degree(node) > 0 for node in second_nodes)
        if not written_first and not written_second:
            continue
        if written_second:
            return Refusal("The second state writes a container that the first state uses", name)
        if len(first_nodes) != 1 or len(second_nodes) != 1:
            return Refusal(
                "A container that the first state writes and the second reads has several access nodes in a state",
                name,
            )
        first_node, second_node = first_nodes[0], second_nodes[0]
        if first_node.data != name or second_node.data != name:
            return Refusal("The states share a member of a structure that the first state writes", name)
        if first.entry_node(first_node) is not None or second.entry_node(second_node) is not None:
            return Refusal("A container that the first state writes and the second reads is used in a scope", name)
        identified.append((first_node, second_node))

    for node in second.nodes():
        if isinstance(node, nodes.NestedSDFG):
            node.sdfg.parent = first
        first.add_node(node)
    for moved in second.edges():
        first.add_edge(moved.src, moved.src_conn, moved.dst, moved.dst_conn, moved.data)
    for first_node, second_node in identified:
        for moved in first.out_edges(second_node):
            first.remove_edge(moved)
            first.add_edge(first_node, moved.src_conn, moved.dst, moved.dst_conn, moved.data)
        first.remove_node(second_node)

    for leaving in graph.out_edges(second):
        graph.add_edge(first, leaving.dst, leaving.data)
    graph.remove_node(second)
    return True
