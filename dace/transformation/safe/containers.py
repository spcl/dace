# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the containers of a program and to the access nodes that stand for them.

* :func:`remove_unused_container` takes a transient out of an SDFG, if no place of the SDFG refers to it;
* :func:`merge_read_access_nodes` and :func:`split_read_access_node` change how many access nodes stand for a
  container that a state reads.
"""

from collections.abc import Sequence

from dace import SDFG, SDFGState
from dace.sdfg import graph, nodes
from dace.transformation.refusal import Refusal
from dace.transformation.safe import occurrences
from dace.transformation.safe.composition import transactional


@transactional
def remove_unused_container(sdfg: SDFG, name: str) -> bool | Refusal:
    """
    Removes a transient container that the SDFG does not use.

    A container is used wherever its name occurs: in access nodes and memlets, in the conditions and assignments of
    interstate edges, in the statements of loops and conditional blocks, in the shapes of other descriptors, and in
    code. In code that is not Python, a word that is spelled like the container counts as a use.

    :param sdfg: The SDFG.
    :param name: The name of the container.
    :return: True, or the reason for which the container stays.
    """
    if name not in sdfg.arrays:
        return Refusal("The SDFG has no container of this name", name)
    if not sdfg.arrays[name].transient:
        return Refusal("The container is part of the interface of the SDFG", name)
    members = sorted(other for other in sdfg.arrays if other.startswith(name + "."))
    if members:
        return Refusal("The container has members with descriptors of their own", name, members)
    found = occurrences.uses(sdfg, name)
    if found:
        return Refusal("The container is used", name, *found)
    sdfg.remove_data(name, validate=False)
    return True


def is_state_level_read(state: SDFGState, node: nodes.Node) -> bool:
    """
    Tells whether a node is an access node at the top level of a state that the state only reads from.

    :param state: The state that contains the node.
    :param node: The node.
    :return: True if the node is an access node outside of every scope and without incoming edges.
    """
    return isinstance(node, nodes.AccessNode) and state.in_degree(node) == 0 and state.entry_node(node) is None


@transactional
def merge_read_access_nodes(state: SDFGState, kept: nodes.AccessNode, merged: nodes.AccessNode) -> bool | Refusal:
    """
    Makes one access node of two that stand for the same container, where the state only reads from both.

    An access node without incoming edges does nothing by itself: it says where the data of its outgoing memlets
    comes from. Which nodes run before which others is the same with one such node as with two.

    :param state: The state that contains the two nodes.
    :param kept: The access node that takes over the outgoing edges.
    :param merged: The access node that is removed.
    :return: True, or the reason for which the nodes cannot be merged.
    """
    if kept is merged:
        return Refusal("The two access nodes are the same node", kept)
    for node in (kept, merged):
        if not is_state_level_read(state, node):
            return Refusal("The node is not an access node that the state only reads from, outside of any scope", node)
    if kept.data != merged.data:
        return Refusal("The two access nodes stand for different containers", kept, merged)
    for edge in state.out_edges(merged):
        state.remove_edge(edge)
        state.add_edge(kept, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
    state.remove_node(merged)
    return True


@transactional
def split_read_access_node(
    state: SDFGState, node: nodes.AccessNode, edges: Sequence[graph.MultiConnectorEdge]
) -> nodes.AccessNode | Refusal:
    """
    Gives some of the outgoing edges of an access node that the state only reads from an access node of their own.
    The reverse of :func:`merge_read_access_nodes`.

    :param state: The state that contains the node.
    :param node: The access node.
    :param edges: The outgoing edges of the node that move to the new access node.
    :return: The new access node, or the reason for which the node cannot be split.
    """
    if not is_state_level_read(state, node):
        return Refusal("The node is not an access node that the state only reads from, outside of any scope", node)
    outgoing = state.out_edges(node)
    for edge in edges:
        if not any(edge is candidate for candidate in outgoing):
            return Refusal("The edge does not leave the access node", edge, node)
    if len({id(edge) for edge in edges}) != len(edges):
        return Refusal("An edge is given twice", *edges)
    new_node = state.add_access(node.data)
    new_node.setzero = node.setzero
    for edge in edges:
        state.remove_edge(edge)
        state.add_edge(new_node, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
    return new_node
