# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the states of a program.

:func:`merge_states` makes one state of two that always run one after the other.
"""

import networkx

from dace import SDFGState, data
from dace.sdfg import graph as gr
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation.refusal import Refusal
from dace.transformation.safe.composition import transactional


def accesses_by_container(state: SDFGState) -> dict[str, list[nodes.AccessNode]]:
    """
    Groups the access nodes of a state by the container they stand for. A member of a structure counts for the
    structure. A view is not a container: what is read or written through it is read from or written to the
    container that its access node is connected to.

    :param state: The state.
    :return: The access nodes of every container that the state uses.
    """
    result: dict[str, list[nodes.AccessNode]] = {}
    for node in state.data_nodes():
        if isinstance(state.sdfg.arrays[node.data.split(".")[0]], data.View):
            continue
        result.setdefault(node.data.split(".")[0], []).append(node)
    return result


def is_view_node(state: SDFGState, node: nodes.Node) -> bool:
    """
    Tells whether a node is an access node of a view.

    :param state: The state that contains the node.
    :param node: The node.
    :return: True for an access node whose descriptor is a view.
    """
    return isinstance(node, nodes.AccessNode) and isinstance(state.sdfg.arrays[node.data.split(".")[0]], data.View)


def views_by_name(state: SDFGState) -> dict[str, set[tuple[str, str, bool]]] | Refusal:
    """
    Describes what every view of a state stands for: the data that its access node is connected to, the memlet of
    that connection, and whether the viewed data is on the input side.

    :param state: The state.
    :return: The descriptions of every view name, or the reason for which a view of the state is not understood.
    """
    result: dict[str, set[tuple[str, str, bool]]] = {}
    for node in state.data_nodes():
        if not is_view_node(state, node):
            continue
        edge = sdutil.get_view_edge(state, node)
        if edge is None:
            return Refusal("A view does not say which data it is a view of", node)
        path = state.memlet_path(edge)
        viewed = path[0].src if edge.dst is node else path[-1].dst
        if not isinstance(viewed, nodes.AccessNode):
            return Refusal("A view is not connected to an access node", node)
        if state.entry_node(node) is None and viewed is not (edge.src if edge.dst is node else edge.dst):
            return Refusal("A view outside of scopes is not directly connected to the data it views", node)
        result.setdefault(node.data, set()).add((viewed.data, str(edge.data), edge.dst is node))
    return result


def has_side_effects(state: SDFGState) -> bool:
    """
    Tells whether running a state may do more than write its containers.

    :param state: The state.
    :return: True if a node of the state may have side effects.
    """
    return any(isinstance(node, nodes.CodeNode) and node.has_side_effects(state.sdfg) for node in state.nodes())


def end_of_read(state: SDFGState, edge: gr.MultiConnectorEdge) -> nodes.Node:
    """
    Returns the node of a state after which a read is over: everything that comes after this node runs after the
    elements were read.

    :param state: The state.
    :param edge: An edge that leaves an access node at the top level of the state.
    :return: The node that reads, or the exit node of the scope that reads.
    """
    if isinstance(edge.dst, nodes.EntryNode):
        return state.exit_node(edge.dst)
    return edge.dst


def start_of_write(state: SDFGState, edge: gr.MultiConnectorEdge) -> nodes.Node:
    """
    Returns the node of a state before which a write has not begun: everything that comes before this node runs
    before an element is written.

    :param state: The state.
    :param edge: An edge that enters an access node at the top level of the state.
    :return: The node that writes, or the entry node of the scope that writes.
    """
    if isinstance(edge.src, nodes.ExitNode):
        return state.entry_node(edge.src)
    return edge.src


def read_ends(state: SDFGState, node: nodes.AccessNode) -> list[nodes.Node]:
    """
    Returns the nodes after which the reads from an access node are over. A view that is connected to the node reads
    nothing by itself: the reads are those of the nodes that read from the view.

    :param state: The state.
    :param node: An access node at the top level of the state.
    :return: One node for every read.
    """
    result: list[nodes.Node] = []
    for edge in state.out_edges(node):
        if is_view_node(state, edge.dst) and sdutil.get_view_edge(state, edge.dst) is edge:
            result.extend(read_ends(state, edge.dst))
        else:
            result.append(end_of_read(state, edge))
    return result


def write_starts(state: SDFGState, node: nodes.AccessNode) -> list[nodes.Node]:
    """
    Returns the nodes before which the writes to an access node have not begun. A view that is connected to the node
    writes nothing by itself: the writes are those of the nodes that write to the view.

    :param state: The state.
    :param node: An access node at the top level of the state.
    :return: One node for every write.
    """
    result: list[nodes.Node] = []
    for edge in state.in_edges(node):
        if is_view_node(state, edge.src) and sdutil.get_view_edge(state, edge.src) is edge:
            result.extend(write_starts(state, edge.src))
        else:
            result.append(start_of_write(state, edge))
    return result


class Accesses:
    """
    The reads and writes of one container in one state, each as the node at which it starts and the node after which
    it is over. A read starts at its access node; a write is over at its access node. Reads and writes through views
    of the container are included.

    :param state: The state.
    :param access_nodes: The access nodes of the container, at the top level of the state.
    """

    def __init__(self, state: SDFGState, access_nodes: list[nodes.AccessNode]) -> None:
        self.read_starts: list[nodes.Node] = []
        self.read_ends: list[nodes.Node] = []
        self.write_starts: list[nodes.Node] = []
        self.write_ends: list[nodes.Node] = []
        for node in access_nodes:
            for end in read_ends(state, node):
                self.read_starts.append(node)
                self.read_ends.append(end)
            for begin in write_starts(state, node):
                self.write_starts.append(begin)
                self.write_ends.append(node)


def last_access_node(state: SDFGState, access_nodes: list[nodes.AccessNode]) -> nodes.AccessNode | None:
    """
    Finds the access node that comes after all other given access nodes of a state.

    :param state: The state.
    :param access_nodes: Access nodes of one container.
    :return: The node that every other node has a path to, or None if there is no such node.
    """
    for candidate in access_nodes:
        if all(other is candidate or networkx.has_path(state.nx, other, candidate) for other in access_nodes):
            return candidate
    return None


@transactional
def merge_states(first: SDFGState, second: SDFGState) -> bool | Refusal:
    """
    Makes one state of two states that always run one after the other. The first state takes over the content and
    the outgoing edges of the second.

    In one state, a node runs before another only if there is a path from the one to the other. Two states run one
    after the other as a whole. The merged state must therefore keep, by its paths, the order of every pair of uses
    of a container of which one is in the first state, the other in the second, and at least one is a write:

    * every use of a container in the first state is over before a write of it from the second state starts;
    * every write of a container in the first state is over before a read of it from the second state starts.

    To this end, the access nodes from which the second state only reads a container become one with the last
    access node of that container in the first state, so that these reads come after everything that leads to that
    node. All other paths are the ones that the dataflow of the two states has anyway, for example from a value
    that the first state computes to the place where the second state stores it. The order is checked on the merged
    state, and the merge is undone if a pair is not ordered. Subsets are not compared: uses of different elements
    of a container count as uses of the same data.

    A view is another name for the data that its access node is connected to. A use through a view is a use of that
    data, which starts or ends at the node that uses the view. A view name that both states use must stand for the
    same data in both.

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
    first_views = views_by_name(first)
    if isinstance(first_views, Refusal):
        return first_views
    second_views = views_by_name(second)
    if isinstance(second_views, Refusal):
        return second_views
    for name in sorted(set(first_views) & set(second_views)):
        if first_views[name] != second_views[name] or len(first_views[name]) != 1:
            return Refusal("A view of one name stands for different data in the two states", name)
    for name in sorted(set(first_accesses) | set(second_accesses)):
        descriptor = sdfg.arrays[name]
        if isinstance(descriptor, data.Reference):
            return Refusal("A state uses a reference, which may share memory with a container", name)
        if isinstance(descriptor, data.Array) and descriptor.may_alias:
            return Refusal("A state uses a container that may share its memory with another container", name)

    # The uses of the containers that need an order, and the access nodes that become one.
    ordered: dict[str, tuple[Accesses, Accesses]] = {}
    identified: dict[nodes.AccessNode, nodes.AccessNode] = {}
    for name in sorted(set(first_accesses) & set(second_accesses)):
        first_nodes = first_accesses[name]
        second_nodes = second_accesses[name]
        written_first = any(first.in_degree(node) > 0 for node in first_nodes)
        written_second = any(second.in_degree(node) > 0 for node in second_nodes)
        if not written_first and not written_second:
            continue
        if any(node.data != name for node in first_nodes + second_nodes):
            return Refusal("The states share a member of a structure that one of them writes", name)
        if any(first.entry_node(node) is not None for node in first_nodes) or any(
            second.entry_node(node) is not None for node in second_nodes
        ):
            return Refusal("A container that both states use and one of them writes is used in a scope", name)
        ordered[name] = (Accesses(first, first_nodes), Accesses(second, second_nodes))
        last = last_access_node(first, first_nodes)
        if last is not None:
            for node in second_nodes:
                if second.in_degree(node) == 0:
                    identified[node] = last

    for node in second.nodes():
        if isinstance(node, nodes.NestedSDFG):
            node.sdfg.parent = first
        first.add_node(node)
    for moved in second.edges():
        first.add_edge(moved.src, moved.src_conn, moved.dst, moved.dst_conn, moved.data)
    for second_node, first_node in identified.items():
        for moved in first.out_edges(second_node):
            first.remove_edge(moved)
            first.add_edge(first_node, moved.src_conn, moved.dst, moved.dst_conn, moved.data)
        first.remove_node(second_node)
    for leaving in graph.out_edges(second):
        graph.add_edge(first, leaving.dst, leaving.data)
    graph.remove_node(second)

    reached: dict[nodes.Node, set[nodes.Node]] = {}

    def unordered(ends: list[nodes.Node], starts: list[nodes.Node]) -> tuple[nodes.Node, nodes.Node] | None:
        """Finds a use that is not over, by the paths of the merged state, before another one starts."""
        for end in ends:
            if end not in reached:
                reached[end] = networkx.descendants(first.nx, end) | {end}
            for begin in starts:
                if identified.get(begin, begin) not in reached[end]:
                    return end, begin
        return None

    for name, (before, after) in ordered.items():
        pair = unordered(before.read_ends + before.write_ends, after.write_starts)
        if pair is not None:
            return Refusal(
                "A use of a container in the first state is not ordered before a write of the second", name, *pair
            )
        pair = unordered(before.write_ends, after.read_starts)
        if pair is not None:
            return Refusal(
                "A write of a container in the first state is not ordered before a read of the second", name, *pair
            )
    return True
