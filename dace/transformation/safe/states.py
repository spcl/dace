# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the states of a program.

The unit of these changes is a *computation*: a group of nodes of a state that exchanges data with the rest of the
state only through containers (a tasklet, a library node, a nested SDFG or a whole scope, with the views it uses; or
a copy between two access nodes).

* :func:`move_to_prior_state` moves one computation of a state into the state that runs directly before it;
* :func:`remove_empty_state` takes a state without nodes out of its control flow region;
* :func:`merge_states` makes one state of two that always run one after the other, by moving every computation of
  the second state and removing what is left of it.

Order within a state
--------------------

In one state, a node runs before another only if there is a path from the one to the other. Two states run one
after the other as a whole. A computation that moves into the prior state must therefore be kept, by paths, after
every use in that state with which it conflicts: a use of a container that the computation writes, or a write of a
container that it reads. Subsets are not compared: uses of different elements of a container count as uses of the
same data. A view is another name for the data that its access node is connected to, so a use through a view is a
use of that data.
"""

import copy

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


class Computation:
    """
    A group of nodes of a state that exchanges data with the rest of the state only through containers.

    :param state: The state.
    :param members: The nodes of the group that are outside of scopes, and are not access nodes of containers: code
                    nodes, entry and exit nodes, access nodes of views.
    :param copies: The edges of the group that lead from one access node of a container directly to another. A group
                   has either members or one such edge.
    """

    def __init__(self, state: SDFGState, members: list[nodes.Node], copies: list[gr.MultiConnectorEdge]) -> None:
        self.state = state
        self.members = members
        self.copies = copies

    def all_nodes(self) -> list[nodes.Node]:
        """
        Returns every node of the computation, with the content of its scopes.

        :return: The nodes, each once.
        """
        result: dict[nodes.Node, None] = {}
        for node in self.members:
            result[node] = None
            if isinstance(node, nodes.EntryNode):
                for inner in self.state.scope_subgraph(node).nodes():
                    result[inner] = None
        return list(result)

    def reads(self) -> list[gr.MultiConnectorEdge]:
        """
        Returns the edges through which the computation reads from access nodes of containers.

        :return: The edges.
        """
        inside = set(self.all_nodes())
        edges = [edge for node in self.members for edge in self.state.in_edges(node) if edge.src not in inside]
        return edges + self.copies

    def writes(self) -> list[gr.MultiConnectorEdge]:
        """
        Returns the edges through which the computation writes to access nodes of containers.

        :return: The edges.
        """
        inside = set(self.all_nodes())
        edges = [edge for node in self.members for edge in self.state.out_edges(node) if edge.dst not in inside]
        return edges + self.copies

    def is_source(self) -> bool:
        """
        Tells whether nothing in the state has to run before the computation: every access node that it reads from is
        one that the state does not write to.

        :return: True if the computation may be the first to run in its state.
        """
        return all(self.state.in_degree(edge.src) == 0 for edge in self.reads())

    def __str__(self) -> str:
        return ", ".join(str(node) for node in self.members if not isinstance(node, nodes.ExitNode)) or ", ".join(
            f"{edge.src} -> {edge.dst}" for edge in self.copies
        )


def computations(state: SDFGState) -> list[Computation]:
    """
    Divides a state into its computations. Every node of the state that is not an access node of a container
    outside of scopes belongs to exactly one computation.

    :param state: The state.
    :return: The computations, in an order in which each comes after the computations it depends on, where the
             order of the nodes of the state allows to tell.
    """
    top_level = state.scope_children()[None]
    group: dict[nodes.Node, nodes.Node] = {}

    def representative(node: nodes.Node) -> nodes.Node:
        while group[node] is not node:
            group[node] = group[group[node]]
            node = group[node]
        return node

    for node in top_level:
        if not isinstance(node, nodes.AccessNode) or is_view_node(state, node):
            group[node] = node
            if isinstance(node, nodes.EntryNode):
                group[state.exit_node(node)] = node
    for node in list(group):
        if isinstance(node, nodes.EntryNode):
            continue
        for edge in state.out_edges(node):
            if edge.dst in group:
                group[representative(edge.dst)] = representative(node)

    members: dict[nodes.Node, list[nodes.Node]] = {}
    result: list[Computation] = []
    for node in sdutil.dfs_topological_sort(state):
        if node in group:
            members.setdefault(representative(node), []).append(node)
        elif node in top_level:
            # An access node of a container: the copies into it come before everything that reads from it
            result.extend(
                Computation(state, [], [edge])
                for edge in state.in_edges(node)
                if edge.src not in group and isinstance(edge.src, nodes.AccessNode)
            )
            continue
        if node in group and len(members[representative(node)]) == 1:
            result.append(Computation(state, members[representative(node)], []))
    return result


class StateUses:
    """
    What a state uses, as far as a computation that moves into it has to know.

    :param state: The state.
    """

    def __init__(self, state: SDFGState) -> None:
        self.state = state
        self.access_nodes = accesses_by_container(state)
        self.views = views_by_name(state)
        self.side_effects = has_side_effects(state)

    def add(self, added: list[nodes.Node]) -> None:
        """
        Takes note of nodes that were added to the state.

        :param added: The new nodes.
        """
        for node in added:
            if isinstance(node, nodes.AccessNode) and not is_view_node(self.state, node):
                self.access_nodes.setdefault(node.data.split(".")[0], []).append(node)
            elif isinstance(node, nodes.CodeNode) and node.has_side_effects(self.state.sdfg):
                self.side_effects = True


def prior_state(state: SDFGState) -> SDFGState | Refusal:
    """
    Finds the state that always runs directly before a state, with nothing in between.

    :param state: The state.
    :return: The prior state, or the reason for which there is none.
    """
    graph = state.parent_graph
    entering = graph.in_edges(state)
    if len(entering) != 1:
        return Refusal("The state is not reached by exactly one edge", state)
    edge = entering[0]
    first = edge.src
    if not isinstance(first, SDFGState) or first is state:
        return Refusal("The block before the state is not another state", state, first)
    if graph.out_degree(first) != 1:
        return Refusal("The state is not the only block after the one before it", first, state)
    if not edge.data.is_unconditional():
        return Refusal("The edge between the states has a condition", edge.data)
    if edge.data.assignments:
        return Refusal("The edge between the states assigns symbols", edge.data)
    return first


def container_refusal(state: SDFGState, name: str) -> Refusal | None:
    """
    Gives the reason for which the uses of a container cannot be told from its name.

    :param state: A state that uses the container.
    :param name: The name of the container.
    :return: The reason, or None.
    """
    descriptor = state.sdfg.arrays[name]
    if isinstance(descriptor, data.Reference):
        return Refusal("A state uses a reference, which may share memory with a container", name)
    if isinstance(descriptor, data.Array) and descriptor.may_alias:
        return Refusal("A state uses a container that may share its memory with another container", name)
    return None


@transactional
def move_to_prior_state(
    state: SDFGState, computation: Computation, prior_uses: StateUses | None = None
) -> bool | Refusal:
    """
    Moves a computation of a state into the state that always runs directly before it.

    In its own state, the computation must be one that nothing has to run before. In the prior state, it has to run
    after everything it conflicts with, which only paths ensure:

    * where the prior state writes a container that the computation reads, the computation reads from the access
      node that all other access nodes of the container in the prior state lead to;
    * every use, in the prior state, of a container that the computation writes must have a path to the
      computation. This is checked after the move, which is undone if a use has none.

    The access nodes of the computation move with it. One that the rest of its state still needs stays there, and
    the computation gets a new one.

    :param state: The state that contains the computation.
    :param computation: The computation, one of :func:`computations` of the state.
    :param prior_uses: What the prior state uses, if the caller keeps track of it over several moves; it is updated.
    :return: True, or the reason for which the computation stays.
    """
    first = prior_state(state)
    if isinstance(first, Refusal):
        return first
    if computation.state is not state:
        return Refusal("The computation is not part of the state", state)
    if not computation.is_source():
        return Refusal("The computation reads what another computation of its state writes", computation)
    uses = prior_uses if prior_uses is not None else StateUses(first)
    if isinstance(uses.views, Refusal):
        return uses.views

    moved = computation.all_nodes()
    if uses.side_effects and any(
        isinstance(node, nodes.CodeNode) and node.has_side_effects(state.sdfg) for node in moved
    ):
        return Refusal("The computation and the prior state have side effects, which one state would not keep in order")
    reads, writes = computation.reads(), computation.writes()
    read_nodes = list(dict.fromkeys(edge.src for edge in reads))
    written_nodes = list(dict.fromkeys(edge.dst for edge in writes))
    inner_containers = {
        node.data.split(".")[0]
        for node in moved
        if isinstance(node, nodes.AccessNode) and not is_view_node(state, node)
    }
    read_containers = {node.data.split(".")[0] for node in read_nodes}
    written_containers = {node.data.split(".")[0] for node in written_nodes}
    for name in sorted(set(uses.access_nodes) | read_containers | written_containers | inner_containers):
        refusal = container_refusal(state, name)
        if refusal is not None:
            return refusal

    # A view name of the computation must stand for the same data where the prior state uses the name
    for node in moved:
        if is_view_node(state, node):
            edge = sdutil.get_view_edge(state, node)
            if edge is None:
                return Refusal("A view does not say which data it is a view of", node)
            path = state.memlet_path(edge)
            viewed = path[0].src if edge.dst is node else path[-1].dst
            if not isinstance(viewed, nodes.AccessNode):
                return Refusal("A view is not connected to an access node", node)
            description = {(viewed.data, str(edge.data), edge.dst is node)}
            if uses.views.setdefault(node.data, description) != description:
                return Refusal("A view of one name stands for different data in the two states", node.data)

    # Where the computation attaches, and which uses of the prior state have to be over before it starts
    attach: dict[nodes.AccessNode, nodes.AccessNode] = {}
    earlier_ends: dict[str, list[nodes.Node]] = {}
    for name in sorted((read_containers | written_containers | inner_containers) & set(uses.access_nodes)):
        prior_nodes = uses.access_nodes[name]
        prior_writes = any(first.in_degree(node) > 0 for node in prior_nodes)
        if not prior_writes and name not in written_containers and name not in inner_containers:
            continue
        if name in inner_containers:
            return Refusal("A container that both states use and one of them writes is used in a scope", name)
        own_nodes = [node for node in read_nodes + written_nodes if node.data.split(".")[0] == name]
        if any(node.data != name for node in prior_nodes + own_nodes):
            return Refusal("The states share a member of a structure that one of them writes", name)
        if any(first.entry_node(node) is not None for node in prior_nodes):
            return Refusal("A container that both states use and one of them writes is used in a scope", name)
        last = last_access_node(first, prior_nodes)
        if name in read_containers:
            if last is None and prior_writes:
                return Refusal(
                    "The prior state has no access node of a container that comes after all its writes", name
                )
            for node in read_nodes:
                if node.data == name and last is not None:
                    attach[node] = last
        if name in written_containers:
            accesses = Accesses(first, prior_nodes)
            earlier_ends[name] = list(dict.fromkeys(accesses.read_ends + accesses.write_ends))

    # Move the nodes. An access node that the rest of the state still uses stays, and the computation gets another.
    own_edges: dict[gr.MultiConnectorEdge, None] = dict.fromkeys(reads + writes)
    for node in moved:
        for edge in state.out_edges(node):
            own_edges[edge] = None
    joined = set(attach.values())
    for node in read_nodes + written_nodes:
        if node in attach:
            continue
        remaining = [edge for edge in state.all_edges(node) if edge not in own_edges]
        attach[node] = copy.deepcopy(node) if remaining else node
    added = [node for node in dict.fromkeys(attach.values()) if node not in joined]
    for node in moved + added:
        if isinstance(node, nodes.NestedSDFG):
            node.sdfg.parent = first
        first.add_node(node)
    for edge in own_edges:
        first.add_edge(
            attach.get(edge.src, edge.src), edge.src_conn, attach.get(edge.dst, edge.dst), edge.dst_conn, edge.data
        )
    for edge in own_edges:
        state.remove_edge(edge)
    for node in moved:
        state.remove_node(node)
    for node in dict.fromkeys(read_nodes + written_nodes):
        if state.degree(node) == 0:
            state.remove_node(node)
    uses.add(moved + added)

    # Every earlier use of a container that the computation writes must lead to the node that writes it
    reaching: dict[nodes.Node, set[nodes.Node]] = {}
    for edge in writes:
        name = edge.dst.data.split(".")[0]
        if name not in earlier_ends:
            continue
        begin = attach.get(edge.src, edge.src)
        if isinstance(begin, nodes.ExitNode):
            begin = first.entry_node(begin)
        if begin not in reaching:
            reaching[begin] = networkx.ancestors(first.nx, begin) | {begin}
        for end in earlier_ends[name]:
            if end not in reaching[begin]:
                return Refusal(
                    "A use of a container in the prior state is not ordered before a write of it", name, end, begin
                )
    return True


@transactional
def remove_empty_state(state: SDFGState) -> bool | Refusal:
    """
    Takes a state without nodes out of its control flow region. The state before it takes over its outgoing edges.

    :param state: The state.
    :return: True, or the reason for which the state stays.
    """
    if state.number_of_nodes() != 0:
        return Refusal("The state is not empty", state)
    first = prior_state(state)
    if isinstance(first, Refusal):
        return first
    graph = state.parent_graph
    for leaving in graph.out_edges(state):
        if leaving.dst is state:
            return Refusal("The state has an edge to itself", state)
        graph.add_edge(first, leaving.dst, leaving.data)
    graph.remove_node(state)
    return True


@transactional
def merge_states(first: SDFGState, second: SDFGState) -> bool | Refusal:
    """
    Makes one state of two states that always run one after the other: every computation of the second state moves
    into the first (:func:`move_to_prior_state`), and the second state, then empty, is removed
    (:func:`remove_empty_state`). If one computation cannot move, none does.

    :param first: The state that runs first.
    :param second: The state that runs second.
    :return: True, or the reason for which the states cannot be merged.
    """
    graph = first.parent_graph
    if first is second or second.parent_graph is not graph:
        return Refusal("The two states are not different states of one control flow region", first, second)
    if len(graph.edges_between(first, second)) != 1 or graph.out_degree(first) != 1 or graph.in_degree(second) != 1:
        return Refusal("The second state is not the only state after the first, reached by one edge", first, second)
    before = prior_state(second)
    if isinstance(before, Refusal):
        return before
    uses = StateUses(first)
    pending = computations(second)
    while pending:
        waiting: list[Computation] = []
        for computation in pending:
            if not computation.is_source():
                waiting.append(computation)
                continue
            moved = move_to_prior_state(second, computation, uses)
            if not moved:
                return Refusal("A computation of the second state cannot move into the first", computation, cause=moved)
        if len(waiting) == len(pending):
            return Refusal("No computation of the second state can run first", second, *waiting)
        pending = waiting
    for node in second.nodes():
        # Access nodes that nothing uses
        if second.degree(node) != 0:
            return Refusal("A node of the second state belongs to no computation", node)
        second.remove_node(node)
    return remove_empty_state(second)
