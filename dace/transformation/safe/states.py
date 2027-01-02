# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the states of a program.

The unit of these changes is a *computation*: a group of nodes of a state that exchanges data with the rest of the
state only through containers (a tasklet, a library node, a nested SDFG or a whole scope, with the views it uses; or
a copy between two access nodes).

* :func:`move_to_prior_state` moves one computation of a state into the state that runs directly before it;
* :func:`move_to_earliest_state` moves it as far towards the start of a chain of states as it can go;
* :func:`remove_empty_state` takes a state without nodes out of its control flow region, and
  :func:`insert_empty_state_before` puts one in;
* :func:`split_state` makes two states of one: chosen computations run in a new state before the rest;
* :func:`merge_states` makes one state of two that always run one after the other, by moving every computation of
  the second state and removing what is left of it;
* :func:`minimize_states` moves every computation of a control flow region as early as it can go, and removes the
  states that this empties.

Order within a state
--------------------

In one state, a node runs before another only if there is a path from the one to the other. Two states run one
after the other as a whole. A computation that moves into the prior state must therefore be kept, by paths, after
every use in that state with which it conflicts: a use of a container that the computation writes, or a write of a
container that it reads. Subsets are not compared: uses of different elements of a container count as uses of the
same data. A view is another name for the data that its access node is connected to, so a use through a view is a
use of that data. A use through a reference is a use of every container that the reference may point to.
"""

import copy

import networkx

from dace import SDFG, Memlet, SDFGState, data, subsets, symbolic
from dace.sdfg import graph as gr
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import (
    BreakBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    FunctionCallRegion,
    NamedRegion,
    ReturnBlock,
    StateSubgraphView,
)
from dace.transformation.passes.analysis import analysis
from dace.transformation.refusal import Refusal
from dace.transformation.safe.composition import atom


class ReferenceTargets:
    """
    The containers that the references of an SDFG may point to, looked up when a reference is met.

    :param sdfg: The SDFG.
    """

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        self.sources: dict[str, set[Memlet | nodes.CodeNode]] | None = None

    def of(self, name: str) -> set[str] | None:
        """
        Returns the containers that a reference may point to.

        :param name: The name of the reference.
        :return: The names of the containers, or None if the reference may point to anything: it comes from outside
                 of the SDFG, is set by code or from a view or another reference, or is never set.
        """
        if not self.sdfg.arrays[name].transient:
            return None
        if self.sources is None:
            self.sources = analysis.FindReferenceSources().apply_pass(self.sdfg, {})[self.sdfg.cfg_id]
        targets: set[str] = set()
        for source in self.sources.get(name, ()):
            if not isinstance(source, Memlet) or source.data is None:
                return None
            target = source.data.split(".")[0]
            if target not in self.sdfg.arrays or isinstance(self.sdfg.arrays[target], (data.View, data.Reference)):
                return None
            targets.add(target)
        return targets or None


def container_names(state: SDFGState, node: nodes.AccessNode, targets: ReferenceTargets) -> list[str] | Refusal:
    """
    Names the containers whose data an access node may stand for: its own container (a member of a structure counts
    for the structure) and, for a reference, every container that the reference may point to.

    :param state: The state that contains the node.
    :param node: An access node that is not one of a view.
    :param targets: The targets of the references of the SDFG.
    :return: The names, or the reason for which they cannot be told.
    """
    name = node.data.split(".")[0]
    descriptor = state.sdfg.arrays[name]
    if isinstance(descriptor, data.Array) and descriptor.may_alias:
        return Refusal("A container may share its memory with another container", name)
    if not isinstance(descriptor, data.Reference):
        return [name]
    pointed_to = targets.of(name)
    if pointed_to is None:
        return Refusal("A reference may point to any container", name)
    return [name, *sorted(pointed_to)]


def accesses_by_container(state: SDFGState, targets: ReferenceTargets) -> dict[str, list[nodes.AccessNode]] | Refusal:
    """
    Groups the access nodes of a state by the containers they may stand for (:func:`container_names`). A view is
    not a container: what is read or written through it is read from or written to the container that its access
    node is connected to.

    :param state: The state.
    :param targets: The targets of the references of the SDFG.
    :return: The access nodes of every container that the state uses, or the reason for which a node of the state
             may stand for any container.
    """
    result: dict[str, list[nodes.AccessNode]] = {}
    for node in state.data_nodes():
        if is_view_node(state, node):
            continue
        names = container_names(state, node, targets)
        if isinstance(names, Refusal):
            return names
        for name in names:
            result.setdefault(name, []).append(node)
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


def does_work(state: SDFGState, node: nodes.Node) -> bool:
    """
    Tells whether something happens at a node when its state runs. Code runs at code nodes and scopes, and a copy
    between two containers is made at the access node that it writes. An access node that is read, or that code
    writes, stands for data: the write is over when the code is.

    :param state: The state.
    :param node: The node.
    :return: False for an access node that no other access node is copied to, True for every other node.
    """
    if not isinstance(node, nodes.AccessNode):
        return True
    return any(isinstance(edge.src, nodes.AccessNode) for edge in state.in_edges(node))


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


def read_ends(state: SDFGState, edge: gr.MultiConnectorEdge) -> list[nodes.Node]:
    """
    Returns the nodes after which the read over an edge out of an access node is over. A view that is connected by
    the edge reads nothing by itself: the reads are those of the nodes that read from the view.

    :param state: The state.
    :param edge: An edge that leaves an access node at the top level of the state.
    :return: One node for every read.
    """
    if is_view_node(state, edge.dst) and sdutil.get_view_edge(state, edge.dst) is edge:
        return [end for onward in state.out_edges(edge.dst) for end in read_ends(state, onward)]
    return [end_of_read(state, edge)]


def write_starts(state: SDFGState, edge: gr.MultiConnectorEdge) -> list[nodes.Node]:
    """
    Returns the nodes before which the write over an edge into an access node has not begun. A view that is
    connected by the edge writes nothing by itself: the writes are those of the nodes that write to the view.

    :param state: The state.
    :param edge: An edge that enters an access node at the top level of the state.
    :return: One node for every write.
    """
    if is_view_node(state, edge.src) and sdutil.get_view_edge(state, edge.src) is edge:
        return [begin for onward in state.in_edges(edge.src) for begin in write_starts(state, onward)]
    return [start_of_write(state, edge)]


class Use:
    """
    One read or write of a container in a state.

    :param write: True for a write, False for a read.
    :param begin: The node before which the use has not begun. A read begins at its access node.
    :param end: The node after which the use is over. A write is over at its access node.
    :param region: The elements of the container that the use may touch, if the memlet at its access node names
                   them; None if they are not known, which stands for all of them.
    """

    def __init__(self, write: bool, begin: nodes.Node, end: nodes.Node, region: subsets.Range | None = None) -> None:
        self.write = write
        self.begin = begin
        self.end = end
        self.region = region

    @property
    def access_node(self) -> nodes.Node:
        """The access node of the use: where a read begins and where a write is over."""
        return self.end if self.write else self.begin


def region_of_use(state: SDFGState, edge: gr.MultiConnectorEdge, write: bool) -> subsets.Range | None:
    """
    Finds the elements of a container that the memlet on an edge at one of its access nodes names. The memlet
    outside of a scope covers what the scope uses, so the region covers the use.

    :param state: The state.
    :param edge: An edge that leaves the access node (a read) or enters it (a write).
    :param write: True if the edge enters the access node.
    :return: The region, or None if it is not known: the node is not one of a plain array or scalar, or the memlet
             does not name a plain range of all the dimensions of the container.
    """
    node = edge.dst if write else edge.src
    descriptor = state.sdfg.arrays.get(node.data)
    if type(descriptor) not in (data.Array, data.Scalar) or edge.data.is_empty():
        return None
    region = edge.data.get_dst_subset(edge, state) if write else edge.data.get_src_subset(edge, state)
    if not isinstance(region, subsets.Range) or len(region.ranges) != len(descriptor.shape):
        return None
    return region


def known_disjoint(first: Use, second: Use) -> bool:
    """
    Tells whether two uses of a container are known to touch no element in common. Uses without a common element
    have no order: it makes no difference which of them runs first, or whether they run at the same time.

    :param first: A use.
    :param second: Another use, of the same container.
    :return: True if both uses name their elements, at access nodes of the same name, and one dimension keeps the
             two regions apart: the ranges do not overlap there, or they have the same step and begin at elements
             that are not a multiple of the step apart. False if they may have an element in common.
    """
    if first.region is None or second.region is None or first.access_node.data != second.access_node.data:
        return False
    if len(first.region.ranges) != len(second.region.ranges):
        return False
    if any(size != 1 for size in first.region.tile_sizes + second.region.tile_sizes):
        return False
    if first.region == second.region:
        return False
    for (begin, _, step), (other_begin, _, other_step) in zip(first.region.ranges, second.region.ranges):
        # Two ranges of the same step never meet if their first elements are not a multiple of the step apart
        if step == other_step and symbolic.pystr_to_symbolic(step).is_Integer and step > 1:
            distance = symbolic.simplify(begin - other_begin)
            if distance.is_Integer and distance % step != 0:
                return True
    try:
        return first.region.intersects(second.region) is False
    except TypeError:
        # The bounds cannot be compared
        return False


def conflict(first: Use, second: Use) -> bool:
    """
    Tells whether two uses of one container have an order that a change must keep.

    :param first: A use.
    :param second: Another use, of the same container.
    :return: True if one of the two writes and they may touch a common element.
    """
    return (first.write or second.write) and not known_disjoint(first, second)


def uses_at(state: SDFGState, access_nodes: list[nodes.AccessNode]) -> list[Use]:
    """
    Lists the reads and writes of a state at given access nodes, with those through views.

    :param state: The state.
    :param access_nodes: Access nodes at the top level of the state.
    :return: The uses.
    """
    result: list[Use] = []
    for node in access_nodes:
        for edge in state.out_edges(node):
            region = region_of_use(state, edge, False)
            result.extend(Use(False, node, end, region) for end in read_ends(state, edge))
        for edge in state.in_edges(node):
            region = region_of_use(state, edge, True)
            result.extend(Use(True, begin, node, region) for begin in write_starts(state, edge))
    return result


def join_write_nodes(state: SDFGState, access_nodes: list[nodes.AccessNode]) -> nodes.AccessNode | None:
    """
    Lets the writes to several access nodes of one container lead to the first of these nodes, if the state only
    writes to them. Such a node orders nothing after itself, so the order of everything in the state stays as it
    is.

    :param state: The state.
    :param access_nodes: Access nodes of one container.
    :return: The node that is left, or None if one of the nodes is read, is inside of a scope or is not only
             written by memlets that carry data into the container; nothing is changed then.
    """
    kept = access_nodes[0]
    for node in access_nodes:
        if state.out_degree(node) != 0 or state.entry_node(node) is not None:
            return None
        if node.data != kept.data or node.setzero != kept.setzero:
            return None
        if any(edge.dst_conn is not None or edge.data.is_empty() for edge in state.in_edges(node)):
            return None
    for node in access_nodes[1:]:
        for edge in state.in_edges(node):
            state.remove_edge(edge)
            state.add_edge(edge.src, edge.src_conn, kept, None, edge.data)
        state.remove_node(node)
    return kept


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

    def __repr__(self) -> str:
        return f"Computation ({self})"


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
    What a state uses, as far as a computation that moves into it or past it has to know.

    :param state: The state.
    """

    def __init__(self, state: SDFGState) -> None:
        self.state = state
        self.targets = ReferenceTargets(state.sdfg)
        self.refusal: Refusal | None = None
        self.access_nodes: dict[str, list[nodes.AccessNode]] = {}
        self.views: dict[str, set[tuple[str, str, bool]]] = {}
        self.side_effects = has_side_effects(state)
        grouped = accesses_by_container(state, self.targets)
        views = views_by_name(state)
        if isinstance(grouped, Refusal):
            self.refusal = grouped
        elif isinstance(views, Refusal):
            self.refusal = views
        else:
            self.access_nodes = grouped
            self.views = views

    def in_scope(self, name: str) -> bool:
        """
        Tells whether the state uses a container through an access node inside of a scope.

        :param name: The name of the container.
        :return: True if one of its access nodes is not at the top level of the state.
        """
        return any(self.state.entry_node(node) is not None for node in self.access_nodes.get(name, ()))

    def add(self, added: list[nodes.Node]) -> None:
        """
        Takes note of nodes that were added to the state.

        :param added: The new nodes.
        """
        for node in added:
            if isinstance(node, nodes.AccessNode) and not is_view_node(self.state, node):
                names = container_names(self.state, node, self.targets)
                if isinstance(names, Refusal):
                    self.refusal = names
                    continue
                for name in names:
                    self.access_nodes.setdefault(name, []).append(node)
            elif isinstance(node, nodes.CodeNode) and node.has_side_effects(self.state.sdfg):
                self.side_effects = True


def edge_before(state: SDFGState) -> gr.Edge | Refusal:
    """
    Finds the edge over which a state is always entered, from a state that always continues with it.

    :param state: The state.
    :return: The edge from the prior state, or the reason for which there is none.
    """
    graph = state.parent_graph
    entering = graph.in_edges(state)
    if len(entering) != 1:
        return Refusal("The state is not reached by exactly one edge", state)
    # The block with which a region begins is also entered from outside of the region, without any edge
    try:
        begins_region = graph.start_block is state
    except ValueError:
        begins_region = True
    if begins_region:
        return Refusal("The state is, or may be, the block with which its control flow region begins", state)
    edge = entering[0]
    if not isinstance(edge.src, SDFGState) or edge.src is state:
        return Refusal("The block before the state is not another state", state, edge.src)
    if graph.out_degree(edge.src) != 1:
        return Refusal("The state is not the only block after the one before it", edge.src, state)
    if not edge.data.is_unconditional():
        return Refusal("The edge between the states has a condition", edge.data)
    return edge


def prior_state(state: SDFGState) -> SDFGState | Refusal:
    """
    Finds the state that always runs directly before a state, with nothing in between.

    :param state: The state.
    :return: The prior state, or the reason for which there is none.
    """
    edge = edge_before(state)
    if isinstance(edge, Refusal):
        return edge
    if edge.data.assignments:
        return Refusal("The edge between the states assigns symbols", edge.data)
    return edge.src


class Move:
    """
    What a computation uses, collected once before it moves.

    :param computation: The computation, in the state that it is part of.
    """

    def __init__(self, computation: Computation) -> None:
        state = computation.state
        targets = ReferenceTargets(state.sdfg)
        self.computation = computation
        self.state = state
        self.nodes = computation.all_nodes()
        self.reads = computation.reads()
        self.writes = computation.writes()
        self.read_nodes = list(dict.fromkeys(edge.src for edge in self.reads))
        self.written_nodes = list(dict.fromkeys(edge.dst for edge in self.writes))
        self.refusal: Refusal | None = None
        self.uses: dict[str, list[Use]] = {}
        self.read_containers: set[str] = set()
        self.written_containers: set[str] = set()
        self.inner_containers: set[str] = set()
        for node in self.nodes:
            if isinstance(node, nodes.AccessNode) and not is_view_node(state, node):
                self.note(container_names(state, node, targets), [], self.inner_containers)
        for edge in self.reads:
            read = [Use(False, edge.src, edge.src, region_of_use(state, edge, False))]
            self.note(container_names(state, edge.src, targets), read, self.read_containers)
        for edge in self.writes:
            region = region_of_use(state, edge, True)
            written = [Use(True, begin, edge.dst, region) for begin in write_starts(state, edge)]
            self.note(container_names(state, edge.dst, targets), written, self.written_containers)
        self.containers = self.read_containers | self.written_containers | self.inner_containers
        self.side_effects = any(
            isinstance(node, nodes.CodeNode) and node.has_side_effects(state.sdfg) for node in self.nodes
        )
        subgraph = StateSubgraphView(state, self.nodes + self.read_nodes + self.written_nodes)
        self.symbols = {str(symbol) for symbol in subgraph.used_symbols(all_symbols=True)}
        self.views: dict[str, set[tuple[str, str, bool]]] = {}
        for node in self.nodes:
            if is_view_node(state, node):
                edge = sdutil.get_view_edge(state, node)
                path = state.memlet_path(edge) if edge is not None else []
                viewed = None if edge is None else path[0].src if edge.dst is node else path[-1].dst
                if not isinstance(viewed, nodes.AccessNode):
                    self.refusal = Refusal("A view of the computation is not connected to an access node", node)
                    break
                self.views.setdefault(node.data, set()).add((viewed.data, str(edge.data), edge.dst is node))

    def note(self, names: list[str] | Refusal, uses: list[Use], containers: set[str]) -> None:
        """
        Records uses of the containers that an access node may stand for.

        :param names: The names of the containers, or the reason for which they cannot be told.
        :param uses: The uses.
        :param containers: The set of names to add the containers to.
        """
        if isinstance(names, Refusal):
            self.refusal = self.refusal or names
            return
        for name in names:
            containers.add(name)
            self.uses.setdefault(name, []).extend(uses)


def crossing_refusal(edge: gr.Edge, move: Move) -> Refusal | None:
    """
    Gives the reason for which a computation cannot run before an edge between two states instead of after it.

    The edge may assign symbols. The computation must not use a symbol that the edge assigns, and must not write a
    container that an assignment reads.

    :param edge: An unconditional edge between two states.
    :param move: The uses of the computation.
    :return: The reason, or None.
    """
    assigned = set(edge.data.assignments)
    if assigned & move.symbols:
        return Refusal(
            "The computation uses a symbol that the edge before its state assigns", *sorted(assigned & move.symbols)
        )
    read = edge.data.read_symbols() & (move.written_containers | move.inner_containers)
    if read:
        return Refusal("The computation writes a container that the edge before its state reads", *sorted(read))
    return None


def independence_refusal(uses: StateUses, move: Move) -> Refusal | None:
    """
    Gives the reason for which a computation may not be run before a whole state instead of after it.

    :param uses: What the state uses.
    :param move: The uses of the computation.
    :return: None if the computation and the state have nothing to do with each other, else the reason.
    """
    state = uses.state
    if uses.refusal is not None:
        return uses.refusal
    if move.refusal is not None:
        return move.refusal
    if uses.side_effects or (move.side_effects and state.number_of_nodes() > 0):
        return Refusal("A side effect runs before or after everything in the other state, and would not", state)
    for name in sorted(move.views):
        if name in uses.views and uses.views[name] != move.views[name]:
            return Refusal("A view of one name stands for different data in the two states", name)
    for name in sorted(move.containers & set(uses.access_nodes)):
        if name in move.inner_containers or uses.in_scope(name):
            # Uses inside of scopes do not say which elements they touch
            if name in move.written_containers or name in move.inner_containers:
                return Refusal("The computation writes a container that the state uses", name, state)
            if any(state.in_degree(node) > 0 for node in uses.access_nodes[name]):
                return Refusal("The computation reads a container that the state writes", name, state)
            continue
        earlier = uses_at(state, uses.access_nodes[name])
        for use in move.uses.get(name, ()):
            if any(conflict(before, use) for before in earlier):
                if use.write:
                    return Refusal("The computation writes a container that the state uses", name, state)
                return Refusal("The computation reads a container that the state writes", name, state)
    return None


@atom
def place_computation(first: SDFGState, move: Move, uses: StateUses) -> bool | Refusal:
    """
    Takes a computation out of its state and puts it at the end of a state that runs earlier, after everything in
    that state that it conflicts with. Whether the computation may pass what lies between the two states is for the
    caller to check.

    Two uses of a container conflict if at least one of them writes and they may touch a common element: uses
    whose memlets name regions that one dimension keeps apart have no order (:func:`known_disjoint`). A use through
    a reference counts for every container that the reference may point to. For every use of the computation, every use of the earlier state
    that conflicts with it must be over before it begins, by a path in the state. A read of the computation gets
    such paths by reading from the access node that the writes of the earlier state lead to, if there is one of the
    same name; everything else has to follow from the dataflow, and is checked after the move.

    :param first: The state that the computation moves into.
    :param move: The uses of the computation.
    :param uses: What the state that the computation moves into uses; it is updated.
    :return: True, or the reason for which the computation has no place in the state.
    """
    state = move.state
    if uses.refusal is not None:
        return uses.refusal
    if move.refusal is not None:
        return move.refusal
    # What a side effect sees or changes is not in the dataflow: it may be anything that the other state did, so it
    # has an order with all of it. The nodes of the earlier state are noted here, and the order is checked after
    # the move.
    effects_before: list[nodes.Node] = []
    working_before: list[nodes.Node] = []
    if uses.side_effects or move.side_effects:
        for node in first.nodes():
            if isinstance(node, nodes.CodeNode) and node.has_side_effects(first.sdfg):
                effects_before.append(node)
            if does_work(first, node):
                working_before.append(node)
    for name in sorted(move.views):
        if uses.views.setdefault(name, move.views[name]) != move.views[name] or len(move.views[name]) != 1:
            return Refusal("A view of one name stands for different data in the two states", name)

    # The pairs of uses that need an order, and the access nodes that the reads of the computation attach to
    read_nodes, written_nodes = move.read_nodes, move.written_nodes
    attach: dict[nodes.AccessNode, nodes.AccessNode] = {}
    ordered: list[tuple[str, Use, Use]] = []
    for name in sorted(move.containers & set(uses.access_nodes)):
        prior_nodes = uses.access_nodes[name]
        prior_writes = any(first.in_degree(node) > 0 for node in prior_nodes)
        if not prior_writes and name not in move.written_containers and name not in move.inner_containers:
            continue
        if name in move.inner_containers or uses.in_scope(name):
            return Refusal("A container that both states use and one of them writes is used in a scope", name)
        earlier = uses_at(first, prior_nodes)
        own = move.uses.get(name, ())

        def written_before(node: nodes.AccessNode) -> list[nodes.AccessNode]:
            """Lists the access nodes of the writes of the earlier state that a read at a node has to see."""
            ends = [
                before.end
                for before in earlier
                if before.write
                and before.end.data == node.data
                and any(use.begin is node and not use.write and conflict(before, use) for use in own)
            ]
            return list(dict.fromkeys(ends))

        # A read that has to see writes to several access nodes, none of which comes last, can follow them all if
        # they lead to one node
        for node in read_nodes:
            written_to = written_before(node)
            if len(written_to) > 1 and last_access_node(first, written_to) is None:
                if join_write_nodes(first, written_to) is not None:
                    for removed in written_to[1:]:
                        prior_nodes.remove(removed)
                    earlier = uses_at(first, prior_nodes)
        for use in own:
            ordered.extend((name, before, use) for before in earlier if conflict(before, use))
        for node in read_nodes:
            written = list(dict.fromkeys(b.end for b in earlier if b.write and b.end.data == node.data))
            if node not in attach and written:
                # A read of a container that the earlier state writes reads from the node after all access nodes
                # of that name, also if it touches none of the elements that were written: the state then has one
                # chain of access nodes for the container. Without such a node, it reads from the node after the
                # writes that it has to see.
                same_name = [other for other in prior_nodes if other.data == node.data]
                last = last_access_node(first, same_name) or last_access_node(first, written_before(node))
                if last is not None and container_names(state, node, uses.targets) == [name]:
                    attach[node] = last
    # Move the nodes. An access node that the rest of the state still uses stays, and the computation gets another.
    own_edges: dict[gr.MultiConnectorEdge, None] = dict.fromkeys(move.reads + move.writes)
    for node in move.nodes:
        for edge in state.out_edges(node):
            own_edges[edge] = None
    joined = set(attach.values())
    for node in read_nodes + written_nodes:
        if node in attach:
            continue
        remaining = [edge for edge in state.all_edges(node) if edge not in own_edges]
        attach[node] = copy.deepcopy(node) if remaining else node
    added = [node for node in dict.fromkeys(attach.values()) if node not in joined]
    for node in move.nodes + added:
        if isinstance(node, nodes.NestedSDFG):
            node.sdfg.parent = first
        first.add_node(node)
    for edge in own_edges:
        first.add_edge(
            attach.get(edge.src, edge.src), edge.src_conn, attach.get(edge.dst, edge.dst), edge.dst_conn, edge.data
        )
    for edge in own_edges:
        state.remove_edge(edge)
    for node in move.nodes:
        state.remove_node(node)
    for node in dict.fromkeys(read_nodes + written_nodes):
        if state.degree(node) == 0:
            state.remove_node(node)
    uses.add(move.nodes + added)

    # A side effect of the earlier state comes before everything that the computation does, and a side effect of the
    # computation after everything that the earlier state does (:func:`does_work`).
    working_moved = [node for node in move.nodes + added if does_work(first, node)]
    for effect in effects_before:
        later = networkx.descendants(first.nx, effect)
        unordered = [node for node in working_moved if node not in later]
        if unordered:
            return Refusal(
                "A side effect of the prior state is not ordered before the computation", effect, unordered[0]
            )
    for effect in move.nodes:
        if isinstance(effect, nodes.CodeNode) and effect.has_side_effects(first.sdfg):
            earlier_nodes = networkx.ancestors(first.nx, effect)
            unordered = [node for node in working_before if node not in earlier_nodes]
            if unordered:
                return Refusal(
                    "A side effect of the computation is not ordered after the prior state", unordered[0], effect
                )

    # Every earlier use must lead to the use of the computation that it conflicts with
    reaching: dict[nodes.Node, set[nodes.Node]] = {}
    for name, before, use in ordered:
        begin = attach.get(use.begin, use.begin)
        if begin not in reaching:
            reaching[begin] = networkx.ancestors(first.nx, begin) | {begin}
        if before.end not in reaching[begin]:
            if use.write:
                return Refusal(
                    "A use of a container in the prior state is not ordered before a write of it",
                    name,
                    before.end,
                    begin,
                )
            return Refusal(
                "A write of a container in the prior state is not ordered before a read of it", name, before.end, begin
            )
    move.computation.state = first
    return True


@atom
def move_to_prior_state(
    state: SDFGState, computation: Computation, prior_uses: StateUses | None = None
) -> bool | Refusal:
    """
    Moves a computation of a state into the state that always runs directly before it.

    In its own state, the computation must be one that nothing has to run before. The edge between the states may
    assign symbols that the computation does not use, from containers that it does not write. In the prior state,
    the computation has to run after everything it conflicts with, which only paths ensure:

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
    edge = edge_before(state)
    if isinstance(edge, Refusal):
        return edge
    if computation.state is not state:
        return Refusal("The computation is not part of the state", state)
    if not computation.is_source():
        return Refusal("The computation reads what another computation of its state writes", computation)
    move = Move(computation)
    refusal = crossing_refusal(edge, move)
    if refusal is not None:
        return refusal
    return place_computation(edge.src, move, prior_uses if prior_uses is not None else StateUses(edge.src))


@atom
def move_to_earliest_state(
    state: SDFGState, computation: Computation, uses: dict[SDFGState, StateUses] | None = None
) -> SDFGState | Refusal:
    """
    Moves a computation of a state into the earliest state of the chain of states before it that it can reach.

    This is what repeating :func:`move_to_prior_state` does, in one step: the computation passes every state that it
    has nothing to do with (neither writes what the other uses, and at most one has side effects), and every edge
    that it may cross. It stops in the first state that it conflicts with, if that state has a place for it, and
    otherwise in the state after that one. The states that it passes are only looked up, not changed.

    :param state: The state that contains the computation.
    :param computation: The computation, one of :func:`computations` of the state.
    :param uses: What the states of the chain use, if the caller keeps track of it over several moves; it is
                 filled and updated.
    :return: The state that the computation moved into, or the reason for which it stays where it is.
    """
    if computation.state is not state:
        return Refusal("The computation is not part of the state", state)
    if not computation.is_source():
        return Refusal("The computation reads what another computation of its state writes", computation)
    known = uses if uses is not None else {}
    move = Move(computation)
    landing: SDFGState | None = None
    stopped: Refusal | None = None
    current = state
    while stopped is None:
        edge = edge_before(current)
        if isinstance(edge, Refusal):
            stopped = edge
            break
        stopped = crossing_refusal(edge, move)
        if stopped is not None:
            break
        candidate = edge.src
        if candidate not in known:
            known[candidate] = StateUses(candidate)
        stopped = independence_refusal(known[candidate], move)
        if stopped is None:
            landing = current = candidate
            continue
        placed = place_computation(candidate, move, known[candidate])
        if placed is True:
            known.pop(state, None)
            return candidate
        stopped = Refusal("The computation conflicts with a state that has no place for it", candidate, cause=placed)
        known.pop(candidate, None)
        move = Move(computation)
    if landing is None:
        return Refusal("The computation cannot move to an earlier state", computation, cause=stopped)
    placed = place_computation(landing, move, known[landing])
    if placed is not True:
        known.pop(landing, None)
        return Refusal("The computation has no place in a state that it has nothing to do with", landing, cause=placed)
    known.pop(state, None)
    return landing


@atom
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


@atom
def insert_empty_state_before(state: SDFGState, label: str | None = None) -> SDFGState | Refusal:
    """
    Puts a state without nodes before a state. Every edge that led to the state leads to the new one, which
    continues with the state unconditionally.

    :param state: The state.
    :param label: A label for the new state.
    :return: The new state, or the reason for which none is inserted.
    """
    graph = state.parent_graph
    if any(edge.src is state for edge in graph.in_edges(state)):
        return Refusal("The state has an edge to itself", state)
    return graph.add_state_before(state, label, is_start_block=graph.start_block is state)


@atom
def split_state(state: SDFGState, first_part: list[Computation]) -> SDFGState | Refusal:
    """
    Makes two states of one: a new state before the given one takes the given computations
    (:func:`insert_empty_state_before`, then :func:`move_to_prior_state` for each).

    The computations are moved in the given order. Each must be one that nothing left in the state has to run
    before, so a computation is listed after those that it reads from, and none of those is left out.

    :param state: The state.
    :param first_part: The computations of the state that shall run in the new state.
    :return: The new state, or the reason for which the state is not split.
    """
    before = insert_empty_state_before(state, f"{state.label}_first")
    if isinstance(before, Refusal):
        return before
    uses = StateUses(before)
    for computation in first_part:
        moved = move_to_prior_state(state, computation, uses)
        if moved is not True:
            return Refusal("A computation cannot run before the rest of its state", computation, cause=moved)
    return before


@atom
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


#: The kinds of control flow regions that only group the blocks inside of them.
GROUPING_REGIONS = (ControlFlowRegion, NamedRegion, FunctionCallRegion)


@atom
def dissolve_region(region: ControlFlowRegion) -> list[ControlFlowBlock] | Refusal:
    """
    Takes a control flow region that only groups a sequence of blocks out of the program: its blocks take its place
    in the region around it.

    A plain region, a named region and the region of a function call run their blocks and do nothing else. If the
    blocks follow each other unconditionally, the region is entered at its first block and left after its last
    one, which is what the edges that led to the region and away from it say once they lead to the first block and
    away from the last one.

    What the region said about the program is lost: its label and, for the region of a function call, the arguments
    of the call. Nothing of the program depends on them, but a tool that reads them no longer finds them, which is
    why nothing dissolves regions unless it is asked to.

    :param region: The region.
    :return: The blocks that were inside of the region, in their order, or the reason for which the region stays.
    """
    if type(region) not in GROUPING_REGIONS:
        return Refusal("The region does more than group its blocks", region, type(region).__name__)
    parent = region.parent_graph
    if not isinstance(parent, ControlFlowRegion):
        return Refusal("The region is not a block of a control flow region", region)
    if region.number_of_nodes() == 0:
        return Refusal("The region has no blocks", region)
    if any(edge.dst is region for edge in parent.out_edges(region)):
        return Refusal("The region has an edge to itself", region)

    sequence: list[ControlFlowBlock] = [region.start_block]
    while True:
        last = sequence[-1]
        if isinstance(last, (BreakBlock, ContinueBlock, ReturnBlock)):
            return Refusal("A block of the region ends a loop iteration or the program", region, last)
        leaving = region.out_edges(last)
        if not leaving:
            break
        if len(leaving) != 1 or not leaving[0].data.is_unconditional():
            return Refusal("The blocks of the region do not follow each other unconditionally", region, last)
        if any(leaving[0].dst is block for block in sequence):
            return Refusal("The blocks of the region form a cycle", region, leaving[0].dst)
        sequence.append(leaving[0].dst)
    if len(sequence) != region.number_of_nodes() or region.number_of_edges() != len(sequence) - 1:
        return Refusal("The blocks of the region are not one sequence", region)

    is_start_block = parent.start_block is region
    for index, block in enumerate(sequence):
        parent.add_node(block, is_start_block=is_start_block and index == 0, ensure_unique_name=True)
    for edge in region.edges():
        parent.add_edge(edge.src, edge.dst, edge.data)
    for edge in parent.in_edges(region):
        parent.add_edge(edge.src, sequence[0], edge.data)
    for edge in parent.out_edges(region):
        parent.add_edge(sequence[-1], edge.dst, edge.data)
    parent.remove_node(region)
    parent.reset_cfg_list()
    return sequence


def chains_of_states(region: ControlFlowRegion) -> list[list[SDFGState]]:
    """
    Finds the chains of states of a control flow region: states that always run one after the other, with only
    unconditional edges between them.

    :param region: The control flow region.
    :return: The chains with more than one state, each from its first state to its last.
    """
    chains: list[list[SDFGState]] = []
    for block in region.nodes():
        if not isinstance(block, SDFGState) or not isinstance(edge_before(block), Refusal):
            continue
        chain = [block]
        while region.out_degree(chain[-1]) == 1:
            following = region.out_edges(chain[-1])[0].dst
            if not isinstance(following, SDFGState) or isinstance(edge_before(following), Refusal):
                break
            chain.append(following)
        if len(chain) > 1:
            chains.append(chain)
    return chains


@atom
def minimize_states(region: ControlFlowRegion) -> int:
    """
    Moves every computation of the chains of states of a control flow region into the earliest state that it can
    reach (:func:`move_to_earliest_state`), from the front of each chain to its end, and removes the states that
    become empty (:func:`remove_empty_state`).

    Within the rules of these moves, a chain whose edges assign no symbols ends up with the fewest states that it
    can have: a computation is kept behind another only by a conflict between the two, and moving the earlier one
    first never makes a later one stop sooner.

    :param region: The control flow region. Regions inside of it are not entered.
    :return: The number of states that were removed.
    """
    removed = 0
    for chain in chains_of_states(region):
        uses: dict[SDFGState, StateUses] = {}
        for state in chain[1:]:
            for computation in computations(state):
                if computation.is_source():
                    move_to_earliest_state(state, computation, uses)
        for state in chain[1:]:
            if state.number_of_nodes() == 0 and remove_empty_state(state) is True:
                removed += 1
    return removed
