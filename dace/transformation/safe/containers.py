# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the containers of a program and to the access nodes that stand for them.

* :func:`remove_unused_container` takes a transient out of an SDFG, if no place of the SDFG refers to it;
* :func:`merge_read_access_nodes` and :func:`split_read_access_node` change how many access nodes stand for a
  container that a state reads;
* :func:`turn_copy_into_view` makes a transient that only holds a copy a view of the data it is a copy of;
* :func:`inline_view` takes out a view: the memlets that named the view name the viewed region;
* :func:`eliminate_container` is the two together, for a transient that only holds a copy;
* :func:`insert_copy` is the way back: what an edge reads from a container, or writes to it, goes through a new
  transient.

Eliminating a copy
------------------

The question is asked of the container, not of a pair of access nodes: is everything this transient ever holds
equal to a region of another container, at every moment at which the transient is used? If so, the transient may be
a view of that region, which moves no data. There are two ways in which this comes about, and one condition for
each.

* The transient is *filled by one copy* from a region of another container, and then only read
  (:func:`turn_copy_into_view_of_its_source`). The condition: nothing writes the other container between the copy
  and the readers.
* The transient is written by the program and then *copied as a whole* into a region of another container, and used
  for nothing else (:func:`turn_copy_into_view_of_its_destination`). The condition: nothing uses the other container
  between the first of these writes and the copy.

That is all the reasoning about what the program computes. Taking the view out again (:func:`inline_view`) is a
translation of indices (:class:`Region`), which covers offsets, steps and dimensions with a single element, and
needs no knowledge of what runs when.
"""

import copy
from collections.abc import Sequence

import networkx
import sympy

from dace import SDFG, Memlet, SDFGState, data, dtypes, journal, subsets, symbolic
from dace.sdfg import graph, nodes, propagation
from dace.sdfg import utils as sdutil
from dace.transformation.refusal import Refusal
from dace.transformation.safe import occurrences, placement, states
from dace.transformation.safe.composition import atom


@atom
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


@atom
def merge_read_access_nodes(state: SDFGState, kept: nodes.AccessNode, merged: nodes.AccessNode) -> bool | Refusal:
    """
    Makes one access node of two that stand for the same container, where the state only reads from the one that
    is removed.

    An access node without incoming edges does nothing by itself: it says where the data of its outgoing memlets
    comes from. Which nodes run before which others is the same with one such node as with two. The node that is
    kept may also be written in the state, if everything that reads from the other node already runs after it: it
    then reads what the writes have left, before and after the change.

    :param state: The state that contains the two nodes.
    :param kept: The access node that takes over the outgoing edges.
    :param merged: The access node that is removed.
    :return: True, or the reason for which the nodes cannot be merged.
    """
    if kept is merged:
        return Refusal("The two access nodes are the same node", kept)
    if not is_state_level_read(state, merged):
        return Refusal("The node is not an access node that the state only reads from, outside of any scope", merged)
    if not isinstance(kept, nodes.AccessNode) or state.entry_node(kept) is not None:
        return Refusal("The node is not an access node outside of any scope", kept)
    if kept.data != merged.data:
        return Refusal("The two access nodes stand for different containers", kept, merged)
    if state.in_degree(kept) > 0:
        for edge in state.out_edges(merged):
            if not networkx.has_path(state.nx, kept, edge.dst):
                return Refusal(
                    "A node reads the container without running after the node that is written", edge.dst, kept
                )
    for edge in state.out_edges(merged):
        state.remove_edge(edge)
        state.add_edge(kept, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
    state.remove_node(merged)
    return True


@atom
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


def is_state_level_write(state: SDFGState, node: nodes.Node) -> bool:
    """
    Tells whether a node is an access node at the top level of a state that the state only writes to.

    :param state: The state that contains the node.
    :param node: The node.
    :return: True if the node is an access node outside of every scope, with incoming edges that carry data into
             the container (not edges that set a reference or connect a view) and without outgoing edges.
    """
    return (
        isinstance(node, nodes.AccessNode)
        and state.out_degree(node) == 0
        and state.entry_node(node) is None
        and all(edge.dst_conn is None and not edge.data.is_empty() for edge in state.in_edges(node))
    )


@atom
def merge_write_access_nodes(state: SDFGState, kept: nodes.AccessNode, merged: nodes.AccessNode) -> bool | Refusal:
    """
    Makes one access node of two that stand for the same container, where the state only writes to the one that is
    removed.

    An access node without outgoing edges orders nothing after itself: it says where the data of its incoming
    memlets goes. Which nodes run before which others is the same with one such node as with two, and so is what
    each of them writes. The node that is kept may also be read in the state, if everything that writes to the other
    node already runs before it: its readers then see these writes, before and after the change.

    :param state: The state that contains the two nodes.
    :param kept: The access node that takes over the incoming edges.
    :param merged: The access node that is removed.
    :return: True, or the reason for which the nodes cannot be merged.
    """
    if kept is merged:
        return Refusal("The two access nodes are the same node", kept)
    if not is_state_level_write(state, merged):
        return Refusal("The node is not an access node that the state only writes to, outside of any scope", merged)
    if not isinstance(kept, nodes.AccessNode) or state.entry_node(kept) is not None:
        return Refusal("The node is not an access node outside of any scope", kept)
    if any(edge.dst_conn is not None or edge.data.is_empty() for edge in state.in_edges(kept)):
        return Refusal("The node is not only written by memlets that carry data into its container", kept)
    if kept.data != merged.data:
        return Refusal("The two access nodes stand for different containers", kept, merged)
    if state.out_degree(kept) > 0:
        for edge in state.in_edges(merged):
            if not networkx.has_path(state.nx, edge.src, kept):
                return Refusal(
                    "A node writes the container without running before the node that is read", edge.src, kept
                )
    if kept.setzero != merged.setzero:
        return Refusal("Only one of the two access nodes sets the container to zero", kept, merged)
    for edge in state.in_edges(merged):
        state.remove_edge(edge)
        state.add_edge(edge.src, edge.src_conn, kept, edge.dst_conn, edge.data)
    state.remove_node(merged)
    return True


@atom
def split_write_access_node(
    state: SDFGState, node: nodes.AccessNode, edges: Sequence[graph.MultiConnectorEdge]
) -> nodes.AccessNode | Refusal:
    """
    Gives some of the incoming edges of an access node that the state only writes to an access node of their own.
    The reverse of :func:`merge_write_access_nodes`.

    :param state: The state that contains the node.
    :param node: The access node.
    :param edges: The incoming edges of the node that move to the new access node.
    :return: The new access node, or the reason for which the node cannot be split.
    """
    if not is_state_level_write(state, node):
        return Refusal("The node is not an access node that the state only writes to, outside of any scope", node)
    incoming = state.in_edges(node)
    for edge in edges:
        if not any(edge is candidate for candidate in incoming):
            return Refusal("The edge does not enter the access node", edge, node)
    if len({id(edge) for edge in edges}) != len(edges):
        return Refusal("An edge is given twice", *edges)
    new_node = state.add_access(node.data)
    new_node.setzero = node.setzero
    for edge in edges:
        state.remove_edge(edge)
        state.add_edge(edge.src, edge.src_conn, new_node, edge.dst_conn, edge.data)
    return new_node


@atom
def consolidate_scope_edges(state: SDFGState, scope_node: nodes.EntryNode | nodes.ExitNode) -> int | Refusal:
    """
    Lets every container enter a scope through one connector of its entry node, or leave it through one connector
    of its exit node (:func:`dace.sdfg.utils.consolidate_edges_scope`): edges that carry data of the same container
    between the same two nodes become one edge, whose memlet covers what the edges covered.

    The memlet on an edge outside of a scope says what the scope may use, not what it uses; a wider one changes
    nothing that is computed. Edges are only united if they come from the same access node (or lead to access nodes
    that nothing reads): an edge from another node may be what orders the scope after a write.

    :param state: The state that contains the scope.
    :param scope_node: The entry node or the exit node of the scope.
    :return: The number of edges that were removed, or the reason for which the edges are not consolidated.
    """
    entering = isinstance(scope_node, nodes.EntryNode)
    if not entering and not isinstance(scope_node, nodes.ExitNode):
        return Refusal("The node is not the entry or exit node of a scope", scope_node)
    ends: dict[str, nodes.Node] = {}
    for edge in state.out_edges(scope_node) if entering else state.in_edges(scope_node):
        if edge.data.is_empty():
            continue
        path = state.memlet_path(edge)
        end = path[0].src if entering else path[-1].dst
        if not isinstance(end, nodes.AccessNode):
            return Refusal("A memlet of the scope does not begin or end at an access node", edge)
        if entering and ends.setdefault(end.data, end) is not end:
            return Refusal("The scope reads a container through more than one access node", end.data, scope_node)
    removed = sdutil.consolidate_edges_scope(state, scope_node)
    for edge in state.in_edges(scope_node) if entering else state.out_edges(scope_node):
        if not edge.data.is_empty() and edge.data.subset is None:
            return Refusal("The memlets of two edges have no common cover", edge)
    return removed


def same_value(first: symbolic.SymbolicType, second: symbolic.SymbolicType) -> bool:
    """
    Tells whether two expressions are known to have the same value.

    :param first: An expression.
    :param second: Another expression.
    :return: True if the difference of the two simplifies to zero. False does not say that they differ.
    """
    difference = symbolic.pystr_to_symbolic(first) - symbolic.pystr_to_symbolic(second)
    # Equal expressions cancel when they are subtracted, and two numbers need no simplification to be compared
    if difference == 0:
        return True
    if difference.is_number:
        return False
    # Expansion settles sums and products; what is left of a polynomial is not zero for all values of its symbols
    expanded = sympy.expand(difference)
    if expanded == 0:
        return True
    if expanded.is_polynomial():
        return False
    return sympy.simplify(expanded) == 0


class Region:
    """
    A region of a container that holds the elements of another container: the element of the other container at an
    index is the element of the region at that position.

    :param container: The name of the container that the region is part of.
    :param subset: The region.
    :param dimensions: For every dimension of the region, the dimension of the other container that runs along it,
                       or None for a dimension of the region with a single element.
    :param rank: The number of dimensions of the other container. Those that run along no dimension of the region
                 have a single element.
    """

    def __init__(self, container: str, subset: subsets.Range, dimensions: list[int | None], rank: int) -> None:
        self.container = container
        self.subset = subset
        self.dimensions = dimensions
        self.rank = rank

    def translate(self, subset: subsets.Subset) -> subsets.Range | Refusal:
        """
        Translates a subset of the other container into the subset of the region that holds the same elements.

        :param subset: A subset of the other container.
        :return: The subset of this region's container, or the reason for which it cannot be given.
        """
        if not isinstance(subset, subsets.Range) or any(tile_size != 1 for tile_size in subset.tile_sizes):
            return Refusal("The subset is not a plain range", subset)
        if len(subset.ranges) != self.rank:
            return Refusal("The subset does not have the dimensions of its container", subset)
        translated = []
        for (begin, _, step), dimension in zip(self.subset.ranges, self.dimensions):
            if dimension is None:
                translated.append((begin, begin, 1))
            else:
                inner_begin, inner_end, inner_step = subset.ranges[dimension]
                translated.append((begin + step * inner_begin, begin + step * inner_end, step * inner_step))
        return subsets.Range(translated)

    def strides(self, descriptor: data.Data) -> list[symbolic.SymbolicType]:
        """
        Returns the distances in memory between neighbouring elements of the region, for every dimension of the
        container whose elements the region holds.

        :param descriptor: The descriptor of the container that the region is part of.
        :return: The strides.
        """
        strides: dict[int, symbolic.SymbolicType] = {}
        for position, dimension in enumerate(self.dimensions):
            if dimension is not None:
                strides[dimension] = descriptor.strides[position] * self.subset.ranges[position][2]
        # A dimension with a single element is never stepped along: any stride does
        return [strides.get(dimension, 1) for dimension in range(self.rank)]

    def has_layout_of(self, replaced: data.Data, descriptor: data.Data) -> bool:
        """
        Tells whether the elements of the region lie in memory as the elements of the other container do, so that
        code which gets a pointer to several elements finds them at the same distances.

        :param replaced: The descriptor of the other container.
        :param descriptor: The descriptor of the container that the region is part of.
        :return: True if the distances are known to be the same.
        """
        return all(
            same_value(descriptor.strides[position] * self.subset.ranges[position][2], replaced.strides[dimension])
            for position, dimension in enumerate(self.dimensions)
            if dimension is not None
        )


def region_for(replaced: data.Data, container: str, subset: subsets.Subset) -> Region | Refusal:
    """
    Matches the dimensions of a region with the dimensions of the container whose elements it holds.

    :param replaced: The descriptor of the container whose elements the region holds.
    :param container: The name of the container that the region is part of.
    :param subset: The region.
    :return: The region with its dimensions matched, or the reason for which the two do not match.
    """
    if not isinstance(subset, subsets.Range) or any(tile_size != 1 for tile_size in subset.tile_sizes):
        return Refusal("The region is not a plain range", subset)
    # The dimensions with more than one element must agree in their order. A dimension with a single element may
    # be on either side only: it does not change which element comes after which.
    shape = list(replaced.shape)
    dimensions: list[int | None] = []
    matched = 0
    for size in subset.size():
        while matched < len(shape) and not same_value(size, shape[matched]) and same_value(shape[matched], 1):
            matched += 1
        if matched < len(shape) and same_value(size, shape[matched]):
            dimensions.append(matched)
            matched += 1
        elif same_value(size, 1):
            dimensions.append(None)
        else:
            return Refusal("The region is not known to have the shape of the container", subset, shape)
    if not all(same_value(size, 1) for size in shape[matched:]):
        return Refusal("The region is not known to have the shape of the container", subset, shape)
    return Region(container, subset, dimensions, len(shape))


def single_access_node(sdfg: SDFG, name: str) -> tuple[SDFGState, nodes.AccessNode] | Refusal:
    """
    Finds the access node of a container that has exactly one access node in the SDFG. This looks at access nodes
    only; whether anything else uses the container is what :func:`uses_beyond_dataflow` tells.

    :param sdfg: The SDFG.
    :param name: The name of the container.
    :return: The state and the access node, or the reason for which there is no such node.
    """
    access_nodes = [(state, node) for state in sdfg.states() for node in state.data_nodes() if node.data == name]
    if len({id(state) for state, _ in access_nodes}) != 1:
        return Refusal("The container is not used in exactly one state", name, len(access_nodes))
    if len(access_nodes) != 1:
        return Refusal("The container does not have exactly one access node", name, *(node for _, node in access_nodes))
    return access_nodes[0]


def uses_beyond_dataflow(sdfg: SDFG, name: str, state: SDFGState) -> Refusal | None:
    """
    Gives the reason for which a container is not used by the access nodes and memlets of one state only. This
    looks at every place of the SDFG in which a name can occur, and is the expensive part of
    :func:`only_access_node`: ask it last.

    :param sdfg: The SDFG.
    :param name: The name of the container.
    :param state: The state that holds the access nodes of the container.
    :return: None if nothing else uses the container, else the reason.
    """
    for occurrence in occurrences.uses(sdfg, name):
        if not isinstance(occurrence.block, SDFGState) or (
            not isinstance(occurrence.owner, nodes.AccessNode) and occurrence.slot != "data"
        ):
            return Refusal("The container is used by more than access nodes and memlets", name, occurrence)
        if occurrence.block is not state:
            return Refusal("The container is not used in exactly one state", name, occurrence)
    return None


def only_access_node(sdfg: SDFG, name: str) -> tuple[SDFGState, nodes.AccessNode] | Refusal:
    """
    Finds the access node of a container that the SDFG uses through one access node and its memlets only.

    :param sdfg: The SDFG.
    :param name: The name of the container.
    :return: The state and the access node, or the reason for which there is no such node.
    """
    located = single_access_node(sdfg, name)
    if isinstance(located, Refusal):
        return located
    refusal = uses_beyond_dataflow(sdfg, name, located[0])
    if refusal is not None:
        return refusal
    return located


def plain_array_refusal(sdfg: SDFG, name: str) -> Refusal | None:
    """
    Gives the reason for which a container is not one whose elements are simply laid out in memory of its own.

    :param sdfg: The SDFG.
    :param name: The name of the container.
    :return: The reason, or None for an array or a scalar without an offset.
    """
    if name not in sdfg.arrays:
        return Refusal("The SDFG has no container of this name", name)
    descriptor = sdfg.arrays[name]
    if type(descriptor) not in (data.Array, data.Scalar):
        return Refusal("The container is not a plain array or scalar", name, type(descriptor).__name__)
    if any(offset != 0 for offset in descriptor.offset):
        return Refusal("The container has an index offset", name)
    return None


def may_share_memory(state: SDFGState, name: str) -> Refusal | None:
    """
    Gives the reason for which another name in a state may stand for the memory of a container.

    :param state: The state.
    :param name: The name of the container.
    :return: The reason, or None if no view of the container and no reference is used in the state.
    """
    sdfg = state.sdfg
    for node in state.data_nodes():
        descriptor = sdfg.arrays[node.data.split(".")[0]]
        if isinstance(descriptor, data.Reference):
            return Refusal("The state uses a reference, which may point to the container", node, name)
        if isinstance(descriptor, data.View):
            viewed = sdutil.get_last_view_node(state, node)
            if viewed is None or viewed.data.split(".")[0] == name:
                return Refusal("The state uses a view of the container", node, name)
    return None


def redirect_memlets(state: SDFGState, name: str, region: Region) -> bool | Refusal:
    """
    Rewrites every memlet of a state that moves elements of a container, so that it moves the same elements of the
    region that holds them.

    :param state: The state.
    :param name: The name of the container whose elements the region holds.
    :param region: The region.
    :return: True, or the reason for which a memlet cannot be rewritten.
    :note: Changes the program also if it refuses; to be called by a safe change, which undoes it.
    """
    sdfg = state.sdfg
    for edge in state.edges():
        memlet = edge.data
        if memlet.is_empty():
            continue
        memlet.try_initialize(sdfg, state, edge)
        if memlet.data == name:
            translated = region.translate(memlet.subset)
            if not translated:
                return Refusal("A memlet on the container cannot be translated", edge, cause=translated)
            memlet.data = region.container
            memlet.subset = translated
        else:
            touches = [
                node for node in (edge.src, edge.dst) if isinstance(node, nodes.AccessNode) and node.data == name
            ]
            if not touches:
                continue
            if memlet.other_subset is None:
                return Refusal("A memlet at the container does not say which of its elements it moves", edge)
            translated = region.translate(memlet.other_subset)
            if not translated:
                return Refusal("A memlet at the container cannot be translated", edge, cause=translated)
            memlet.other_subset = translated
    return True


def code_gets_several_elements(state: SDFGState, name: str) -> graph.MultiConnectorEdge | None:
    """
    Finds a memlet that hands several elements of a container to code, which then depends on how the elements lie
    in memory.

    :param state: The state.
    :param name: The name of the container.
    :return: An edge with such a memlet, or None.
    """
    for edge in state.edges():
        if edge.data.data != name or edge.data.subset is None:
            continue
        if not isinstance(edge.src, nodes.CodeNode) and not isinstance(edge.dst, nodes.CodeNode):
            continue
        if edge.data.subset.num_elements() != 1:
            return edge
    return None


def copy_partner(
    sdfg: SDFG, state: SDFGState, node: nodes.AccessNode, copy_edge: graph.MultiConnectorEdge, partner: nodes.Node
) -> Region | Refusal:
    """
    Checks that an edge moves a whole container from or to a region of another container, and returns the region.

    :param sdfg: The SDFG.
    :param state: The state that contains the edge.
    :param node: The access node of the container that is moved as a whole.
    :param copy_edge: The edge between the two access nodes.
    :param partner: The node at the other end of the edge.
    :return: The region of the other container, or the reason for which the edge is not such a copy.
    """
    name = node.data
    descriptor = sdfg.arrays[name]
    if not isinstance(partner, nodes.AccessNode):
        return Refusal("The other end of the edge is not an access node", copy_edge)
    if "." in partner.data or partner.data == name:
        return Refusal("The other container is a member of a structure, or the container itself", partner)
    refusal = plain_array_refusal(sdfg, partner.data)
    if refusal is not None:
        return refusal
    other = sdfg.arrays[partner.data]
    if other.dtype != descriptor.dtype:
        return Refusal("The two containers differ in the type of their elements", name, partner)
    if other.may_alias or descriptor.may_alias:
        return Refusal("One of the two containers may share its memory with another container", name, partner)
    if state.entry_node(node) is not state.entry_node(partner):
        return Refusal("The two access nodes are in different scopes", node, partner)
    memlet = copy_edge.data
    if memlet.wcr is not None or memlet.dynamic:
        return Refusal("The edge combines values, or may move nothing", copy_edge)
    if copy_edge.src is node:
        own_subset = memlet.get_src_subset(copy_edge, state)
        region_subset = memlet.get_dst_subset(copy_edge, state)
    else:
        own_subset = memlet.get_dst_subset(copy_edge, state)
        region_subset = memlet.get_src_subset(copy_edge, state)
    # A copy whose memlet names the elements of one container only moves them to or from the beginning of the other
    # one, in as many elements as it names; this is the whole of the other container if the two have the same shape,
    # which is checked with the region
    if region_subset is None:
        region_subset = subsets.Range.from_array(other)
    if own_subset is None:
        own_subset = subsets.Range.from_array(descriptor)
    if own_subset is not None and own_subset != subsets.Range.from_array(descriptor):
        return Refusal("The edge does not move the whole container", copy_edge, own_subset)
    return region_for(descriptor, partner.data, region_subset)


def keeps_values_between_runs(descriptor: data.Data) -> bool:
    """
    Tells whether the elements of a transient have a value before the program writes them, namely the value that an
    earlier run of the program left there.

    For every other transient, an element that was never written has no defined value: a program that reads it means
    nothing in particular, and a change may let such a read see any value.

    :param descriptor: The descriptor of the transient.
    :return: True if elements that a run does not write keep their values.
    :note: This is the one place to extend when DaCe gets further lifetimes that outlast a run of the program (for
           example, one for the whole process).
    """
    return descriptor.lifetime is dtypes.AllocationLifetime.Persistent


def copy_candidate(sdfg: SDFG, name: str) -> tuple[SDFGState, nodes.AccessNode] | Refusal:
    """
    Checks what both ways of turning a copy into a view need of the container itself.

    :param sdfg: The SDFG.
    :param name: The name of the container.
    :return: The state and the only access node of the container, or the reason for which it cannot become a view.
    :note: Whether anything but access nodes and memlets uses the container is not checked here, but by
           :func:`make_view`, after the checks that cost less.
    """
    refusal = plain_array_refusal(sdfg, name)
    if refusal is not None:
        return refusal
    descriptor = sdfg.arrays[name]
    if not descriptor.transient:
        return Refusal("The container is part of the interface of the SDFG", name)
    if any(other.startswith(name + ".") for other in sdfg.arrays):
        return Refusal("The container has members with descriptors of their own", name)
    return single_access_node(sdfg, name)


def make_view(sdfg: SDFG, state: SDFGState, name: str, region: Region) -> Refusal | None:
    """
    Replaces the descriptor of a container by a view that lies in memory as a region of another container does.

    :param sdfg: The SDFG.
    :param state: The only state that uses the container.
    :param name: The name of the container.
    :param region: The region of the other container that holds its elements.
    :return: None, or the reason for which the container cannot lie in memory as the region does.
    :note: Changes the program also if it refuses; to be called by a safe change, which undoes it.
    """
    descriptor = sdfg.arrays[name]
    other = sdfg.arrays[region.container]
    if not region.has_layout_of(descriptor, other):
        edge = code_gets_several_elements(state, name)
        if edge is not None:
            return Refusal("Code gets several elements of the container, which lie differently in the region", edge)
    refusal = uses_beyond_dataflow(sdfg, name, state)
    if refusal is not None:
        return refusal
    view = data.ArrayView(
        dtype=descriptor.dtype,
        shape=descriptor.shape,
        storage=other.storage,
        location=other.location,
        strides=region.strides(other),
        allow_conflicts=other.allow_conflicts,
        may_alias=other.may_alias,
        alignment=other.alignment,
        debuginfo=descriptor.debuginfo,
        total_size=descriptor.total_size,
    )
    view.transient = True
    journal.touch(sdfg.arrays)
    sdfg.arrays[name] = view
    if other.storage != descriptor.storage:
        # The container lay in other memory than the region does: what used it must be able to reach that memory
        for edge in state.edges():
            if edge.data.data == name:
                refusal = placement.access_refusal(state, edge)
                if refusal is not None:
                    return Refusal(
                        "The container is used where the memory of the region cannot be reached", name, cause=refusal
                    )
    return None


@atom
def turn_copy_into_view_of_its_source(
    sdfg: SDFG, name: str, located: tuple[SDFGState, nodes.AccessNode] | Refusal | None = None
) -> bool | Refusal:
    """
    Makes a transient that is filled by one copy from a region of another container, and then only read, a view of
    that region.

    The readers of the view see what the copy saw only if the other container is not written between the copy and
    the readers. Every other access node of the other container that is written in the state must therefore come
    before the node that the copy reads from.

    :param sdfg: The SDFG.
    :param name: The name of the transient.
    :param located: The result of :func:`copy_candidate` for the transient, if the caller has it.
    :return: True, or the reason for which the transient does not become a view this way.
    """
    if located is None:
        located = copy_candidate(sdfg, name)
    if not located:
        return located
    state, node = located
    if state.in_degree(node) != 1:
        return Refusal("The container is not filled by exactly one edge", node)
    copy_edge = state.in_edges(node)[0]
    region = copy_partner(sdfg, state, node, copy_edge, copy_edge.src)
    if not region:
        return Refusal("The container is not filled by a copy of a region", node, cause=region)
    source = copy_edge.src
    refusal = may_share_memory(state, source.data)
    if refusal is not None:
        return refusal
    for other in state.data_nodes():
        if other is source or other.data.split(".")[0] != source.data:
            continue
        if state.in_degree(other) > 0 and not networkx.has_path(state.nx, other, source):
            return Refusal("The other container may be written after the copy was made", source.data, other)
    if any(edge.dst is source for edge in state.out_edges(node)):
        return Refusal("The container is copied back to the node it was copied from", node)

    refusal = make_view(sdfg, state, name, region)
    if refusal is not None:
        return refusal
    state.remove_edge(copy_edge)
    node.add_in_connector("views")
    state.add_edge(
        source, copy_edge.src_conn, node, "views", Memlet(data=source.data, subset=copy.deepcopy(region.subset))
    )
    return True


@atom
def turn_copy_into_view_of_its_destination(
    sdfg: SDFG, name: str, located: tuple[SDFGState, nodes.AccessNode] | Refusal | None = None
) -> bool | Refusal:
    """
    Makes a transient that the program writes and then copies as a whole into a region of another container,
    without using it for anything else, a view of that region.

    Before, the region got its new elements all at once, when the copy ran; through the view it gets them as they
    are written. This is the same only if nothing uses the other container in between: every other use of the
    other container in the state must come after the node that the copy writes to, or be over before the first
    write to the transient begins.

    The copy replaced the whole region, also by elements of the transient that the program never wrote. Those have
    no defined value, so the region may as well keep what it held. This does not hold for a transient that keeps its
    values between runs (:func:`keeps_values_between_runs`): there, every element would have to be known to be
    written, which the memlets of a program do not say exactly. Such a transient is refused.

    :param sdfg: The SDFG.
    :param name: The name of the transient.
    :param located: The result of :func:`copy_candidate` for the transient, if the caller has it.
    :return: True, or the reason for which the transient does not become a view this way.
    """
    if located is None:
        located = copy_candidate(sdfg, name)
    if not located:
        return located
    state, node = located
    if state.out_degree(node) != 1:
        return Refusal("The container is not read by exactly one edge", node)
    copy_edge = state.out_edges(node)[0]
    region = copy_partner(sdfg, state, node, copy_edge, copy_edge.dst)
    if not region:
        return Refusal("The container is not copied as a whole into a region", node, cause=region)
    destination = copy_edge.dst
    refusal = may_share_memory(state, destination.data)
    if refusal is not None:
        return refusal
    writers = state.in_edges(node)
    if any(edge.src is destination for edge in writers):
        return Refusal("The container is filled from the node it is copied to", node)
    starts = [begin for edge in writers for begin in states.write_starts(state, edge)]
    for other in state.data_nodes():
        if other is destination or other.data.split(".")[0] != destination.data:
            continue
        if networkx.has_path(state.nx, destination, other):
            continue
        # A use that is not after the copy must be over before the first write to the transient begins. A node
        # that both reads the other container and writes the transient does not count as over: its two
        # arguments would become the same memory.
        ends = [other] if state.in_degree(other) > 0 else []
        for edge in state.out_edges(other):
            if not edge.data.is_empty():
                ends.extend(states.read_ends(state, edge))
        over = state.entry_node(other) is None and all(
            end is not begin and networkx.has_path(state.nx, end, begin) for end in ends for begin in starts
        )
        if not over:
            return Refusal("The other container may be used before the copy was made", destination.data, other)
    for edge in state.edges():
        if edge.data.data == name and edge.data.wcr is not None:
            return Refusal("A memlet on the container combines its value with the one that is there", edge)
    if keeps_values_between_runs(sdfg.arrays[name]):
        return Refusal(
            "Elements that this run does not write keep their values of the last run, and the container is not "
            "known to be written as a whole",
            name,
        )

    refusal = make_view(sdfg, state, name, region)
    if refusal is not None:
        return refusal
    state.remove_edge(copy_edge)
    node.add_out_connector("views")
    state.add_edge(
        node,
        "views",
        destination,
        copy_edge.dst_conn,
        Memlet(data=destination.data, subset=copy.deepcopy(region.subset)),
    )
    return True


@atom
def turn_copy_into_view(sdfg: SDFG, name: str) -> bool | Refusal:
    """
    Makes a transient that only holds a copy of a region of another container a view of that region, in whichever
    of the two ways applies: :func:`turn_copy_into_view_of_its_source` or
    :func:`turn_copy_into_view_of_its_destination`.

    :param sdfg: The SDFG.
    :param name: The name of the transient.
    :return: True, or the reasons for which the transient does not become a view.
    """
    located = copy_candidate(sdfg, name)
    of_source = turn_copy_into_view_of_its_source(sdfg, name, located)
    if of_source:
        return True
    of_destination = turn_copy_into_view_of_its_destination(sdfg, name, located)
    if of_destination:
        return True
    return Refusal(
        f"The container is not a copy that can be a view. As a copy of its source: {of_source}",
        name,
        cause=of_destination,
    )


@atom
def inline_view(sdfg: SDFG, name: str) -> bool | Refusal:
    """
    Takes out a view of a region of another container: every memlet that named the view names the elements of the
    region instead, and the access node and the descriptor of the view are removed.

    The view must be nothing but a name for the region: its elements are the elements of the region, in the same
    order and at the same distances in memory. What the program computes does not enter.

    :param sdfg: The SDFG.
    :param name: The name of the view.
    :return: True, or the reason for which the view stays.
    """
    if name not in sdfg.arrays:
        return Refusal("The SDFG has no container of this name", name)
    descriptor = sdfg.arrays[name]
    if type(descriptor) is not data.ArrayView:
        return Refusal("The container is not a view of an array", name, type(descriptor).__name__)
    if any(offset != 0 for offset in descriptor.offset):
        return Refusal("The view has an index offset", name)
    located = single_access_node(sdfg, name)
    if not located:
        return located
    state, node = located
    view_edge = sdutil.get_view_edge(state, node)
    if view_edge is None:
        return Refusal("The view does not say which data it is a view of", node)
    reads = view_edge.dst is node
    viewed = view_edge.src if reads else view_edge.dst
    if not isinstance(viewed, nodes.AccessNode) or "." in viewed.data or viewed.data == name:
        return Refusal("The view is not directly connected to an access node of another container", view_edge)
    other = sdfg.arrays[viewed.data]
    if type(other) not in (data.Array, data.Scalar, data.ArrayView) or any(offset != 0 for offset in other.offset):
        return Refusal("The viewed container is not a plain array, scalar or view", viewed)
    if other.dtype != descriptor.dtype:
        return Refusal("The view gives the elements another type", name)
    memlet = view_edge.data
    own_subset = memlet.get_dst_subset(view_edge, state) if reads else memlet.get_src_subset(view_edge, state)
    region_subset = memlet.get_src_subset(view_edge, state) if reads else memlet.get_dst_subset(view_edge, state)
    if region_subset is None:
        return Refusal("The view does not say which region it is a view of", view_edge)
    if own_subset is not None and own_subset != subsets.Range.from_array(descriptor):
        return Refusal("The edge to the viewed data does not stand for the whole view", view_edge)
    region = region_for(descriptor, viewed.data, region_subset)
    if not region:
        return Refusal("The view does not have the shape of the region it views", name, cause=region)
    if not region.has_layout_of(descriptor, other):
        return Refusal("The elements of the view do not lie in memory as the elements of the region do", name)
    others_on_view_side = state.in_edges(node) if reads else state.out_edges(node)
    if len(others_on_view_side) != 1:
        return Refusal("The view has other edges on the side of the viewed data", node)
    users = state.out_edges(node) if reads else state.in_edges(node)
    if any((edge.dst if reads else edge.src) is viewed for edge in users):
        return Refusal("The view is also connected to the viewed node in the other direction", node)

    refusal = uses_beyond_dataflow(sdfg, name, state)
    if refusal is not None:
        return refusal
    state.remove_edge(view_edge)
    redirected = redirect_memlets(state, name, region)
    if not redirected:
        return redirected
    for edge in users:
        state.remove_edge(edge)
        if reads:
            state.add_edge(viewed, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        else:
            state.add_edge(edge.src, edge.src_conn, viewed, edge.dst_conn, edge.data)
    state.remove_node(node)
    sdfg.remove_data(name, validate=False)
    left = occurrences.uses(sdfg, name)
    if left:
        return Refusal("The view is still used after its memlets were redirected", name, *left)
    return True


@atom
def eliminate_container(sdfg: SDFG, name: str) -> bool | Refusal:
    """
    Eliminates a transient that only holds a copy of a region of another container: the transient becomes a view of
    the region (:func:`turn_copy_into_view`), and the view is taken out (:func:`inline_view`).

    :param sdfg: The SDFG.
    :param name: The name of the transient.
    :return: True, or the reason for which the transient is not eliminated.
    """
    viewed = turn_copy_into_view(sdfg, name)
    if not viewed:
        return Refusal("The container cannot become a view", name, cause=viewed)
    inlined = inline_view(sdfg, name)
    if not inlined:
        return Refusal("The container became a view, which cannot be taken out", name, cause=inlined)
    return True


def shifted_to_origin(subset: subsets.Subset, region: subsets.Range) -> subsets.Range | Refusal:
    """
    Translates a subset of a container into the subset of a copy of a region of the container that holds the same
    elements. The copy has the dimensions of the region and starts at index zero.

    :param subset: A subset of the container, inside of the region.
    :param region: The region that was copied, with unit steps.
    :return: The subset of the copy, or the reason for which it cannot be given.
    """
    if not isinstance(subset, subsets.Range) or any(tile_size != 1 for tile_size in subset.tile_sizes):
        return Refusal("The subset is not a plain range", subset)
    if len(subset.ranges) != len(region.ranges):
        return Refusal("The subset does not have the dimensions of the region", subset, region)
    return subsets.Range(
        [(begin - start, end - start, step) for (begin, end, step), (start, _, _) in zip(subset.ranges, region.ranges)]
    )


def edges_that_continue(state: SDFGState, edge: graph.MultiConnectorEdge) -> list[graph.MultiConnectorEdge]:
    """
    Lists the edges that carry the data of an edge further into the scopes that it enters.

    :param state: The state.
    :param edge: An edge that reads from a container.
    :return: The edges below the given one in its memlet tree, without the edge itself and without what leads to it.
    """
    found: list[graph.MultiConnectorEdge] = []
    pending = list(state.memlet_tree(edge).children)
    while pending:
        tree_node = pending.pop()
        found.append(tree_node.edge)
        pending.extend(tree_node.children)
    return found


def memlet_that_may_leave_its_region(
    state: SDFGState, edge: graph.MultiConnectorEdge
) -> graph.MultiConnectorEdge | None:
    """
    Finds an edge, below a given one in its memlet tree, whose memlet is not known to stay inside of the region that
    the memlet on the edge above it names. The memlet outside of a scope is meant to cover what the scope uses, but
    nothing checks that it does.

    :param state: The state.
    :param edge: An edge that reads from a container.
    :return: None if every memlet below the edge stays inside of the region of the one above it, else such an edge.
    """
    pending = [state.memlet_tree(edge)]
    while pending:
        tree_node = pending.pop()
        above = tree_node.edge
        for child in tree_node.children:
            if not isinstance(above.dst, nodes.MapEntry) or above.data.subset is None:
                return child.edge
            used = propagation.propagate_memlet(state, child.edge.data, above.dst, union_inner_edges=False)
            if used.subset is None or not above.data.subset.covers(used.subset):
                return child.edge
            pending.append(child)
    return None


@atom
def insert_copy(
    state: SDFGState, edge: graph.MultiConnectorEdge, name: str | None = None
) -> nodes.AccessNode | Refusal:
    """
    Lets an edge between an access node and a computation go through a new transient.

    * An edge that *reads* a region of a container: the region is copied into the transient, and the computation
      reads the transient. If the edge enters a scope, the memlets inside the scope that continue it are translated
      as well. The copy is made where the read was, so it holds what the read would have seen.
    * An edge that reads a region *inside of a scope*, from the entry node of the scope: the copy is made inside
      of the scope, once for each of its iterations. The transient must have the same size in all of them, and
      nothing inside of the scope may write the container: the copy is made when an iteration begins, which is
      earlier than the read.
    * An edge that *writes* one element from a tasklet: the tasklet writes the transient, which is copied to the
      element. A write of more than one element is refused: the copy would also overwrite the elements that the
      computation leaves alone, with values that the transient never got.

    This is the way back from :func:`eliminate_container`.

    :param state: The state.
    :param edge: The edge. One of its ends is an access node of a plain array or scalar outside of scopes, or the
                 entry node of a scope that the data of such a container enters; the other end is not an access
                 node.
    :param name: A name for the transient; it is changed if it is in use.
    :return: The access node of the transient, or the reason for which no copy is inserted.
    """
    sdfg = state.sdfg
    memlet = edge.data
    in_scope = isinstance(edge.src, nodes.EntryNode) and not isinstance(edge.dst, nodes.ExitNode)
    reads = in_scope or isinstance(edge.src, nodes.AccessNode)
    node = edge.src if reads else edge.dst
    other = edge.dst if reads else edge.src
    if in_scope:
        if memlet.is_empty() or memlet.data is None or isinstance(other, nodes.AccessNode):
            return Refusal("The edge does not carry data from the entry node of a scope to a computation", edge)
        origin = state.memlet_path(edge)[0].src
        if not isinstance(origin, nodes.AccessNode) or origin.data != memlet.data:
            return Refusal("The data of the edge does not come from an access node of its container", edge, origin)
        container = memlet.data
    else:
        if not isinstance(node, nodes.AccessNode) or isinstance(other, nodes.AccessNode):
            return Refusal("The edge does not connect an access node with a computation", edge)
        if state.entry_node(node) is not None:
            return Refusal("The access node is inside of a scope", node)
        container = node.data
    refusal = plain_array_refusal(sdfg, container)
    if refusal is not None:
        return refusal
    descriptor = sdfg.arrays[container]
    if memlet.is_empty() or memlet.data != container or memlet.other_subset is not None or memlet.wcr is not None:
        return Refusal("The memlet is not a plain read or write of a region of the container", edge)
    region = memlet.subset
    if not isinstance(region, subsets.Range) or any(tile_size != 1 for tile_size in region.tile_sizes):
        return Refusal("The region is not a plain range", region)
    if any(not same_value(step, 1) for _, _, step in region.ranges):
        return Refusal("The region has a step other than one", region)

    if in_scope:
        refusal = may_share_memory(state, container)
        if refusal is not None:
            return refusal
        local_names: set[str] = set()
        scope_entry = node
        while scope_entry is not None:
            local_names.update(scope_entry.map.params if isinstance(scope_entry, nodes.MapEntry) else [])
            local_names.update([scope_entry.consume.pe_index] if isinstance(scope_entry, nodes.ConsumeEntry) else [])
            local_names.update(inner.dst_conn for inner in sdutil.dynamic_map_inputs(state, scope_entry))
            scope_entry = state.entry_node(scope_entry)
        size_names = {
            str(symbol) for extent in region.size() for symbol in symbolic.pystr_to_symbolic(extent).free_symbols
        }
        if size_names & local_names:
            return Refusal("The size of the region differs between the iterations of the scope", region, node)
        body = state.scope_subgraph(node)
        for inner in body.edges():
            written = inner.dst if isinstance(inner.dst, nodes.AccessNode) else None
            if inner.dst is state.exit_node(node) or written is not None:
                if not inner.data.is_empty() and inner.data.data.split(".")[0] == container:
                    return Refusal("The scope writes the container that it would read a copy of", container, inner)
                if written is not None and written.data.split(".")[0] == container:
                    return Refusal("The scope writes the container that it would read a copy of", container, inner)
    if reads:
        leaving = memlet_that_may_leave_its_region(state, edge)
        if leaving is not None:
            return Refusal(
                "A memlet inside of the scope is not known to stay inside of the region that is copied", leaving
            )
        continued = edges_that_continue(state, edge)
        for inner in continued:
            if inner.data.data != container or inner.data.other_subset is not None or inner.data.wcr is not None:
                return Refusal(
                    "A memlet that continues the edge in a scope is not a plain read of the container", inner
                )
    else:
        if not isinstance(other, nodes.Tasklet) or memlet.dynamic:
            return Refusal("Only a write that a tasklet always makes can go through a copy", edge)
        if not same_value(region.num_elements(), 1):
            return Refusal("The write is not known to be of exactly one element", edge, region)
        continued = []

    new_name, _ = sdfg.add_transient(
        name or f"{container}_copy",
        region.size(),
        descriptor.dtype,
        storage=dtypes.StorageType.Default if in_scope else descriptor.storage,
        find_new_name=True,
    )
    whole = subsets.Range.from_array(sdfg.arrays[new_name])
    copy_node = state.add_access(new_name)
    for inner in continued:
        translated = shifted_to_origin(inner.data.subset, region)
        if isinstance(translated, Refusal):
            return Refusal("A memlet that continues the edge cannot be translated", inner, cause=translated)
        inner.data.data = new_name
        inner.data.subset = translated
    state.remove_edge(edge)
    moved = Memlet(data=new_name, subset=copy.deepcopy(whole), dynamic=memlet.dynamic, volume=memlet.volume)
    copied = Memlet(data=container, subset=copy.deepcopy(region), other_subset=copy.deepcopy(whole))
    if reads:
        state.add_edge(node, edge.src_conn, copy_node, None, copied)
        state.add_edge(copy_node, None, other, edge.dst_conn, moved)
    else:
        state.add_edge(other, edge.src_conn, copy_node, None, moved)
        state.add_edge(copy_node, None, node, edge.dst_conn, copied)
    return copy_node
