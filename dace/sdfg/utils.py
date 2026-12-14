# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Various utility functions to create, traverse, and modify SDFGs."""

import ast
import collections
import copy
import re
import time
import warnings
from collections.abc import Callable, Collection, Container, Generator, Iterable, Mapping, Sequence
from typing import Any, Optional

import numpy
import sympy

import dace.sdfg.nodes
from dace import config, dtypes
from dace import data as dt
from dace import graphlib as nx
from dace import memlet as mm
from dace import subsets as sbs
from dace.cli.progress import optional_progressbar
from dace.codegen import compiled_sdfg as csdfg
from dace.codegen import compiler as sdfg_compiler
from dace.frontend.python import astutils
from dace.ordered import OrderedSet
from dace.properties import CodeBlock
from dace.sdfg import graph as gr
from dace.sdfg import nodes as nd
from dace.sdfg import propagation
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.nodes import NestedSDFG, Node
from dace.sdfg.scope import ScopeSubgraphView
from dace.sdfg.sdfg import SDFG, InterstateEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    DataflowGraphView,
    LoopRegion,
    SDFGState,
    StateSubgraphView,
    SymbolResolver,
    UnstructuredControlFlow,
    sdfg_scope_symbols,
)


def node_path_graph(*args) -> gr.OrderedDiGraph:
    """
    Generates a path graph passing through the input nodes.

    The function generates a graph using as nodes the input arguments.
    Subsequently, it creates a path passing through all the nodes, in
    the same order as they were given in the function input.

    :param args: Variable number of nodes or a list of nodes.
    :return: A directed graph based on the input arguments.
    """

    # 1. Create new networkx directed graph.
    path = gr.OrderedDiGraph()
    # 2. Place input nodes in a list.
    if len(args) == 1 and isinstance(args[0], list):
        # Input is a single list of nodes.
        input_nodes = args[0]
    else:
        # Input is a variable number of nodes.
        input_nodes = list(args)
    # 3. Add nodes to the graph.
    path.add_nodes_from(input_nodes)
    # 4. Add path edges to the graph.
    for i in range(len(input_nodes) - 1):
        path.add_edge(input_nodes[i], input_nodes[i + 1], None)
    # 5. Return the graph.
    return path


def depth_limited_search(source, depth):
    """Return best node and its value using a limited-depth Search (depth-limited DFS)."""
    value = source.evaluate()
    if depth == 0:
        return source, value

    candidate = source
    candidate_value = value

    # Node, depth, children generator
    stack = [(source, 0, source.children_iter())]
    while stack:
        node, cur_depth, children = stack[-1]
        try:
            child = next(children)
            child_val = child.evaluate()
            # Check for best candidate
            if child_val > candidate_value:
                candidate = child
                candidate_value = child_val

            if cur_depth < depth - 1:
                stack.append((child, cur_depth + 1, child.children_iter()))
        except StopIteration:
            stack.pop()

    # Return maximal candidate
    return candidate, candidate_value


def depth_limited_dfs_iter(source, depth):
    """Produce nodes in a Depth-Limited DFS."""
    if depth == 0:
        yield source
        return

    # Node, depth, children generator
    stack = [(source, 0, source.children_iter())]
    while stack:
        node, cur_depth, children = stack[-1]
        try:
            child = next(children)
            yield child

            if cur_depth < depth - 1:
                stack.append((child, cur_depth + 1, child.children_iter()))
        except StopIteration:
            stack.pop()


def dfs_topological_sort(G, sources=None, condition=None, reverse=False):
    """
    Produce nodes in a depth-first topological ordering.

    The function produces nodes in a depth-first topological ordering
    (DFS to make sure maps are visited properly), with the condition
    that each node visited had all its predecessors visited. Applies
    for DAGs only, but works on any directed graph.

    :param G: An input DiGraph (assumed acyclic).
    :param sources: (optional) node or list of nodes that
                    specify starting point(s) for depth-first search and return
                    edges in the component reachable from source.
    :param reverse: If True, traverses the graph backwards from the sources.
    :return: A generator of nodes in the lastvisit depth-first-search.

    :note: Based on http://www.ics.uci.edu/~eppstein/PADS/DFS.py by D. Eppstein, July 2004.

    :note: If a source is not specified then a source is chosen arbitrarily and
           repeatedly until all components in the graph are searched.
    """
    is_dace_graph = isinstance(G, gr.Graph)
    if reverse:
        source_nodes = G.sink_nodes if is_dace_graph else None
        predecessors = G.successors
        neighbors = G.predecessors
    else:
        source_nodes = G.source_nodes if is_dace_graph else None
        predecessors = G.predecessors
        neighbors = G.successors

    if sources is None:
        # produce edges for all components
        nodes = list(source_nodes()) if source_nodes is not None else list(G)
        if len(nodes) == 0:
            nodes = G
    else:
        # produce edges for components with source
        try:
            nodes = iter(sources)
        except TypeError:
            nodes = [sources]

    visited = set()
    for start in nodes:
        if start in visited:
            continue
        yield start
        visited.add(start)
        stack = [(start, iter(neighbors(start)))]
        while stack:
            parent, children = stack[-1]
            try:
                child = next(children)
                if child not in visited:
                    # Make sure that all predecessors have been visited
                    skip = False
                    for pred in predecessors(child):
                        if pred not in visited:
                            skip = True
                            break
                    if skip:
                        continue

                    visited.add(child)
                    if condition is None or condition(parent, child):
                        yield child
                        stack.append((child, iter(neighbors(child))))
            except StopIteration:
                stack.pop()


def _find_nodes_impl(
    node_to_start: Node,
    state: SDFGState,
    forward: bool,
    seen: set[Node] | None,
) -> set[Node]:
    to_scan: list[Node] = [node_to_start]
    scanned_nodes: OrderedSet[Node] = OrderedSet() if seen is None else seen
    if forward:
        get_edges = state.out_edges
        get_node = lambda e: e.dst
    else:
        get_edges = state.in_edges
        get_node = lambda e: e.src
    while len(to_scan) != 0:
        node_to_scan = to_scan.pop()
        if node_to_scan in scanned_nodes:
            continue
        to_scan.extend(get_node(edge) for edge in get_edges(node_to_scan) if get_node(edge) not in scanned_nodes)
        scanned_nodes.add(node_to_scan)
    return scanned_nodes


def find_downstream_nodes(node_to_start: Node, state: SDFGState, seen: set[Node] | None = None) -> set[Node]:
    """Find all downstream nodes of `node_to_start`.

    The function will explore the state, similar to a BFS, just that the order in which the nodes of
    the dataflow is explored is unspecific. It is possible to pass a `set` of nodes that should be
    considered as already visited. It is important that the function will return the set of found
    nodes. In case `seen` was passed that `set` will be updated in place and be returned.

    :param node_to_start: Where to start the exploration of the state.
    :param state: The state on which we operate on.
    :param seen: The set of already seen nodes.

    :note: See also `find_upstream_nodes()` in case the dataflow should be explored in the reverse direction.
    """
    return _find_nodes_impl(node_to_start=node_to_start, state=state, seen=seen, forward=True)


def find_upstream_nodes(node_to_start: Node, state: SDFGState, seen: set[Node] | None = None) -> set[Node]:
    """Find all upstream nodes of `node_to_start`.

    The function will explore the state, similar to a BFS, just that the order in which the nodes of
    the dataflow is explored is unspecific. It is possible to pass a `set` of nodes that should be
    considered as already visited. It is important that the function will return the set of found
    nodes. In case `seen` was passed that `set` will be updated in place and be returned.

    The main difference to `find_downstream_nodes()` is that the dataflow is traversed in reverse
    order or "against the flow".

    :param node_to_start: Where to start the exploration of the state.
    :param state: The state on which we operate on.
    :param seen: The set of already seen nodes.
    """
    return _find_nodes_impl(node_to_start=node_to_start, state=state, seen=seen, forward=False)


class StopTraversal(Exception):
    """
    Special exception that stops DFS conditional traversal beyond the current node.

    :see: dfs_conditional
    """

    pass


def dfs_conditional(G, sources=None, condition=None, reverse=False, yield_parent=False):
    """
    Produce nodes in a depth-first ordering with an optional condition to stop traversal.
    If ``StopTraversal`` is raised during iteration, the outgoing edges of the current node
    will not be traversed.

    :param G: An input DiGraph (may have cycles).
    :param sources: (optional) node or list of nodes that
                    specify starting point(s) for depth-first search and return
                    edges in the component reachable from source. If None, traverses from
                    every node in the graph.
    :param condition: (optional) a callback that receives the traversed parent and child.
                      Called before each child node is traversed.
                      If it returns True, traversal proceeds normally. If False, the child
                      and reachable nodes are not traversed.
    :param reverse: If True, traverses the graph backwards from the sources.
    :param yield_parent: If True, yields a 2-tuple of (parent, child)
    :return: A generator of edges in the lastvisit depth-first-search.

    :note: Based on http://www.ics.uci.edu/~eppstein/PADS/DFS.py by D. Eppstein, July 2004.

    :note: If a source is not specified then a source is chosen arbitrarily and
           repeatedly until all components in the graph are searched.
    """
    if reverse:
        successors = G.predecessors
    else:
        successors = G.successors

    if sources is None:
        # produce edges for all components
        nodes = G
    else:
        # produce edges for components with source
        try:
            nodes = iter(sources)
        except TypeError:
            nodes = [sources]

    visited = set()
    for start in nodes:
        if start in visited:
            continue
        try:
            if yield_parent:
                yield None, start
            else:
                yield start
        except StopTraversal:
            return
        visited.add(start)
        stack = [(start, iter(successors(start)))]
        while stack:
            parent, children = stack[-1]
            try:
                child = next(children)
                if child not in visited:
                    visited.add(child)
                    if condition is None or condition(parent, child):
                        try:
                            if yield_parent:
                                yield parent, child
                            else:
                                yield child
                            stack.append((child, iter(successors(child))))
                        except StopTraversal:
                            pass
            except StopIteration:
                stack.pop()


def scope_aware_topological_sort(
    G: SDFGState,
    sources: Sequence[Node] | None = None,
    condition: Callable[[Node, Node], bool] | None = None,
    reverse: bool = False,
    visited: set[Node] | None = None,
):
    """
    Traverses an SDFG state in topological order, yielding one node at a time, with the requirement that every scope
    (e.g., map) is traversed continuously. This means that the sort will start on the outer nodes, and as it
    encounters an entry node it will traverse the scope completely, without skipping out of it,
    until all nodes in the scope (and sub-scopes) have been visited.

    :param G: The state to traverse.
    :param sources: An optional sequence of nodes to start traversal from. If not given, all source
                    (or sink) nodes will be used.
    :param condition: An optional callable that receives (current node, child node), and upon returning
                      False, will stop traversal of the child node and its descendants.
    :param reverse: If True, the graph will be traversed in reverse order (entering scopes via their exit node)
    :param visited: An optional set that will be filled with the visited nodes.
    """
    is_dace_graph = isinstance(G, gr.Graph)
    if reverse:
        source_nodes = G.sink_nodes if is_dace_graph else None
        predecessors = G.successors
        neighbors = G.predecessors
    else:
        source_nodes = G.source_nodes if is_dace_graph else None
        predecessors = G.predecessors
        neighbors = G.successors

    if sources is None:
        # produce edges for all components
        nodes = list(source_nodes()) if source_nodes is not None else list(G)
        if len(nodes) == 0:
            nodes = G
    else:
        # produce edges for components with source
        try:
            nodes = iter(sources)
        except TypeError:
            nodes = [sources]

    visited = visited if visited is not None else set()
    for start in nodes:
        if start in visited:
            continue
        yield start
        visited.add(start)
        stack = [(start, iter(neighbors(start)))]
        while stack:
            parent, children = stack[-1]
            try:
                child = next(children)
                if child not in visited:
                    # Make sure that all predecessors have been visited
                    skip = False
                    for pred in predecessors(child):
                        if pred not in visited:
                            skip = True
                            break
                    if skip:
                        continue

                    visited.add(child)
                    if (reverse and isinstance(child, dace.nodes.ExitNode)) or (
                        not reverse and isinstance(child, dace.nodes.EntryNode)
                    ):
                        if reverse:
                            entry = G.entry_node(child)
                            scope_subgraph = G.scope_subgraph(entry)
                        else:
                            scope_subgraph = G.scope_subgraph(child)
                        yield from scope_aware_topological_sort(
                            scope_subgraph, sources=[child], condition=condition, reverse=reverse, visited=visited
                        )
                    if condition is None or condition(parent, child):
                        yield child
                        stack.append((child, iter(neighbors(child))))
            except StopIteration:
                stack.pop()
    return visited


def nodes_in_all_simple_paths(G, source, target, condition: Callable[[Any], bool] = None) -> set[Any]:
    """
    Returns a set of nodes that appear in any of the paths from ``source``
    to ``targets``. Optionally, a condition can be given to control traversal.

    :param G: The graph to traverse.
    :param source: Source node.
    :param targets:

    :note: This algorithm uses a modified depth-first search, adapted from
           ``networkx.all_simple_paths``.

    :note: The algorithm is written for directed *graphs*. For multigraphs, use
           ``networkx.all_simple_paths``!

    References:
    [1] R. Sedgewick, "Algorithms in C, Part 5: Graph Algorithms", Addison Wesley Professional, 3rd ed., 2001.
    """

    cutoff = len(G) - 1
    result = set()
    visited = dict.fromkeys([source])
    targets = {target}
    stack = [iter(G[source])]
    while stack:
        children = stack[-1]
        child = next(children, None)
        if condition is not None:
            while child is not None and not condition(child):
                child = next(children, None)
        if child is None:
            stack.pop()
            visited.popitem()
        elif len(visited) < cutoff:
            if child in visited:
                continue
            if child is target:
                result.update(list(visited))
                result.add(child)
            visited[child] = None
            if targets - set(visited.keys()):  # expand stack until find all targets
                stack.append(iter(G[child]))
            else:
                visited.popitem()  # maybe other ways to child
        else:  # len(visited) == cutoff:
            for tgt in (targets & (set(children) | {child})) - set(visited.keys()):
                result.update(list(visited))
                result.add(tgt)
            stack.pop()
            visited.popitem()

    return result


def change_edge_dest(
    graph: gr.OrderedDiGraph,
    node_a: nd.Node | gr.OrderedMultiDiConnectorGraph,
    node_b: nd.Node | gr.OrderedMultiDiConnectorGraph,
):
    """Changes the destination of edges from node A to node B.

    The function finds all edges in the graph that have node A as their
    destination. It then creates a new edge for each one found,
    using the same source nodes and data, but node B as the destination.
    Afterwards, it deletes the edges found and inserts the new ones into
    the graph.

    :param graph: The graph upon which the edge transformations will be
                  applied.
    :param node_a: The original destination of the edges.
    :param node_b: The new destination of the edges to be transformed.
    """

    # Create new incoming edges to node B, by copying the incoming edges to
    # node A and setting their destination to node B.
    edges = list(graph.in_edges(node_a))
    for e in edges:
        # Delete the incoming edges to node A from the graph.
        graph.remove_edge(e)
        # Insert the new edges to the graph.
        if isinstance(e, gr.MultiConnectorEdge):
            graph.add_edge(e.src, e.src_conn, node_b, e.dst_conn, e.data)
        else:
            graph.add_edge(e.src, node_b, e.data)


def change_edge_src(
    graph: gr.OrderedDiGraph,
    node_a: nd.Node | gr.OrderedMultiDiConnectorGraph,
    node_b: nd.Node | gr.OrderedMultiDiConnectorGraph,
):
    """Changes the sources of edges from node A to node B.

    The function finds all edges in the graph that have node A as their
    source. It then creates a new edge for each one found, using the same
    destination nodes and data, but node B as the source. Afterwards, it
    deletes the edges
    found and inserts the new ones into the graph.

    :param graph: The graph upon which the edge transformations will be
                  applied.
    :param node_a: The original source of the edges to be transformed.
    :param node_b: The new source of the edges to be transformed.
    """

    # Create new outgoing edges from node B, by copying the outgoing edges from
    # node A and setting their source to node B.
    edges = list(graph.out_edges(node_a))
    for e in edges:
        # Delete the outgoing edges from node A from the graph.
        graph.remove_edge(e)
        # Insert the new edges to the graph.
        if isinstance(e, gr.MultiConnectorEdge):
            graph.add_edge(node_b, e.src_conn, e.dst, e.dst_conn, e.data)
        else:
            graph.add_edge(node_b, e.dst, e.data)


ParamsType = list["dace.symbolic.symbol"]
RangesType = list[sbs.Subset]


def merge_maps(
    graph: SDFGState,
    outer_map_entry: nd.MapEntry,
    outer_map_exit: nd.MapExit,
    inner_map_entry: nd.MapEntry,
    inner_map_exit: nd.MapExit,
    param_merge: Callable[[ParamsType, ParamsType], ParamsType] = lambda p1, p2: p1 + p2,
    range_merge: Callable[[RangesType, RangesType], RangesType] = lambda r1, r2: type(r1)(r1.ranges + r2.ranges),
) -> tuple[nd.MapEntry, nd.MapExit]:
    """Merges two maps (their entries and exits). It is assumed that the
    operation is valid."""

    outer_map = outer_map_entry.map
    inner_map = inner_map_entry.map

    # Create merged map by inheriting attributes from outer map and using
    # the merge functions for parameters and ranges.
    merged_map = copy.deepcopy(outer_map)
    merged_map.label = outer_map.label
    merged_map.params = param_merge(outer_map.params, inner_map.params)
    merged_map.range = range_merge(outer_map.range, inner_map.range)

    merged_entry = nd.MapEntry(merged_map)
    merged_entry.in_connectors = outer_map_entry.in_connectors
    merged_entry.out_connectors = outer_map_entry.out_connectors

    merged_exit = nd.MapExit(merged_map)
    merged_exit.in_connectors = outer_map_exit.in_connectors
    merged_exit.out_connectors = outer_map_exit.out_connectors

    graph.add_nodes_from([merged_entry, merged_exit])

    # Handle the case of dynamic map inputs in the inner map
    inner_dynamic_map_inputs = dynamic_map_inputs(graph, inner_map_entry)
    for edge in inner_dynamic_map_inputs:
        remove_conn = len(list(graph.out_edges_by_connector(edge.src, edge.src_conn))) == 1
        conn_to_remove = edge.src_conn[4:]
        if remove_conn:
            merged_entry.remove_in_connector("IN_" + conn_to_remove)
            merged_entry.remove_out_connector("OUT_" + conn_to_remove)
        merged_entry.add_in_connector(edge.dst_conn, inner_map_entry.in_connectors[edge.dst_conn])
        outer_edge = next(graph.in_edges_by_connector(outer_map_entry, "IN_" + conn_to_remove))
        graph.add_edge(outer_edge.src, outer_edge.src_conn, merged_entry, edge.dst_conn, outer_edge.data)
        if remove_conn:
            graph.remove_edge(outer_edge)

    # Redirect inner in edges.
    for edge in graph.out_edges(inner_map_entry):
        if edge.src_conn is None:  # Empty memlets
            graph.add_edge(merged_entry, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            continue

        # Get memlet path and edge
        path = graph.memlet_path(edge)
        ind = path.index(edge)
        # Add an edge directly from the previous source connector to the
        # destination
        graph.add_edge(merged_entry, path[ind - 1].src_conn, edge.dst, edge.dst_conn, edge.data)

    # Redirect inner out edges.
    for edge in graph.in_edges(inner_map_exit):
        if edge.dst_conn is None:  # Empty memlets
            graph.add_edge(edge.src, edge.src_conn, merged_exit, edge.dst_conn, edge.data)
            continue

        # Get memlet path and edge
        path = graph.memlet_path(edge)
        ind = path.index(edge)
        # Add an edge directly from the source to the next destination
        # connector
        graph.add_edge(edge.src, edge.src_conn, merged_exit, path[ind + 1].dst_conn, edge.data)

    # Redirect outer edges.
    change_edge_dest(graph, outer_map_entry, merged_entry)
    change_edge_src(graph, outer_map_exit, merged_exit)

    # Clean-up
    graph.remove_nodes_from([outer_map_entry, outer_map_exit, inner_map_entry, inner_map_exit])

    return merged_entry, merged_exit


def canonicalize_memlet_trees_of_scope_node(
    state: SDFGState,
    scope_node: nd.EntryNode | nd.ExitNode,
) -> int:
    """Canonicalize the Memlet trees of a single scope nodes.

    The function will modify all Memlets that are adjacent to `scope_node` such that
    the Memlet always refers to the data that is on the outside.
    This function only operates on a single scope node, i.e. either a `MapEntry` or
    a `MapExit`, if you want to process a whole Map then you should use
    `canonicalize_memlet_trees_for_map()`.

    :param state: The SDFG state in which the scope to consolidate resides.
    :param scope_node: The scope node whose edges will be consolidated.
    :return: Number of modified Memlets.

    :note: This is the "historical" expected format of Memlet trees at scope nodes,
        which was present before the introduction of `other_subset`. Running this
        transformation might fix some issues.
    """
    if isinstance(scope_node, nd.EntryNode):
        may_have_dynamic_map_range = True
        is_downward_tree = True
        outer_edges = state.in_edges(scope_node)
        get_outer_edge_connector = lambda e: e.dst_conn
        inner_edges_for = lambda conn: state.out_edges_by_connector(scope_node, conn)
        inner_prefix = "OUT_"
        outer_prefix = "IN_"

        def get_outer_data(e: MultiConnectorEdge[dace.Memlet]):
            mpath = state.memlet_path(e)
            assert isinstance(mpath[0].src, nd.AccessNode)
            return mpath[0].src.data

    else:
        may_have_dynamic_map_range = False
        is_downward_tree = False
        outer_edges = state.out_edges(scope_node)
        get_outer_edge_connector = lambda e: e.src_conn
        inner_edges_for = lambda conn: state.in_edges_by_connector(scope_node, conn)
        inner_prefix = "IN_"
        outer_prefix = "OUT_"

        def get_outer_data(e: MultiConnectorEdge[dace.Memlet]):
            mpath = state.memlet_path(e)
            assert isinstance(mpath[-1].dst, nd.AccessNode)
            return mpath[-1].dst.data

    def swap_prefix(conn: str) -> str:
        if conn.startswith(inner_prefix):
            return outer_prefix + conn[len(inner_prefix) :]
        else:
            assert conn.startswith(outer_prefix), (
                f"Expected connector to start with '{outer_prefix}', but it was '{conn}'."
            )
            return inner_prefix + conn[len(outer_prefix) :]

    modified_memlet = 0
    for outer_edge in outer_edges:
        outer_edge_connector = get_outer_edge_connector(outer_edge)
        if may_have_dynamic_map_range and (not outer_edge_connector.startswith(outer_prefix)):
            continue
        assert outer_edge_connector.startswith(outer_prefix)
        corresponding_inner_connector = swap_prefix(outer_edge_connector)

        # In case `scope_node` is at the global scope it should be enough to run
        #  `outer_edge.data.data` but this way it is more in line with consolidate.
        outer_data = get_outer_data(outer_edge)

        for inner_edge in inner_edges_for(corresponding_inner_connector):
            for mtree in state.memlet_tree(inner_edge).traverse_children(include_self=True):
                medge: MultiConnectorEdge[dace.Memlet] = mtree.edge
                if medge.data.data == outer_data:
                    # This edge is already referring to the outer data, so no change is needed.
                    continue

                # Now we have to extract subset from the Memlet.
                if is_downward_tree:
                    subset = medge.data.get_src_subset(medge, state)
                    other_subset = medge.data.dst_subset
                else:
                    subset = medge.data.get_dst_subset(medge, state)
                    other_subset = medge.data.src_subset

                # Now update them correctly.
                medge.data._data = outer_data
                medge.data._subset = subset
                medge.data._other_subset = other_subset
                medge.data.try_initialize(state.sdfg, state, medge)
                modified_memlet += 1

    return modified_memlet


def canonicalize_memlet_trees_for_map(
    state: SDFGState,
    map_node: nd.EntryNode | nd.ExitNode,
) -> int:
    """Canonicalize the Memlets of an entire Map scope.

    This function is similar to `canonicalize_memlet_trees_of_scope_node()`, but it acts
    on both scope nodes, i.e. `MapEntry` and `MapExit`, that constitute the Map scope.
    The function returns the number of canonicalized Memlets.

    :param state: The state that contains the Map.
    :param map_node: Either the `MapEntry` or `MapExit` node of the map that should be canonicalized.
    """
    if isinstance(map_node, nd.MapEntry):
        me = map_node
        mx = state.exit_node(me)
    else:
        assert isinstance(map_node, nd.MapExit)
        mx = map_node
        me = state.entry_node(mx)

    ret = canonicalize_memlet_trees_of_scope_node(state, me)
    ret += canonicalize_memlet_trees_of_scope_node(state, mx)
    return ret


def canonicalize_memlet_trees(
    sdfg: "dace.SDFG",
    starting_scope: Optional["dace.sdfg.scope.ScopeTree"] = None,
) -> int:
    """Canonicalize the Memlet trees of all scopes in the SDFG.

    This function runs `canonicalize_memlet_trees_of_scope_node()` on all scopes
    in the SDFG. Note that this function does not recursively processes
    nested SDFGs.

    :param sdfg: The SDFG to consolidate.
    :param starting_scope: If not None, starts with a certain scope. Note in that
        mode only the state in which the scope is located will be processes.
    :return: Number of modified Memlets.
    """

    total_modified_memlets = 0
    for state in sdfg.states():
        # Start bottom-up
        if starting_scope is not None and starting_scope.entry not in state.nodes():
            continue

        queue = [starting_scope] if starting_scope else state.scope_leaves()
        next_queue = []
        while len(queue) > 0:
            for scope in queue:
                if scope.entry is not None:
                    total_modified_memlets += canonicalize_memlet_trees_of_scope_node(state, scope.entry)
                if scope.exit is not None:
                    total_modified_memlets += canonicalize_memlet_trees_of_scope_node(state, scope.exit)
                if scope.parent is not None:
                    next_queue.append(scope.parent)
            queue = next_queue
            next_queue = []

        if starting_scope is not None:
            # No need to traverse other states
            break

    return total_modified_memlets


def reanchor_stranded_ordering(state: SDFGState, outer: Node, anchor: Node, is_input: bool) -> bool:
    """Move ``outer``'s ordering edges to ``anchor`` when the fold left ``outer`` unwritten.

    Only for a folded WRITE, and only once ``outer`` has no producer left: then ``anchor`` stands for
    the write ``outer`` received, so a happens-after on ``outer`` means a happens-after on
    ``anchor``. Transfers are left alone -- a read of a node nothing writes is a different
    defect, and silently re-pointing it would hide it.

    :param state: State holding both nodes.
    :param outer: The stranded outer endpoint of the folded edge.
    :param anchor: A node that completes with the absorbed write and precedes nothing ordered after
                   ``outer`` -- the node that delivered the write to ``outer``, or the access node
                   that absorbed it when no later scope writes that node.
    :param is_input: Whether the folded edge was an input; nothing is done if so.
    :returns: ``True`` if the ordering was moved.
    """
    if is_input or anchor is outer:
        return False
    # Either endpoint can already be gone: the caller removes the folded path first, and a path can
    # take its own root with it. Nothing to re-anchor then, and querying a removed node raises.
    nodes = state.nodes()
    if outer not in nodes or anchor not in nodes:
        return False
    if state.in_edges(outer):
        return False  # still written: its ordering still means what it says
    ordering = [e for e in state.out_edges(outer) if e.data.is_empty()]
    if not ordering or len(ordering) != state.out_degree(outer):
        return False
    for e in ordering:
        # A fresh Memlet per edge -- never the object the old edge carried.
        state.add_nedge(anchor, e.dst, dace.Memlet())
        state.remove_edge(e)
    if state.degree(outer) == 0:
        state.remove_node(outer)
    return True


def ordering_can_move(state: SDFGState, old: Node, first: Node | None, last: Node) -> bool:
    """Whether :func:`move_ordering` can hand ``old``'s ordering edges to ``first`` and ``last`` without a cycle.

    ``None`` for ``first`` refuses any ordering edge into ``old``.
    """
    for e in state.in_edges(old):
        if e.data.is_empty() and (first is None or nx.has_path(state._nx, first, e.src)):
            return False
    return not any(nx.has_path(state._nx, e.dst, last) for e in state.out_edges(old) if e.data.is_empty())


def move_ordering(state: SDFGState, old: Node, first: Node | None, last: Node) -> None:
    """Re-attach the ordering (empty-memlet) edges of ``old``, which is about to go: what ran before ``old`` now runs
    before ``first``, the earliest node taking its place, and what waited for ``old`` waits for ``last``, the latest.

    An ordering edge is a happens-before; dropping it with ``old`` would let the nodes it held apart run in either
    order. Check :func:`ordering_can_move` first.
    """
    for e in [e for e in state.all_edges(old) if e.data.is_empty()]:
        src, dst = (last, e.dst) if e.src is old else (e.src, first)
        state.remove_edge(e)
        if src is not dst and not state.edges_between(src, dst):
            state.add_nedge(src, dst, dace.Memlet())


def reanchor_stranded_read(state: SDFGState, outer: Node, anchor: Node) -> bool:
    """Move ``outer``'s ordering edges to ``anchor`` when the fold took ``outer``'s only read.

    ``anchor`` now performs the read ``outer`` did, so a happens-before on ``outer`` is one on
    ``anchor``. Left in place, ``outer`` is reached by ordering alone and read by nothing: a sink
    inside the enclosing scope, which every scope walk then trips on.

    :param state: State holding both nodes.
    :param outer: The read node the fold left without an out-edge.
    :param anchor: The read node that absorbed the folded read.
    :returns: ``True`` if the ordering was moved.
    """
    nodes = state.nodes()
    if not isinstance(outer, nd.AccessNode) or anchor is outer or outer not in nodes or anchor not in nodes:
        return False
    if state.out_degree(outer):
        return False
    ordering = state.in_edges(outer)
    if not ordering or not all(e.data.is_empty() for e in ordering):
        return False
    for e in ordering:
        if not state.edges_between(e.src, anchor):
            state.add_nedge(e.src, anchor, dace.Memlet())
        state.remove_edge(e)
    state.remove_node(outer)
    return True


def consolidate_edges_scope(
    state: SDFGState, scope_node: nd.EntryNode | nd.ExitNode, symbols: Optional["SymbolResolver"] = None
) -> int:
    """
    Union scope-entering memlets relating to the same data node in a scope.
    This effectively reduces the number of connectors and allows more
    transformations to be performed, at the cost of losing the individual
    per-tasklet memlets.

    :param state: The SDFG state in which the scope to consolidate resides.
    :param scope_node: The scope node whose edges will be consolidated.
    :param symbols: The ``SymbolResolver`` of the ongoing consolidation, one is made if not given.
    :return: Number of edges removed.
    """
    if scope_node is None:
        return 0
    data_to_conn = {}
    consolidated = 0
    if isinstance(scope_node, nd.EntryNode):
        outer_edges = state.in_edges
        inner_edges = state.out_edges
        inner_conn = lambda e: e.src_conn
        remove_outer_connector = scope_node.remove_in_connector
        remove_inner_connector = scope_node.remove_out_connector
        prefix, oprefix = "IN_", "OUT_"

        def get_outer_data(e: MultiConnectorEdge[dace.Memlet]):
            mpath = state.memlet_path(e)
            src = mpath[0].src
            assert isinstance(src, nd.AccessNode)
            # A written access node is its own program point: folding a read taken through it into
            # a read of the same container taken elsewhere would move it across that write.
            if any(not ie.data.is_empty() for ie in state.in_edges(src)):
                return (src.data, src)
            return (src.data, None)

        def get_outer_subset(e: MultiConnectorEdge[dace.Memlet]):
            return e.data.get_src_subset(e, state)

        def set_outer_subset(e: MultiConnectorEdge[dace.Memlet], new_subset: sbs.Subset):
            e.data.src_subset = new_subset

    else:
        outer_edges = state.out_edges
        inner_edges = state.in_edges
        inner_conn = lambda e: e.dst_conn
        remove_outer_connector = scope_node.remove_out_connector
        remove_inner_connector = scope_node.remove_in_connector
        prefix, oprefix = "OUT_", "IN_"

        def get_outer_data(e: MultiConnectorEdge[dace.Memlet]):
            mpath = state.memlet_path(e)
            assert isinstance(mpath[-1].dst, nd.AccessNode)
            return mpath[-1].dst.data

        def get_outer_subset(e: MultiConnectorEdge[dace.Memlet]):
            return e.data.get_dst_subset(e, state)

        def set_outer_subset(e: MultiConnectorEdge[dace.Memlet], new_subset: sbs.Subset):
            e.data.dst_subset = new_subset

    edges_by_connector = collections.defaultdict(list)
    # Ordered: the disjointness guard below keeps the first write of an overlapping pair and refuses
    # the rest, so a plain set would let PYTHONHASHSEED decide which one survives.
    connectors_to_remove = OrderedSet()
    for e in inner_edges(scope_node):
        if e.data.is_empty():
            continue
        conn = inner_conn(e)
        edges_by_connector[conn].append(e)
        odata = get_outer_data(e)
        if odata not in data_to_conn:
            data_to_conn[odata] = conn
        elif data_to_conn[odata] != conn:  # Need to consolidate
            connectors_to_remove.add(conn)

    if not connectors_to_remove:
        return 0
    # Per retained (write-side) connector, the exact subset of each write folded into it so far; ``sbs.union`` only
    # computes a bounding box, so candidates are checked against the precise per-write subsets
    merged_write_subsets: dict[str, list[sbs.Subset]] = collections.defaultdict(list)

    # Facts outside the scope
    facts = (symbols if symbols is not None else SymbolResolver()).facts_at(
        state, scope_node if isinstance(scope_node, nd.EntryNode) else state.entry_node(scope_node)
    )
    for conn in connectors_to_remove:
        e = edges_by_connector[conn][0]
        odata = get_outer_data(e)
        offset = 3 if conn.startswith("IN_") else (4 if conn.startswith("OUT_") else len(oprefix))
        # Outer side of the scope - find the edges first, mutate nothing yet
        target_conn = prefix + data_to_conn[odata][offset:]
        conn_to_remove = prefix + conn[offset:]
        if isinstance(scope_node, nd.EntryNode):
            out_edges = [ed for ed in outer_edges(scope_node) if ed.dst_conn == target_conn]
            edges_to_remove = [ed for ed in outer_edges(scope_node) if ed.dst_conn == conn_to_remove]
        else:
            out_edges = [ed for ed in outer_edges(scope_node) if ed.src_conn == target_conn]
            edges_to_remove = [ed for ed in outer_edges(scope_node) if ed.src_conn == conn_to_remove]
        assert len(edges_to_remove) == 1 and len(out_edges) == 1
        edge_to_remove = edges_to_remove[0]
        out_edge = out_edges[0]

        if isinstance(scope_node, nd.ExitNode):
            # These are two write paths merging into one outer edge. Consolidation drops
            # one of the writes' individual position in program order, so it is only safe
            # when the subsets provably cannot overlap: anything but a proven FALSE means "may overlap".
            incoming = get_outer_subset(edge_to_remove)
            history = merged_write_subsets[target_conn]
            if not history:
                history.append(get_outer_subset(out_edge))
            if any(sbs.intersects(incoming, prior, facts) is not dace.symbolic.Truth.FALSE for prior in history):
                continue
            # The dropped write's node may order a later scope that itself writes the kept node;
            # moving that ordering onto the kept node would close a cycle, and dropping it would
            # lose a happens-before. Keep both writes apart instead.
            if any(
                nx.has_path(state._nx, oe.dst, out_edge.dst)
                for oe in state.out_edges(edge_to_remove.dst)
                if oe.data.is_empty()
            ):
                continue
            history.append(incoming)
        else:
            # The folded read's node can also carry ordering edges in. Once the fold takes its only
            # read, those move to the read that absorbed it (below), unless that read already
            # precedes one of their sources.
            read_from, absorbing = edge_to_remove.src, out_edge.src
            if state.out_degree(read_from) == 1 and any(
                nx.has_path(state._nx, absorbing, ie.src) for ie in state.in_edges(read_from) if ie.data.is_empty()
            ):
                continue

        remove_outer_connector(conn_to_remove)
        set_outer_subset(out_edge, sbs.union(get_outer_subset(out_edge), get_outer_subset(edge_to_remove), facts))

        # The disjointness test above reasons about DATA. The dropped edge is also a program point:
        # whatever it wrote to is where some later scope's happens-before may be anchored, and once
        # nothing writes that node the constraint means nothing. Captured before the removal, since
        # the removal is what strands it.
        stranded, absorbed = edge_to_remove.dst, out_edge.dst

        # Check if dangling connectors have been created and remove them,
        # as well as their parent edges
        remove_edge_and_dangling_path(state, edge_to_remove)
        if isinstance(scope_node, nd.ExitNode):
            reanchor_stranded_ordering(state, stranded, absorbed, False)
        else:
            reanchor_stranded_read(state, read_from, absorbing)

        consolidated += 1
        # Inner side of the scope - remove and reconnect
        if isinstance(scope_node, nd.EntryNode):
            remove_inner_connector(e.src_conn)
            for e in edges_by_connector[conn]:
                e._src_conn = data_to_conn[odata]
        else:
            remove_inner_connector(e.dst_conn)
            for e in edges_by_connector[conn]:
                e._dst_conn = data_to_conn[odata]

    return consolidated


def remove_edge_and_dangling_path(state: SDFGState, edge: MultiConnectorEdge) -> int:
    """
    Removes an edge and all of its parent edges in a memlet path, including now
    unused connectors. Furthermore, all nodes that become isolated are also
    removed from the state.

    :param state: The state in which the edge exists.
    :param edge: The edge to remove.
    """

    if edge.data.is_empty():
        state.remove_edge(edge)
        if state.degree(edge.dst) == 0:
            state.remove_node(edge.dst)
        if state.degree(edge.src) == 0:
            state.remove_node(edge.src)
        return 1

    # Traverse tree upwards, removing edges and connectors as necessary
    mtree = state.memlet_tree(edge)
    curr_tree = mtree
    nb_removed_edges = 0
    while curr_tree is not None:
        curr_edge = curr_tree.edge
        assert not curr_edge.data.is_empty()
        state.remove_edge(curr_edge)
        nb_removed_edges += 1

        if curr_tree.downwards:
            if state.degree(curr_edge.dst) == 0:
                # If target node is isolated we can remove it.
                state.remove_node(curr_edge.dst)
            else:
                # If the node is not isolated we must look at its connectors and clean them.
                if isinstance(curr_edge.dst, nd.EntryNode) and curr_edge.dst_conn.startswith("IN_"):
                    curr_edge.dst.remove_out_connector("OUT_" + curr_edge.dst_conn[3:])
                if (
                    curr_edge.dst_conn
                    and len(list(state.in_edges_by_connector(curr_edge.dst, curr_edge.dst_conn))) == 0
                ):
                    curr_edge.dst.remove_in_connector(curr_edge.dst_conn)

            # There is a fan-out, i.e. the `curr_edge.src_conn` is still in use and we are done here.
            if len(list(state.out_edges_by_connector(curr_edge.src, curr_edge.src_conn))) != 0:
                return nb_removed_edges

        else:
            if state.degree(curr_edge.src) == 0:
                state.remove_node(curr_edge.src)
            else:
                if isinstance(curr_edge.src, nd.ExitNode) and curr_edge.src_conn.startswith("OUT_"):
                    curr_edge.src.remove_in_connector("IN_" + curr_edge.src_conn[4:])
                if (
                    curr_edge.src_conn
                    and len(list(state.out_edges_by_connector(curr_edge.src, curr_edge.src_conn))) == 0
                ):
                    curr_edge.src.remove_out_connector(curr_edge.src_conn)

            # The connector might be collecting.
            if len(list(state.in_edges_by_connector(curr_edge.dst, curr_edge.dst_conn))) != 0:
                return nb_removed_edges

        # Continue traversing tree upwards
        curr_tree = curr_tree.parent

    # Check if an isolated node have been created at the root and remove
    root_edge = mtree.root().edge
    root_node: nd.Node = root_edge.src if mtree.downwards else root_edge.dst
    if state.degree(root_node) == 0:
        state.remove_node(root_node)

    return nb_removed_edges


def consolidate_edges(
    sdfg: SDFG,
    starting_scope=None,
    propagate: bool = True,
) -> int:
    """
    Union scope-entering memlets relating to the same data node in all states.
    This effectively reduces the number of connectors and allows more
    transformations to be performed, at the cost of losing the individual
    per-tasklet memlets.

    :param sdfg: The SDFG to consolidate.
    :param starting_scope: If not None, starts with a certain scope
    :param propagate: If True, applies memlet propagation after consolidation
    :return: Number of edges removed.
    """
    from dace.sdfg.propagation import propagate_memlets_scope

    # What is visible at SDFG scope is fixed for the whole call: consolidation unions edges inside
    # a scope and propagation rewrites memlet subsets, so neither adds a symbol, a descriptor or an
    # interstate edge. Rebuilding it per scope walked every descriptor again -- 93% of this
    # function's time on CloudSC.
    resolver = SymbolResolver(sdfg, sdfg_scope_symbols(sdfg)) if propagate else SymbolResolver()

    total_consolidated = 0
    for state in sdfg.states():
        # Start bottom-up
        if starting_scope and starting_scope.entry not in state.nodes():
            continue

        queue = [starting_scope] if starting_scope else state.scope_leaves()
        next_queue = []
        while len(queue) > 0:
            for scope in queue:
                entry_consolidated = consolidate_edges_scope(state, scope.entry, resolver)
                exit_consolidated = consolidate_edges_scope(state, scope.exit, resolver)
                total_consolidated += entry_consolidated + exit_consolidated

                # Repropagate memlets
                if propagate:
                    propagate_memlets_scope(
                        sdfg, state, scope, entry_consolidated > 0, exit_consolidated > 0, symbols=resolver
                    )

                if scope.parent is not None:
                    next_queue.append(scope.parent)
            queue = next_queue
            next_queue = []

        if starting_scope is not None:
            # No need to traverse other states
            break

    return total_consolidated


def is_array_stream_view(sdfg: SDFG, dfg: SDFGState, node: nd.AccessNode):
    """Test whether a stream is directly connected to an array."""

    # Test all memlet paths from the array. If the path goes directly
    # to/from a stream, construct a stream array view
    all_source_paths = []
    source_paths = []
    all_sink_paths = []
    sink_paths = []
    for e in dfg.in_edges(node):
        src_node = dfg.memlet_path(e)[0].src
        # Append empty path to differentiate between a copy and an array-view
        if isinstance(src_node, nd.CodeNode):
            all_source_paths.append(None)
        # Append path from source node
        if isinstance(src_node, nd.AccessNode) and isinstance(src_node.desc(sdfg), dt.Array):
            source_paths.append(src_node)
    for e in dfg.out_edges(node):
        sink_node = dfg.memlet_path(e)[-1].dst

        # Append empty path to differentiate between a copy and an array-view
        if isinstance(sink_node, nd.CodeNode):
            all_sink_paths.append(None)
        # Append path to sink node
        if isinstance(sink_node, nd.AccessNode) and isinstance(sink_node.desc(sdfg), dt.Array):
            sink_paths.append(sink_node)

    all_sink_paths.extend(sink_paths)
    all_source_paths.extend(source_paths)

    # Special case: stream can be represented as a view of an array
    if (len(all_source_paths) > 0 and len(sink_paths) == 1) or (len(all_sink_paths) > 0 and len(source_paths) == 1):
        # TODO: What about a source path?
        if not sink_paths:
            return False  # E.g., a stream that is filled from an array and consumed by code in the same state
        arrnode = sink_paths[0]
        # Only works if the stream itself is not an array of streams
        if list(node.desc(sdfg).shape) == [1]:
            node.desc(sdfg).sink = arrnode.data  # For memlet generation
            arrnode.desc(sdfg).src = node.data  # TODO: Move src/sink to node, not array
            return True
    return False


def get_view_node(state: DataflowGraphView, view: nd.AccessNode) -> nd.AccessNode:
    """
    Given a view access node, returns the viewed access node
    if existent, else None
    """
    view_edge = get_view_edge(state, view)
    if view_edge is None:
        return None

    # Follow the memlet path
    memlet_path = state.memlet_path(view_edge)
    if view_edge.dst == view:
        return memlet_path[0].src
    return memlet_path[-1].dst


def get_last_view_node(state: SDFGState, view: nd.AccessNode) -> nd.AccessNode:
    """
    Given a view access node, returns the last viewed access node
    if existent, else None
    """
    sdfg = state.parent
    node = view
    desc = sdfg.arrays[node.data]
    # A view chain is only a chain if it ends. Two views that answer ``get_view_edge`` with each
    # other -- which a staged view and its host copy in one state do -- make this walk run forever
    # instead of failing, so the cycle is treated as the unresolvable chain it is.
    seen: set[int] = {id(node)}
    while isinstance(desc, dt.View):
        node = get_view_node(state, node)
        if node is None or not isinstance(node, nd.AccessNode) or id(node) in seen:
            return None
        seen.add(id(node))
        desc = sdfg.arrays[node.data]
    return node


def get_all_view_nodes(state: SDFGState, view: nd.AccessNode) -> list[nd.AccessNode]:
    """
    Given a view access node, returns a list of viewed access nodes
    if existent, else None
    """
    sdfg = state.parent
    node = view
    desc = sdfg.arrays[node.data]
    result = [node]
    # See :func:`get_last_view_node`: a cyclic chain is unresolvable, not infinite.
    seen: set[int] = {id(node)}
    while isinstance(desc, dt.View):
        node = get_view_node(state, node)
        if node is None or not isinstance(node, nd.AccessNode) or id(node) in seen:
            return None
        seen.add(id(node))
        desc = sdfg.arrays[node.data]
        result.append(node)
    return result


def get_all_view_edges(state: SDFGState, view: nd.AccessNode) -> list[gr.MultiConnectorEdge[mm.Memlet]]:
    """
    Given a view access node, returns a list of viewed access nodes as edges
    if existent, else None
    """
    sdfg = state.parent
    previous_node = view
    result = []
    seen: set[int] = {id(previous_node)}

    desc = sdfg.arrays[previous_node.data]
    forward = None
    while isinstance(desc, dt.View):
        edge = get_view_edge(state, previous_node)
        if edge is None:
            break

        if forward is None:
            forward = edge.src is previous_node

        if forward:
            next_node = edge.dst
        else:
            next_node = edge.src

        # ``previous_node is next_node`` catches a self-loop; ``seen`` catches the longer cycle a
        # pair of mutually-viewing nodes makes. See :func:`get_last_view_node`.
        if previous_node is next_node or id(next_node) in seen:
            break
        if not isinstance(next_node, nd.AccessNode):
            break
        seen.add(id(next_node))
        desc = sdfg.arrays[next_node.data]
        result.append(edge)
        previous_node = next_node

    return result


def is_nonmaterial_memlet(sdfg: SDFG, memlet: mm.Memlet | None) -> bool:
    """Whether ``memlet`` accesses a descriptor that occupies no memory (a dependency token)."""
    return memlet is not None and isinstance(sdfg.arrays.get(memlet.data), dt.NonMaterial)


def is_ordering_memlet(sdfg: SDFG, memlet: mm.Memlet) -> bool:
    """Whether ``memlet`` only orders its endpoints: an empty memlet, or one on a token."""
    return memlet.is_empty() or is_nonmaterial_memlet(sdfg, memlet)


def moves_no_data(sdfg: SDFG, state: DataflowGraphView, edge: gr.MultiConnectorEdge[mm.Memlet]) -> bool:
    """Whether ``edge`` moves no data: an ordering memlet, or a memlet path with a non-material access node at either
    end. Copy insertion and code generation skip such an edge."""
    if is_ordering_memlet(sdfg, edge.data):
        return True
    path = state.memlet_path(edge)
    return any(
        isinstance(end, nd.AccessNode) and isinstance(sdfg.arrays.get(end.data), dt.NonMaterial)
        for end in (path[0].src, path[-1].dst)
    )


def scopes_its_end(state: DataflowGraphView, edge: gr.MultiConnectorEdge[mm.Memlet], scope: dict | None = None) -> bool:
    """Whether ``edge`` ties a node to its scope: from a scope entry to a node directly inside it, or from a node
    directly inside a scope to its exit (an inner map's exit to the outer exit included). The one job an empty memlet
    has; any other order is a token, a data edge, or none."""
    scope = state.scope_dict() if scope is None else scope

    def parent(node: nd.Node) -> nd.EntryNode | None:
        # The scope dictionary maps an exit node to its own entry; the exit sits where that entry sits
        return scope.get(scope.get(node)) if isinstance(node, nd.ExitNode) else scope.get(node)

    if isinstance(edge.src, nd.EntryNode) and (parent(edge.dst) is edge.src or scope.get(edge.dst) is edge.src):
        return True
    return isinstance(edge.dst, nd.ExitNode) and parent(edge.src) is scope.get(edge.dst)


def misplaced_empty_edges(state: DataflowGraphView) -> list[gr.MultiConnectorEdge[mm.Memlet]]:
    """The empty-memlet edges of ``state`` that do not tie a node to its scope (:func:`scopes_its_end`)."""
    empty = [e for e in state.edges() if e.data.is_empty()]
    if not empty:
        return []
    scope = state.scope_dict()
    return [e for e in empty if not scopes_its_end(state, e, scope)]


def get_view_edge(state: DataflowGraphView, view: nd.AccessNode) -> gr.MultiConnectorEdge[mm.Memlet]:
    """
    Given a view access node, returns the
    incoming/outgoing edge which points to the viewed access node.
    See the ruleset in the documentation of ``dace.data.View``.

    :param state: The state in which the view resides.
    :param view: The view access node.
    :return: An edge pointing to the viewed data or None if view is invalid.
    :see: ``dace.data.View``
    """

    # Ordering edges carry no binding, on either side
    in_edges = data_in_edges(state, view)
    out_edges = data_out_edges(state, view)

    # Invalid case: No data to view
    if len(in_edges) == 0 and len(out_edges) == 0:
        return None

    # If there is one edge (in/out) that leads (via memlet path) to an access
    # node, and the other side (out/in) has a different number of edges.
    if len(in_edges) == 1 and len(out_edges) != 1:
        # If the edge is not leading to an access node, fail
        mpath = state.memlet_path(in_edges[0])
        if not isinstance(mpath[0].src, nd.AccessNode):
            return None

        return in_edges[0]
    if len(out_edges) == 1 and len(in_edges) != 1:
        # If the edge is not leading to an access node, fail
        mpath = state.memlet_path(out_edges[0])
        if not isinstance(mpath[-1].dst, nd.AccessNode):
            return None

        return out_edges[0]
    if len(out_edges) == len(in_edges) and len(out_edges) != 1:
        return None

    # No in-edges, several out-edges: the viewed data must be on the side that has edges, so the
    # view is well formed only when exactly one of them reaches an access node.
    if not in_edges:
        viewed = [e for e in out_edges if isinstance(state.memlet_path(e)[-1].dst, nd.AccessNode)]
        return viewed[0] if len(viewed) == 1 else None

    in_edge = in_edges[0]
    out_edge = out_edges[0] if len(out_edges) > 0 else None

    # If there is one incoming and one outgoing edge, and one leads to a code
    # node, the one that leads to an access node is the viewed data.
    inmpath = state.memlet_path(in_edge)
    outmpath = state.memlet_path(out_edge) if out_edge else None
    src_is_data, dst_is_data = False, False
    if isinstance(inmpath[0].src, nd.AccessNode):
        src_is_data = True
    if outmpath and isinstance(outmpath[-1].dst, nd.AccessNode):
        dst_is_data = True

    if src_is_data and not dst_is_data:
        return in_edge
    if not src_is_data and dst_is_data:
        return out_edge
    if not src_is_data and not dst_is_data:
        return None

    # Check if there is a 'views' connector
    if in_edge.dst_conn and in_edge.dst_conn == "views":
        return in_edge
    if out_edge.src_conn and out_edge.src_conn == "views":
        return out_edge

    # TODO: This sounds arbitrary and is not well communicated to the frontends. Revisit in the future.
    # If both sides lead to access nodes, if one memlet's data points to the view it cannot point to the viewed node.
    if in_edge.data.data == view.data and out_edge.data.data != view.data:
        return out_edge
    if in_edge.data.data != view.data and out_edge.data.data == view.data:
        return in_edge
    if in_edge.data.data == view.data and out_edge.data.data == view.data:
        return None

    # If both memlets' data are the respective access nodes, the access
    # node at the highest scope is the one that is viewed.
    if isinstance(in_edge.src, nd.EntryNode):
        return in_edge
    if isinstance(out_edge.dst, nd.ExitNode):
        return out_edge

    # If both access nodes reside in the same scope, the input data is viewed.
    warnings.warn(f"Ambiguous view: in_edge {in_edge} -> view {view.data} -> out_edge {out_edge}")
    return in_edge


def convert_to_view(sdfg: SDFG, name: str, viewed: str, subset: sbs.Subset) -> dt.View:
    """
    Turns a data container into a view of a subset of another one, in every state of an SDFG.

    The view keeps the name, shape, strides and data type of the container (the data type may differ from the viewed
    container's, which reinterprets its memory), so no memlet needs to change. Every access node of the container is
    connected to a new access node of ``viewed`` through a ``views`` connector, so that its view edge is never
    ambiguous (see ``get_view_edge``): a node that is only read views ``viewed`` through its incoming edge, one that is
    only written through its outgoing edge, and one that is both is split into a written view, followed by ``viewed``,
    followed by a read view.

    :param sdfg: The SDFG that contains both containers. Nested SDFGs are not modified.
    :param name: The name of the container to turn into a view.
    :param viewed: The name of the container to view.
    :param subset: The subset of ``viewed`` that the view refers to.
    :return: The new view descriptor, which replaces the container in ``sdfg``.
    """
    view = dt.View.view(sdfg.arrays[name])
    sdfg.arrays[name] = view

    for state in sdfg.states():
        for node in [n for n in state.data_nodes() if n.data == name]:
            _attach_view_edges(state, node, viewed, subset)

    return view


def _attach_view_edges(state: SDFGState, node: nd.AccessNode, viewed: str, subset: sbs.Subset) -> None:
    """Connects a view access node to a new access node of the container it views; see ``convert_to_view``."""
    is_written = any(not e.data.is_empty() for e in state.in_edges(node))
    is_read = any(not e.data.is_empty() for e in state.out_edges(node))
    scope_entry = state.entry_node(node)

    viewed_node = state.add_access(viewed)
    if is_written:
        # The written view (``node``) is followed by the viewed container. Dependencies that follow ``node`` now
        # follow the viewed container, so that the view edge is the only outgoing edge of the written view.
        for e in [e for e in state.out_edges(node) if e.data.is_empty()]:
            state.remove_edge(e)
            state.add_edge(viewed_node, None, e.dst, e.dst_conn, e.data)
        read_edges = list(state.out_edges(node))
        node.add_out_connector("views", force=True)
        state.add_edge(node, "views", viewed_node, None, mm.Memlet(data=viewed, subset=copy.deepcopy(subset)))
        if not is_read:
            return

        # Split the reads off into a read view that follows the viewed container
        read_view = state.add_access(node.data)
        for e in read_edges:
            state.remove_edge(e)
            if e.src_conn is not None:
                read_view.add_out_connector(e.src_conn, force=True)
            state.add_edge(read_view, e.src_conn, e.dst, e.dst_conn, e.data)
        node = read_view
    elif scope_entry is not None:
        # A viewed container that only precedes a view has no other edge that places it in the view's scope
        state.add_nedge(scope_entry, viewed_node, mm.Memlet())

    node.add_in_connector("views", force=True)
    state.add_edge(viewed_node, None, node, "views", mm.Memlet(data=viewed, subset=copy.deepcopy(subset)))


def dynamic_map_inputs(state: SDFGState, map_entry: nd.MapEntry) -> list[gr.MultiConnectorEdge]:
    """
    For a given map entry node, returns a list of dynamic-range input edges.

    :param state: The state in which the map entry node resides.
    :param map_entry: The given node.
    :return: A list of edges in state whose destination is map entry and denote
             dynamic-range input memlets.
    """
    return [e for e in state.in_edges(map_entry) if e.dst_conn and not e.dst_conn.startswith("IN_")]


def has_dynamic_map_inputs(state: SDFGState, map_entry: nd.MapEntry) -> bool:
    """
    Returns True if a map entry node has dynamic-range inputs.

    :param state: The state in which the map entry node resides.
    :param map_entry: The given node.
    :return: True if there are dynamic-range input memlets, False otherwise.
    """
    return len(dynamic_map_inputs(state, map_entry)) > 0


def is_parallel(
    state: SDFGState, node: nd.Node | None = None, schedules: Collection[dtypes.ScheduleType] | None = None
) -> bool:
    """
    Returns True if a node or state are contained within a parallel
    section.

    :param state: The state to test.
    :param node: An optional node in the state to test. If None, only checks
                 state.
    :param schedules: The schedules that count as parallel. By default every schedule but ``Sequential`` does.
    :return: True if the state or node are located within a map scope that
             is scheduled to run in parallel, False otherwise. Scopes of the SDFGs nesting the state's SDFG count.
    """
    while True:
        if node is not None:
            sdict = state.scope_dict()
            scope = sdict[node]
            while scope is not None:
                if (
                    (scope.schedule in schedules)
                    if schedules is not None
                    else (scope.schedule != dtypes.ScheduleType.Sequential)
                ):
                    return True
                scope = sdict[scope]
        nsdfg_node = state.sdfg.parent_nsdfg_node
        if nsdfg_node is None:
            return False
        state, node = state.sdfg.parent, nsdfg_node


def find_input_arraynode(graph, edge):
    result = graph.memlet_path(edge)[0]
    if not isinstance(result.src, nd.AccessNode):
        raise RuntimeError("Input array node not found for memlet " + str(edge.data))
    return result.src


def find_output_arraynode(graph, edge):
    result = graph.memlet_path(edge)[-1]
    if not isinstance(result.dst, nd.AccessNode):
        raise RuntimeError("Output array node not found for memlet " + str(edge.data))
    return result.dst


def weakly_connected_component(dfg, node_in_component: Node) -> StateSubgraphView:
    """
    Returns a subgraph of all nodes that form the weakly connected component in
    `dfg` that contains `node_in_component`.
    """
    seen = set()
    to_search = [node_in_component]
    while to_search:
        node = to_search.pop()
        if node in seen:
            continue
        seen.add(node)
        to_search.extend(dfg.successors(node))
    to_search = [node_in_component]
    seen.remove(node_in_component)
    while to_search:
        node = to_search.pop()
        if node in seen:
            continue
        seen.add(node)
        for succ in dfg.predecessors(node):
            to_search.append(succ)
    subgraph = StateSubgraphView(dfg, seen)
    return subgraph


def concurrent_subgraphs(graph):
    """Finds subgraphs of an SDFGState or ScopeSubgraphView that can
    run concurrently."""
    from dace.sdfg.scope import ScopeSubgraphView

    if not isinstance(graph, (SDFGState, ScopeSubgraphView)):
        raise TypeError(f"Expected SDFGState or ScopeSubgraphView, got: {type(graph).__name__}")
    candidates = graph.source_nodes()
    components = collections.OrderedDict()  # {start node: nodes in component}
    for cand in candidates:
        if isinstance(cand, nd.AccessNode):
            # AccessNodes can be read from multiple concurrent components, so
            # check all out edges
            start_nodes = [e.dst for e in graph.out_edges(cand)]
            for n in start_nodes:
                if n not in components:
                    components[n] = {cand, n}
                else:
                    # Components can read from multiple start arrays
                    components[n].add(cand)
        else:
            # The source node == the first control or compute node
            components[cand] = {cand}
    subgraphs = []  # [{nodes in subgraph}]
    for i, start_node in enumerate(components):
        # Do BFS and find all nodes reachable from this start node
        seen = set()
        to_search = [start_node]
        while len(to_search) > 0:
            node = to_search.pop()
            if node in seen:
                continue
            seen.add(node)
            to_search.extend(e.dst for e in graph.out_edges(node) if e.dst not in seen)
        # If this component overlaps with any previously determined components,
        # fuse them
        to_delete = []
        for i, other in enumerate(subgraphs):
            if not other.isdisjoint(seen):
                to_delete.append(i)
        if len(to_delete) == 0:
            # If there was no overlap, this is a concurrent subgraph
            subgraphs.append(seen | components[start_node])
        else:
            # Merge overlapping subgraphs
            new_subgraph = seen | components[start_node]

            for index in reversed(to_delete):
                new_subgraph |= subgraphs.pop(index)

            subgraphs.append(new_subgraph)

    # Now stick each of the found components in a ScopeSubgraphView and return
    # them. Sort according to original order of nodes
    all_nodes = graph.nodes()
    return [ScopeSubgraphView(graph, [n for n in all_nodes if n in sg], None) for sg in subgraphs]


def separate_maps(state, dfg, schedule):
    """Separates the given ScopeSubgraphView into subgraphs with and without
    maps of the given schedule type. The function assumes that the given
    ScopeSubgraph view does not contain any concurrent segments (i.e. pass
    it through concurrent_subgraphs first). Only top level maps will be
    accounted for, if the desired schedule occurs in another (undesired)
    map, it will be ignored.

    Returns a list with the subgraph views in order of the original DFG.
    ScopeSubgraphViews for the parts with maps, StateSubgraphViews for the
    parts without maps."""

    from dace import nodes
    from dace.sdfg.scope import StateSubgraphView

    sorted_nodes = list(dfs_topological_sort(dfg, dfg.source_nodes()[0]))
    # Membership only, never iterated.
    nodes_to_skip = {dfg.source_nodes()[0], dfg.sink_nodes()[0]}
    result = []

    current = []
    for node in sorted_nodes:
        if node in nodes_to_skip:
            continue
        if isinstance(node, nodes.MapEntry):
            if node.map.schedule == schedule:
                result.append(StateSubgraphView(state, current))
                result.append(state.scope_subgraph(node))
                nodes_to_skip.update(result[-1].nodes())
                current = []
            else:
                temp_nodes = state.scope_subgraph(node).nodes()
                nodes_to_skip.update(temp_nodes)
                current += temp_nodes
        else:
            current.append(node)

    if len(current) > 0:
        result.append(StateSubgraphView(state, current))

    return result


def _transients_in_scope(sdfg, outer_scope, scope_dict, include_nested):
    scopes = [outer_scope.entry]
    transients = set()
    while scopes:
        scope = scopes.pop()
        for node in scope_dict[scope]:
            if isinstance(node, nd.AccessNode) and sdfg.arrays[node.data].transient:
                transients.add(node.data)
            if isinstance(node, nd.EntryNode) and node is not scope and include_nested:
                # "Recurse" into nested scopes
                scopes.append(node)
        if not include_nested:
            # Only run the first iteration of the while loop
            break
    return transients


def local_transients(sdfg, dfg, entry_node, include_nested=False):
    """
    Returns transients local to the scope defined by the specified entry node in
    the dataflow graph.

    :param entry_node: The entry node that opens the scope. If `None`, the
                       top-level scope is used.
    :param include_nested: Include transients defined in nested scopes.
    """
    state: SDFGState = dfg._graph
    scope_children = state.scope_children()
    scope_tree = state.scope_tree()
    current_scope = scope_tree[entry_node]

    # Start by setting shared transients as defined
    defined_transients = set(sdfg.shared_transients())

    # Get access nodes in current scope
    transients = _transients_in_scope(sdfg, current_scope, scope_children, include_nested)

    # Add transients defined in parent scopes
    while current_scope.parent is not None:
        current_scope = current_scope.parent
        defined_transients.update(_transients_in_scope(sdfg, current_scope, scope_children, False))

    return sorted(transients - defined_transients)


def trace_nested_access(
    node: nd.AccessNode, state: SDFGState, sdfg: SDFG
) -> list[tuple[nd.AccessNode, SDFGState, SDFG]]:
    """
    Given an AccessNode in a nested SDFG, trace the accessed memory
    back to the outermost scope in which it is defined.

    :param node: An access node.
    :param state: State in which the access node is located.
    :param sdfg: SDFG in which the access node is located.
    :return: A list of scopes ((input_node, output_node), (memlet_read, memlet_write), state, sdfg) in which
             the given data is accessed, from outermost scope to innermost
             scope.
    """
    curr_sdfg = sdfg
    curr_read = None
    memlet_read = None
    for m in state.out_edges(node):
        if not m.data.is_empty():
            curr_read = node
            memlet_read = m.data
            break

    curr_write = None
    memlet_write = None
    for m in state.in_edges(node):
        if not m.data.is_empty():
            curr_write = node
            memlet_read = m.data
            break

    trace = [((curr_read, curr_write), (memlet_read, memlet_write), state, sdfg)]

    while curr_sdfg.parent is not None:
        curr_state = curr_sdfg.parent

        # Find the nested SDFG containing ourself in the parent state
        nested_sdfg = curr_sdfg.parent_nsdfg_node

        if curr_read is not None:
            for e in curr_state.in_edges(nested_sdfg):
                if e.dst_conn == curr_read.data:
                    # See if the input to this connector traces back to an
                    # access node. If not, just give up here
                    n = find_input_arraynode(curr_state, e)
                    if isinstance(n, nd.AccessNode):
                        curr_read = n
                        memlet_read = e.data
                        break
            else:
                curr_read = None
                memlet_read = None
        if curr_write is not None:
            for e in curr_state.out_edges(nested_sdfg):
                if e.src_conn == curr_write.data:
                    # See if the output of this connector traces back to an
                    # access node. If not, just give up here
                    n = find_output_arraynode(curr_state, e)
                    if isinstance(curr_write, nd.AccessNode):
                        curr_write = n
                        memlet_write = e.data
                        break
            else:
                curr_write = None
                memlet_write = None
        if curr_read is not None or curr_write is not None:
            trace.append(((curr_read, curr_write), (memlet_read, memlet_write), curr_state, curr_state.parent))
        else:
            break
        curr_sdfg = curr_state.parent  # Recurse
    return list(reversed(trace))


def refusals_after_fusion(
    cfg: ControlFlowRegion, refused: set, first: ControlFlowBlock, second: ControlFlowBlock
) -> set:
    """The refused block pairs of ``cfg`` that still hold after fusing ``first`` and ``second``: a refusal reads the
    pair, the edges around it and data fusing leaves alone, so only the two blocks and their neighbours lose theirs."""
    touched = {first, second}
    for block in (first, second):
        if block in cfg._nodes:
            touched.update(cfg.predecessors(block), cfg.successors(block))
    return {pair for pair in refused if pair[0] not in touched and pair[1] not in touched}


def fuse_states(
    sdfg: SDFG,
    permissive: bool = False,
    progress: bool = None,
    aggressive_merges: bool = False,
    order_array_seeds: bool = False,
) -> int:
    """
    Fuses all possible states of an SDFG (and all sub-SDFGs) using an optimized
    routine that uses the structure of the StateFusionExtended transformation.

    :param sdfg: The SDFG to transform.
    :param permissive: If True, operates in permissive mode, which ignores some
                       race condition checks.
    :param progress: If True, prints out a progress bar of fusion (may be
                     inaccurate, requires ``tqdm``). If None, prints out
                     progress if over 5 seconds have passed. If False, never
                     shows progress bar.
    :return: The total number of states fused.
    """
    from dace.transformation.interstate import BlockFusion, StateFusionExtended  # Avoid import loop

    if progress is None and not config.Config.get_bool("progress"):
        progress = False

    if progress is True or progress is None:
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None

    counter = 0
    if progress is True or progress is None:
        fusible_states = 0
        for cfg in sdfg.all_control_flow_regions():
            fusible_states += cfg.number_of_edges()

    if progress is True:
        pbar = tqdm(total=fusible_states, desc="Fusing states")

    start = time.time()

    # One instance, reused: ``setup_match(..., override=True)`` overwrites all a probe reads
    sf = StateFusionExtended()
    sf.aggressive_merges = aggressive_merges
    sf.order_array_seeds = order_array_seeds
    for sd in sdfg.all_sdfgs_recursive():
        for cfg in sd.all_control_flow_regions():
            # Fusing states changes neither the regions nor the symbols the facts of a state are derived from. A fused
            # state inherits the verdicts on its parts: both had no side effect and a fusible shape.
            sf.region_facts = {}
            sf.side_effect_cache = {}
            sf.shape_cache = {}
            # Pairs refused in an earlier sweep, see ``refusals_after_fusion``.
            refused = set()
            while True:
                edges = list(cfg.nx.edges)
                applied = 0
                skip_nodes = set()
                for u, v in edges:
                    if progress is None and tqdm is not None and (time.time() - start) > 5:
                        progress = True
                        pbar = tqdm(total=fusible_states, desc="Fusing states", initial=counter)

                    if u in skip_nodes or v in skip_nodes or (u, v) in refused:
                        continue

                    if isinstance(u, SDFGState) and isinstance(v, SDFGState):
                        candidate = {StateFusionExtended.first_state: u, StateFusionExtended.second_state: v}
                        sf.setup_match(cfg, cfg.cfg_id, -1, candidate, 0, override=True)
                        fusible = sf.can_be_applied(cfg, 0, sd, permissive=permissive)
                        if fusible:
                            sf.fuse(cfg, sd)
                    else:
                        candidate = {BlockFusion.first_block: u, BlockFusion.second_block: v}
                        bf = BlockFusion()
                        bf.setup_match(cfg, cfg.cfg_id, -1, candidate, 0, override=True)
                        fusible = bf.can_be_applied(cfg, 0, sd, permissive=permissive)
                        if fusible:
                            bf.apply(cfg, sd)
                    if not fusible:
                        refused.add((u, v))
                        continue
                    applied += 1
                    counter += 1
                    if progress:
                        pbar.update(1)
                    skip_nodes.add(u)
                    skip_nodes.add(v)
                    refused = refusals_after_fusion(cfg, refused, u, v)
                if applied == 0:
                    break
    if progress:
        pbar.close()
    return counter


def inline_control_flow_regions(
    sdfg: SDFG,
    types: list[type[AbstractControlFlowRegion]] | None = None,
    ignore_region_types: list[type[AbstractControlFlowRegion]] | None = None,
    progress: bool = None,
    lower_returns: bool = False,
    eliminate_dead_states: bool = False,
) -> int:
    if types:
        blocks = [n for n, _ in sdfg.all_nodes_recursive() if type(n) in types]
    elif ignore_region_types:
        blocks = [
            n
            for n, _ in sdfg.all_nodes_recursive()
            if isinstance(n, AbstractControlFlowRegion) and type(n) not in ignore_region_types
        ]
    else:
        blocks = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, AbstractControlFlowRegion)]
    count = 0

    for _block in optional_progressbar(
        reversed(blocks), title="Inlining control flow regions", n=len(blocks), progress=progress
    ):
        block: ControlFlowRegion = _block
        # Control flow regions where the parent is a conditional block are not inlined.
        if block.parent_graph and type(block.parent_graph) == ConditionalBlock:
            continue
        if block.inline(lower_returns=lower_returns)[0]:
            count += 1
    if eliminate_dead_states:
        # Avoid cyclic imports.
        from dace.transformation.passes.dead_state_elimination import DeadStateElimination

        DeadStateElimination().apply_pass(sdfg, {})

    return count


def inline_sdfgs(sdfg: SDFG, permissive: bool = False, progress: bool = None, multistate: bool = True) -> int:
    """
    Inlines all possible nested SDFGs (or sub-SDFGs) using an optimized
    routine that uses the structure of the SDFG hierarchy.

    :param sdfg: The SDFG to transform.
    :param permissive: If True, operates in permissive mode, which ignores some
                       checks.
    :param progress: If True, prints out a progress bar of inlining (may be
                     inaccurate, requires ``tqdm``). If None, prints out
                     progress if over 5 seconds have passed. If False, never
                     shows progress bar.
    :param multistate: If True, include multi-state inlining.
    :return: The total number of SDFGs inlined.
    """
    # Avoid import loops
    from dace.transformation.interstate import InlineMultistateSDFG, InlineSDFG

    counter = 0
    nsdfgs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, NestedSDFG)]

    for nsdfg_node in optional_progressbar(reversed(nsdfgs), title="Inlining SDFGs", n=len(nsdfgs), progress=progress):
        # We have to reevaluate every time due to changing IDs
        # e.g., InlineMultistateSDFG may fission states
        nsdfg: SDFG = nsdfg_node.sdfg
        parent_state = nsdfg.parent
        parent_sdfg = parent_state.sdfg
        parent_state_id = parent_state.block_id

        if multistate:
            candidate = {
                InlineMultistateSDFG.nested_sdfg: nsdfg_node,
            }
            inliner = InlineMultistateSDFG()
            inliner.setup_match(
                sdfg=parent_sdfg,
                cfg_id=parent_state.parent_graph.cfg_id,
                state_id=parent_state_id,
                subgraph=candidate,
                expr_index=0,
                override=True,
            )
            if inliner.can_be_applied(parent_state, 0, parent_sdfg, permissive=permissive):
                inliner.apply(parent_state, parent_sdfg)
                counter += 1
                continue

        candidate = {
            InlineSDFG.nested_sdfg: nsdfg_node,
        }
        inliner = InlineSDFG()
        inliner.setup_match(
            sdfg=parent_sdfg,
            cfg_id=parent_state.parent_graph.cfg_id,
            state_id=parent_state_id,
            subgraph=candidate,
            expr_index=0,
            override=True,
        )
        if inliner.can_be_applied(parent_state, 0, parent_sdfg, permissive=permissive):
            inliner.apply(parent_state, parent_sdfg)
            counter += 1

    return counter


def load_precompiled_sdfg(*args, **kwargs) -> csdfg.CompiledSDFG:

    warnings.warn(
        "Used deprecated ``dace.sdfg.utils.load_precompiled_sdfg()`` function, use the one from ``dace.codegen.compiler`` instead.",
        category=DeprecationWarning,
        stacklevel=2,
    )

    return sdfg_compiler.load_precompiled_sdfg(*args, **kwargs)


class DistributedCompilationError(RuntimeError):
    """Compiling or loading an SDFG failed on another rank of a :func:`distributed_compile`."""


def distributed_compile(sdfg: SDFG | None, comm, *, validate: bool = True) -> csdfg.CompiledSDFG:
    """
    Compiles an SDFG in rank 0 of MPI communicator ``comm``. Then, the compiled SDFG is loaded in all other ranks.

    Every rank raises if any rank fails: rank 0 to compile, or another rank to load. A rank that holds an SDFG checks
    that it is the one rank 0 compiled (rank-dependent programs, e.g., with the rank as a constant, cannot share a
    build).

    :param sdfg: SDFG to be compiled. Ranks other than 0 only load, and may pass ``None``.
    :param comm: MPI communicator. ``Intracomm`` is the base mpi4py communicator class. Only ``Get_rank``, ``bcast``
                 and ``allgather`` are used, so any object with these methods works.
    :param validate: If True, validates the SDFG prior to generating code.
    :return: Compiled SDFG.
    :raises DistributedCompilationError: On the ranks that succeeded, if another rank failed. A rank that failed
                                         raises its own error.
    :note: This method can be used only if the module mpi4py is installed.
    :note: Only rank 0 builds, so a rank holding the SDFG is pinned to rank 0's folder.
    :todo: Relocate this function to `dace.codegen.compiler`.
    """

    rank = comm.Get_rank()
    func = None
    error = None
    root_outcome = None

    # Rank 0 compiles SDFG.
    if rank == 0:
        try:
            digest = sdfg.hash_sdfg()
            func = sdfg.compile(validate=validate)
            root_outcome = (sdfg.build_folder, digest, None)
        except Exception as ex:
            error = ex
            root_outcome = (None, None, f"{type(ex).__name__}: {ex}")

    # Broadcasts build folder (or the error).
    folder, digest, root_error = comm.bcast(root_outcome, root=0)
    if root_error is not None:
        if error is not None:
            raise error
        raise DistributedCompilationError(f"Compilation failed on rank 0: {root_error}")

    # Loads compiled SDFG.
    if rank > 0:
        try:
            if sdfg is not None:
                if sdfg.hash_sdfg() != digest:
                    raise ValueError(f"The SDFG {sdfg.name} differs from the SDFG that rank 0 compiled")
                sdfg.build_folder = folder
            func = sdfg_compiler.load_precompiled_sdfg(folder)
        except Exception as ex:
            error = ex

    # Every rank learns whether every rank succeeded.
    outcomes = comm.allgather(None if error is None else f"{type(error).__name__}: {error}")
    if error is not None:
        raise error
    failures = [(r, outcome) for r, outcome in enumerate(outcomes) if outcome is not None]
    if failures:
        details = "\n".join(f"  rank {r}: {outcome}" for r, outcome in failures)
        raise DistributedCompilationError(f"Loading the compiled SDFG failed on other ranks:\n{details}")

    return func


def is_empty_state(block: ControlFlowBlock) -> bool:
    """Whether ``block`` is a state without nodes; any other block (a region, a return) is not empty."""
    return isinstance(block, SDFGState) and block.number_of_nodes() == 0


def get_next_nonempty_states(sdfg: SDFG, state: SDFGState) -> set[ControlFlowBlock]:
    """
    From the given state, return the next set of states that are reachable
    in the SDFG, skipping empty states. Traversal stops at the non-empty
    state.

    This function is used to determine whether synchronization should happen
    at the end of a GPU state.

    :param sdfg: The SDFG that contains the state.
    :param state: The state to start from.
    :return: A set of reachable non-empty states.
    """
    result: set[SDFGState] = set()

    # Traverse children until states are not empty
    for succ in state.parent_graph.successors(state):
        result |= set(
            dfs_conditional(state.parent_graph, sources=[succ], condition=lambda parent, child: is_empty_state(parent))
        )

    # Filter out empty states
    result = {s for s in result if not is_empty_state(s)}

    return result


def unique_node_repr(graph: SDFGState | ScopeSubgraphView, node: Node) -> str:
    """
    Returns unique string representation of the given node,
    considering its placement into the SDFG graph.
    Useful for hashing, or building node-based dictionaries.

    :param graph: the state/subgraph that contains the node
    :param node: node to represent
    :return: the unique representation
    """

    # Build a unique representation
    sdfg = graph.parent
    state = graph if isinstance(graph, SDFGState) else graph._graph
    return str(sdfg.cfg_id) + "_" + str(sdfg.node_id(state)) + "_" + str(state.node_id(node))


def view_edge_with_memlet(state: DataflowGraphView, view: nd.AccessNode) -> MultiConnectorEdge[mm.Memlet] | None:
    """The edge binding ``view`` if it carries a memlet; ``None`` for an orphaned view without one."""
    e = get_view_edge(state, view)
    return e if e is not None and e.data else None


#: Most elements one array may hold on a thread's stack.
THREAD_CAPACITY = 4096


def has_literal_capacity(desc: dt.Data) -> bool:
    """A symbolic shape in a literal ``total_size``: every iteration fits what is allocated once."""
    return bool(desc.free_symbols) and not sympy.sympify(desc.total_size).free_symbols


def is_nonfree_sym_dependent(node: nd.AccessNode, desc: dt.Data, state: DataflowGraphView, fsymbols: set[str]) -> bool:
    """
    Checks whether the Array or View descriptor is non-free symbol dependent.
    An Array is non-free symbol dependent when its attributes (e.g., shape)
    depend on non-free symbols. A View is non-free symbol dependent when either
    its adjacent edges or its viewed node depend on non-free symbols.

    :param node: the access node to check
    :param desc: the data descriptor to check
    :param state: the state that contains the node
    :param fsymbols: the free symbols to check against
    """
    if isinstance(desc, (dt.View)):
        # Views can be non-free symbol dependent due to the adjacent edges.
        e = view_edge_with_memlet(state, node)
        if e is not None:
            src_subset = e.data.get_src_subset(e, state)
            dst_subset = e.data.get_dst_subset(e, state)
            free_symbols = set()
            if src_subset:
                free_symbols |= src_subset.free_symbols
            if dst_subset:
                free_symbols |= dst_subset.free_symbols
            if any(str(s) not in fsymbols for s in free_symbols):
                return True
        # If the viewed node/descriptor is non-free symbol dependent, then so
        # is the View.
        n = get_view_node(state, node)
        if n and isinstance(n, nd.AccessNode):
            d = state.sdfg.arrays[n.data]
            return is_nonfree_sym_dependent(n, d, state, fsymbols)
    elif isinstance(desc, dt.Array):
        if any(str(s) not in fsymbols for s in desc.free_symbols) and not has_literal_capacity(desc):
            return True
    return False


def _tswds_state(
    sdfg: SDFG,
    state: SDFGState,
    symbols: dict[str, dtypes.typeclass],
    recursive: bool,
) -> Generator[tuple[SDFGState, Node, dict[str, dtypes.typeclass]], None, None]:
    """
    Helper function for ``traverse_sdfg_with_defined_symbols``.

    :see: traverse_sdfg_with_defined_symbols.
    """
    # Traverse state by scopes
    sdict = state.scope_children()

    def _traverse(scope: Node, symbols: dict[str, dtypes.typeclass]):
        for node in sdict[scope]:
            yield state, node, symbols
            # Traverse inside scopes
            if node in sdict:
                inner_syms = {}
                inner_syms.update(symbols)
                inner_syms.update(node.new_symbols(sdfg, state, inner_syms))
                yield from _traverse(node, inner_syms)
            if isinstance(node, dace.sdfg.nodes.NestedSDFG) and recursive:
                yield from traverse_sdfg_with_defined_symbols(node.sdfg, recursive)

    # Start with top-level nodes
    yield from _traverse(None, symbols)


def _tswds_cf_region(
    sdfg: SDFG, cfg: AbstractControlFlowRegion, symbols: dict[str, dtypes.typeclass], recursive: bool = False
) -> Generator[tuple[SDFGState, Node, dict[str, dtypes.typeclass]], None, None]:
    sub_regions = cfg.sub_regions() or [cfg]
    for region in sub_regions:
        # Add symbols newly defined by this region, if present.
        region_symbols = region.new_symbols(symbols)
        symbols.update({k: v for k, v in region_symbols.items() if v is not None})

        # Add symbols from inter-state edges along the state machine
        start_region = region.start_block
        visited = set()
        visited_edges = set()
        for edge in region.dfs_edges(start_region):
            # Source -> inter-state definition -> Destination
            visited_edges.add(edge)
            # Source
            if edge.src not in visited:
                visited.add(edge.src)
                if isinstance(edge.src, SDFGState):
                    yield from _tswds_state(sdfg, edge.src, symbols, recursive)
                elif isinstance(edge.src, AbstractControlFlowRegion):
                    yield from _tswds_cf_region(sdfg, edge.src, symbols, recursive)

            # Add edge symbols into defined symbols
            issyms = edge.data.new_symbols(sdfg, symbols)
            symbols.update({k: v for k, v in issyms.items() if v is not None})

            # Destination
            if edge.dst not in visited:
                visited.add(edge.dst)
                if isinstance(edge.dst, SDFGState):
                    yield from _tswds_state(sdfg, edge.dst, symbols, recursive)
                elif isinstance(edge.dst, AbstractControlFlowRegion):
                    yield from _tswds_cf_region(sdfg, edge.dst, symbols, recursive)

        # If there is only one state, the DFS will miss it
        if start_region not in visited:
            if isinstance(start_region, SDFGState):
                yield from _tswds_state(sdfg, start_region, symbols, recursive)
            elif isinstance(start_region, AbstractControlFlowRegion):
                yield from _tswds_cf_region(sdfg, start_region, symbols, recursive)


def traverse_sdfg_with_defined_symbols(
    sdfg: SDFG, recursive: bool = False
) -> Generator[tuple[SDFGState, Node, dict[str, dtypes.typeclass]], None, None]:
    """
    Traverses the SDFG, its states and nodes, yielding the defined symbols and their types at each node.

    :return: A generator that yields tuples of (state, node in state, currently-defined symbols)
    """
    # Start with global symbols and scalar constants
    symbols = dict(sdfg.symbols)
    symbols.update({k: desc.dtype for k, (desc, _) in sdfg.constants_prop.items() if isinstance(desc, dt.Scalar)})

    yield from _tswds_cf_region(sdfg, sdfg, symbols, recursive)


CFBlockDictT = dict[ControlFlowBlock, ControlFlowBlock]


def immediate_dominators(graph: nx.DiGraph, start: ControlFlowBlock) -> CFBlockDictT:
    """Immediate dominators of all nodes reachable from ``start``, with ``start`` mapped to itself."""
    return {start: start, **nx.immediate_dominators(graph, start)}


def postdominators(
    cfg: ControlFlowRegion, return_alldoms: bool = False
) -> CFBlockDictT | tuple[CFBlockDictT, dict[ControlFlowBlock, set[ControlFlowBlock]]] | None:
    """
    Return the immediate postdominators of a CFG. This may require creating new nodes and removing them, which
    happens in-place on the CFG.

    :param cfg: The CFG to generate the postdominators from.
    :param return_alldoms: If True, returns the "all postdominators" dictionary as well.
    :return: Immediate postdominators, or a 2-tuple of (ipostdom, allpostdoms) if ``return_alldoms`` is True.
    """
    from dace.sdfg.analysis import cfg as cfg_analysis

    # Get immediate post-dominators
    sink_nodes = cfg.sink_nodes()
    if len(sink_nodes) > 1:
        sink = cfg.add_state()
        for snode in sink_nodes:
            cfg.add_edge(snode, sink, dace.InterstateEdge())
    elif len(sink_nodes) == 0:
        return None
    else:
        sink = sink_nodes[0]
    ipostdom: CFBlockDictT = immediate_dominators(cfg._nx.reverse(), sink)

    if return_alldoms:
        allpostdoms = cfg_analysis.all_dominators(cfg, ipostdom)
        retval = (ipostdom, allpostdoms)
    else:
        retval = ipostdom

    # If a new sink was added for post-dominator computation, remove it
    if len(sink_nodes) > 1:
        cfg.remove_node(sink)

    return retval


def map_view_to_array(
    vdesc: dt.View, adesc: dt.Array, subset: sbs.Range
) -> tuple[dict[int, int], list[int], list[int]] | None:
    """
    Finds the matching dimensions mapping between a data descriptor and a view reinterpreting it, if and only
    if the view represents a slice (with potential new, "unsqueezed" axes).
    Views have the following relationship (w.l.o.g.): (array) --subset--> (view). For every memlet that goes
    out of a view, we need to compose the subset with the new view dimensions and new subset.
    The precondition to this method is that the array has unique strides (if not, the process fails).
    The process works in three steps, as follows:

        * First, The degenerate (shape=1) dimensions are removed from both the array and the view for consideration.
        * The mapping between non-degenerate dimensions is done from the view to the array based on the strides.
            Note that in a slice, the strides can be expanded or squeezed, but never reordered. This fact is used
            during matching. If any non-degenerate dimension remains in the view, the process fails.
        * Second, we find the "unsqueezed" dimensions by looking at the remainder of the view dimensions:
            any dimension that is between the dimensions in the existing mapping is considered for strides. Dimensions
            that fall before or after the sizes, or between two consecutive dimensions, are considered new axes.
        * Third, the remainder of the dimensions of the original (non-view) data descriptor are considered
            "squeezed".


    For example, a scalar view ``A[i, j] -> v`` would return ``({}, [], [0, 1])``.
    Example 2: ``A[0:2, 3:5, i, j, 0:N] -> V[0:2, 0, 0:2, 0, 0:N, 0]`` would return
    ``({0: 0, 2: 1, 3: 2, 4: 4}, [1, 5], [3])``.

    :param vdesc: The data descriptor of the view.
    :param adesc: The data descriptor of the viewed data container.
    :return: A tuple of (mapping of view->array, expanded, squeezed) dimensions, or None if the process failed.
    """

    # Strides can be squeezed or expanded, but never reordered.
    # traverse both shapes and strides, ignoring shape-1 dimensions along the way
    dimension_mapping: dict[int, int] = {}
    unsqueezed: list[int] = []
    squeezed: list[int] = []

    # First, remove shape=1 dimensions (unsqueezed or squeezed)
    non_squeeze_vdims = [i for i, s in enumerate(vdesc.shape) if s != 1]
    non_squeeze_adims = [i for i, s in enumerate(adesc.shape) if s != 1]
    astrides = [adesc.strides[i] for i in non_squeeze_adims]

    # Find matching strides
    last_adim = 0
    for i in non_squeeze_vdims:
        try:
            last_adim = astrides.index(vdesc.strides[i], last_adim)
            dimension_mapping[i] = non_squeeze_adims[last_adim]
        except ValueError:  # Index not found
            return None

    # Find degenerate dimension mapping (stride-matching and new axes / "unsqueezed")
    dims_iter = iter(sorted(dimension_mapping.items()))  # Sorted matched dimensions
    prev_dim = 0
    next_dim = next(dims_iter, (-1, -1))[1]  # First matched dimension in data container
    new_dims: dict[int, int] = {}
    for i, vstride in enumerate(vdesc.strides):
        if i not in dimension_mapping:
            try:
                if next_dim < 0:
                    match = adesc.strides.index(vstride, prev_dim)
                else:
                    match = adesc.strides.index(vstride, prev_dim, next_dim)
                new_dims[i] = match
            except ValueError:  # No match found - new axis
                unsqueezed.append(i)
        else:
            prev_dim = dimension_mapping[i] + 1

            # If we are out of dimensions, return -1 so that anything further is unsqueezed
            next_dim = next(dims_iter, (-1, -1))[1]

    # Add new mappings after the loop to avoid interfering with it
    dimension_mapping.update(new_dims)

    # Find degenerate dimension mapping in remainder of data container (squeezed)
    subset_size = subset.size() if subset is not None else None
    inverse_dim_mapping = {v: k for k, v in dimension_mapping.items()}
    for i in range(len(adesc.shape)):
        if i not in inverse_dim_mapping:
            if subset_size is not None and subset_size[i] != 1:
                # A squeezed dimension must have a subset of size = 1 on the source data container
                return None
            squeezed.append(i)

    return dimension_mapping, unsqueezed, squeezed


def compose_view_subset(mapping: dict[int, int], subset: sbs.Range, view_subset: sbs.Subset) -> sbs.Range:
    """
    Composes a subset in the coordinates of a view into the coordinates of the data container it views, affinely.

    Offset-and-size is not composition. Reading only ``min_element``/``size`` discards the view subset's own step and
    re-derives the end as ``offset + size - 1``, turning a strided window into a contiguous one holding the same number
    of elements: ``a[0:N, 0:N][:, 0:N:2]`` folded into ``a[0:N, 0:N//2]``.

    :param mapping: The mapping from view dimensions to container dimensions, as given by ``map_view_to_array``.
    :param subset: The subset of the container the view covers.
    :param view_subset: The subset to compose, in the coordinates of the view.
    :return: The composed subset, in the coordinates of the container. Dimensions the view squeezes keep the index
             ``subset`` gives them.
    """
    new_subset: list[tuple[Any, Any, Any]] = subset.ndrange()
    for vdim, adim in mapping.items():
        rb, re, rs = new_subset[adim]
        vb, ve, vs = view_subset.ranges[vdim]
        new_subset[adim] = (rb + rs * vb, rb + rs * ve, rs * vs)
    return sbs.Range(new_subset)


def check_sdfg(sdfg: SDFG):
    """Checks that the parent attributes of an SDFG are correct.

    :param sdfg: The SDFG to check.
    :raises AssertionError: If any of the parent attributes are incorrect.
    """
    for state in sdfg.nodes():
        for node in state.nodes():
            if isinstance(node, dace.nodes.NestedSDFG):
                assert node.sdfg.parent_nsdfg_node is node
                assert node.sdfg.parent is state
                assert node.sdfg.parent_sdfg is sdfg
                assert node.sdfg.parent.parent is sdfg
                check_sdfg(node.sdfg)


def normalize_offsets(sdfg: SDFG):
    """
    Normalizes descriptor offsets to 0 and adjusts the Memlet subsets accordingly. This operation is done in-place.

    :param sdfg: The SDFG to be normalized.
    """

    import ast

    for sd in sdfg.all_sdfgs_recursive():
        offsets = dict()
        for arrname, arrdesc in sd.arrays.items():
            if not isinstance(arrdesc, dt.Array):  # NOTE: Does this work with Views properly?
                continue
            if any(o != 0 for o in arrdesc.offset):
                offsets[arrname] = arrdesc.offset
                arrdesc.offset = [0] * len(arrdesc.shape)
        if offsets:
            for e in sd.edges():
                memlets = e.data.get_read_memlets(sd.arrays)
                for m in memlets:
                    if m.data in offsets:
                        m.subset.offset(offsets[m.data], False)
                for node in ast.walk(e.data.condition.code[0]):
                    if isinstance(node, ast.Subscript):
                        m = memlets.pop(0)
                        subscript: ast.Subscript = ast.parse(str(m)).body[0].value
                        assert isinstance(node.value, ast.Name) and node.value.id == m.data
                        node.slice = ast.copy_location(subscript.slice, node.slice)
                e.data._cond_sympy = None
                for k, v in e.data.assignments.items():
                    vast = ast.parse(v)
                    for node in ast.walk(vast):
                        if isinstance(node, ast.Subscript):
                            m = memlets.pop(0)
                            subscript: ast.Subscript = ast.parse(str(m)).body[0].value
                            assert isinstance(node.value, ast.Name) and node.value.id == m.data
                            node.slice = ast.copy_location(subscript.slice, node.slice)
                    newv = astutils.unparse(vast)
                    e.data.assignments[k] = newv
                assert not memlets
            for state in sd.states():
                # NOTE: Ideally, here we just want to iterate over the edges. However, we need to handle both the
                # subset and the other subset. Therefore, it is safer to traverse the Memlet paths.
                for node in state.nodes():
                    if isinstance(node, nd.AccessNode) and node.data in offsets:
                        off = offsets[node.data]
                        visited = set()
                        for e0 in state.all_edges(node):
                            for e1 in state.memlet_tree(e0):
                                if e1 in visited:
                                    continue
                                visited.add(e1)
                                if e1.data.data == node.data:
                                    e1.data.subset.offset(off, False)
                                else:
                                    e1.data.other_subset.offset(off, False)


def prune_symbols(sdfg: SDFG):
    """
    Prunes unused symbols from the SDFG and the NestedSDFG symbol mappings. This operation is done in place. See also
    `dace.transformation.interstate.PruneSymbols`.

    :param sdfg: The SDFG to have its symbols pruned.
    """
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nd.NestedSDFG):
                prune_symbols(node.sdfg)
                declared_symbols = set(node.sdfg.symbols.keys())
                free_symbols = node.sdfg.free_symbols
                defined_symbols = declared_symbols - free_symbols
                for s in defined_symbols:
                    node.sdfg.remove_symbol(s)


def make_dynamic_map_inputs_unique(sdfg: SDFG):
    for sd in sdfg.all_sdfgs_recursive():
        dynamic_map_inputs = set(sd.arrays.keys())
        for state in sd.states():
            for node in state.nodes():
                repl_dict = {}
                if isinstance(node, nd.MapEntry):
                    # Find all dynamic map inputs
                    for e in state.in_edges(node):
                        if not e.dst_conn.startswith("IN_"):
                            if e.dst_conn in dynamic_map_inputs:
                                new_name = dace.utils.find_new_name(e.dst_conn, dynamic_map_inputs)
                                dynamic_map_inputs.add(new_name)
                                repl_dict[e.dst_conn] = new_name
                                e._dst_conn = new_name
                            else:
                                dynamic_map_inputs.add(e.dst_conn)
                    if repl_dict:
                        in_connectors = {
                            repl_dict[n] if n in repl_dict else n: t for n, t in node.in_connectors.items()
                        }
                        node.in_connectors = in_connectors
                        node.map.range.replace(repl_dict)
                        state.scope_subgraph(node).replace_dict(repl_dict)
                        propagation.propagate_memlets_scope(sd, state, state.scope_tree()[node])


def get_thread_local_data(sdfg: SDFG) -> list[str]:
    """Returns a list of all data that are thread-local in the SDFG.

    This method DOES NOT apply recursively to nested SDFGs. It is also does not take into account outer Maps.

    :param sdfg: The SDFG to check.
    :return: A list of the names of all data that are thread-local in the SDFG.
    """
    # NOTE: We could exclude non-transient data here, but it is interesting to see if we find any non-transient data
    # only inside a Map.
    data_to_check = dict.fromkeys(sdfg.arrays.keys())
    for state in sdfg.nodes():
        scope_dict = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, nd.AccessNode):
                # If the data was already removed from the candidated, continue
                if node.data not in data_to_check:
                    continue
                # If the data is not in a scope, i.e., cannot be thread-local, remove it from the candidates
                if scope_dict[node] is None:
                    del data_to_check[node.data]
                    continue
                # If the data is in a Map ...
                if isinstance(scope_dict[node], nd.MapEntry):
                    # ... if we haven't seen the data yet, note down the scope
                    if data_to_check[node.data] is None:
                        data_to_check[node.data] = scope_dict[node]
                    # ... if we have seen the data before, but in a different scope, remove it from the candidates
                    elif data_to_check[node.data] != scope_dict[node]:
                        del data_to_check[node.data]

    result = list(data_to_check.keys())
    for name in result:
        if not sdfg.arrays[name].transient:
            warnings.warn(f'Found thread-local data "{name}" that is not transient.')
    return result


def get_global_memlet_path_src(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge) -> nd.Node:
    """
    Finds the global source node of an edge/memlet path, crossing nested SDFG scopes.

    :param sdfg: The SDFG containing the edge.
    :param state: The state containing the edge.
    :param edge: The edge to find the global source node for.
    :return: The global source node of the edge.
    """
    src = state.memlet_path(edge)[0].src
    if isinstance(src, nd.AccessNode) and not sdfg.arrays[src.data].transient and sdfg.parent is not None:
        psdfg = sdfg.parent_sdfg
        pstate = sdfg.parent
        pnode = sdfg.parent_nsdfg_node
        pedges = list(pstate.in_edges_by_connector(pnode, src.data))
        if len(pedges) > 0:
            pedge = pedges[0]
            return get_global_memlet_path_src(psdfg, pstate, pedge)
        else:
            pedges = list(pstate.out_edges_by_connector(pnode, src.data))
            if len(pedges) > 0:
                pedge = pedges[0]
                return get_global_memlet_path_dst(psdfg, pstate, pedge)
    return src


def get_global_memlet_path_dst(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge) -> nd.Node:
    """
    Finds the global destination node of an edge/memlet path, crossing nested SDFG scopes.

    :param sdfg: The SDFG containing the edge.
    :param state: The state containing the edge.
    :param edge: The edge to find the global destination node for.
    :return: The global destination node of the edge.
    """
    dst = state.memlet_path(edge)[-1].dst
    if isinstance(dst, nd.AccessNode) and not sdfg.arrays[dst.data].transient and sdfg.parent is not None:
        psdfg = sdfg.parent_sdfg
        pstate = sdfg.parent
        pnode = sdfg.parent_nsdfg_node
        pedges = list(pstate.out_edges_by_connector(pnode, dst.data))
        if len(pedges) > 0:
            pedge = pedges[0]
            return get_global_memlet_path_dst(psdfg, pstate, pedge)
    return dst


def get_control_flow_block_dominators(
    sdfg: SDFG,
    idom: dict[ControlFlowBlock, ControlFlowBlock] | None = None,
    all_dom: dict[ControlFlowBlock, set[ControlFlowBlock]] | None = None,
    ipostdom: dict[ControlFlowBlock, ControlFlowBlock] | None = None,
    all_postdom: dict[ControlFlowBlock, set[ControlFlowBlock]] | None = None,
):
    """
    Find the dominator and postdominator relationship between control flow blocks of an SDFG.
    This transitively computes the domination relationship across control flow regions, as if the SDFG were to be
    inlined entirely.

    :param idom: A dictionary in which to store immediate dominator relationships. Not computed if None.
    :param all_dom: A dictionary in which to store all dominator relationships. Not computed if None.
    :param ipostdom: A dictionary in which to store immediate postdominator relationships. Not computed if None.
    :param all_postdom: A dictionary in which to all postdominator relationships. Not computed if None.
    """
    # Avoid cyclic import
    from dace.sdfg.analysis import cfg as cfg_analysis

    if idom is not None or all_dom is not None:
        added_sinks: dict[AbstractControlFlowRegion, SDFGState] = {}
        if idom is None:
            idom = {}
        for cfg in sdfg.all_control_flow_regions(parent_first=True):
            if isinstance(cfg, ConditionalBlock):
                for _, b in cfg.branches:
                    idom[b] = cfg
            else:
                sinks = cfg.sink_nodes()
                if len(sinks) > 1:
                    added_sinks[cfg] = cfg.add_state()
                    for s in sinks:
                        cfg.add_edge(s, added_sinks[cfg], InterstateEdge())
                idom.update(immediate_dominators(cfg.nx, cfg.start_block))
        # Compute the transitive relationship of immediate dominators:
        # - For every start state in a control flow region, the immediate dominator is the immediate dominator of the
        #   parent control flow region.
        # - If the immediate dominator is a conditional or a loop, change the immediate dominator to be the immediate
        #   dominator of that loop or conditional.
        # - If the immediate dominator is any other control flow region, change the immediate dominator to be the
        #   immediate dominator of that region's end / exit - or a virtual one if no single one exists.
        roots: set[ControlFlowBlock] = set()
        for k in idom:
            if k.parent_graph is not sdfg and k is k.parent_graph.start_block:
                region = k.parent_graph
                next_dom = idom[region]
                # Only a region that opens its parent is its own dominator there; climb past it, never past a block.
                while next_dom is region and region.parent_graph is not sdfg and region not in roots:
                    region = region.parent_graph
                    next_dom = idom[region]
                # A plain region that starts the SDFG is the root: its first block becomes the root instead
                if next_dom is region and not isinstance(region, (LoopRegion, ConditionalBlock)):
                    roots.add(k)
                    next_dom = k
                idom[k] = next_dom
        changed = True
        while changed:
            changed = False
            for k, v in idom.items():
                if isinstance(v, AbstractControlFlowRegion):
                    if isinstance(v, (LoopRegion, ConditionalBlock)):
                        idom[k] = idom[v]
                    elif v in added_sinks:
                        idom[k] = idom[added_sinks[v]]
                    else:
                        idom[k] = v.sink_nodes()[0]
                    if idom[k] is not v:
                        changed = True

        for cf, v in added_sinks.items():
            cf.remove_node(v)

        if all_dom is not None:
            all_dom.update(cfg_analysis.all_dominators(sdfg, idom))

    if ipostdom is not None or all_postdom is not None:
        added_sinks: dict[AbstractControlFlowRegion, SDFGState] = {}
        sinks_per_cfg: dict[AbstractControlFlowRegion, ControlFlowBlock] = {}
        if ipostdom is None:
            ipostdom = {}

        for cfg in sdfg.all_control_flow_regions(parent_first=True):
            if isinstance(cfg, ConditionalBlock):
                sinks_per_cfg[cfg] = cfg
                for _, b in cfg.branches:
                    ipostdom[b] = cfg
            else:
                # Get immediate post-dominators
                sink_nodes = cfg.sink_nodes()
                if len(sink_nodes) > 1:
                    sink = cfg.add_state()
                    added_sinks[cfg] = sink
                    sinks_per_cfg[cfg] = sink
                    for snode in sink_nodes:
                        cfg.add_edge(snode, sink, dace.InterstateEdge())
                elif len(sink_nodes) == 0:
                    return None
                else:
                    sink = sink_nodes[0]
                    sinks_per_cfg[cfg] = sink
                ipostdom.update(immediate_dominators(cfg._nx.reverse(), sink))

        # Compute the transitive relationship of immediate postdominators, similar to how it works for immediate
        # dominators, but inverse.
        roots: set[ControlFlowBlock] = set()
        for k in ipostdom:
            if k.parent_graph is not sdfg and (
                k is sinks_per_cfg[k.parent_graph] or isinstance(k.parent_graph, ConditionalBlock)
            ):
                region = k.parent_graph
                next_pdom = ipostdom[region]
                # Only a region that closes its parent is its own post-dominator there; climb past it, never past a block.
                while next_pdom is region and region.parent_graph is not sdfg and region not in roots:
                    region = region.parent_graph
                    next_pdom = ipostdom[region]
                # A plain region that ends the SDFG is the root: its last block becomes the root instead
                if next_pdom is region and not isinstance(region, (LoopRegion, ConditionalBlock)):
                    roots.add(k)
                    next_pdom = k
                ipostdom[k] = next_pdom
        changed = True
        while changed:
            changed = False
            for k, v in ipostdom.items():
                if isinstance(v, AbstractControlFlowRegion):
                    if isinstance(v, (LoopRegion, ConditionalBlock)):
                        ipostdom[k] = ipostdom[v]
                    else:
                        ipostdom[k] = v.start_block
                    if ipostdom[k] is not v:
                        changed = True

        for cf, v in added_sinks.items():
            cf.remove_node(v)

        if all_postdom is not None:
            all_postdom.update(cfg_analysis.all_dominators(sdfg, ipostdom))


def set_nested_sdfg_parent_references(sdfg: SDFG):
    """
    Sets the parent_sdfg attribute for all NestedSDFGs recursively, and rebuilds the CFG list once.

    The graph operations keep both in place; this is the repair for a tree assembled around them.
    """
    sdfg.reset_cfg_list()
    point_nested_sdfgs_at_their_parents(sdfg)


def point_nested_sdfgs_at_their_parents(sdfg: SDFG):
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, NestedSDFG):
                node.sdfg.parent_sdfg = sdfg
                point_nested_sdfgs_at_their_parents(node.sdfg)


def get_used_data(
    scope: ControlFlowRegion | SDFGState | nd.MapEntry | nd.NestedSDFG, parent_state: SDFGState | None = None
) -> set[str]:
    """
    Returns a set of all data names that are used in the given control flow region, state, map entry or nested SDFG node.
    Data is considered used if there is an access node within the scope to data or it appears in an interstate edge.

    :param cfg: The control flow region, state, or map entry node to check.
    :param parent_state: The parent state of the scope, used only for MapEntry nodes. Can't be None if scope is a MapEntry.
    :return: A set of used data names.
    """
    if isinstance(scope, SDFGState) or isinstance(scope, ControlFlowRegion):
        read_data, write_data = scope.read_and_write_sets()
        return read_data.union(write_data)
    elif isinstance(scope, nd.NestedSDFG):
        read_data, write_data = scope.sdfg.read_and_write_sets()
        return read_data.union(write_data)
    elif isinstance(scope, nd.MapEntry):
        assert parent_state is not None, "parent_state must be provided for MapEntry nodes"
        state: SDFGState = parent_state
        # How can data be accessed in an SDFG?:
        # Read interstate edges or access nodes using memlets
        # Written to access nodes using memlets
        # For map inputs the data might be not directly coming through an access node,
        # need to check the edges too
        #
        # To get all used data, within a state iterate access nodes
        # If data is passed to a nested SDFG (even if it is only used on an interstate edge),
        # the access node must be present in the parent graph.
        used_data = set()

        # All data used in the NestedSDFGs need to be connected through access nodes
        for node in state.all_nodes_between(scope, state.exit_node(scope)):
            if isinstance(node, nd.AccessNode):
                used_data.add(node.data)
        # Need to consider map inputs and outputs too
        for ie in state.in_edges(scope):
            if ie.data is not None and ie.data.data is not None:
                used_data.add(ie.data.data)
        for oe in state.out_edges(scope):
            if oe.data is not None and oe.data.data is not None:
                used_data.add(oe.data.data)

        return used_data
    else:
        raise Exception(f"Unsupported scope type for get_constant_data: {type(scope)}")


def get_constant_data(
    scope: ControlFlowRegion | SDFGState | nd.NestedSDFG | nd.MapEntry, parent_state: SDFGState | None = None
) -> set[str]:
    """
    Returns a set of all constant data in the given control flow region, state, or with the map scope.
    Data is considered constant if there is any incoming edge to an access node of the data.
    Due to the semantics of SDFG, if a nested SDFG writes to the data container it needs to be
    visible in the parent graph as well, so the function does not need to be recursive.

    :param cfg: The control flow region, state or a map entry node to check.
    :param parent_state: The parent_state of the scope, used only for MapEntry nodes.
    :return: A set of constant data names.
    """

    def _incoming_memlet(state: SDFGState, node: nd.AccessNode) -> bool:
        return state.in_degree(node) > 0 and any(e.data is not None for e in state.in_edges(node))

    if isinstance(scope, (SDFGState, ControlFlowRegion)):
        read_data, write_data = scope.read_and_write_sets()
        return read_data - write_data
    elif isinstance(scope, nd.NestedSDFG):
        read_data, write_data = scope.sdfg.read_and_write_sets()
        return read_data - write_data
    elif isinstance(scope, nd.MapEntry):
        state: SDFGState = parent_state

        # Which data are const:
        # All access nodes that have no incoming edges
        used_data = set()
        written_data = set()

        # All data used in the NestedSDFGs need to be connected through access nodes
        for node in state.all_nodes_between(scope, state.exit_node(scope)):
            if isinstance(node, nd.AccessNode):
                # Either no incoming edge, or no incoming edge has a Memlet (dependency edge only)
                if _incoming_memlet(state, node):
                    written_data.add(node.data)

        # Need to consider map inputs and outputs too
        for ie in state.in_edges(scope):
            if ie.data is not None and ie.data.data is not None:
                used_data.add(ie.data.data)
        for oe in state.out_edges(state.exit_node(scope)):
            # A dependency edge carries no memlet (``oe.data`` or ``oe.data.data``
            # is None) -- skip it, otherwise ``oe.data.data`` raises AttributeError.
            # An output datum is both written and used, so ``used - written`` nets
            # it out of the const set regardless.
            if oe.data is not None and oe.data.data is not None:
                written_data.add(oe.data.data)
                used_data.add(oe.data.data)

        return used_data - written_data
    else:
        raise Exception(f"Unsupported scope type for get_constant_data: {type(scope)}")


def get_used_symbols(
    scope: SDFG | ControlFlowRegion | SDFGState | nd.MapEntry | nd.NestedSDFG,
    parent_state: SDFGState | None = None,
    include_symbols_for_offset_calculations: bool = False,
) -> set[str]:
    """
    Returns a set of all used symbols, that have been defined by the scope or were already defined for the duration of the
    scope in the given control flow region, state, or with the map scope.

    :param cfg: The control flow region, state or a map entry node to check.
    :param parent_state: The parent graph of the scope, used only for MapEntry nodes.
    :return: A set of symbol names.
    """
    return _get_used_symbols_impl(
        scope=scope,
        constant_syms_only=False,
        parent_state=parent_state,
        include_symbols_for_offset_calculations=include_symbols_for_offset_calculations,
    )


def get_constant_symbols(
    scope: SDFG | ControlFlowRegion | SDFGState | nd.MapEntry | nd.NestedSDFG,
    parent_state: SDFGState | None = None,
    include_symbols_for_offset_calculations: bool = False,
) -> set[str]:
    """
    Returns a set of all constant symbols in the given control flow region, state, or with the map scope,
    which have been defined by the scope (e.g. map) or defined for the duration of the scope.
    A symbol is considered constant if no interstate edge within the scope writes to it.

    :param cfg: The control flow region, state or a map entry node to check.
    :param parent_state: The parent graph of the scope, used only for MapEntry nodes.
    :return: A set of constant symbol names.
    """
    return _get_used_symbols_impl(
        scope=scope,
        constant_syms_only=True,
        parent_state=parent_state,
        include_symbols_for_offset_calculations=include_symbols_for_offset_calculations,
    )


def map_scope_used_symbols(map_entry: nd.MapEntry, parent_state: SDFGState, include_range_symbols: bool) -> set[str]:
    """Symbols used inside a map scope; the map's own range symbols only with ``include_range_symbols``,
    as they are iteration/offset-calculation symbols."""
    used_symbols = map_entry.used_symbols_within_scope(parent_state=parent_state)
    return used_symbols if include_range_symbols else used_symbols - map_entry.free_symbols


def _get_used_symbols_impl(
    scope: SDFG | ControlFlowRegion | SDFGState | nd.MapEntry | nd.NestedSDFG,
    constant_syms_only: bool,
    parent_state: SDFGState | None,
    include_symbols_for_offset_calculations: bool,
) -> set[str]:
    """
    Returns a set of all constant symbols in the given control flow region, state, or with the map scope.
    A symbol is considered constant if no interstate edge writes to it.

    :param cfg: The control flow region, state or a map entry node to check.
    :param parent_state: The parent graph of the scope, used only for MapEntry nodes.
    :return: A set of constant symbol names.
    """

    def _get_assignments(cfg: ControlFlowRegion | SDFG) -> set[str]:
        written_symbols = set()
        for edge in cfg.all_interstate_edges():
            if edge.data is not None:
                written_symbols.update(edge.data.assignments.keys())
        return written_symbols

    offset_symbols = set()
    if include_symbols_for_offset_calculations:
        used_data = get_used_data(scope=scope, parent_state=parent_state)
        for data in used_data:
            parent_graph = parent_state if isinstance(scope, nd.MapEntry) else scope
            if data in parent_graph.sdfg.arrays:
                desc = parent_graph.sdfg.arrays[data]
                offset_symbols.update(str(sym) for sym in desc.free_symbols)

    if isinstance(scope, SDFGState):
        symbols = scope.used_symbols(all_symbols=False)
        # Since no symbol can change within a state we are good to go
        return offset_symbols | symbols
    elif isinstance(scope, (SDFG, ControlFlowRegion)):
        # Need to get all used symbols within the SDFG or CFG
        used_symbols = scope.used_symbols(all_symbols=False)
        # Get all symbols that are written to
        written_symbols = _get_assignments(scope)
        if constant_syms_only:
            return (offset_symbols | used_symbols) - written_symbols
        else:
            return offset_symbols | used_symbols
    elif isinstance(scope, nd.NestedSDFG):
        used_symbols = scope.sdfg.used_symbols(all_symbols=False)
        # Can't pass them as const if they are written to in the nested SDFG
        written_symbols = _get_assignments(scope.sdfg)
        if constant_syms_only:
            return (offset_symbols | used_symbols) - written_symbols
        else:
            return offset_symbols | used_symbols
    elif isinstance(scope, nd.MapEntry):
        return offset_symbols | map_scope_used_symbols(scope, parent_state, include_symbols_for_offset_calculations)
    else:
        raise Exception(f"Unsupported scope type for get_constant_data: {type(scope)}")


def _specialize_scalar_impl(root: "dace.SDFG", sdfg: "dace.SDFG", scalars: dict[str, float | int | str]):
    # This function replaces the scalars named by <scalars> with their constant values
    # A scalar can appear on:
    # 1. Interstate Edge
    # -> For 1: Replace occurence on the interstate edge with scalar_name
    # 2. Dynamic Input to a Map
    # -> For 2: Rm. dynamic in connector, remove the edge and the node if the degree is None
    # 3. Access Node
    # -> If access node is used then e.g. [scalar] -> [tasklet]
    # -> then create a [tasklet] that uses the scalar_val as a constant value inside
    import ast
    import re

    def token_replace(code: str, src: str, dst: str) -> str:
        # Whole identifiers only (`o = _in*3`), not attributes (`x._in`)
        return re.sub(r"(?<![A-Za-z0-9_.])" + re.escape(src) + r"(?![A-Za-z0-9_])", dst, code).strip()

    def scalar_literal(value: float | int | str, dtype) -> str:
        # An integer replacing a floating-point scalar stays a float literal: `_in / 2` must not become `5 / 2`
        floating = dtype is not None and numpy.issubdtype(dtype.as_numpy_dtype(), numpy.floating)
        if isinstance(value, str):
            if not floating:
                return value
            try:
                value = float(value)
            except ValueError:
                return value
        if floating:
            # At the scalar's width: 0.1 stored in a float32 is not the double 0.1
            return repr(float(dtype.type(value)))
        return repr(value) if isinstance(value, float) else str(value)

    def rewrite_code(code: CodeBlock | None, repl: dict[str, str]) -> CodeBlock | None:
        if code is None:  # A while loop has no init or update statement
            return None
        if code.language == dace.dtypes.Language.Python:
            # On the AST: precedence holds, and a sympy round-trip loses float64 digits and turns 1/3 into int division
            replacer = astutils.ASTFindReplace(dict(repl))
            body = CodeBlock(code.as_string, dace.dtypes.Language.Python).code
            new_body = [ast.fix_missing_locations(replacer.visit(stmt)) for stmt in body]
            return CodeBlock(code=new_body, language=dace.dtypes.Language.Python)
        text = code.as_string
        for src, dst in repl.items():
            # A negative or compound value keeps its own parentheses: `y-x` must not become `y--1.5`
            text = token_replace(text, src, dst if re.fullmatch(r"[\w.]+", dst) else f"({dst})")
        return CodeBlock(code=text, language=code.language)

    def carried_scalar(edge: "dace.sdfg.graph.MultiConnectorEdge") -> str | None:
        # A copy's memlet may name either endpoint
        for node in (edge.src, edge.dst):
            if isinstance(node, nd.AccessNode) and node.data in scalars:
                return node.data
        return edge.data.data if edge.data is not None and edge.data.data in scalars else None

    def removable(node: nd.Node) -> bool:
        return not isinstance(node, nd.CodeNode) or not node.has_side_effects(sdfg)

    # Captured before the descriptors are removed below (see scalar_literal).
    scalar_dtypes = {name: (sdfg.arrays[name].dtype if name in sdfg.arrays else None) for name in scalars}
    literals = {name: scalar_literal(val, scalar_dtypes[name]) for name, val in scalars.items()}

    # Before replacing anything collect all nested SDFGs and their in-out edges for recursion
    nsdfgs = [
        (node, state, state.in_edges(node), state.out_edges(node))
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, nd.NestedSDFG)
    ]

    # If we are the root SDFG then we need can't remove non-transient scalar (but will just not use it)
    # For nestedSDFGs we will remove
    if root != sdfg:
        for scalar_name in scalars:
            if scalar_name in sdfg.arrays:
                sdfg.remove_data(scalar_name, validate=False)

            if scalar_name in sdfg.symbols:
                sdfg.remove_symbol(scalar_name)

    for state in sdfg.states():
        # Check dynamic inputs
        for e in state.edges():
            if e not in state.edges():
                continue
            scalar_name = carried_scalar(e)
            if scalar_name is None:
                continue
            literal = literals[scalar_name]

            src = e.src
            dst = e.dst
            # What a map entry keeps an edge to once the scalar's path through it is gone
            scope_target = dst

            if isinstance(dst, nd.Tasklet) and e.dst_conn is not None:
                dst.code = rewrite_code(dst.code, {e.dst_conn: literal})
                dst.remove_in_connector(e.dst_conn)
            elif isinstance(dst, nd.AccessNode) and dst.data not in scalars and not e.data.is_empty():
                # A copy out of the scalar: its target still needs the value
                scope_target = state.add_tasklet(f"{scalar_name}_value", {}, {"__out": None}, f"__out = {literal}")
                subset = e.data.get_dst_subset(e, state) or dace.subsets.Range.from_array(sdfg.arrays[dst.data])
                dst_memlet = dace.Memlet(data=dst.data, subset=copy.deepcopy(subset), wcr=e.data.wcr)
                state.add_edge(scope_target, "__out", dst, e.dst_conn, dst_memlet)
            elif isinstance(dst, nd.LibraryNode) and e.dst_conn is not None:
                # The expansion reads the connector, so it keeps it
                scope_target = state.add_tasklet(f"{scalar_name}_value", {}, {"__out": None}, f"__out = {literal}")
                name, desc = sdfg.add_scalar(
                    f"__{scalar_name}_value", scalar_dtypes[scalar_name], transient=True, find_new_name=True
                )
                access = state.add_access(name)
                state.add_edge(scope_target, "__out", access, None, dace.Memlet.from_array(name, desc))
                state.add_edge(access, None, dst, e.dst_conn, dace.Memlet.from_array(name, desc))
            elif e.dst_conn is not None:
                dst.remove_in_connector(e.dst_conn)

            state.remove_edge(e)
            if e.src_conn is not None:
                src.remove_out_connector(e.src_conn)

            if isinstance(src, nd.MapEntry) and (state.out_degree(src) == 0 or state.in_degree(scope_target) == 0):
                # Add a dep edge, to not invalidate the map
                state.add_edge(src, None, scope_target, None, dace.memlet.Memlet())
            elif state.degree(src) == 0 and removable(src):
                state.remove_node(src)
            if state.in_degree(dst) == 0:
                if isinstance(dst, nd.MapExit):
                    state.add_edge(src, None, dst, None, dace.memlet.Memlet())
                elif state.degree(dst) == 0 and removable(dst):
                    state.remove_node(dst)

        # Uses as a free name: map ranges, memlet subsets, tasklet code, nested symbol mappings
        state.replace_dict(literals)

    # Replace on for CFGs as
    for cfg in sdfg.all_control_flow_regions():
        if isinstance(cfg, LoopRegion):
            cfg.loop_condition = rewrite_code(cfg.loop_condition, literals)
            cfg.init_statement = rewrite_code(cfg.init_statement, literals)
            cfg.update_statement = rewrite_code(cfg.update_statement, literals)
            assert cfg.loop_variable not in scalars, (
                f"Loop variable {cfg.loop_variable} cannot be the same as a specialized scalar"
            )
        if isinstance(cfg, ConditionalBlock):
            for i, (n_cond, n_body) in enumerate(cfg.branches):
                if n_cond is not None:
                    cfg.branches[i] = (rewrite_code(n_cond, literals), n_body)

    # Not recursive: a nested SDFG binds names of its own and is reached through its connectors below
    for edge in sdfg.all_interstate_edges():
        edge.data.replace_dict(literals, replace_keys=False)

    if root != sdfg:
        for scalar_name in scalars:
            sdfg.parent_nsdfg_node.symbol_mapping.pop(scalar_name, None)

    for nsdfg_node, state, in_edges, out_edges in nsdfgs:
        # Captured before the loop above, which may have deleted the nest
        if nsdfg_node not in state.nodes():
            continue
        assert not any(oe.data.data in scalars for oe in out_edges)
        # By connector: one scalar can feed several
        inner = {ie.dst_conn: scalars[ie.data.data] for ie in in_edges if ie.data.data in scalars}
        if inner:
            _specialize_scalar_impl(root, nsdfg_node.sdfg, inner)


def values_interact(values: dict[str, float | int | str]) -> bool:
    """Whether any value mentions another entry's name.

    Batching substitutes SIMULTANEOUSLY; the one-at-a-time loop substitutes SEQUENTIALLY, and the two
    differ exactly when a value names ANOTHER entry's key -- ``{a: 'b+1', b: '2'}`` folds to ``a=3``
    sequentially but to ``a=b+1`` simultaneously. Naming its own key is degenerate, not an
    interaction. Only a string value can name anything, so numbers are always safe.
    """
    names = values.keys()
    return any(
        isinstance(val, str) and ((names - {name}) & set(re.findall(r"[A-Za-z_]\w*", val)))
        for name, val in values.items()
    )


def specialize_scalar(sdfg: "dace.SDFG", scalar_name: str, scalar_val: float | int | str):
    """Bake a scalar data container to a constant. Single-entry case of :func:`specialize_scalars`."""
    assert isinstance(scalar_name, str), f"Expected scalar name to be str got {type(scalar_name)}"
    specialize_scalars(sdfg, {scalar_name: scalar_val})


def specialize_scalars(sdfg: "dace.SDFG", values: Mapping[str, float | int | str]):
    """Bake scalar data containers to constant values, recursively through nested SDFGs.

    Folds each scalar's reads into the reading tasklets, drops its edges/connectors and rewrites loop
    and branch conditions and interstate edges. Doing the whole set in one call is what makes it cheap:
    the traversal (every state, every nested SDFG, every interstate edge) costs the same for one name
    as for twenty, so N names cost one walk instead of N.

    :param sdfg: The SDFG to specialize.
    :param values: Map of scalar name to the constant value to substitute in.
    """

    def sympy_to_python_number(val: float | int | str | sympy.Number) -> float | int | str:
        """Convert any SymPy numeric type to a native Python int or float."""
        if isinstance(val, sympy.Integer):
            return int(val)
        elif isinstance(val, (sympy.Float, sympy.Rational)):
            return float(val)
        elif isinstance(val, sympy.Number):
            # Fallback for any other sympy numeric type
            return float(val.evalf())
        return val  # unchanged if not a number

    if not values:
        return

    scalars = {}
    for name, val in values.items():
        assert isinstance(val, (float, int, str, sympy.Number)), (
            f"Expected scalar value to be float, int, str, or sympy.Number, got {type(val)}"
        )
        scalars[name] = sympy_to_python_number(val) if not isinstance(val, (float, int, str)) else val

    if values_interact(scalars):
        # Cannot fold into one pass without changing the result -- keep the sequential meaning.
        for name, val in scalars.items():
            _specialize_scalar_impl(sdfg, sdfg, {name: val})
        return

    _specialize_scalar_impl(sdfg, sdfg, scalars)


def specialize_symbol(sdfg: "dace.SDFG", symbol_name: str, value: float | int | str):
    """Bake a free symbol to a constant value, recursively through nested SDFGs.

    Substitutes ``symbol_name`` with ``value`` everywhere (subsets, memlets,
    tasklets, interstate edges) and drops the now-unused symbol. ``replace_dict``
    on a single SDFG does not descend into nested SDFG bodies, so this walks every
    SDFG via :meth:`all_sdfgs_recursive` and also strips the symbol from each
    nested SDFG node's ``symbol_mapping``. For a *scalar data container* holding
    the value, use :func:`specialize_scalar`.

    :param sdfg: The SDFG to specialize.
    :param symbol_name: The symbol to replace.
    :param value: The constant value to substitute in.
    """
    specialize_symbols(sdfg, {symbol_name: value})


def specialize_symbols(sdfg: "dace.SDFG", values: dict[str, float | int | str]) -> None:
    """Bake free symbols to constant values, recursively through nested SDFGs.

    Plural form of :func:`specialize_symbol`, and the one to call when baking several symbols: the
    recursive walk over every nested SDFG costs the same for one symbol as for twenty, so folding N
    symbols into a single call turns N walks into one.

    Substituting the symbols together is identical to substituting them one at a time as long as no
    value names another key; :func:`values_interact` detects the exception and falls back to sequential.

    :param sdfg: The SDFG to specialize.
    :param values: Map of symbol name to the constant value to substitute in.
    """
    if not values:
        return
    if values_interact(values):
        # Cannot fold into one pass without changing the result -- keep the sequential meaning.
        for name, value in values.items():
            specialize_symbols(sdfg, {name: value})
        return
    bake_symbols(sdfg, {name: str(value) for name, value in values.items()})


def scope_iterators(sdfg: "dace.SDFG") -> set[str]:
    """Iterators of the loops and maps of ``sdfg``, not of its nested SDFGs."""
    loops = {r.loop_variable for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)}
    return loops | {p for s in sdfg.states() for n in s.nodes() if isinstance(n, nd.MapEntry) for p in n.map.params}


def nested_bindings(sdfg: "dace.SDFG") -> set[str]:
    """Names ``sdfg`` binds itself, which a value mapped in from outside cannot replace."""
    return {name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments} | scope_iterators(sdfg)


def bake_symbols(sdfg: "dace.SDFG", vals: dict[str, str]) -> None:
    iterators = scope_iterators(sdfg)
    vals = {name: val for name, val in vals.items() if name not in iterators}
    # Drop their interstate definitions first: replace_dict would turn the key into a literal (`5 = ...`)
    for e in sdfg.all_interstate_edges():
        for name in vals:
            e.data.assignments.pop(name, None)
    free = {str(s) for s in sdfg.free_symbols}
    present = {name: val for name, val in vals.items() if name in sdfg.symbols or name in free}
    if present:
        sdfg.replace_dict(present)
    for name in vals:
        if name in sdfg.symbols:
            sdfg.remove_symbol(name)
    # Inside a nest a name means its symbol_mapping value: `foo(n + 1)` bakes the nested `n` to the constant it became
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, NestedSDFG):
                continue
            bound = nested_bindings(node.sdfg)
            mapped = {name: dace.symbolic.pystr_to_symbolic(str(val)) for name, val in node.symbol_mapping.items()}
            inner = {name: str(val) for name, val in mapped.items() if not val.free_symbols and name not in bound}
            for name in inner:
                del node.symbol_mapping[name]
            if inner:
                bake_symbols(node.sdfg, inner)


def symbol_demotes_to_transient_scalar(
    sdfg: "dace.SDFG", symbol_str: str, free_symbols: set[str] | None = None
) -> bool:
    """Whether demoting ``symbol_str`` would produce a TRANSIENT scalar of ``sdfg``.

    False for a symbol that enters ``sdfg`` from outside -- a top-level argument (shape,
    stride or loop bound, i.e. a member of :attr:`~dace.sdfg.SDFG.free_symbols`) or a value
    bound by the parent nested-SDFG node's symbol mapping. Such a symbol has no definition
    inside ``sdfg`` to turn into a scalar assignment, so :func:`demote_symbol_to_scalar`
    needs an ``in_scalar_name`` to write into and raises without one. Callers that demote
    opportunistically test this first and leave the symbol alone.

    :param sdfg: The SDFG holding the symbol.
    :param symbol_str: Name of the symbol.
    :param free_symbols: ``sdfg.free_symbols``, when the caller already holds it for an UNMUTATED
        span. That property is uncached and re-parses every interstate assignment, so asking it per
        candidate symbol re-walks the whole SDFG per symbol. ``None`` reads it here, as before.
    :return: ``True`` if the demoted scalar would be transient.
    """
    if sdfg.parent_nsdfg_node is None:
        return symbol_str not in (sdfg.free_symbols if free_symbols is None else free_symbols)
    return symbol_str not in sdfg.parent_nsdfg_node.symbol_mapping


def structural_symbols(sdfg: "dace.SDFG") -> set[str]:
    """Every symbol :func:`symbol_carries_graph_structure` would refuse, collected in ONE scan.

    That predicate walks the whole SDFG per symbol, so a selection loop over many candidates is
    quadratic in the graph. Build this once for a span during which ``sdfg`` is NOT mutated and
    answer every candidate by membership instead.

    :param sdfg: The SDFG to scan, at the depth :func:`demote_symbol_to_scalar` rewrites (this
        SDFG's own blocks, not the bodies of nested SDFGs).
    :return: Names with a structural (non-tasklet) use.
    """
    structural: set[str] = set()
    for desc in sdfg.arrays.values():
        structural.update(str(s) for s in desc.free_symbols)
    for cfr in sdfg.all_control_flow_regions():
        if isinstance(cfr, LoopRegion):
            structural.update(loop_domain_symbols(cfr))
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nd.MapEntry):
                structural.update(str(s) for s in node.map.range.free_symbols)
            elif isinstance(node, nd.NestedSDFG):
                structural.update(nested_mapping_symbols(node))
            elif isinstance(node, nd.LibraryNode):
                # A library node reads its properties' symbols (a BLAS alpha), which a demotion cannot rewrite
                structural.update(str(s) for s in node.free_symbols)
            if isinstance(node, nd.Tasklet) and node.code.language is dtypes.Language.Python:
                structural.update(
                    subscript_index_symbols(node.code.code, node.in_connectors.keys() | node.out_connectors.keys())
                )
        for edge in state.edges():
            structural.update(str(s) for s in edge.data.free_symbols)
    for edge in sdfg.all_interstate_edges():
        structural.update(subscript_index_symbols(edge.data.condition.code, sdfg.arrays))
        for value in edge.data.assignments.values():
            structural.update(subscript_index_symbols(ast.parse(value), sdfg.arrays))
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, (LoopRegion, ConditionalBlock)):
            for code in block.get_meta_codeblocks():
                structural.update(subscript_index_symbols(code.code, sdfg.arrays))
    return structural


def subscript_index_symbols(code: ast.AST | list[ast.AST], containers: Container[str]) -> set[str]:
    """The names an index of a subscript into one of ``containers`` is written in: ``k`` in ``A[k, i] > 0``.

    Such a name selects the element a data access reads, wherever the access is written -- a branch condition, an
    interstate edge or a tasklet's own subscript of a connector -- so it is a data-access symbol.
    """
    names: set[str] = set()
    for tree in code if isinstance(code, list) else [code]:
        if isinstance(tree, str):  # C++ has no AST here: every name of the text may index
            names.update(re.findall(r"[A-Za-z_]\w*", tree))
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in containers:
                names.update(n.id for n in ast.walk(node.slice) if isinstance(n, ast.Name))
    return names


def scalar_like(desc: dt.Data | None) -> bool:
    """Whether ``desc`` is a ``Scalar`` or a one-element ``Array`` of shape ``(1,)``."""
    return isinstance(desc, dt.Scalar) or (isinstance(desc, dt.Array) and tuple(desc.shape) == (1,))


def is_token_node(state: SDFGState, node: Node) -> bool:
    """Whether ``node`` is the access node of an ordering token (a non-material container)."""
    return isinstance(node, nd.AccessNode) and isinstance(state.sdfg.arrays.get(node.data), dt.NonMaterial)


#: An edge of a dataflow state that carries a value.
ValueEdge = MultiConnectorEdge[mm.Memlet]


def value_edges(edges: Iterable[MultiConnectorEdge[mm.Memlet]]) -> list[ValueEdge]:
    """The edges of ``edges`` that carry a value, dropping empty-memlet ordering edges."""
    return [e for e in edges if e.data is not None and not e.data.is_empty()]


def data_in_edges(state: SDFGState, node: Node) -> list[MultiConnectorEdge]:
    """The in-edges of ``node`` that carry data: no empty ordering memlet, no edge from an ordering token."""
    return [e for e in state.in_edges(node) if not e.data.is_empty() and not is_token_node(state, e.src)]


def data_out_edges(state: SDFGState, node: Node) -> list[MultiConnectorEdge]:
    """The out-edges of ``node`` that carry data: no empty ordering memlet, no edge into an ordering token."""
    return [e for e in state.out_edges(node) if not e.data.is_empty() and not is_token_node(state, e.dst)]


def enclosing_loops(
    block: ControlFlowBlock, stop: ControlFlowRegion | None = None, across_nested: bool = False
) -> list[LoopRegion]:
    """The loops enclosing ``block``, innermost first: those of its own SDFG, or also those around the nested SDFG
    nodes holding it with ``across_nested``. The walk ends below ``stop`` when given."""
    found: list[LoopRegion] = []
    region = block.parent_graph
    while region is not None and region is not stop:
        if isinstance(region, LoopRegion):
            found.append(region)
        if isinstance(region, SDFG):
            region = region.parent.parent_graph if across_nested and region.parent is not None else None
        else:
            region = region.parent_graph
    return found


def innermost_loop(block: ControlFlowBlock, across_nested: bool = False) -> LoopRegion | None:
    """The loop directly enclosing ``block`` (see :func:`enclosing_loops`), or ``None``."""
    loops = enclosing_loops(block, across_nested=across_nested)
    return loops[0] if loops else None


def loop_domain_symbols(loop: LoopRegion) -> set[str]:
    """The symbols ``loop``'s iteration domain is written in: its variable and its init, condition and update."""
    names = {str(loop.loop_variable)} if loop.loop_variable else set()
    for code in (loop.init_statement, loop.loop_condition, loop.update_statement):
        if code is not None:
            names.update(str(s) for s in code.get_free_symbols())
    return names


def nested_mapping_symbols(node: nd.NestedSDFG) -> set[str]:
    """The symbols ``node`` passes into its nested SDFG, which reads them as symbols."""
    return {
        str(s) for value in node.symbol_mapping.values() for s in dace.symbolic.pystr_to_symbolic(value).free_symbols
    }


def symbol_carries_graph_structure(sdfg: "dace.SDFG", symbol_str: str, structural: set[str] | None = None) -> bool:
    """Whether ``symbol_str`` is load-bearing anywhere outside tasklet code in ``sdfg``.

    A demoted symbol becomes a scalar container of the demotion dtype, so any use that
    the graph itself evaluates symbolically -- a descriptor shape or stride, a memlet
    subset, a map range, a loop's iteration domain, a nested SDFG's symbol mapping -- stops
    being expressible. Those uses
    make the symbol undemotable; a symbol read only by tasklet code (typically bound by an
    interstate-edge assignment) is free to become a scalar.

    Scanned at the same depth :func:`demote_symbol_to_scalar` rewrites: this SDFG's own
    blocks, not the bodies of nested SDFGs.

    :param sdfg: The SDFG to scan.
    :param symbol_str: Name of the symbol.
    :param structural: :func:`structural_symbols` for ``sdfg``, when the caller already holds it for
        an UNMUTATED span; answered by membership then. ``None`` runs the scan here, as before.
    :return: ``True`` if some structural use would break under demotion.
    """
    return symbol_str in (structural if structural is not None else structural_symbols(sdfg))


def demote_symbol_to_scalar(
    sdfg: "dace.SDFG",
    symbol_str: str,
    default_type: Optional["dace.dtypes.typeclass"] = None,
    in_scalar_name: str | None = None,
    free_symbols: set[str] | None = None,
) -> None:
    # ``free_symbols``: ``sdfg.free_symbols`` when the caller already holds it; see
    # :func:`symbol_demotes_to_transient_scalar`.
    # Avoid import loop: both modules import dace.sdfg.utils at module scope.
    import dace.sdfg.construction_utils as cutil
    import dace.sdfg.tasklet_utils as tutil

    if default_type is None:
        default_type = dace.int32

    # If assignment is to symbol_str, append it to last scalar before
    if symbol_str in sdfg.symbols:
        sym_dtype = sdfg.symbols[symbol_str]
    else:
        warnings.warn(f"Symbol {symbol_str} not in the symbols of {sdfg.label}, using the default type {default_type}")
        sym_dtype = default_type

    # If top-level and in free symbols
    # Or not top-level and in symbol mapping need to make it non transient
    is_transient = symbol_demotes_to_transient_scalar(sdfg, symbol_str, free_symbols=free_symbols)

    if is_transient is False:
        if in_scalar_name is None:
            raise Exception(
                "Scalar to symbol demotion only works if the resulting scalar would be transient or an input scalar name is provided"
            )

    if symbol_str in sdfg.symbols:
        sdfg.remove_symbol(symbol_str)

    if is_transient is True:
        sdfg.add_scalar(
            name=symbol_str, dtype=sym_dtype, storage=dace.dtypes.StorageType.Register, transient=is_transient
        )
        scalar_name = symbol_str
    else:
        scalar_name = in_scalar_name

    # For any tasklet that uses the symbol - make an access node to the scalar and connect through the in connector
    # 1. Replace all symbols of name appearing
    # 2.1 If symbol <- expr in any interstate edge
    # 2.2 Add a new state before edge.dst, and add assignment to the scalar

    # 1
    # Replace all code in tasklets and access nodes
    for g in sdfg.states():
        # Once per state, not per match: the mutations below clear the scope-dict cache, and no
        # lookup here is of a node they touch. Lazy, so a state with no match is never walked.
        sdict = None
        for n in g.nodes():
            if isinstance(n, dace.nodes.Tasklet):
                assert isinstance(g, dace.SDFGState)
                if tutil.tasklet_has_symbol(n, symbol_str):
                    # 2. If used in tasklet try to replace symbol name with an in connector and add an access to the scalar
                    # Sanity check no tasklet should assign to a symbol. Read off the statements, not
                    # off a ``" = "`` split of the source: a body need not be a single assignment, or
                    # any assignment at all -- a C++ guard tasklet is ``if (s > 0) { std::abort(); }``
                    # and splitting that crashed here instead of checking anything.
                    assert not tutil.tasklet_assigns_name(n, symbol_str)
                    assert symbol_str != "True"
                    assert symbol_str != "False"
                    # Token replacement over the whole body, in every language: a C++ guard such as
                    # ``if (s > 0) { std::abort(); }`` must be rewritten too, and a Python body must
                    # keep its expression as written -- the sympy path reorders it (``a - s`` into
                    # ``-s + a``) and changes the rounding of anything with three or more terms.
                    tutil.tasklet_replace_code(n, {symbol_str: f"_in_{symbol_str}"}, py_only=False, use_sym_expr=False)
                    n.add_in_connector(f"_in_{symbol_str}")
                    if sdict is None:
                        sdict = g.scope_dict()
                    access = g.add_access(scalar_name)
                    g.add_edge(access, None, n, f"_in_{symbol_str}", dace.memlet.Memlet(expr=f"{scalar_name}[0]"))
                    # If parent scope is not None add a dependency edge to it
                    if sdict[n] is not None:
                        g.add_edge(sdict[n], None, access, None, dace.memlet.Memlet())

    # 2
    # Snapshot, since the writes add edges. Each write goes on its OWN edge: ``add_state_before`` moves every
    # in-edge of ``e.dst``, so a join ran every branch's write on every path and the last one won.
    for e in list(sdfg.all_interstate_edges()):
        matching_assignments = {(k, v) for k, v in e.data.assignments.items() if k.strip() == symbol_str}
        if len(matching_assignments) > 0:
            cfg = e.dst.parent_graph
            state = cfg.add_state(label=f"_{e.dst}_sym_assign")
            cfg.remove_edge(e)
            cfg.add_edge(e.src, state, e.data)
            cfg.add_edge(state, e.dst, dace.InterstateEdge())
            # Go through all matching assignments
            # Add symbols etc. as necessary
            for k, v in matching_assignments:
                del e.data.assignments[k]
                symbol_str = k.strip()
                if symbol_str in state.sdfg.symbols:
                    state.sdfg.remove_symbol(symbol_str)
                if symbol_str not in state.sdfg.arrays:
                    state.sdfg.add_scalar(
                        name=symbol_str,
                        dtype=sym_dtype,
                        storage=dace.dtypes.StorageType.Register,
                        transient=is_transient,
                    )
                cutil.generate_assignment_as_tasklet_in_state(state, k, v)


def in_edge_with_name(node: nd.Node, state: SDFGState, name: str) -> MultiConnectorEdge:
    """
    Find the edge that connects to input connector `name` on `node`.

    :param node: the node.
    :param state: the state.
    :param name: the input connector name.
    :return: the edge that connects to connector `name`.
    """
    cands = list(state.in_edges_by_connector(node, name))
    if len(cands) != 1:
        raise ValueError(f"Expected to find exactly one edge with name '{name}', found {len(cands)}")
    return cands[0]


def out_edge_with_name(node: nd.Node, state: SDFGState, name: str) -> MultiConnectorEdge:
    """
    Find the edge that connects to output connector `name` on `node`.

    :param node: the node.
    :param state: the state.
    :param name: the output connector name.
    :return: the edge that connects to connector `name`.
    """
    cands = list(state.out_edges_by_connector(node, name))
    if len(cands) != 1:
        raise ValueError(f"Expected to find exactly one edge with name '{name}', found {len(cands)}")
    return cands[0]


def in_desc_with_name(node: nd.Node, state: SDFGState, sdfg: SDFG, name: str) -> dt.Data:
    """
    Find the descriptor of the data that connects to input connector `name`.

    :param node: the node.
    :param state: the state.
    :param sdfg: the sdfg.
    :param name: the input connector name.
    :return: the descriptor of the data that connects to connector `name`.
    """
    return sdfg.arrays[in_edge_with_name(node, state, name).data.data]


def out_desc_with_name(node: nd.Node, state: SDFGState, sdfg: SDFG, name: str) -> dt.Data:
    """
    Find the descriptor of the data that connects to output connector `name`.

    :param node: the node.
    :param state: the state.
    :param sdfg: the sdfg.
    :param name: the output connector name.
    :return: the descriptor of the data that connects to connector `name`.
    """
    return sdfg.arrays[out_edge_with_name(node, state, name).data.data]


def expand_nodes(sdfg: SDFG, predicate: Callable[[nd.Node], bool]):
    """
    Recursively expand library nodes in the SDFG using a given predicate.

    :param sdfg: the sdfg to expand nodes on.
    :param predicate: a predicate that will be called to check if a node should be expanded.
    """
    if sdfg is None:
        return
    states = list(sdfg.states())
    while len(states) > 0:
        state = states.pop()
        expanded_something = False
        for node in list(state.nodes()):
            if isinstance(node, nd.NestedSDFG):
                expand_nodes(node.sdfg, predicate=predicate)
            elif isinstance(node, nd.LibraryNode):
                if predicate(node):
                    impl_name = node.expand(state)
                    if config.Config.get_bool("debugprint"):
                        print(f'Automatically expanded library node "{str(node)}" with implementation "{impl_name}".')
                    expanded_something = True

        if expanded_something:
            states.append(state)


def unstructured_control_flow(sdfg: SDFG, recursive: bool = False) -> Generator[ControlFlowBlock, None, None]:
    """Yield what makes the control flow of ``sdfg`` unstructured.

    Structured control flow branches only through ``ConditionalBlock`` and loops only through ``LoopRegion``, so every
    region is a line of blocks joined by unconditional edges. This yields each ``UnstructuredControlFlow`` region and
    each block that leaves through more than one interstate edge or through a conditional one.

    :param sdfg: The SDFG to inspect.
    :param recursive: Whether to inspect nested SDFGs as well.
    """
    for region in sdfg.all_control_flow_regions(recursive=recursive):
        if isinstance(region, UnstructuredControlFlow):
            yield region
        elif isinstance(region, ControlFlowRegion):
            for block in region.nodes():
                out_edges = region.out_edges(block)
                if len(out_edges) > 1 or (out_edges and not out_edges[0].data.is_unconditional()):
                    yield block


def require_structured_control_flow(sdfg: SDFG, consumer: str) -> None:
    """Raise if ``sdfg`` or an SDFG nested in it still has unstructured control flow, which ``consumer`` does not support.

    :param sdfg: The SDFG to inspect.
    :param consumer: The pass or pipeline that relies on structured control flow, named in the error.
    :raises NotImplementedError: If any block makes the control flow unstructured; the message names every one.
    """
    offending = [block.label for block in unstructured_control_flow(sdfg, recursive=True)]
    if offending:
        raise NotImplementedError(
            f"{consumer} requires structured control flow, which ControlFlowRaising could not "
            f"produce: these blocks branch through interstate edges: {offending}"
        )


def upward_exposed_reads(st: SDFGState) -> set:
    """Containers ``st`` reads before writing -- the only reads repetition can change.

    An ordering edge carries no data, but it does order: a read node that a writer of the same container precedes
    (through data or ordering edges) reads the value written in ``st``.

    :param st: The state to inspect.
    :returns: The names read before being written in ``st``.
    """
    writers: dict[str, list[nd.AccessNode]] = {}
    readers: list[nd.AccessNode] = []
    for n in st.data_nodes():
        if any(not e.data.is_empty() for e in st.in_edges(n)):
            writers.setdefault(n.data, []).append(n)
        elif any(not e.data.is_empty() for e in st.out_edges(n)):
            readers.append(n)
    return {n.data for n in readers if not writers.get(n.data) or not preceded_by(st, n, writers[n.data])}


def preceded_by(st: SDFGState, node: nd.Node, candidates: list[nd.AccessNode]) -> bool:
    """Whether a node of ``candidates`` reaches ``node`` in ``st``."""
    wanted, seen, frontier = set(candidates), {node}, [node]
    while frontier:
        for edge in st.in_edges(frontier.pop()):
            if edge.src in wanted:
                return True
            if edge.src not in seen:
                seen.add(edge.src)
                frontier.append(edge.src)
    return False
