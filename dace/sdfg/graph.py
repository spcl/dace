# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""File containing DaCe-serializable versions of graphs, nodes, and edges."""

import itertools
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, Generic, TypeVar

import networkx as nx
from ordered_set import OrderedSet

import dace.serialize
from dace.dtypes import deduplicate


class NodeNotFoundError(Exception):
    pass


class EdgeNotFoundError(Exception):
    pass


class NodeRemovalError(RuntimeError):
    """Raised when dependency-preserving removal encounters unsupported edges.

    All offending edges are available in :attr:`edges`, in graph insertion order.
    """

    def __init__(self, message: str, edges: Iterable["Edge[Any]"] = ()) -> None:
        self.edges: list[Edge[Any]] = list(edges)
        super().__init__(message)


T = TypeVar("T")
NodeT = TypeVar("NodeT")
EdgeT = TypeVar("EdgeT")


@dace.serialize.serializable
class Edge(Generic[T]):
    def __init__(self, src, dst, data: T):
        self._src = src
        self._dst = dst
        self._data: T = data

    @property
    def src(self):
        return self._src

    @property
    def dst(self):
        return self._dst

    @property
    def data(self) -> T:
        return self._data

    @data.setter
    def data(self, new_data: T):
        self._data = new_data

    def __iter__(self):
        yield self._src
        yield self._dst
        yield self._data

    def to_json(self, parent_graph):
        memlet_ret = self.data.to_json()
        ret = {
            "type": type(self).__name__,
            "attributes": {"data": memlet_ret},
            "src": str(parent_graph.node_id(self.src)),
            "dst": str(parent_graph.node_id(self.dst)),
        }

        return ret

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "Edge":
            raise TypeError("Invalid data type")

        ret = Edge(json_obj["src"], json_obj["dst"], dace.serialize.from_json(json_obj["attributes"]["data"], context))

        return ret

    @staticmethod
    def __len__():
        return 3

    def reverse(self):
        self._src, self._dst = self._dst, self._src


@dace.serialize.serializable
class MultiEdge(Edge, Generic[T]):
    def __init__(self, src, dst, data: T, key):
        super().__init__(src, dst, data)
        self._key = key

    @property
    def key(self):
        return self._key


@dace.serialize.serializable
class MultiConnectorEdge(MultiEdge, Generic[T]):
    def __init__(self, src, src_conn: str, dst, dst_conn: str, data: T, key):
        super().__init__(src, dst, data, key)
        self._src_conn: str = src_conn
        self._dst_conn: str = dst_conn

    def to_json(self, parent_graph):
        ret = super().to_json(parent_graph)

        ret["dst_connector"] = self.dst_conn
        ret["src_connector"] = self.src_conn

        ret["type"] = "MultiConnectorEdge"

        return ret

    @staticmethod
    def from_json(json_obj, context=None):

        sdfg = context["sdfg_state"]
        if sdfg is None:
            raise Exception("parent_graph must be defined for this method")
        data = dace.serialize.from_json(json_obj["attributes"]["data"], context)
        src_nid = json_obj["src"]
        dst_nid = json_obj["dst"]

        dst = sdfg.nodes()[int(dst_nid)]
        src = sdfg.nodes()[int(src_nid)]

        dst_conn = json_obj["dst_connector"]
        src_conn = json_obj["src_connector"]

        # Auto-create key (used when uniquely identifying networkx multigraph
        # edges)
        ret = MultiConnectorEdge(src, src_conn, dst, dst_conn, data, None)

        return ret

    @property
    def src_conn(self):
        return self._src_conn

    @src_conn.setter
    def src_conn(self, val):
        self._src_conn = val

    @property
    def dst_conn(self):
        return self._dst_conn

    @dst_conn.setter
    def dst_conn(self, val):
        self._dst_conn = val

    @property
    def data(self) -> T:
        return self._data

    @data.setter
    def data(self, new_data: T):
        self._data = new_data

    def __iter__(self):
        yield self._src
        yield self._src_conn
        yield self._dst
        yield self._dst_conn
        yield self._data

    @staticmethod
    def __len__():
        return 5

    def __repr__(self):
        return f"{self.src}:{self.src_conn}  -({self.data})->  {self.dst}:{self.dst_conn}"


@dace.serialize.serializable
class Graph(Generic[NodeT, EdgeT]):
    def _not_implemented_error(self):
        return NotImplementedError("Not implemented for " + str(type(self)))

    def to_json(self):
        ret = {
            "type": type(self).__name__,
            "attributes": dace.serialize.all_properties_to_json(self),
            "nodes": [n.to_json(self) for n in self.nodes()],
            "edges": [e.to_json(self) for e in self.edges()],
        }
        return ret

    @property
    def nx(self):
        """Returns a networkx version of this graph if available."""
        raise TypeError("No networkx version exists for this graph type")

    def nodes(self) -> Iterable[NodeT]:
        """Returns an iterable to internal graph nodes."""
        raise self._not_implemented_error()

    def edges(self) -> Iterable[Edge[EdgeT]]:
        """Returns an iterable to internal graph edges."""
        raise self._not_implemented_error()

    def in_edges(self, node: NodeT) -> Iterable[Edge[EdgeT]]:
        """Returns an iterable to Edge objects."""
        raise self._not_implemented_error()

    def out_edges(self, node: NodeT) -> Iterable[Edge[EdgeT]]:
        """Returns an iterable to Edge objects."""
        raise self._not_implemented_error()

    def __getitem__(self, node: NodeT) -> Iterable[NodeT]:
        """Returns an iterable to neighboring nodes."""
        return (e.dst for e in self.out_edges(node))

    def all_edges(self, *nodes: NodeT) -> Iterable[Edge[EdgeT]]:
        """Returns an iterable to incoming and outgoing Edge objects."""
        result = OrderedSet()
        for node in nodes:
            result.update(self.in_edges(node))
            result.update(self.out_edges(node))
        return list(result)

    def add_node(self, node: NodeT):
        """Adds node to the graph."""
        raise self._not_implemented_error()

    def add_nodes_from(self, node_list: Sequence[NodeT]):
        """Adds nodes from an iterable to the graph"""
        for node in node_list:
            self.add_node(node)

    def node_id(self, node: NodeT) -> int:
        """Returns a numeric ID that corresponds to the node index in the
        internal graph representation (unique)."""
        for i, n in enumerate(self.nodes()):
            if node == n:
                return i
        raise NodeNotFoundError(node)

    def edge_id(self, edge: Edge[EdgeT]) -> int:
        """Returns a numeric ID that corresponds to the edge index in the
        internal graph representation (unique)."""
        for i, e in enumerate(self.edges()):
            if edge == e:
                return i
        raise EdgeNotFoundError(edge)

    def add_edge(self, source: NodeT, destination: NodeT, data: EdgeT):
        """Adds an edge to the graph containing the specified data.
        Returns the added edge."""
        raise self._not_implemented_error()

    def remove_node(self, node: NodeT, preserve_dependencies: bool = True) -> None:
        """Removes a node, preserving dependencies when the graph supports splicing.

        :param node: Node to remove.
        :param preserve_dependencies: Whether to reconnect rather than discard incident dependencies.
        :raises NodeRemovalError: If dependencies cannot be preserved by this graph type.
        :raises NodeNotFoundError: If dependency preservation is requested for a missing node.
        """
        raise self._not_implemented_error()

    def remove_nodes_from(self, node_list: Sequence[NodeT], preserve_dependencies: bool = True) -> None:
        """Removes nodes, preflighting missing nodes and dependencies that cannot be preserved.

        Internal edges are removed, duplicate nodes are ignored, and unsupported dangling edges
        abort the operation before mutation. SDFG states override this to splice ordering chains.

        :param node_list: Nodes to remove.
        :param preserve_dependencies: Whether to reconnect rather than discard incident dependencies.
        """
        requested = dict.fromkeys(node_list)
        if not preserve_dependencies:
            for node in requested:
                self.remove_node(node, preserve_dependencies=False)
            return

        present_nodes = self.nodes()
        present = dict.fromkeys(present_nodes)
        missing = [node for node in requested if node not in present]
        if missing:
            raise NodeNotFoundError(missing[0])
        nodes = dict.fromkeys(node for node in present_nodes if node in requested)

        graph_edges = list(self.edges())
        dangling = [edge for edge in graph_edges if (edge.src in nodes) != (edge.dst in nodes)]
        if dangling:
            raise NodeRemovalError(
                f"Removing {len(nodes)} node(s) would implicitly delete {len(dangling)} edge(s) with exactly one "
                "endpoint in the removed set. Remove or rewire them explicitly, or use remove_nodes_and_edges_from. "
                f"Offending edges: {'; '.join(repr(edge) for edge in dangling[:5])}",
                edges=dangling,
            )

        internal = [edge for edge in graph_edges if edge.src in nodes and edge.dst in nodes]
        for edge in internal:
            self.remove_edge(edge)
        for node in nodes:
            self.remove_node(node)

    def remove_node_and_edges(self, node: NodeT) -> None:
        """Removes a node and all incident edges without preserving dependencies.

        :param node: Node to remove.
        """
        raise self._not_implemented_error()

    def remove_nodes_and_edges_from(self, node_list: Sequence[NodeT]) -> None:
        """Removes nodes and incident edges without preserving dependencies.

        :param node_list: Nodes to remove in the given order.
        """
        for node in node_list:
            self.remove_node_and_edges(node)

    def isolate_node(self, node: NodeT) -> None:
        """Removes every incident edge while keeping the node in the graph.

        :param node: Node to isolate.
        :raises NodeNotFoundError: If the node is not in the graph.
        """
        if node not in dict.fromkeys(self.nodes()):
            raise NodeNotFoundError(node)
        incident_edges = [edge for edge in self.edges() if edge.src == node or edge.dst == node]
        for edge in incident_edges:
            self.remove_edge(edge)

    def remove_edge(self, edge: Edge[EdgeT]):
        """Removes the specified Edge object."""
        raise self._not_implemented_error()

    def edges_between(self, source: NodeT, destination: NodeT) -> Iterable[Edge[EdgeT]]:
        """Returns all edges that connect source and destination directly"""
        raise self._not_implemented_error()

    def predecessors(self, node: NodeT) -> Iterable[NodeT]:
        """Returns an iterable of nodes that have edges leading to the passed
        node"""
        return deduplicate([e.src for e in self.in_edges(node)])

    def successors(self, node: NodeT) -> Iterable[NodeT]:
        """Returns an iterable of nodes that have edges leading to the passed
        node"""
        return deduplicate([e.dst for e in self.out_edges(node)])

    def neighbors(self, node: NodeT) -> Iterable[NodeT]:
        return itertools.chain(self.predecessors(node), self.successors(node))

    def in_degree(self, node: NodeT) -> int:
        """Returns the number of incoming edges to the specified node."""
        raise self._not_implemented_error()

    def out_degree(self, node: NodeT) -> int:
        """Returns the number of outgoing edges from the specified node."""
        raise self._not_implemented_error()

    def degree(self, node: NodeT) -> int:
        """Returns the number of edges connected to/from the specified node."""
        return self.in_degree(node) + self.out_degree(node)

    def number_of_nodes(self) -> int:
        """Returns the total number of nodes in the graph."""
        raise self._not_implemented_error()

    def number_of_edges(self) -> int:
        """Returns the total number of edges in the graph."""
        raise self._not_implemented_error()

    def is_directed(self) -> bool:
        raise self._not_implemented_error()

    def is_multigraph(self) -> bool:
        raise self._not_implemented_error()

    def __iter__(self) -> Iterator[NodeT]:
        return iter(self.nodes())

    def __len__(self) -> int:
        """Returns the total number of nodes in the graph (nx compatibility)"""
        return self.number_of_nodes()

    def edge_bfs(self, node: NodeT | Sequence[NodeT], reverse: bool = False) -> Iterable[Edge[EdgeT]]:
        """Returns a generator over edges in the graph originating from the
        passed node in BFS order.

        :note: All reachable edges are yielded including back edges
        """
        if isinstance(node, (tuple, list)):
            queue = deque(node)
        else:
            queue = deque([node])
        visited = set()
        while len(queue) > 0:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            edges = self.out_edges(node) if not reverse else self.in_edges(node)
            for e in edges:
                next_node = e.dst if not reverse else e.src
                if next_node not in visited:
                    queue.append(next_node)
                yield e

    def dfs_edges(
        self, source: NodeT | Sequence[NodeT], condition: Callable[[NodeT, NodeT, Any], bool] = None
    ) -> Iterable[Edge[EdgeT]]:
        """Traverse a graph (DFS) with an optional condition to filter out nodes"""
        if isinstance(source, list):
            nodes = source
        else:
            nodes = [source]
        visited = set()
        for start in nodes:
            if start in visited:
                continue
            visited.add(start)
            stack = [(start, self.out_edges(start).__iter__())]
            while stack:
                parent, children = stack[-1]
                try:
                    e = next(children)
                    to_yield = condition is None or condition(e.src, e.dst, e.data)
                    if e.dst not in visited:
                        visited.add(e.dst)
                        if to_yield:
                            stack.append((e.dst, self.out_edges(e.dst).__iter__()))
                    if to_yield:
                        yield e
                except StopIteration:
                    stack.pop()

    def source_nodes(self) -> list[NodeT]:
        """Returns nodes with no incoming edges."""
        return [n for n in self.nodes() if self.in_degree(n) == 0]

    def sink_nodes(self) -> list[NodeT]:
        """Returns nodes with no outgoing edges."""
        return [n for n in self.nodes() if self.out_degree(n) == 0]

    def bfs_nodes(self, source: NodeT | None = None) -> Iterable[NodeT]:
        """Returns an iterable over nodes traversed in breadth-first search
        order starting from ``source``."""
        if source is not None:
            sources = [source]
        else:
            sources = self.source_nodes()
            if len(sources) != 1:
                source = next(iter(self.nodes()), None)
                if source is None:
                    return []  # graph has no nodes
                sources = [source]

        seen = OrderedDict()  # No OrderedSet in Python
        queue = deque(sources)
        while len(queue) > 0:
            node = queue.popleft()
            seen[node] = None
            for e in self.out_edges(node):
                succ = e.dst
                if succ not in seen:
                    seen[succ] = None
                    queue.append(succ)
        return seen.keys()

    def all_simple_paths(
        self, source_node: NodeT, dest_node: NodeT, as_edges: bool = False
    ) -> Iterable[Sequence[Edge[EdgeT] | NodeT]]:
        """
        Finds all simple paths (with no repeating nodes) from ``source_node``
        to ``dest_node``.

        :param source_node: Node to start from.
        :param dest_node: Node to end at.
        :param as_edges: If True, returns list of edges instead of nodes.
        """
        if as_edges:
            for path in map(nx.utils.pairwise, nx.all_simple_paths(self._nx, source_node, dest_node)):
                yield [Edge(e[0], e[1], self._nx.edges[e]["data"]) for e in path]
        else:
            yield from nx.all_simple_paths(self._nx, source_node, dest_node)

    def all_nodes_between(self, begin: NodeT, end: NodeT) -> Sequence[NodeT]:
        """Finds all nodes between begin and end.

        Returns an EMPTY set if any path starting at begin does not reach end -- that is, if the
        walk meets a node with no out-edges. The whole traversal is discarded in that case, not
        just the dead-ending node, so a single sink empties the result even when every other node
        reached end. A write-only scratch scalar is enough to trigger it.

        A caller that wants "the nodes of this scope" therefore cannot use this: an empty answer
        is indistinguishable from an empty scope, so a predicate written over the result reports
        "nothing found" without having inspected anything. Use
        :meth:`~dace.sdfg.state.SDFGState.scope_subgraph` for that question instead.

        :note: The name says ``None`` in older docs; it has always returned a set.
        """
        to_visit = [begin]
        seen = set()
        while len(to_visit) > 0:
            n = to_visit.pop()
            if n == end:
                continue  # We've reached the end node
            if n in seen:
                continue  # We've already visited this node
            if n != begin:
                seen.add(n)
            # Keep chasing all paths to reach the end node
            node_out_edges = self.out_edges(n)
            if len(node_out_edges) == 0:
                # We traversed to the end without finding the end
                return set()
            for e in node_out_edges:
                next_node = e.dst
                if next_node != end and next_node not in seen:
                    to_visit.append(next_node)
        return seen


@dace.serialize.serializable
class SubgraphView(Graph[NodeT, EdgeT], Generic[NodeT, EdgeT]):
    """
    :note: Modification of the full graph are not reflected in the output of `nodes()`
        or any other node related function. However, changes that affects the edges
        will be reflected in the output of `edges()` and in other edge related functions.
    """

    def __init__(self, graph: Graph[NodeT, EdgeT], subgraph_nodes: Sequence[NodeT]):
        super().__init__()
        self._graph = graph
        # Is there an inherent reason why the nodes are in the same relative order than
        #  in their source graph. If there is no reason we can even drop the `sorted()`
        #  and store them in a `set`. Note as of Pathon 3.6, `dict` is ordered.
        if isinstance(graph, OrderedDiGraph):
            members = dict.fromkeys(subgraph_nodes)
            self._subgraph_nodes = {n: None for n in graph.nodes() if n in members}
            if len(self._subgraph_nodes) != len(members):
                raise NodeNotFoundError(next(n for n in members if n not in self._subgraph_nodes))
        else:
            self._subgraph_nodes = dict.fromkeys(sorted(subgraph_nodes, key=lambda n: graph.node_id(n)))

    def nodes(self) -> list[NodeT]:
        # TODO: The `Graph` interface defines that `nodes()` returns an `Iterable`, but here
        #   it was "promoted" to a `Sequence`. Figuring out if we can go back to an `Interable`
        #   and get rid of the `list` creation. The same applies to `edges()`.
        return list(self._subgraph_nodes.keys())

    def edges(self) -> list[Edge[EdgeT]]:
        # NOTE: If the edge or node structure in the containing graph changes then the output of
        #   this function changes as well, while the output of `self.nodes()` is not affected.
        return [e for e in self._graph.edges() if e.src in self._subgraph_nodes and e.dst in self._subgraph_nodes]

    def in_edges(self, node: NodeT) -> list[Edge[EdgeT]]:
        if node not in self._subgraph_nodes:
            raise NodeNotFoundError

        return [e for e in self._graph.in_edges(node) if e.src in self._subgraph_nodes]

    def out_edges(self, node: NodeT) -> list[Edge[EdgeT]]:
        if node not in self._subgraph_nodes:
            raise NodeNotFoundError

        return [e for e in self._graph.out_edges(node) if e.dst in self._subgraph_nodes]

    def add_node(self, node):
        raise PermissionError

    def add_nodes_from(self, node_list):
        raise PermissionError

    def node_id(self, node: NodeT) -> int:
        if node not in self._subgraph_nodes:
            raise NodeNotFoundError
        return self._graph.node_id(node)

    def add_edge(self, source, destination, data):
        raise PermissionError

    def remove_node(self, node, preserve_dependencies: bool = True):
        raise PermissionError

    def remove_nodes_from(self, node_list, preserve_dependencies: bool = True):
        raise PermissionError

    def remove_edge(self, edge):
        raise PermissionError

    def edges_between(self, source, destination) -> Iterable[Edge[EdgeT]]:
        if not (source in self._subgraph_nodes and destination in self._subgraph_nodes):
            raise NodeNotFoundError
        return self._graph.edges_between(source, destination)

    def in_degree(self, node) -> int:
        return len(self.in_edges(node))

    def out_degree(self, node) -> int:
        return len(self.out_edges(node))

    def number_of_nodes(self) -> int:
        return len(self._subgraph_nodes)

    def number_of_edges(self) -> int:
        return len(self.edges())

    def is_directed(self) -> bool:
        return self._graph.is_directed()

    def is_multigraph(self) -> bool:
        return self._graph.is_multigraph()

    @property
    def graph(self) -> Graph[NodeT, EdgeT]:
        return self._graph


@dace.serialize.serializable
class DiGraph(Graph[NodeT, EdgeT], Generic[NodeT, EdgeT]):
    def __init__(self):
        super().__init__()
        self._nx = nx.DiGraph()

    def nodes(self):
        return self._nx.nodes()

    @staticmethod
    def _from_nx(edge):
        return Edge(edge[0], edge[1], edge[2]["data"])

    def edges(self) -> list[Edge[EdgeT]]:
        return [self._from_nx(edge) for edge in self._nx.edges(data=True)]

    def in_edges(self, node):
        return [DiGraph._from_nx(e) for e in self._nx.in_edges(node, True)]

    def out_edges(self, node):
        return [DiGraph._from_nx(e) for e in self._nx.out_edges(node, True)]

    def add_node(self, node):
        return self._nx.add_node(node)

    def add_edge(self, source, destination, data):
        return self._nx.add_edge(source, destination, data=data)

    def remove_node(self, node: NodeT, preserve_dependencies: bool = True) -> None:
        if preserve_dependencies:
            if node not in self._nx:
                raise NodeNotFoundError(node)
            incident_edges = [edge for edge in self.edges() if edge.src == node or edge.dst == node]
            if incident_edges:
                raise NodeRemovalError(
                    f"Removing node '{node}' cannot preserve {len(incident_edges)} connected edge(s). "
                    "Remove or rewire them explicitly, or set preserve_dependencies=False.",
                    edges=incident_edges,
                )
        DiGraph.remove_node_and_edges(self, node)

    def remove_node_and_edges(self, node: NodeT) -> None:
        """Removes a node and all incident edges without preserving dependencies.

        :param node: Node to remove.
        """
        self._nx.remove_node(node)

    def remove_edge(self, edge):
        self._nx.remove_edge(edge.src, edge.dst)

    def in_degree(self, node):
        return self._nx.in_degree(node)

    def out_degree(self, node):
        return self._nx.out_degree(node)

    def number_of_nodes(self):
        return self._nx.number_of_nodes()

    def number_of_edges(self):
        return self._nx.number_of_edges()

    def is_directed(self):
        return True

    def is_multigraph(self):
        return False

    def edges_between(self, source, destination):
        return [e for e in self.out_edges(source) if e.dst == destination]

    def find_cycles(self):
        return nx.simple_cycles(self._nx)

    def has_cycles(self) -> bool:
        try:
            nx.find_cycle(self._nx, self.source_nodes())
            return True
        except nx.NetworkXNoCycle:
            return False


class MultiDiGraph(DiGraph[NodeT, EdgeT], Generic[NodeT, EdgeT]):
    def __init__(self):
        super().__init__()
        self._nx = nx.MultiDiGraph()

    @staticmethod
    def _from_nx(edge) -> MultiEdge[EdgeT]:
        return MultiEdge(edge[0], edge[1], edge[3]["data"], edge[2])

    def edges(self) -> list[MultiEdge[EdgeT]]:
        return [self._from_nx(edge) for edge in self._nx.edges(keys=True, data=True)]

    def add_edge(self, source: NodeT, destination: NodeT, data: EdgeT):
        key = self._nx.add_edge(source, destination, data=data)
        return source, destination, data, key

    def remove_edge(self, edge: MultiEdge[EdgeT]):
        self._nx.remove_edge(edge.src, edge.dst, edge.key)

    def is_multigraph(self) -> bool:
        return True


class MultiDiConnectorGraph(MultiDiGraph[NodeT, EdgeT], Generic[NodeT, EdgeT]):
    def __init__(self):
        super().__init__()

    @staticmethod
    def _from_nx(edge):
        return MultiConnectorEdge(edge[0], edge[3]["src_conn"], edge[1], edge[3]["dst_conn"], edge[3]["data"], edge[2])

    def add_edge(self, source: NodeT, src_connector: str, destination: NodeT, dst_connector: str, data: EdgeT):
        key = self._nx.add_edge(source, destination, data=data, src_conn=src_connector, dst_conn=dst_connector)
        return source, src_connector, destination, dst_connector, data, key

    def remove_edge(self, edge: MultiConnectorEdge[EdgeT]):
        self._nx.remove_edge(edge.src, edge.dst, edge.key)

    def is_multigraph(self) -> bool:
        return True


@dace.serialize.serializable
class OrderedDiGraph(Graph[NodeT, EdgeT], Generic[NodeT, EdgeT]):
    """Directed graph where nodes and edges are returned in the order they
    were added."""

    def __init__(self):
        self._nx = nx.DiGraph()
        # {node: ({in edge: None}, {out edges: None})}
        self._nodes = OrderedDict()
        # {(src, dst): edge}
        self._edges = OrderedDict()
        # {node: position}, built by ``node_id``, and its inverse, built by ``node``; a removal shifts later positions, so it drops both
        self._node_indices: dict[NodeT, int] | None = None
        self._node_list: list[NodeT] | None = None

    @property
    def nx(self):
        return self._nx

    def node(self, id: int) -> NodeT:
        if self._node_list is None:
            self._node_list = list(self._nodes)
        if id < 0 or id >= len(self._node_list):
            raise NodeNotFoundError
        return self._node_list[id]

    def node_id(self, node: NodeT) -> int:
        if self._node_indices is None:
            self._node_indices = {n: i for i, n in enumerate(self._nodes)}
        try:
            return self._node_indices[node]
        except KeyError:
            raise NodeNotFoundError(node)

    def nodes(self) -> list[NodeT]:
        return list(self._nodes.keys())

    def edges(self) -> list[Edge[EdgeT]]:
        return list(self._edges.values())

    def in_edges(self, node: NodeT) -> list[Edge[EdgeT]]:
        return list(self._nodes[node][0].values())

    def out_edges(self, node: NodeT) -> list[Edge[EdgeT]]:
        return list(self._nodes[node][1].values())

    def add_node(self, node: NodeT):
        if node in self._nodes:
            raise RuntimeError("Duplicate node added")
        self._nodes[node] = (OrderedDict(), OrderedDict())
        self._nx.add_node(node)
        if self._node_indices is not None:
            self._node_indices[node] = len(self._node_indices)
        if self._node_list is not None:
            self._node_list.append(node)

    def add_edge(self, src: NodeT, dst: NodeT, data: EdgeT = None):
        t = (src, dst)
        if t in self._edges:
            raise RuntimeError("Duplicate edge added")
        if src not in self._nodes:
            self.add_node(src)
        if dst not in self._nodes:
            self.add_node(dst)
        edge = Edge(src, dst, data)
        self._edges[t] = edge
        self._nodes[src][1][t] = edge
        self._nodes[dst][0][t] = edge
        self._nx.add_edge(src, dst, data=data)
        return edge

    def remove_node(self, node: NodeT, preserve_dependencies: bool = True) -> None:
        if preserve_dependencies:
            if node not in self._nodes:
                raise NodeNotFoundError(node)
            incident_edges = [edge for edge in self.edges() if edge.src == node or edge.dst == node]
            if incident_edges:
                raise NodeRemovalError(
                    f"Removing node '{node}' cannot preserve {len(incident_edges)} connected edge(s). "
                    "Remove or rewire them explicitly, or set preserve_dependencies=False.",
                    edges=incident_edges,
                )
        OrderedDiGraph.remove_node_and_edges(self, node)

    def remove_node_and_edges(self, node: NodeT) -> None:
        """Removes a node and all incident edges, ignoring a missing node.

        :param node: Node to remove.
        """
        if node not in self._nodes:
            return
        incident_edges = [edge for edge in self.edges() if edge.src == node or edge.dst == node]
        for edge in incident_edges:
            self.remove_edge(edge)
        del self._nodes[node]
        self._node_indices = None
        self._node_list = None
        self._nx.remove_node(node)

    def remove_edge(self, edge: Edge[EdgeT]):
        src = edge.src
        dst = edge.dst
        t = (src, dst)
        self._nx.remove_edge(src, dst)
        del self._nodes[src][1][t]
        del self._nodes[dst][0][t]
        del self._edges[t]

    def in_degree(self, node):
        return self._nx.in_degree(node)

    def out_degree(self, node):
        return self._nx.out_degree(node)

    def number_of_nodes(self):
        return len(self._nodes)

    def number_of_edges(self):
        return len(self._edges)

    def is_directed(self):
        return True

    def is_multigraph(self):
        return False

    def find_cycles(self):
        return nx.simple_cycles(self._nx)

    def has_cycles(self) -> bool:
        try:
            sources = self.source_nodes()
            if len(sources) == 0:
                nx.find_cycle(self._nx)
            else:
                nx.find_cycle(self._nx, sources)
            return True
        except nx.NetworkXNoCycle:
            return False

    def edges_between(self, source: NodeT, destination: NodeT) -> list[Edge[EdgeT]]:
        if (source, destination) in self._edges:
            return [self._edges[(source, destination)]]
        if source not in self.nodes():
            return []
        return [e for e in self.out_edges(source) if e.dst == destination]

    def reverse(self):
        """Reverses source and destination of all edges in the graph"""
        raise self._not_implemented_error()


class OrderedMultiDiGraph(OrderedDiGraph[NodeT, EdgeT], Generic[NodeT, EdgeT]):
    """Directed multigraph where nodes and edges are returned in the order
    they were added."""

    def __init__(self):
        self._nx = nx.MultiDiGraph()
        # {node: ({in edge: edge}, {out edge: edge})}
        self._nodes = OrderedDict()
        # {edge: edge}
        self._edges = OrderedDict()
        self._node_indices: dict[NodeT, int] | None = None
        self._node_list: list[NodeT] | None = None

    def add_edge(self, src: NodeT, dst: NodeT, data: EdgeT) -> MultiEdge[EdgeT]:
        key = self._nx.add_edge(src, dst, data=data)
        edge = MultiEdge(src, dst, data, key)
        if src not in self._nodes:
            self.add_node(src)
        if dst not in self._nodes:
            self.add_node(dst)
        self._nodes[src][1][edge] = edge
        self._nodes[dst][0][edge] = edge
        self._edges[edge] = edge
        return edge

    def remove_edge(self, edge: MultiEdge[EdgeT]):
        del self._edges[edge]
        del self._nodes[edge.src][1][edge]
        del self._nodes[edge.dst][0][edge]
        self._nx.remove_edge(edge.src, edge.dst, edge.key)

    def in_edges(self, node) -> list[MultiEdge[EdgeT]]:
        return super().in_edges(node)

    def out_edges(self, node) -> list[MultiEdge[EdgeT]]:
        return super().out_edges(node)

    def edges_between(self, source: NodeT, destination: NodeT) -> list[MultiEdge[EdgeT]]:
        return super().edges_between(source, destination)

    def reverse(self) -> None:
        self._nx.reverse(False)
        for e in self._edges.keys():
            e.reverse()
        for n, (in_edges, out_edges) in self._nodes.items():
            self._nodes[n] = (out_edges, in_edges)

    def is_multigraph(self) -> bool:
        return True


class OrderedMultiDiConnectorGraph(OrderedMultiDiGraph[NodeT, EdgeT], Generic[NodeT, EdgeT]):
    """Directed multigraph with node connectors (SDFG states), where nodes
    and edges are returned in the order they were added."""

    def __init__(self):
        super().__init__()

    def add_edge(self, src: NodeT, src_conn: str, dst: NodeT, dst_conn: str, data: EdgeT) -> MultiConnectorEdge[EdgeT]:
        key = self._nx.add_edge(src, dst, data=data, src_conn=src_conn, dst_conn=dst_conn)
        edge = MultiConnectorEdge(src, src_conn, dst, dst_conn, data, key)
        if src not in self._nodes:
            self.add_node(src)
        if dst not in self._nodes:
            self.add_node(dst)
        self._nodes[src][1][edge] = edge
        self._nodes[dst][0][edge] = edge
        self._edges[edge] = edge
        return edge

    def add_nedge(self, src: NodeT, dst: NodeT, data: EdgeT) -> MultiConnectorEdge[EdgeT]:
        """Adds an edge without (value=None) connectors."""
        return self.add_edge(src, None, dst, None, data)

    def remove_edge(self, edge: MultiConnectorEdge[EdgeT]):
        del self._edges[edge]
        del self._nodes[edge.src][1][edge]
        del self._nodes[edge.dst][0][edge]
        self._nx.remove_edge(edge.src, edge.dst, edge.key)

    def reverse(self) -> None:
        self._nx.reverse(False)
        for e in self._edges.keys():
            e.reverse()
        for n, (in_edges, out_edges) in self._nodes.items():
            self._nodes[n] = (out_edges, in_edges)

    def in_edges(self, node) -> list[MultiConnectorEdge[EdgeT]]:
        return super().in_edges(node)

    def out_edges(self, node) -> list[MultiConnectorEdge[EdgeT]]:
        return super().out_edges(node)

    def all_edges(self, *nodes: NodeT) -> Iterable[MultiConnectorEdge[EdgeT]]:
        return super().all_edges(*nodes)

    def edges_between(self, source: NodeT, destination: NodeT) -> list[MultiConnectorEdge[EdgeT]]:
        return super().edges_between(source, destination)

    def is_multigraph(self) -> bool:
        return True


def generate_element_id(element) -> str:
    return str(uuid.uuid4())
