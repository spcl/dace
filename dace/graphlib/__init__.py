# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""dace.graphlib -- static networkx graph layer.

Mechanical migration target for every `import networkx as nx` in dace: `from dace import graphlib as nx`.
Graphs built via DiGraph()/MultiDiGraph() are plain networkx instances, so every call below runs the
same networkx code a direct `import networkx` would. Two helpers go beyond a bare re-export:

- immediate_dominators maps the start block to itself (networkx dropped the self-entry in 3.6, and
  several callers index the map at the entry block directly).
- weakly_connected_component returns the single weak component of a directed graph containing a node
  (what `networkx.node_connected_component(G.to_undirected(as_view=True), node)` computes), in graph
  node order rather than as a bare set, since the result can reach codegen.
"""

from collections.abc import Callable, Iterable, KeysView
from typing import Any

import networkx

from dace.graphlib import isomorphism
from networkx.exception import NetworkXError, NetworkXNoCycle, NetworkXNoPath, NetworkXUnfeasible, NodeNotFound

__all__ = [
    "DiGraph",
    "MultiDiGraph",
    "has_path",
    "immediate_dominators",
    "weakly_connected_components",
    "weakly_connected_component",
    "topological_sort",
    "lexicographical_topological_sort",
    "condensation",
    "UnionFind",
    "simple_cycles",
    "find_cycle",
    "is_directed_acyclic_graph",
    "descendants",
    "ancestors",
    "all_simple_paths",
    "transitive_closure",
    "transitive_closure_dag",
    "dfs_edges",
    "shortest_path_length",
    "minimum_cut",
    "get_node_attributes",
    "isomorphism",
    "NetworkXError",
    "NetworkXNoCycle",
    "NetworkXNoPath",
    "NetworkXUnfeasible",
    "NodeNotFound",
]


def DiGraph(incoming_graph_data: networkx.Graph | None = None) -> networkx.DiGraph:
    return networkx.DiGraph(incoming_graph_data)


def MultiDiGraph() -> networkx.MultiDiGraph:
    return networkx.MultiDiGraph()


def has_path(G: networkx.Graph, source: Any, target: Any) -> bool:
    return networkx.has_path(G, source, target)


def immediate_dominators(G: networkx.Graph, start: Any) -> dict[Any, Any]:
    """``{node: immediate dominator}`` over what ``start`` reaches, with ``start`` mapped to itself.

    networkx dropped the self-entry in 3.6; every caller here predates that and reads the map as total
    over the reachable blocks, so it is restored here rather than at each call site.
    """
    idom = networkx.immediate_dominators(G, start)
    idom.setdefault(start, start)
    return idom


def weakly_connected_components(G: networkx.Graph) -> Iterable[set[Any]]:
    return networkx.weakly_connected_components(G)


def weakly_connected_component(G: networkx.Graph, node: Any) -> KeysView[Any]:
    """The single weak component of the directed graph ``G`` containing ``node``, in graph node order.

    Iteration over a set of id()-hashed DaCe nodes is not reproducible across processes and this result
    can reach codegen, so node order is used instead of a bare set. The KeysView is still a
    collections.abc.Set, so `in`/`len`/set operators work exactly as on networkx's own return value.
    """
    component = networkx.node_connected_component(G.to_undirected(as_view=True), node)
    return dict.fromkeys(n for n in G.nodes() if n in component).keys()


def topological_sort(G: networkx.Graph) -> Iterable[Any]:
    return networkx.topological_sort(G)


def lexicographical_topological_sort(G: networkx.Graph, key: Callable[[Any], Any] | None = None) -> Iterable[Any]:
    return networkx.lexicographical_topological_sort(G, key)


def condensation(G: networkx.DiGraph, scc: Iterable[set[Any]] | None = None) -> networkx.DiGraph:
    return networkx.condensation(G, scc)


UnionFind = networkx.utils.UnionFind


def simple_cycles(G: networkx.Graph) -> Iterable[list[Any]]:
    return networkx.simple_cycles(G)


def find_cycle(G: networkx.Graph, source: Any = None) -> list[tuple[Any, Any]]:
    return networkx.find_cycle(G, source)


def is_directed_acyclic_graph(G: networkx.Graph) -> bool:
    return networkx.is_directed_acyclic_graph(G)


def descendants(G: networkx.Graph, source: Any) -> set[Any]:
    return networkx.descendants(G, source)


def ancestors(G: networkx.Graph, source: Any) -> set[Any]:
    return networkx.ancestors(G, source)


def all_simple_paths(G: networkx.Graph, source: Any, target: Any) -> Iterable[list[Any]]:
    return networkx.all_simple_paths(G, source, target)


def transitive_closure(G: networkx.Graph) -> networkx.DiGraph:
    return networkx.transitive_closure(G)


def transitive_closure_dag(G: networkx.Graph) -> networkx.DiGraph:
    return networkx.transitive_closure_dag(G)


def dfs_edges(G: networkx.Graph, source: Any | None = None) -> Iterable[tuple[Any, Any]]:
    return networkx.dfs_edges(G, source)


def shortest_path_length(G: networkx.Graph, source: Any, target: Any) -> int:
    return networkx.shortest_path_length(G, source, target)


def get_node_attributes(G: networkx.Graph, name: str, default: Any = None) -> dict[Any, Any]:
    return networkx.get_node_attributes(G, name, default)


def minimum_cut(
    G: networkx.Graph,
    s: Any,
    t: Any,
    capacity: str = "capacity",
    flow_func: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> tuple[Any, tuple[set[Any], set[Any]]]:
    return networkx.minimum_cut(G, s, t, capacity=capacity, flow_func=flow_func, **kwargs)
