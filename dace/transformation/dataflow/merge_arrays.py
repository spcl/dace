# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
from dace.sdfg import SDFG, SDFGState, nodes, utils
from dace.sdfg.graph import OrderedDiGraph
from dace.sdfg.propagation import propagate_memlet
from dace.transformation import transformation
from dace.transformation.refusal import Refusal
from dace.transformation.safe import containers as safe_containers


class InMergeArrays(transformation.SingleStateTransformation):
    """Merge duplicate arrays connected to the same scope entry."""

    array1 = transformation.PatternNode(nodes.AccessNode)
    array2 = transformation.PatternNode(nodes.AccessNode)
    map_entry = transformation.PatternNode(nodes.EntryNode)

    @classmethod
    def expressions(cls):
        # Matching
        #   o  o
        #   |  |
        # /======\

        g = OrderedDiGraph()
        g.add_node(cls.array1)
        g.add_node(cls.array2)
        g.add_node(cls.map_entry)
        g.add_edge(cls.array1, cls.map_entry, None)
        g.add_edge(cls.array2, cls.map_entry, None)
        return [g]

    def can_be_applied(self, graph: SDFGState, expr_index, sdfg, permissive=False):
        # Ensure both arrays contain the same data
        arr1 = self.array1
        arr2 = self.array2
        if arr1.data != arr2.data:
            return Refusal("The two access nodes refer to different containers", arr1, arr2)

        # Ensure only arr1's node ID contains incoming edges
        if graph.in_degree(arr2) > 0:
            return Refusal("The second access node has incoming edges", arr2)

        # Ensure arr1 and arr2's node IDs are ordered (avoid duplicates)
        arr1_id = graph.node_id(self.array1)
        arr2_id = graph.node_id(self.array2)
        if graph.in_degree(arr1) == 0 and graph.in_degree(arr2) == 0 and arr1_id >= arr2_id:
            return Refusal("The two access nodes are matched in the opposite order", arr1, arr2)

        map = self.map_entry

        # If array's connector leads directly to map, skip it
        if all(e.dst_conn and not e.dst_conn.startswith("IN_") for e in graph.edges_between(arr1, map)):
            return Refusal("The first access node only provides the range of the map", arr1, map)
        if all(e.dst_conn and not e.dst_conn.startswith("IN_") for e in graph.edges_between(arr2, map)):
            return Refusal("The second access node only provides the range of the map", arr2, map)

        if any(e.dst != map for e in graph.out_edges(arr1)) or any(e.dst != map for e in graph.out_edges(arr2)):
            return Refusal("One of the two access nodes is also read by another node than the map", arr1, arr2, map)

        # Ensure arr1 and arr2 are the first two incoming nodes (avoid further
        # duplicates)
        all_source_nodes = {
            graph.node_id(e.src)
            for e in graph.in_edges(map)
            if e.src != arr1
            and e.src != arr2
            and e.src.data == arr1.data
            and e.dst_conn
            and e.dst_conn.startswith("IN_")
            and graph.in_degree(e.src) == 0
        }
        if any(nid < arr1_id or nid < arr2_id for nid in all_source_nodes):
            return Refusal(
                "Another access node of the same container comes before one of the two access nodes", arr1, arr2
            )

        return True

    def match_to_str(self, graph):
        arr = self.array1
        map = self.map_entry
        nid1, nid2 = graph.node_id(self.array1), graph.node_id(self.array2)
        return "%s (%d, %d) -> %s" % (arr.data, nid1, nid2, map.label)

    def apply(self, graph, sdfg):
        array = self.array1
        map = self.map_entry
        map_edge = next(e for e in graph.out_edges(array) if e.dst == map)
        result_connector = map_edge.dst_conn[3:]

        # Find all other incoming access nodes without incoming edges
        source_edges = [
            e
            for e in graph.in_edges(map)
            if isinstance(e.src, nodes.AccessNode)
            and e.src.data == array.data
            and e.src != array
            and e.dst_conn
            and e.dst_conn.startswith("IN_")
            and graph.in_degree(e.src) == 0
        ]

        # Modify connectors to point to first array
        connectors_to_remove = set()
        for e in source_edges:
            connector = e.dst_conn[3:]
            connectors_to_remove.add(connector)
            for inner_edge in graph.out_edges(map):
                if inner_edge.src_conn[4:] == connector:
                    inner_edge._src_conn = "OUT_" + result_connector

        # Remove other nodes from state
        graph.remove_nodes_from({e.src for e in source_edges})

        # Remove connectors from scope entry
        for c in connectors_to_remove:
            map.remove_in_connector("IN_" + c)
            map.remove_out_connector("OUT_" + c)

        # Re-propagate memlets
        edge_to_propagate = next(e for e in graph.out_edges(map) if e.src_conn[4:] == result_connector)
        map_edge._data = propagate_memlet(
            dfg_state=graph, memlet=edge_to_propagate.data, scope_node=map, union_inner_edges=True
        )


class OutMergeArrays(transformation.SingleStateTransformation):
    """Merge duplicate arrays connected to the same scope entry."""

    array1 = transformation.PatternNode(nodes.AccessNode)
    array2 = transformation.PatternNode(nodes.AccessNode)
    map_exit = transformation.PatternNode(nodes.ExitNode)

    @classmethod
    def expressions(cls):
        # Matching
        # \======/
        #   |  |
        #   o  o

        g = OrderedDiGraph()
        g.add_node(cls.array1)
        g.add_node(cls.array2)
        g.add_node(cls.map_exit)
        g.add_edge(cls.map_exit, cls.array1, None)
        g.add_edge(cls.map_exit, cls.array2, None)
        return [g]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        arr1_id = self.subgraph[OutMergeArrays.array1]
        arr2_id = self.subgraph[OutMergeArrays.array2]

        # Ensure both arrays contain the same data
        arr1 = self.array1
        arr2 = self.array2
        if arr1.data != arr2.data:
            return Refusal("The two access nodes refer to different containers", arr1, arr2)

        # Ensure only arr1's node ID contains outgoing edges
        if graph.out_degree(arr2) > 0:
            return Refusal("The second access node has outgoing edges", arr2)

        # Ensure arr1 and arr2's node IDs are ordered (avoid duplicates)
        if graph.out_degree(arr1) == 0 and graph.out_degree(arr2) == 0 and arr1_id >= arr2_id:
            return Refusal("The two access nodes are matched in the opposite order", arr1, arr2)

        map = self.map_exit

        if any(e.src != map for e in graph.in_edges(arr1)) or any(e.src != map for e in graph.in_edges(arr2)):
            return Refusal("One of the two access nodes is also written by another node than the map", arr1, arr2, map)

        # Ensure arr1 and arr2 are the first two sink nodes (avoid further
        # duplicates)
        all_sink_nodes = {
            graph.node_id(e.dst)
            for e in graph.out_edges(map)
            if e.dst != arr1
            and e.dst != arr2
            and e.dst.data == arr1.data
            and e.src_conn
            and e.src_conn.startswith("OUT_")
            and graph.out_degree(e.dst) == 0
        }
        if any(nid < arr1_id or nid < arr2_id for nid in all_sink_nodes):
            return Refusal(
                "Another access node of the same container comes before one of the two access nodes", arr1, arr2
            )

        return True

    def match_to_str(self, graph):
        arr = self.array1
        map = self.map_exit
        nid1, nid2 = graph.node_id(self.array1), graph.node_id(self.array2)
        return "%s (%d, %d) -> %s" % (arr.data, nid1, nid2, map.label)

    def apply(self, graph, sdfg):
        array = self.array1
        map = self.map_exit
        map_edge = next(e for e in graph.in_edges(array) if e.src == map)
        result_connector = map_edge.src_conn[4:]

        # Find all other outgoing access nodes without outgoing edges
        dst_edges = [
            e
            for e in graph.out_edges(map)
            if isinstance(e.dst, nodes.AccessNode)
            and e.dst.data == array.data
            and e.dst != array
            and e.src_conn
            and e.src_conn.startswith("OUT_")
            and graph.out_degree(e.dst) == 0
        ]

        # Modify connectors to point to first array
        connectors_to_remove = set()
        for e in dst_edges:
            connector = e.src_conn[4:]
            connectors_to_remove.add(connector)
            for inner_edge in graph.in_edges(map):
                if inner_edge.dst_conn[3:] == connector:
                    inner_edge.dst_conn = "IN_" + result_connector

        # Remove other nodes from state
        graph.remove_nodes_from({e.dst for e in dst_edges})

        # Remove connectors from scope entry
        for c in connectors_to_remove:
            map.remove_in_connector("IN_" + c)
            map.remove_out_connector("OUT_" + c)

        # Re-propagate memlets
        edge_to_propagate = next(e for e in graph.in_edges(map) if e.dst_conn[3:] == result_connector)
        map_edge._data = propagate_memlet(
            dfg_state=graph, memlet=edge_to_propagate.data, scope_node=map, union_inner_edges=True
        )


class MergeSourceSinkArrays(transformation.TransactionalSingleStateTransformation):
    """
    Merge duplicate arrays that are source/sink nodes: the access nodes of one container that a state only reads
    from become one node, and so do those that it only writes to.

    The changes themselves are :func:`~dace.transformation.safe.containers.merge_read_access_nodes` and
    :func:`~dace.transformation.safe.containers.merge_write_access_nodes`.
    """

    certified = True

    array1 = transformation.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        # Matching
        #   o  o
        return [utils.node_path_graph(cls.array1)]

    def apply(self, graph: SDFGState, sdfg: SDFG):
        kept = self.array1
        is_source = graph.in_degree(kept) == 0
        is_sink = graph.out_degree(kept) == 0
        if not is_source and not is_sink:
            return Refusal("The access node is neither a source nor a sink of the state", kept)
        degree = graph.in_degree if is_source else graph.out_degree
        others = [node for node in graph.data_nodes() if node.data == kept.data and degree(node) == 0]
        # One match for all duplicates: the first of them takes the others in
        if others[0] is not kept:
            return Refusal(
                "Another source or sink access node of the same container comes before the access node", kept
            )
        if len(others) == 1:
            return Refusal("The container has no other access node that is a source or sink of the state", kept)
        merge = safe_containers.merge_read_access_nodes if is_source else safe_containers.merge_write_access_nodes
        for other in others[1:]:
            merged = merge(graph, kept, other)
            if isinstance(merged, Refusal):
                return merged
        return None
