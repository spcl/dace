# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sink a scalar load staged in a map body into the nested map that reads it.

``Map i { s = a[i]; Map j { ... s ... } }`` becomes ``Map i { Map j { s = a[i]; ... s ... } }``. The nested map then
is the only content of the outer one, which :class:`MapCollapse` needs. A nested SDFG that reads ``s`` (a guard's
operand) cannot take the element straight from ``a`` as ``ForwardValues`` does for a tasklet: its connector must name
the whole container it is bound to. The load repeats once per inner iteration and writes a scalar nobody else uses.
"""

import copy

from dace import SDFG, SDFGState, data
from dace.memlet import Memlet
from dace.properties import make_properties
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import is_written
from dace.transformation import transformation
from dace.transformation.passes.analysis import loop_analysis


@make_properties
class SinkLoadIntoMap(transformation.SingleStateTransformation):
    """Move a one-element copy into a transient scalar from the outer map's body into the inner map's."""

    outer_entry = transformation.PatternNode(nodes.MapEntry)
    scalar = transformation.PatternNode(nodes.AccessNode)
    inner_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        # Matching is induced: the inner map usually also reads from the outer one directly.
        direct = sdutil.node_path_graph(cls.outer_entry, cls.scalar, cls.inner_entry)
        direct.add_edge(cls.outer_entry, cls.inner_entry, None)
        return [sdutil.node_path_graph(cls.outer_entry, cls.scalar, cls.inner_entry), direct]

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        outer, scalar, inner = self.outer_entry, self.scalar, self.inner_entry
        desc = sdfg.arrays[scalar.data]
        if not (isinstance(desc, data.Scalar) and desc.transient):
            return False
        if graph.in_degree(scalar) != 1 or graph.out_degree(scalar) != 1:
            return False
        load, feed = graph.in_edges(scalar)[0], graph.out_edges(scalar)[0]
        if load.src is not outer or load.data.is_empty() or load.data.wcr is not None:
            return False
        if not (feed.dst_conn or "").startswith("IN_"):
            return False
        root = graph.memlet_path(load)[0].src
        subset = load.data.get_src_subset(load, graph)
        # Not a stream, whose read takes an element, nor a view, whose container another name may write
        if not isinstance(root, nodes.AccessNode) or type(sdfg.arrays[root.data]) not in (data.Array, data.Scalar):
            return False
        if subset is None or subset.num_elements() != 1:
            return False
        # Nothing else reads or names the scalar, and the source stays as loaded until the inner map is done.
        if any(
            node.data == scalar.data for state in sdfg.states() for node in state.data_nodes() if node is not scalar
        ) or scalar.data in loop_analysis.control_reads(sdfg):
            return False
        scope = graph.scope_subgraph(outer)
        stored = [node for node in scope.data_nodes() if is_written(graph, node)]
        stored += [e.dst for e in graph.out_edges(graph.exit_node(outer)) if isinstance(e.dst, nodes.AccessNode)]
        return all(node.data != root.data and not isinstance(sdfg.arrays[node.data], data.View) for node in stored)

    def apply(self, graph: SDFGState, sdfg: SDFG) -> None:
        outer, scalar, inner = self.outer_entry, self.scalar, self.inner_entry
        load, feed = graph.in_edges(scalar)[0], graph.out_edges(scalar)[0]
        source = graph.memlet_path(load)[0].src.data
        subset = load.data.get_src_subset(load, graph)
        target = load.data.get_dst_subset(load, graph)
        use_edges = [e for e in graph.out_edges(inner) if e.src_conn == "OUT_" + feed.dst_conn[3:]]
        graph.remove_edge(load)
        graph.remove_edge(feed)
        graph.remove_node(scalar)
        name = inner.next_connector()
        inner.add_in_connector("IN_" + name)
        inner.add_out_connector("OUT_" + name)
        graph.add_edge(outer, load.src_conn, inner, "IN_" + name, Memlet(data=source, subset=copy.deepcopy(subset)))
        local = graph.add_access(scalar.data)
        graph.add_edge(
            inner,
            "OUT_" + name,
            local,
            None,
            Memlet(data=source, subset=subset, other_subset=target),
        )
        for use in use_edges:
            graph.remove_edge(use)
            graph.add_edge(local, None, use.dst, use.dst_conn, use.data)
        inner.remove_in_connector(feed.dst_conn)
        inner.remove_out_connector("OUT_" + feed.dst_conn[3:])
