# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contains the access deduplication transformation."""

import copy
import warnings
from collections import defaultdict

import dace.transformation.helpers as helpers
from dace import sdfg as sd
from dace import subsets
from dace.memlet import Memlet
from dace.sdfg import dealias, nodes
from dace.sdfg import graph as gr
from dace.sdfg.state import SymbolResolver
from dace.transformation import transformation as xf


def far_end(state: sd.SDFGState, edge, upstream: bool) -> tuple[str, subsets.Subset]:
    """The container an edge of a map's scope moves data from (``upstream``) or to, and the subset moved there.
    A copy's memlet may name the container inside the scope instead."""
    path = state.memlet_path(edge)
    node = path[0].src if upstream else path[-1].dst
    memlet = edge.data
    if not isinstance(node, nodes.AccessNode) or memlet.data == node.data:
        return memlet.data, memlet.subset
    subset = memlet.get_src_subset(edge, state) if upstream else memlet.get_dst_subset(edge, state)
    return node.data, subsets.Range.from_array(node.desc(state.sdfg)) if subset is None else subset


class DeduplicateAccess(xf.SingleStateTransformation):
    """
    This transformation takes a node that is connected to multiple destinations
    with overlapping memlets, and consolidates those accesses through a
    transient array or scalar.
    """

    map_entry = xf.PatternNode(nodes.MapEntry)
    node1 = xf.PatternNode(nodes.Node)
    node2 = xf.PatternNode(nodes.Node)

    @classmethod
    def expressions(cls):
        state = gr.OrderedMultiDiConnectorGraph()
        state.add_nedge(cls.map_entry, cls.node1, Memlet())
        state.add_nedge(cls.map_entry, cls.node2, Memlet())
        return [state]

    def can_be_applied(self, graph: sd.SDFGState, expr_index, sdfg, permissive=False):
        map_entry = self.map_entry
        nid1 = graph.node_id(self.node1)
        node1 = self.node1
        nid2 = graph.node_id(self.node2)
        node2 = self.node2

        # Two nodes must be ordered (avoid duplicates/nondeterminism)
        if nid1 >= nid2:
            return False

        # Two nodes must belong to same connector
        edges1 = {e.src_conn for e in graph.edges_between(map_entry, node1)}
        edges2 = {e.src_conn for e in graph.edges_between(map_entry, node2)}
        if len(edges1 & edges2) == 0:
            return False

        # For each common connector
        for conn in edges1 & edges2:
            # Deduplication: Only apply to first pair of edges
            node_ids = [graph.node_id(e.dst) for e in graph.out_edges(map_entry) if e.src_conn == conn]
            if any(nid < nid1 for nid in node_ids):
                return False
            if any(nid < nid2 for nid in node_ids if nid != nid1):
                return False

            # Matching condition: Bounding box union of subsets is smaller than
            # adding the subset sizes
            copies = [e for e in graph.out_edges(map_entry) if e.src_conn == conn]
            memlets: list[Memlet] = [e.data for e in copies]
            read = [far_end(graph, e, True)[1] for e in copies]
            facts = SymbolResolver().facts_at(graph, node1)
            union_subset = read[0]
            for subset in read[1:]:
                union_subset = subsets.bounding_box_union(union_subset, subset, facts)

            # TODO: Enhance me!
            # NOTE: This does not always result in correct behaviour for certain
            # ranges whose volume is not comparable by "<",
            # e.g "2*K" >? "K+1" > "K-1" >? "1"

            if permissive:
                try:
                    if union_subset.num_elements() < sum(m.subset.num_elements() for m in memlets):
                        return True
                except TypeError:
                    pass

        return True

    def apply(self, graph: sd.SDFGState, sdfg: sd.SDFG):
        map_entry = self.map_entry
        node1 = self.node1
        node2 = self.node2

        # Steps:
        # 1. Find unique subsets
        # 2. Find sets of contiguous subsets
        # 3. Create transients for subsets
        # 4. Redirect edges through new transients

        edges1 = {e.src_conn for e in graph.edges_between(map_entry, node1)}
        edges2 = {e.src_conn for e in graph.edges_between(map_entry, node2)}

        # Only apply to first connector (determinism)
        conn = sorted(edges1 & edges2)[0]

        edges = [e for e in graph.out_edges(map_entry) if e.src_conn == conn]
        facts = SymbolResolver().facts_at(graph, node1)

        # Get original data descriptor
        read = {e: far_end(graph, e, True) for e in edges}
        dname = read[edges[0]][0]
        desc = sdfg.arrays[dname]

        # Get unique subsets
        unique_subsets = {subset for _, subset in read.values()}

        # Find largest contiguous subsets
        try:
            # Start from stride-1 dimension
            contiguous_subsets = helpers.find_contiguous_subsets(
                unique_subsets, facts=facts, dim=next(i for i, s in enumerate(desc.strides) if s == 1)
            )
        except (StopIteration, NotImplementedError):
            warnings.warn("DeduplicateAcces::Not operating on Stride One Dimension!")
            contiguous_subsets = unique_subsets
        # Then find subsets for rest of the dimensions
        contiguous_subsets = helpers.find_contiguous_subsets(contiguous_subsets, facts=facts)
        # Map original edges to subsets
        edge_mapping = defaultdict(list)
        for e in edges:
            for ind, subset in enumerate(contiguous_subsets):
                if subset.covers(read[e][1], facts):
                    edge_mapping[ind].append(e)
                    break
            else:
                raise ValueError(f"Failed to find contiguous subset for edge {e.data}")

        # Create transients for subsets and redirect edges
        for ind, subset in enumerate(contiguous_subsets):
            name, _ = sdfg.add_temp_transient(subset.size(), desc.dtype)
            anode = graph.add_access(name)
            graph.add_edge(map_entry, conn, anode, None, Memlet(data=dname, subset=subset))
            for e in edge_mapping[ind]:
                if e.data.data == dname:
                    new_memlet = copy.deepcopy(e.data)
                else:
                    # The tree below is renamed to the new transient, so the copy has to name what it reads
                    new_memlet = Memlet(
                        data=dname,
                        subset=copy.deepcopy(read[e][1]),
                        other_subset=copy.deepcopy(e.data.get_dst_subset(e, graph)),
                        wcr=e.data.wcr,
                    )
                graph.remove_edge(e)
                new_edge = graph.add_edge(anode, None, e.dst, e.dst_conn, new_memlet)
                moved = list(graph.memlet_tree(new_edge))
                for pe in moved:
                    # Rename data on memlet
                    pe.data.data = name
                    # Offset memlets to match new transient
                    pe.data.subset.offset(subset, True)

                # A nested SDFG consumer moves to the deduplicated transient's origin
                dealias.rebase_reconnected_edges(moved, subset)
