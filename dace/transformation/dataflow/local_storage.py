# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that implement transformations relating to streams
and transient nodes."""

import copy
import warnings
from abc import ABC

from dace import sdfg as sd
from dace import subsets, symbolic
from dace.properties import Property, make_properties
from dace.sdfg import dealias, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import SDFGState
from dace.transformation import transformation as xf
from dace.transformation.refusal import Refusal


@make_properties
class LocalStorage(xf.SingleStateTransformation, ABC):
    """Implements the Local Storage prototype transformation, which adds a
    transient data node between two nodes.
    """

    node_a = xf.PatternNode(nodes.Node)
    node_b = xf.PatternNode(nodes.Node)

    array = Property(
        dtype=str,
        category="Parameters",
        desc="Array to create local storage for (if empty, first available)",
        default=None,
        allow_none=True,
    )

    prefix = Property(
        dtype=str, default="trans_", allow_none=True, category="Parameters", desc="Prefix for new data node"
    )

    create_array = Property(
        dtype=bool, default=True, category="Memory", desc="if false, it does not create a new array.", allow_none=True
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._local_name = None
        self._data_node = None

    @staticmethod
    def annotates_memlets():
        # Skip memlet propagation for now
        return True

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.node_a, cls.node_b)]

    def match_to_str(self, graph):
        a = self.node_a
        b = self.node_b
        return f"{a} -> {b}"

    def apply(self, graph: SDFGState, sdfg: SDFG):
        node_a = self.node_a
        node_b = self.node_b
        prefix = self.prefix

        # Determine direction of new memlet
        scope_dict = graph.scope_dict()
        propagate_forward = sd.scope_contains_scope(scope_dict, node_a, node_b)

        array = self.array
        if array is None or len(array) == 0:
            array = next(
                e.data.data
                for e in graph.edges_between(node_a, node_b)
                if e.data.data is not None and e.data.wcr is None
            )

        original_edge = None
        invariant_memlet = None
        for edge in graph.edges_between(node_a, node_b):
            if array == edge.data.data:
                original_edge = edge
                invariant_memlet = edge.data
                break
        if invariant_memlet is None:
            for edge in graph.edges_between(node_a, node_b):
                original_edge = edge
                invariant_memlet = edge.data
                warnings.warn(f"Array {array} not found! Using array {invariant_memlet.data} instead.")
                array = invariant_memlet.data
                break
        if invariant_memlet is None:
            raise NameError(f"Array {array} not found!")
        if self.create_array:
            # Add transient array
            new_data, _ = sdfg.add_transient(
                name=prefix + invariant_memlet.data,
                shape=[symbolic.overapproximate(r).simplify() for r in invariant_memlet.bounding_box_size()],
                dtype=sdfg.arrays[invariant_memlet.data].dtype,
                find_new_name=True,
            )

        else:
            new_data = prefix + invariant_memlet.data
        data_node = nodes.AccessNode(new_data)
        # Store as fields so that other transformations can use them
        self._local_name = new_data
        self._data_node = data_node

        to_data_mm = copy.deepcopy(invariant_memlet)
        from_data_mm = copy.deepcopy(invariant_memlet)
        offset = subsets.Range.from_indices([r[0] for r in invariant_memlet.subset])

        # The copy between the original array and the local storage only covers the part of the local storage
        # given by the original subset, which can be smaller than the local storage (e.g., on a partial tile).
        local_subset = copy.deepcopy(invariant_memlet.subset)
        local_subset.offset(offset, True)

        # Reconnect, assuming one edge to the access node
        graph.remove_edge(original_edge)
        if propagate_forward:
            to_data_mm.other_subset = local_subset
            graph.add_edge(node_a, original_edge.src_conn, data_node, None, to_data_mm)
            new_edge = graph.add_edge(data_node, None, node_b, original_edge.dst_conn, from_data_mm)
        else:
            from_data_mm.other_subset = local_subset
            new_edge = graph.add_edge(node_a, original_edge.src_conn, data_node, None, to_data_mm)
            graph.add_edge(data_node, None, node_b, original_edge.dst_conn, from_data_mm)

        # Offset all edges in the memlet tree (including the new edge)
        moved = list(graph.memlet_tree(new_edge))
        for edge in moved:
            edge.data.subset.offset(offset, True)
            edge.data.data = new_data

        # A nested SDFG consumer moves to the local copy's origin
        dealias.rebase_reconnected_edges(moved, offset)

        return data_node


@make_properties
class InLocalStorage(LocalStorage):
    """Implements the InLocalStorage transformation, which adds a transient
    data node between two scope entry nodes.
    """

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        node_a = self.node_a
        node_b = self.node_b
        if isinstance(node_a, nodes.EntryNode) and isinstance(node_b, nodes.EntryNode):
            # Empty memlets cannot match
            for edge in graph.edges_between(node_a, node_b):
                if edge.data.data is not None:
                    return True
            return Refusal("No data moves between the two scope entries", node_a, node_b)
        return Refusal("The two nodes are not both scope entries", node_a, node_b)


@make_properties
class OutLocalStorage(LocalStorage):
    """Implements the OutLocalStorage transformation, which adds a transient
    data node between two scope exit nodes.
    """

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        node_a = self.node_a
        node_b = self.node_b

        if isinstance(node_a, nodes.ExitNode) and isinstance(node_b, nodes.ExitNode):
            for edge in graph.edges_between(node_a, node_b):
                # Empty memlets cannot match; WCR edges not supported (use
                # AccumulateTransient instead)
                if edge.data.data is not None and edge.data.wcr is None:
                    return True
            return Refusal("No data moves between the two scope exits without a reduction", node_a, node_b)
        return Refusal("The two nodes are not both scope exits", node_a, node_b)
