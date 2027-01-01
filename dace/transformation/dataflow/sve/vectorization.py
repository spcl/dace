# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""
SVE Vectorization: This module offers all functionality to vectorize an SDFG for the Arm SVE codegen.
"""

import dace.dtypes
import dace.frontend.operations
import dace.sdfg
import dace.sdfg.infer_types
import dace.transformation.dataflow
import dace.transformation.helpers
from dace import data, dtypes
from dace.codegen.targets import sve
from dace.codegen.targets.sve import util
from dace.properties import SymbolicProperty, make_properties
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import vector_inference
from dace.sdfg.state import SDFGState
from dace.transformation import transformation
from dace.transformation.dataflow.sve import infer_types
from dace.transformation.refusal import Refusal


@make_properties
class SVEVectorization(transformation.SingleStateTransformation):
    """Implements the Arm SVE vectorization transform.

    Takes a map entry of a possibly multidimensional map and enforces a
    vectorization on the innermost param for the SVE codegen.
    """

    map_entry = transformation.PatternNode(nodes.MapEntry)

    vec_len = SymbolicProperty(category="Parameters", desc="Vector length", default=util.SVE_LEN)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, state: SDFGState, expr_index, sdfg: SDFG, permissive=False) -> bool | Refusal:
        map_entry = self.map_entry
        current_map = map_entry.map
        subgraph = state.scope_subgraph(map_entry)
        subgraph_contents = state.scope_subgraph(map_entry, include_entry=False, include_exit=False)

        # Prevent infinite repeats
        if current_map.schedule == dace.dtypes.ScheduleType.SVE_Map:
            return Refusal("The map already has the SVE_Map schedule", map_entry)

        # Infer all connector types for later checks (without modifying the graph)
        inferred = infer_types.infer_connector_types(sdfg, state, subgraph)

        ########################
        # Ensure only Tasklets and AccessNodes are within the map
        for node, _ in subgraph_contents.all_nodes_recursive():
            if not isinstance(node, (nodes.Tasklet, nodes.AccessNode)):
                return Refusal("The map contains a node that is neither a tasklet nor an access node", map_entry, node)

        ########################
        # Check for unsupported datatypes on the connectors (including on the Map itself)
        bit_widths = set()
        for node, _ in subgraph.all_nodes_recursive():
            for conn in node.in_connectors:
                t = inferred[(node, conn, True)]
                bit_widths.add(util.get_base_type(t).bytes)
                if not t.type in sve.util.TYPE_TO_SVE:
                    return Refusal("SVE does not support the data type of an input connector in the map", t, node, conn)
            for conn in node.out_connectors:
                t = inferred[(node, conn, False)]
                bit_widths.add(util.get_base_type(t).bytes)
                if not t.type in sve.util.TYPE_TO_SVE:
                    return Refusal(
                        "SVE does not support the data type of an output connector in the map", t, node, conn
                    )

        # Multiple different bit widths occuring (messes up the predicates)
        if len(bit_widths) > 1:
            return Refusal("The connectors in the map have data types of different sizes in bytes", bit_widths)

        ########################
        # Check for unsupported memlets
        param_name = current_map.params[-1]
        for e, _ in subgraph.all_edges_recursive():
            # Check for unsupported strides
            # The only unsupported strides are the ones containing the innermost
            # loop param because they are not constant during a vector step
            if param_name in {str(sym) for sym in e.data.get_stride(sdfg, map_entry.map).free_symbols}:
                return Refusal("The stride of a memlet depends on the last map parameter", e.data, param_name)

            # Check for unsupported WCR
            if e.data.wcr is not None:
                # Unsupported reduction type
                reduction_type = dace.frontend.operations.detect_reduction_type(e.data.wcr)
                if reduction_type not in sve.util.REDUCTION_TYPE_TO_SVE:
                    return Refusal("SVE does not support the reduction type of a memlet", reduction_type, e.data)

                # Param in memlet during WCR is not supported
                if param_name in e.data.subset.free_symbols and e.data.wcr_nonatomic:
                    return Refusal(
                        "A memlet with non-atomic write-conflict resolution is indexed by the last map parameter",
                        e.data,
                        param_name,
                    )

                # vreduce is not supported
                dst_node = state.memlet_path(e)[-1]
                if isinstance(dst_node, nodes.Tasklet):
                    if isinstance(dst_node.in_connectors[e.dst_conn], dtypes.vector):
                        return Refusal(
                            "A reduction writes to a vector connector of a tasklet", e.data, e.dst_conn, dst_node
                        )
                elif isinstance(dst_node, nodes.AccessNode):
                    desc = dst_node.desc(sdfg)
                    if isinstance(desc, data.Scalar) and isinstance(desc.dtype, dtypes.vector):
                        return Refusal("A reduction writes to a scalar container of a vector type", e.data, dst_node)

        ########################
        # Check for invalid copies in the subgraph
        for node, _ in subgraph.all_nodes_recursive():
            if not isinstance(node, nodes.Tasklet):
                continue

            for e in state.in_edges(node):
                # Check for valid copies from other tasklets and/or streams
                if e.data.data is not None:
                    src_node = state.memlet_path(e)[0].src
                    if not isinstance(src_node, (nodes.Tasklet, nodes.AccessNode)):
                        # Make sure we only have Code->Code copies and from arrays
                        return Refusal(
                            "A tasklet input originates from a node that is neither a tasklet nor an access node",
                            node,
                            src_node,
                        )

                    if isinstance(src_node, nodes.AccessNode):
                        src_desc = src_node.desc(sdfg)
                        if isinstance(src_desc, dace.data.Stream):
                            # Stream pops are not implemented
                            return Refusal("A tasklet input is popped from a stream", node, src_node)

        # Run the vector inference algorithm to check if vectorization is feasible
        try:
            vector_inference.infer_vectors(
                sdfg,
                state,
                map_entry,
                self.vec_len,
                flags=vector_inference.VectorInferenceFlags.Allow_Stride,
                apply=False,
            )
        except vector_inference.VectorInferenceException as ex:
            return Refusal("Vector inference found that the map cannot be vectorized", *ex.args)

        return True

    def apply(self, state: SDFGState, sdfg: SDFG):
        map_entry = self.map_entry
        current_map = map_entry.map

        # Expand the innermost map if multidimensional
        if len(current_map.params) > 1:
            ext, rem = dace.transformation.helpers.extract_map_dims(
                sdfg, map_entry, list(range(len(current_map.params) - 1))
            )
            map_entry = rem
            current_map = map_entry.map

        subgraph = state.scope_subgraph(map_entry)

        # Set the schedule
        current_map.schedule = dace.dtypes.ScheduleType.SVE_Map

        # Infer all connector types and apply them
        inferred = infer_types.infer_connector_types(sdfg, state, subgraph)
        infer_types.apply_connector_types(inferred)

        # Infer vector connectors and AccessNodes and apply them
        vector_inference.infer_vectors(
            sdfg, state, map_entry, self.vec_len, flags=vector_inference.VectorInferenceFlags.Allow_Stride, apply=True
        )
