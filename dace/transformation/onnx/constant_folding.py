# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
import math

import numpy as np
from onnx import helper
from onnx.reference import ReferenceEvaluator

import dace
from dace.libraries.onnx.converters import clean_onnx_name
from dace.libraries.onnx.nodes.onnx_op import ONNXOp
from dace.properties import make_properties
from dace.sdfg import nodes as nd
from dace.sdfg import utils as sdutil
from dace.transformation import transformation

# Layout operations preserve the weight's element count and dtype. Fold them
# even for large weights to avoid rearranging the data on every inference.
_LAYOUT_OPS = {"Flatten", "Reshape", "Squeeze", "Transpose", "Unsqueeze"}

# Set the per-tensor limit to the next power of two above BERT's 512 x 768 position embedding table.
_MAX_ELEMENTS = 512 * 1024

# blocklist of nondeterministic ops
# fmt: off
NONDETERMINISTIC_OPS = {"ONNXBernoulli",
                        "ONNXDropout",
                        "ONNXGradient",
                        "ONNXGraphCall",
                        "ONNXIf",
                        "ONNXLoop",
                        "ONNXMomentum",
                        "ONNXMultinomial",
                        "ONNXRandomNormal",
                        "ONNXRandomNormalLike",
                        "ONNXRandomUniform",
                        "ONNXRandomUniformLike",
                        "ONNXSVMClassifier",
                        "ONNXSVMRegressor",
                        "ONNXScan",
                        "ONNXTreeEnsembleClassifier",
                        "ONNXTreeEnsembleRegressor"}
# fmt: on


@make_properties
class ConstantFolding(transformation.SingleStateTransformation):
    """Evaluate a single-output ONNX node and reuse its output as a model weight."""

    onnx_node = transformation.PatternNode(ONNXOp)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.onnx_node)]

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive=False):
        parent = getattr(sdfg, "_parent_onnx_model", None)
        node = self.onnx_node
        proto = parent._node_protos.get(node) if parent is not None else None
        if proto is None or proto.domain or "ONNX" + proto.op_type in NONDETERMINISTIC_OPS:
            return False
        if len(proto.output) != 1 or graph.out_degree(node) != 1:
            return False

        # Only evaluate the original bindings, before expansion or GPU staging changes them.
        output = graph.out_edges(node)[0].dst
        if not isinstance(output, nd.AccessNode) or output.data != clean_onnx_name(proto.output[0]):
            return False
        desc = sdfg.arrays[output.data]
        if graph.in_degree(output) != 1 or not desc.transient or desc.free_symbols:
            return False
        inputs = graph.in_edges(node)
        names = [name for name in proto.input if name]
        if not inputs or len(inputs) != len(names):
            return False
        if any(not isinstance(e.src, nd.AccessNode) or e.src.data != clean_onnx_name(n) for e, n in zip(inputs, names)):
            return False

        # Shape and Size need only the input descriptor, even for runtime data.
        if proto.op_type in {"Shape", "Size"}:
            source = sdfg.arrays[inputs[0].src.data]
            if source.free_symbols:
                return False
            shape = () if isinstance(source, dace.data.Scalar) else source.shape
            attrs = {a.name: a.i for a in proto.attribute}
            dims = shape[attrs.get("start") : attrs.get("end")]
            value = np.asarray(dims if proto.op_type == "Shape" else math.prod(shape), dtype=np.int64)
        else:
            if any(graph.in_degree(e.src) for e in inputs) or any(n not in parent.weights for n in names):
                return False
            if proto.op_type not in _LAYOUT_OPS and (
                desc.total_size > _MAX_ELEMENTS or any(parent.weights[n].numel() > _MAX_ELEMENTS for n in names)
            ):
                return False

            # A bare NodeProto uses the latest opset. Wrap it in a graph to honor the model's opset.
            opsets = {op.domain: op.version for op in parent.model.opset_import}
            info = helper.make_empty_tensor_value_info
            try:
                feeds = {n: parent.weights[n].numpy() for n in names}
                single = helper.make_graph([proto], "fold", [info(n) for n in feeds], [info(proto.output[0])])
                value = np.asarray(ReferenceEvaluator(single, opsets=opsets).run(None, feeds)[0])
            except (ValueError, TypeError, RuntimeError, OverflowError):
                # Leave operators unsupported by the reference evaluator for normal expansion.
                return False

        # Check the result before changing the SDFG. Reuse it when this match is applied.
        expected_shape = () if isinstance(desc, dace.data.Scalar) else tuple(desc.shape)
        if value.shape != expected_shape or value.dtype != desc.dtype.as_numpy_dtype():
            return False
        self._value = value
        return True

    @classmethod
    def match_to_str(cls, graph):
        node: ONNXOp = cls.onnx_node
        return f"Precompute outputs of {node}"

    def apply(self, state: dace.SDFGState, sdfg: dace.SDFG):
        # Replaying a transformation can skip the matching step.
        if not hasattr(self, "_value") and not self.can_be_applied(state, 0, sdfg):
            raise ValueError("Cannot evaluate this ONNX node as a constant")
        parent = sdfg._parent_onnx_model
        node = self.onnx_node
        name = parent._node_protos[node].output[0]
        parent._add_constant_tensor((name, self._value), sdfg.arrays[clean_onnx_name(name)].storage)
        # Keep the original output access for consumers and any shared input accesses.
        adjacent = {e.src for e in state.in_edges(node)} | {e.dst for e in state.out_edges(node)}
        state.remove_node(node)
        for access in adjacent:
            if state.degree(access) == 0:
                state.remove_node(access)


def remove_node_and_computation(sdfg: dace.SDFG, state: dace.SDFGState, node: nd.Node, connector: str | None = None):
    """Remove a node and the parent nodes that compute this node, if the outputs are not used elsewhere.

    :param sdfg: the sdfg containing the node.
    :param state: the state containing the node.
    :param node: the node to remove
    :param connector: if not None, the computation of the connector of
                      ``node`` will be removed, but not ``node`` itself.
    """
    if connector is not None:
        if connector not in node.in_connectors:
            return
        node.remove_in_connector(connector)
        edges = state.in_edges_by_connector(node, connector)
        for e in edges:
            state.remove_edge(e)
    else:
        edges = state.out_edges(node)
        for e in edges:
            state.remove_edge(e)

    # remove dangling nodes, this can happen with non-transients
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, nd.AccessNode) and parent.in_degree(node) + parent.out_degree(node) == 0:
            parent.remove_node(node)
