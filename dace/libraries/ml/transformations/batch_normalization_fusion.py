# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fuse an exclusively used convolution result into an inference batch-normalization node."""

import copy

from dace import nodes, symbolic
from dace.sdfg import utils as sdutil
from dace.transformation import transformation as xf

from .activation_fusion import _covers


class FuseConvolutionBatchNormalization(xf.SingleStateTransformation):
    """Convolution -> transient -> inference BN becomes one node with MIOpen/pure implementations.

    Training, shared convolution results, and observable saved statistics are kept separate. A subsequent ReLU
    can be folded into the result with the existing activation transformation.
    """

    convolution = xf.PatternNode(nodes.LibraryNode)
    access = xf.PatternNode(nodes.AccessNode)
    batch_norm = xf.PatternNode(nodes.LibraryNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.convolution, cls.access, cls.batch_norm)]

    def _types(self):
        from dace.libraries.ml.nodes import BatchNormalization, Convolution, ConvolutionBatchNormalization
        from dace.libraries.torch import nodes as aten

        if type(self.convolution) is aten.Convolution and type(self.batch_norm) is aten.BatchNormalization:
            output = "output" if self.batch_norm.target == "aten.batch_norm.default" else "output_0"
            return (
                aten.ConvolutionBatchNormalization,
                "input",
                output,
                {"weight": "bn_scale", "bias": "bn_bias", "running_mean": "bn_mean", "running_var": "bn_var"},
            )
        if type(self.convolution) is Convolution and type(self.batch_norm) is BatchNormalization:
            return (
                ConvolutionBatchNormalization,
                "_x",
                "_y",
                {"_scale": "_bn_scale", "_bias": "_bn_bias", "_mean": "_bn_mean", "_var": "_bn_var"},
            )
        return None

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        types = self._types()
        if types is None:
            return False
        conv, access, bn = self.convolution, self.access, self.batch_norm
        args = getattr(bn, "arguments", {})
        if args.get("training", getattr(bn, "training", False)) or conv.activation != "none":
            return False
        if getattr(conv, "arguments", {}).get("transposed", getattr(conv, "transposed", False)):
            return False
        desc = sdfg.arrays[access.data]
        if (
            not desc.transient
            or graph.out_degree(conv) != 1
            or graph.in_degree(access) != 1
            or graph.out_degree(access) != 1
        ):
            return False
        # Names are local to each SDFG. The degree checks above also exclude nested consumers,
        # whose input connectors may use another name.
        uses = sum(1 for state in sdfg.states() for n in state.data_nodes() if n.data == access.data)
        if uses != 1:
            return False
        _, input_conn, output_conn, parameters = types
        edge = graph.out_edges(access)[0]
        if edge.dst_conn != input_conn or edge.data.wcr or not _covers(edge.data.subset, desc.shape):
            return False
        conv_edge = graph.in_edges(access)[0]
        if conv_edge.data.wcr or not _covers(conv_edge.data.subset, desc.shape):
            return False
        ins = {e.dst_conn: e for e in graph.in_edges(bn)}
        if not set(parameters).issubset(ins):
            return False
        outputs = graph.out_edges(bn)
        data_outputs = [e for e in outputs if e.src_conn == output_conn]
        if len(data_outputs) != 1 or data_outputs[0].data.wcr:
            return False
        # Empty saved/reserve tensors carry no data. Nonempty statistics must stay observable.
        if any(
            symbolic.equal(sdfg.arrays[e.data.data].total_size, 0) is not True
            for e in outputs
            if e.src_conn != output_conn
        ):
            return False
        out_desc = sdfg.arrays[data_outputs[0].data.data]
        return out_desc.dtype == desc.dtype and _covers(data_outputs[0].data.subset, desc.shape)

    def apply(self, graph, sdfg):
        conv, access, bn = self.convolution, self.access, self.batch_norm
        cls, _, output_conn, parameters = self._types()
        if hasattr(conv, "arguments"):
            args = copy.deepcopy(conv.arguments)
            args["bn_epsilon"] = bn.arguments.get("eps", bn.arguments.get("epsilon", 1e-5))
            fused = cls(conv.name + "_batch_norm", target=conv.target, arguments=args)
            conv_output = "output"
        else:
            fused = cls(
                conv.name + "_batch_norm",
                strides=conv.strides,
                pads=conv.pads,
                dilations=conv.dilations,
                output_padding=conv.output_padding,
                groups=conv.groups,
                transposed=conv.transposed,
            )
            fused.epsilon = bn.epsilon
            conv_output = "_y"
        fused.activation = bn.activation
        fused.schedule = conv.schedule
        fused.location = copy.deepcopy(conv.location)
        graph.add_node(fused)
        for edge in graph.in_edges(conv):
            fused.add_in_connector(edge.dst_conn)
            graph.add_edge(edge.src, edge.src_conn, fused, edge.dst_conn, copy.deepcopy(edge.data))
        for edge in graph.in_edges(bn):
            if edge.dst_conn in parameters:
                conn = parameters[edge.dst_conn]
                fused.add_in_connector(conn)
                graph.add_edge(edge.src, edge.src_conn, fused, conn, copy.deepcopy(edge.data))
        for edge in graph.out_edges(bn):
            if edge.src_conn == output_conn:
                fused.add_out_connector(conv_output)
                graph.add_edge(fused, conv_output, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
        graph.remove_nodes_from([conv, access, bn])
        sdfg.remove_data(access.data, validate=False)


def fuse_batch_normalization(sdfg):
    """Fuse all eligible convolution -> inference batch-normalization pairs."""
    return sdfg.apply_transformations_repeated(FuseConvolutionBatchNormalization, validate=False)
