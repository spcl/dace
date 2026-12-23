# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Inference convolution followed by batch normalization, with a MIOpen fusion plan."""

from dace import SDFG, Memlet, dtypes, library, nodes, properties, symbolic
from dace.libraries.ml import environments as env
from dace.transformation.transformation import ExpandTransformation

from .batch_normalization import BatchNormalization
from .convolution import (
    Convolution,
    _edges_by_connector,
    _gpu_operands,
    _miopen_code,
    _new_plan_field,
    _operand,
    _plan_tasklet,
)


@library.node
class ConvolutionBatchNormalization(nodes.LibraryNode):
    """Convolution + inference BN (+ activation), using ``_bn_scale``, ``_bn_bias``, ``_bn_mean``, ``_bn_var``."""

    implementations = {}
    default_implementation = "pure"
    strides = properties.ListProperty(element_type=int, default=[], desc="Convolution strides")
    pads = properties.ListProperty(element_type=int, default=[], desc="Convolution padding")
    dilations = properties.ListProperty(element_type=int, default=[], desc="Convolution dilation")
    output_padding = properties.ListProperty(element_type=int, default=[], desc="Convolution output padding")
    groups = properties.Property(dtype=int, default=1, desc="Convolution groups")
    transposed = properties.Property(dtype=bool, default=False, desc="Transposed convolution")
    activation = properties.Property(
        dtype=str, default="none", choices=("none", "relu"), desc="Activation after batch norm"
    )
    epsilon = properties.Property(dtype=float, default=1e-5, desc="Batch-normalization variance regularizer")

    def __init__(
        self,
        name,
        strides=None,
        pads=None,
        dilations=None,
        output_padding=None,
        groups=1,
        transposed=False,
        activation="none",
        **kwargs,
    ):
        super().__init__(name, inputs={"_x", "_w"}, outputs={"_y"}, **kwargs)
        self.strides = list(strides or [])
        self.pads = list(pads or [])
        self.dilations = list(dilations or [])
        self.output_padding = list(output_padding or [])
        self.groups, self.transposed, self.activation = groups, transposed, activation

    def validate(self, sdfg, state):
        result = Convolution.validate(self, sdfg, state)
        ins, _ = _edges_by_connector(state, self)
        for conn in ("_bn_scale", "_bn_bias", "_bn_mean", "_bn_var"):
            if conn not in ins:
                raise ValueError(f"ConvolutionBatchNormalization requires '{conn}'")
            desc = _operand(sdfg, ins[conn])
            if len(desc.shape) != 1 or symbolic.equal(desc.shape[0], result[-1].shape[1]) is False:
                raise ValueError(f"ConvolutionBatchNormalization '{conn}' must be a channel-sized vector")
        return result


@library.register_expansion(ConvolutionBatchNormalization, "pure")
class ExpandConvolutionBatchNormalizationPure(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg):
        node.validate(parent_sdfg, parent_state)
        ins, outs = _edges_by_connector(parent_state, node)
        sdfg = SDFG("convolution_batch_normalization")
        for conn, edge in list(ins.items()) + list(outs.items()):
            desc = _operand(parent_sdfg, edge)
            sdfg.add_array(conn, desc.shape, desc.dtype, strides=desc.strides, storage=desc.storage)
        y = sdfg.arrays["_y"]
        sdfg.add_transient("_conv_result", y.shape, y.dtype, storage=y.storage)
        state = sdfg.add_state()
        conv = Convolution(
            node.name + "_conv",
            strides=node.strides,
            pads=node.pads,
            dilations=node.dilations,
            output_padding=node.output_padding,
            groups=node.groups,
            transposed=node.transposed,
        )
        if node.implementation == "MIOpen":
            # Unsupported BN parameter layouts still use the vendor convolution, followed by pure normalization.
            conv.implementation = "MIOpen"
        bn = BatchNormalization(node.name + "_bn", epsilon=node.epsilon, activation=node.activation)
        state.add_nodes_from([conv, bn])
        for conn in ("_x", "_w", "_b"):
            if conn in sdfg.arrays:
                conv.add_in_connector(conn)
                state.add_edge(state.add_read(conn), None, conv, conn, Memlet.from_array(conn, sdfg.arrays[conn]))
        middle = state.add_access("_conv_result")
        state.add_edge(conv, "_y", middle, None, Memlet.from_array("_conv_result", sdfg.arrays["_conv_result"]))
        state.add_edge(middle, None, bn, "_x", Memlet.from_array("_conv_result", sdfg.arrays["_conv_result"]))
        for name in ("scale", "bias", "mean", "var"):
            conn = "_" + name
            array = "_bn" + conn
            bn.add_in_connector(conn)
            state.add_edge(state.add_read(array), None, bn, conn, Memlet.from_array(array, sdfg.arrays[array]))
        state.add_edge(bn, "_y", state.add_write("_y"), None, Memlet.from_array("_y", y))
        return sdfg


@library.register_expansion(ConvolutionBatchNormalization, "MIOpen")
class ExpandConvolutionBatchNormalizationMIOpen(ExpandTransformation):
    environments = [env.miopen.MIOpen]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg):
        operands = _gpu_operands(node, parent_sdfg, parent_state, "forward")
        if any(desc.strides[0] != 1 for conn, desc in operands.items() if conn.startswith("_bn_")):
            return ExpandConvolutionBatchNormalizationPure.expansion(node, parent_state, parent_sdfg)
        if any(desc.dtype != dtypes.float32 for conn, desc in operands.items() if conn.startswith("_bn_")):
            return ExpandConvolutionBatchNormalizationPure.expansion(node, parent_state, parent_sdfg)
        field = _new_plan_field()
        return _plan_tasklet(node, "forward", operands, "Miopen", _miopen_code(node, "forward", operands, field), field)
