# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Channel-wise batch normalization, shared by the ATen batch-norm variants."""

import math

from dace import SDFG, Memlet, dtypes, library, nodes, properties, symbolic
from dace.libraries.ml import environments as env
from dace.transformation.transformation import ExpandTransformation

from .convolution import ACTIVATIONS, _MIOPEN_DTYPES, _activated, _c_list, _edges_by_connector, _operand


@library.node
class BatchNormalization(nodes.LibraryNode):
    """Normalize ``(N, C, spatial...)`` tensors with per-channel affine parameters.

    Inputs: ``_x``, optional ``_scale``, ``_bias``, ``_mean`` and ``_var``. Outputs: ``_y``, optional
    ``_saved_mean``, ``_saved_invstd``, ``_out_mean`` and ``_out_var``. Training uses biased batch variance for
    normalization and unbiased variance for the running-statistic update. Running outputs may alias their inputs
    (the mutating ATen variants) or be separate buffers (the functional variant).
    """

    implementations = {}
    default_implementation = "pure"

    training = properties.Property(
        dtype=bool, default=False, desc="Use batch statistics and update running statistics"
    )
    epsilon = properties.Property(dtype=float, default=1e-5, desc="Variance regularizer")
    momentum = properties.Property(dtype=float, default=0.1, desc="Weight of new statistics in the running average")
    activation = properties.Property(
        dtype=str, default="none", choices=ACTIVATIONS, desc="Activation after normalization"
    )

    def __init__(self, name, training=False, epsilon=1e-5, momentum=0.1, activation="none", **kwargs):
        super().__init__(name, inputs={"_x"}, outputs={"_y"}, **kwargs)
        self.training, self.epsilon, self.momentum, self.activation = training, epsilon, momentum, activation

    def validate(self, sdfg, state):
        ins, outs = _edges_by_connector(state, self)
        if "_x" not in ins or "_y" not in outs:
            raise ValueError("BatchNormalization requires '_x' and '_y'")
        operands = {c: _operand(sdfg, e) for c, e in list(ins.items()) + list(outs.items())}
        x, y = operands["_x"], operands["_y"]
        if len(x.shape) < 2 or len(x.shape) != len(y.shape):
            raise ValueError("BatchNormalization requires matching input/output ranks of at least two")
        if any(symbolic.equal(a, b) is False for a, b in zip(x.shape, y.shape)) or x.dtype != y.dtype:
            raise ValueError("BatchNormalization input and output must have matching shapes and dtypes")
        if not self.training and not {"_mean", "_var"}.issubset(ins):
            raise ValueError("Inference batch normalization requires running mean and variance")
        if self.epsilon < 0:
            raise ValueError("BatchNormalization epsilon must be nonnegative")
        for conn, desc in operands.items():
            if conn in ("_x", "_y"):
                continue
            if len(desc.shape) != 1 or symbolic.equal(desc.shape[0], x.shape[1]) is False:
                raise ValueError(f"BatchNormalization '{conn}' must be a channel-sized vector")
        return operands


@library.register_expansion(BatchNormalization, "pure")
class ExpandBatchNormalizationPure(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg):
        operands = node.validate(parent_sdfg, parent_state)
        sdfg = SDFG("batch_normalization_pure")
        for conn, desc in operands.items():
            sdfg.add_array(conn, desc.shape, desc.dtype, strides=desc.strides, storage=desc.storage)
        x = operands["_x"]
        channels = x.shape[1]
        accum_dtype = dtypes.float32 if x.dtype in (dtypes.float16, dtypes.bfloat16) else x.dtype
        params = {f"__i{k}": f"0:{s}" for k, s in enumerate(x.shape)}
        index = ", ".join(params)
        count = math.prod(s for k, s in enumerate(x.shape) if k != 1)
        channel = "__i1"
        mean, variance = "_mean", "_var"
        state = sdfg.add_state("statistics")
        if node.training:
            mean, variance = "_batch_mean", "_batch_var"
            for name in (mean, variance):
                sdfg.add_transient(name, [channels], accum_dtype, storage=x.storage)
            state.add_mapped_tasklet(
                "init",
                {"__c": f"0:{channels}"},
                {},
                "__m = 0\n__v = 0",
                {"__m": Memlet(f"{mean}[__c]"), "__v": Memlet(f"{variance}[__c]")},
                external_edges=True,
            )
            state = sdfg.add_state_after(state, "mean")
            state.add_mapped_tasklet(
                "mean",
                params,
                {"__x": Memlet(f"_x[{index}]")},
                f"__m = {accum_dtype}(__x) / ({count})",
                {"__m": Memlet(f"{mean}[{channel}]", wcr="lambda a, b: a + b")},
                external_edges=True,
            )
            state = sdfg.add_state_after(state, "variance")
            state.add_mapped_tasklet(
                "variance",
                params,
                {"__x": Memlet(f"_x[{index}]"), "__m": Memlet(f"{mean}[{channel}]")},
                f"__d = {accum_dtype}(__x) - __m\n__v = __d * __d / ({count})",
                {"__v": Memlet(f"{variance}[{channel}]", wcr="lambda a, b: a + b")},
                external_edges=True,
            )
        state = sdfg.add_state_after(state, "normalize")
        inputs = {
            "__x": Memlet(f"_x[{index}]"),
            "__m": Memlet(f"{mean}[{channel}]"),
            "__v": Memlet(f"{variance}[{channel}]"),
        }
        code = f"__z = ({accum_dtype}(__x) - __m) / sqrt(__v + {node.epsilon})"
        if "_scale" in operands:
            inputs["__s"] = Memlet(f"_scale[{channel}]")
            code += "\n__z = __z * __s"
        if "_bias" in operands:
            inputs["__b"] = Memlet(f"_bias[{channel}]")
            code += "\n__z = __z + __b"
        code += f"\n__y = {_activated('__z', node.activation)}"
        state.add_mapped_tasklet(
            "normalize", params, inputs, code, {"__y": Memlet(f"_y[{index}]")}, external_edges=True
        )
        # Normalize before updating aliased running inputs (inference may return their values as saved statistics).
        state = sdfg.add_state_after(state, "save_statistics")
        inputs = {"__m": Memlet(f"{mean}[__c]"), "__v": Memlet(f"{variance}[__c]")}
        outputs, code = {}, []
        for conn, expression in (("_saved_mean", "__m"), ("_saved_invstd", f"1 / sqrt(__v + {node.epsilon})")):
            if conn in operands:
                tasklet_conn = "__" + conn.lstrip("_")
                outputs[tasklet_conn] = Memlet(f"{conn}[__c]")
                code.append(f"{tasklet_conn} = {expression}")
        updates = (("_out_mean", "_mean", "__m"), ("_out_var", "_var", f"__v * ({count}) / ({count} - 1)"))
        for out, source, value in updates:
            if out in operands:
                old_conn = "__old" + source
                out_conn = "__" + out.lstrip("_")
                inputs[old_conn] = Memlet(f"{source}[__c]")
                outputs[out_conn] = Memlet(f"{out}[__c]")
                expr = old_conn
                if node.training:
                    expr = f"(1 - {node.momentum}) * {old_conn} + {node.momentum} * ({value})"
                code.append(f"{out_conn} = {expr}")
        if outputs:
            state.add_mapped_tasklet(
                "save", {"__c": f"0:{channels}"}, inputs, "\n".join(code), outputs, external_edges=True
            )
        return sdfg


def _miopen_geometry(desc):
    shape, strides = list(desc.shape), list(desc.strides)
    while len(shape) < 4:
        shape.append(1)
        strides.append(1)
    return shape, strides


@library.register_expansion(BatchNormalization, "MIOpen")
class ExpandBatchNormalizationMIOpen(ExpandTransformation):
    """MIOpen forward call, with a cached fusion plan for batch normalization plus activation."""

    environments = [env.miopen.MIOpen]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg):
        operands = node.validate(parent_sdfg, parent_state)
        if any(d.storage != dtypes.StorageType.GPU_Global for d in operands.values()):
            raise ValueError("MIOpen batch normalization requires GPU_Global operands")
        if "_scale" not in operands or "_bias" not in operands:
            # Supply optional affine inputs using the pure expansion, which has identical semantics.
            return ExpandBatchNormalizationPure.expansion(node, parent_state, parent_sdfg)
        x, y = operands["_x"], operands["_y"]
        if x.dtype not in _MIOPEN_DTYPES:
            return ExpandBatchNormalizationPure.expansion(node, parent_state, parent_sdfg)
        parameter_dtype = dtypes.float32
        if any(d.dtype != parameter_dtype for c, d in operands.items() if c not in ("_x", "_y")):
            return ExpandBatchNormalizationPure.expansion(node, parent_state, parent_sdfg)
        if any(symbolic.equal(d.strides[0], 1) is False for c, d in operands.items() if c not in ("_x", "_y")):
            return ExpandBatchNormalizationPure.expansion(node, parent_state, parent_sdfg)
        shape, strides = _miopen_geometry(x)
        yshape, ystrides = _miopen_geometry(y)
        if len(shape) > 5:
            return ExpandBatchNormalizationPure.expansion(node, parent_state, parent_sdfg)
        from .convolution import _new_plan_field

        field = "bn_" + _new_plan_field()
        outputs = set(operands) & {"_y", "_saved_mean", "_saved_invstd", "_out_mean", "_out_var"}

        def ptr(conn):
            return conn if conn in operands else "nullptr"

        def mutable(conn):
            # Legacy MIOpen APIs take void* even for read-only affine parameters and inference statistics.
            return f"const_cast<void*>(static_cast<const void*>({conn}))"

        # Running output buffers have been initialized by the ATen wrapper, including functional outputs.
        if node.training:
            call = (
                "miopenBatchNormalizationForwardTraining(__h, miopenBNSpatial, &__alpha, &__beta, __plan.input, _x, "
                f"__plan.output, _y, __plan.parameters, {mutable('_scale')}, {mutable('_bias')}, {node.momentum}, "
                f"{ptr('_out_mean')}, {ptr('_out_var')}, {node.epsilon}, {ptr('_saved_mean')}, {ptr('_saved_invstd')})"
            )
            fusion_args = (
                "miopenSetOpArgsBatchNormForward(__plan.fusion_args, __plan.bn_op, &__alpha, &__beta, "
                f"_scale, _bias, {ptr('_saved_mean')}, {ptr('_saved_invstd')}, {ptr('_out_mean')}, "
                f"{ptr('_out_var')}, {node.momentum}, {node.epsilon})"
            )
        else:
            call = (
                "miopenBatchNormalizationForwardInference(__h, miopenBNSpatial, &__alpha, &__beta, __plan.input, _x, "
                f"__plan.output, _y, __plan.parameters, {mutable('_scale')}, {mutable('_bias')}, "
                f"{mutable('_mean')}, {mutable('_var')}, {node.epsilon})"
            )
            fusion_args = (
                "miopenSetOpArgsBatchNormInference(__plan.fusion_args, __plan.bn_op, &__alpha, &__beta, "
                f"_scale, _bias, _mean, _var, {node.epsilon})"
            )
        # Native GPU inference can return running statistics; compute those through the pure implementation.
        if not node.training and outputs - {"_y"}:
            return ExpandBatchNormalizationPure.expansion(node, parent_state, parent_sdfg)
        setup = ""
        if node.activation != "none":
            setup = (
                f"__plan.SetupFusion(__h, {'true' if node.training else 'false'}, "
                f"{'true' if '_out_mean' in operands or '_out_var' in operands else 'false'});"
            )
        code = env.miopen.MIOpen.handle_setup_code(node) + f"""
    auto &__plan = __state->{field};
    auto &__h = __dace_miopen_handle;
    if (__plan.Configure({{{_c_list(shape + strides + ystrides)}}})) {{
        int __dims[] = {{{_c_list(shape)}}}, __strides[] = {{{_c_list(strides)}}};
        int __ydims[] = {{{_c_list(yshape)}}}, __ystrides[] = {{{_c_list(ystrides)}}};
        dace::ml::CheckMiopenError(miopenSetTensorDescriptor(__plan.input, {_MIOPEN_DTYPES[x.dtype]},
            {len(shape)}, __dims, __strides));
        dace::ml::CheckMiopenError(miopenSetTensorDescriptor(__plan.output, {_MIOPEN_DTYPES[y.dtype]},
            {len(shape)}, __ydims, __ystrides));
        dace::ml::CheckMiopenError(miopenDeriveBNTensorDescriptor(__plan.parameters, __plan.input, miopenBNSpatial));
        {setup}
    }}
    float __alpha = 1.0f, __beta = 0.0f;
"""
        separate = f"dace::ml::CheckMiopenError({call});"
        if node.activation == "none":
            code += separate
        else:
            code += f"""
    if (__plan.fused) {{
        dace::ml::CheckMiopenError({fusion_args});
        dace::ml::CheckMiopenError(miopenSetOpArgsActivForward(__plan.fusion_args, __plan.activation_op,
            &__alpha, &__beta, 0.0, 0.0, 0.0));
        auto __status = miopenExecuteFusionPlan(__h, __plan.fusion, __plan.input, _x,
            __plan.output, _y, __plan.fusion_args);
        if (__status == miopenStatusNotImplemented) __plan.fused = false; else dace::ml::CheckMiopenError(__status);
    }}
    if (!__plan.fused) {{
        {separate}
        dace::ml::CheckMiopenError(miopenActivationForward(__h, __plan.activation, &__alpha, __plan.output, _y,
            &__beta, __plan.output, _y));
    }}
"""
        return nodes.Tasklet(
            node.name + "_miopen",
            {conn: dtypes.pointer(desc.dtype) for conn, desc in operands.items() if conn not in outputs},
            {conn: dtypes.pointer(operands[conn].dtype) for conn in outputs},
            code,
            language=dtypes.Language.CPP,
            state_fields=[f"dace::ml::MiopenBatchNormalizationPlan {field};"],
        )
