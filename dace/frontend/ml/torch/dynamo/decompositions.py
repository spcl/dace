# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Decomposition table handed to AOTAutograd.

Follows the Inductor strategy: decompose composite ATen operators into a small primitive set (pointwise, reductions,
views, matmul, convolution) that the frontend lowers natively. Operators that DaCe lowers directly (library nodes or
structured maps) are removed from the table so they are not decomposed into less efficient forms.
"""

from collections.abc import Iterable
from contextlib import contextmanager

import torch

aten = torch.ops.aten

#: Composite operators that ``core_aten_decompositions`` leaves intact but we want decomposed into primitives.
EXTRA_DECOMPOSITIONS = [
    "_softmax",
    "_log_softmax",
    "softmax",
    "log_softmax",
    "native_layer_norm",
    "layer_norm",
    "native_group_norm",
    "group_norm",
    "batch_norm",
    "cudnn_batch_norm",
    "gelu",
    "silu",
    "mish",
    "hardtanh",
    "hardswish",
    "hardsigmoid",
    "leaky_relu",
    "elu",
    "celu",
    "selu",
    "softplus",
    "log_sigmoid_forward",
    "log_sigmoid",
    "tril",
    "triu",
    "masked_fill",
    "baddbmm",
    "logsumexp",
    "var_mean",
    "var",
    "std",
    "std_mean",
    "norm",
    "linalg_vector_norm",
    "repeat",
    "roll",
    "stack",
    "expand_as",
    "reshape",
    "flatten",
    "squeeze",
    "unsqueeze",
    "index_select",
    "embedding",
    "nan_to_num",
    "cumsum",
    "_adaptive_avg_pool2d",
    "binary_cross_entropy_with_logits",
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "huber_loss",
    "nll_loss_forward",
    "nll_loss",
    "cross_entropy_loss",
]

#: Operators lowered natively by the frontend (maps or library nodes); removed from the decomposition table.
NATIVE_OPS = [
    "_native_batch_norm_legit_no_training",
    "_native_batch_norm_legit",
    "_native_batch_norm_legit_functional",
    "native_batch_norm",
    "miopen_batch_norm",
    "mm",
    "bmm",
    "addmm",
    "mv",
    "dot",
    "matmul",
    "convolution",
    "native_dropout",
    "native_dropout_backward",
    "_to_copy",
    "clone",
    "cat",
    "clamp",
    "clamp_min",
    "clamp_max",
    "expand",
    "view",
    "_unsafe_view",
    "permute",
    "t",
    "transpose",
    "slice",
    "select",
    "alias",
    "detach",
    "split",
    "split_with_sizes",
    "unbind",
    "narrow",
    "as_strided",
    "index",
    "_unsafe_index",
    "gather",
    "slice_scatter",
    "select_scatter",
    "max_pool2d_with_indices",
    "max_pool1d_with_indices",
    "max_pool3d_with_indices",
    "avg_pool2d",
    "avg_pool1d",
    "avg_pool3d",
    "upsample_nearest1d",
    "upsample_nearest2d",
    "upsample_nearest3d",
    "sum",
    "mean",
    "amax",
    "amin",
    "prod",
    "max",
    "min",
    "argmax",
    "argmin",
    "where",
    "full",
    "full_like",
    "zeros",
    "zeros_like",
    "ones",
    "ones_like",
    "empty",
    "empty_like",
    "new_zeros",
    "new_ones",
    "new_full",
    "new_empty",
    "arange",
    "scalar_tensor",
    "addcmul",
    "addcdiv",
    "lerp",
    "rsub",
    "sigmoid",
    "tanh",
    "relu",
    "flip",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "square",
    "reciprocal",
    "pow",
    "copy",
]


@contextmanager
def preserve_native_upsampling():
    """Keep nearest upsampling intact during inference's post-dispatch tracing.

    PyTorch also registers these decompositions as CompositeImplicitAutograd
    Python kernels. Removing them from the AOT table alone does not preserve
    them. Use the same scoped preservation mechanism as torch.export, restoring
    the dispatcher on exit. Training continues to use the autograd decomposition.
    """
    from torch._export.utils import _special_op_to_preserve_cia
    from torch.export.exported_program import _override_composite_implicit_decomp

    preserved = {
        getattr(getattr(aten, f"upsample_nearest{nd}d"), overload): _special_op_to_preserve_cia
        for nd in (1, 2, 3)
        for overload in ("default", "vec")
    }
    with _override_composite_implicit_decomp(preserved):
        yield


def _resolve_packets(names: Iterable):
    result = []
    for name in names:
        if isinstance(name, str):
            try:
                result.append(getattr(aten, name))
            except (AttributeError, RuntimeError):
                continue
        else:
            result.append(name)
    return result


def _materialize(table) -> dict:
    if hasattr(table, "materialize"):
        return dict(table.materialize())
    return dict(table)


def _packets(ops: Iterable):
    result = set()
    for op in ops:
        if isinstance(op, torch._ops.OpOverloadPacket):
            result.add(op)
        elif isinstance(op, torch._ops.OpOverload):
            result.add(op.overloadpacket)
    return result


def build_decomposition_table(extra: Iterable | None = None, native_ops: Iterable | None = None) -> dict:
    """
    Builds the decomposition table for AOTAutograd.

    :param extra: Additional operators (overloads or packets) to decompose.
    :param native_ops: Additional operators that must not be decomposed (lowered natively by the user/frontend).
    """
    from torch._decomp import core_aten_decompositions, get_decompositions

    table = _materialize(core_aten_decompositions())
    wanted = _resolve_packets(EXTRA_DECOMPOSITIONS) + list(extra or [])
    table.update(get_decompositions(wanted))

    keep_native = _packets(_resolve_packets(NATIVE_OPS)) | _packets(native_ops or [])
    for op in list(table.keys()):
        packet = op.overloadpacket if isinstance(op, torch._ops.OpOverload) else op
        if packet in keep_native:
            del table[op]
    return table
