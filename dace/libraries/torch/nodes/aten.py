# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
ATen operators as DaCe library nodes.

The TorchDynamo frontend turns every ATen operator that it does not lower itself (views, pointwise maps, reductions,
...) into one :class:`ATenOp`: the tensor operands are input connectors named after the operator schema (``input``,
``weight``, ...; ``<name>_<i>`` for tensor lists), the results are output connectors ``output`` (``output_<i>`` for
tuples), and the remaining arguments are kept in :attr:`ATenOp.arguments`. An operator without a registered expansion
stays in the SDFG and fails only when the SDFG is expanded, naming the operator. Implementations are added per
operator by subclassing (see :class:`Convolution`) and registering expansions with
:func:`dace.library.register_expansion`; operators implemented by :mod:`dace.libraries.ml` use :func:`delegate`, which
gives the ATen node the implementations of the ``ml`` node (``pure``, ``cuDNN``, ``MIOpen``, ...).

This module does not import torch, so SDFGs containing these nodes load and expand without it.
"""

import copy
from typing import Any

import sympy

from dace import SDFG, SDFGState, library, nodes, properties, symbolic
from dace.libraries import ml
from dace.memlet import Memlet
from dace.transformation import transformation as xf

#: Node class by operator name (``aten.convolution.default``); operators not listed use :class:`ATenOp`
_NODE_CLASSES: dict[str, type["ATenOp"]] = {}


def aten_node(*targets: str):
    """Class decorator: a library node (see :func:`dace.library.node`) that stands for the given ATen operators."""

    def decorator(cls):
        cls = library.node(cls)
        for target in targets:
            _NODE_CLASSES[target] = cls
        return cls

    return decorator


def node_class(target: str) -> type["ATenNode"]:
    """The library node class that stands for an ATen operator name."""
    return _NODE_CLASSES.get(target, ATenOp)


def registered_targets() -> list[str]:
    """ATen operator names with a dedicated library node class."""
    return list(_NODE_CLASSES)


@properties.make_properties
class ATenNode(nodes.LibraryNode):
    """
    Base class of the ATen library nodes (see the module documentation). Not a library node itself: the library
    registry keys nodes by class, so the generic :class:`ATenOp` and the operator-specific nodes are siblings.
    """

    target = properties.Property(dtype=str, default="", desc="Operator name, e.g. 'aten.convolution.default'")
    arguments = properties.Property(
        dtype=dict,
        default=None,
        allow_none=True,
        to_json=lambda d: d,
        from_json=lambda d, context=None: d,
        desc="Non-tensor arguments by schema name (numbers, booleans, strings, lists; symbolic values as strings)",
    )
    input_tree = properties.Property(dtype=dict, default={}, desc="Schema arguments with connector references")
    result_tree = properties.Property(dtype=dict, default={}, desc="Schema results with connector references")
    expressions = properties.ListProperty(element_type=sympy.Basic, default=[], desc="Symbolic call arguments")
    produced_extents = properties.ListProperty(
        element_type=sympy.Basic, default=[], desc="Runtime-sized tensor extents produced by this operator"
    )
    effects = properties.ListProperty(element_type=str, default=[], desc="Arguments written or other operator effects")

    def __init__(self, name: str, target: str = "", arguments: dict[str, Any] | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self.target = target
        self.arguments = dict(arguments or {})

    @property
    def free_symbols(self) -> set[str]:
        return super().free_symbols | {str(s) for expr in self.expressions for s in expr.free_symbols}

    @property
    def resolved_arguments(self) -> dict[str, Any]:
        """Non-tensor arguments for existing expansions."""
        return {name: self._resolve(value) for name, value in self.arguments.items()}

    def _resolve(self, value: Any) -> Any:
        if isinstance(value, dict) and "expression" in value:
            return self.expressions[value["expression"]]
        if isinstance(value, list):
            return [self._resolve(v) for v in value]
        return value

    def has_side_effects(self, sdfg) -> bool:
        return bool(self.effects) or super().has_side_effects(sdfg)

    def expand(self, *args, **kwargs) -> str:
        if not type(self).implementations or self.produced_extents:
            raise NotImplementedError(
                f"No DaCe implementation is registered for the ATen operator {self.target} (library node "
                f"{type(self).__name__} '{self.name}'). Register an expansion with dace.library.register_expansion "
                "or decompose the operator (extra_decompositions)."
            )
        return super().expand(*args, **kwargs)


@library.node
class ATenOp(ATenNode):
    """A call of an ATen operator that has no dedicated node class (see the module documentation)."""

    implementations = {}
    default_implementation = None


# ---------------------------------------------------------------------------------------------- expansion helpers
def as_symbolic(value: Any) -> Any:
    """Parses the strings in an argument value (recursively) as symbolic expressions."""
    if isinstance(value, str):
        return symbolic.pystr_to_symbolic(value)
    if isinstance(value, (list, tuple)):
        return [as_symbolic(v) for v in value]
    return value


def int_list(value: Any, length: int) -> list[int]:
    """Normalizes an ``int`` or ``List[int]`` argument (e.g. ``stride``) to a list of ``length`` integers."""
    value = as_symbolic(value)
    if not isinstance(value, (list, tuple)):
        value = [value]
    value = [int(v) for v in value]
    return value * length if len(value) == 1 and length > 1 else value


def expansion_sdfg(node: ATenNode, parent_state: SDFGState, parent_sdfg: SDFG) -> tuple[SDFG, SDFGState]:
    """
    An SDFG for an expansion of ``node`` with one array per connector, named after the connector and shaped like the
    memlet connected to it (strides and storage of the connected container).
    """
    sdfg = SDFG(node.name + "_expansion")
    state = sdfg.add_state()
    for edge in parent_state.in_edges(node):
        _add_connector_array(sdfg, parent_sdfg, edge.dst_conn, edge.data, edge.data.src_subset)
    for edge in parent_state.out_edges(node):
        _add_connector_array(sdfg, parent_sdfg, edge.src_conn, edge.data, edge.data.dst_subset)
    return sdfg, state


def _add_connector_array(sdfg: SDFG, parent_sdfg: SDFG, name: str, memlet: Memlet, subset) -> None:
    desc = parent_sdfg.arrays[memlet.data]
    subset = copy.deepcopy(subset)
    if subset.dims() == len(desc.shape):
        strides = list(desc.strides)
    else:  # The memlet addresses a slice of lower rank: keep the strides of the remaining dimensions
        kept = subset.squeeze()
        strides = [s for i, s in enumerate(desc.strides) if i in kept]
    sdfg.add_array(name, subset.size(), desc.dtype, strides=strides, storage=desc.storage)


def connect(state: SDFGState, libnode: nodes.LibraryNode, inputs: dict[str, str], outputs: dict[str, str]) -> None:
    """
    Adds ``libnode`` to ``state`` and connects it to the arrays named in ``inputs``/``outputs`` (array name ->
    connector name); arrays that do not exist in the SDFG (optional operands) are skipped.
    """
    state.add_node(libnode)
    arrays = state.sdfg.arrays
    for array, conn in inputs.items():
        if array in arrays:
            libnode.add_in_connector(conn)
            state.add_edge(state.add_read(array), None, libnode, conn, Memlet.from_array(array, arrays[array]))
    for array, conn in outputs.items():
        if array in arrays:
            libnode.add_out_connector(conn)
            state.add_edge(libnode, conn, state.add_write(array), None, Memlet.from_array(array, arrays[array]))


def delegate(aten_class: type[ATenNode], ml_class: type[nodes.LibraryNode]):
    """
    Decorator for the builder of an ATen node that delegates to a node of :mod:`dace.libraries.ml`: registers one
    expansion of ``aten_class`` per implementation of ``ml_class`` (``pure``, ``cuDNN``, ``MIOpen``, ...), each of which
    builds the nested SDFG with the decorated ``build(node, sdfg, state) -> list[LibraryNode]`` and sets its
    implementation on the returned nodes that have it. The implementation chosen for the ATen node (by hand or by
    ``set_fast_implementations``) therefore reaches the ``ml`` node; the default is the default of ``ml_class``.
    """

    def decorator(build):
        for implementation in ml_class.implementations:
            _register_delegation(aten_class, ml_class, implementation, build)
        aten_class.default_implementation = ml_class.default_implementation
        return build

    return decorator


def _register_delegation(aten_class, ml_class, implementation: str, build) -> None:
    class Expand(xf.ExpandTransformation):
        environments = []

        @staticmethod
        def expansion(node: ATenNode, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
            sdfg, state = expansion_sdfg(node, parent_state, parent_sdfg)
            for libnode in build(node, sdfg, state):
                if implementation in type(libnode).implementations:
                    libnode.implementation = implementation
            return sdfg

    Expand.__name__ = Expand.__qualname__ = f"Expand{aten_class.__name__}{implementation.replace(' ', '')}"
    Expand.__doc__ = f"Delegates to :class:`dace.libraries.ml.{ml_class.__name__}` ({implementation})."
    library.register_expansion(aten_class, implementation)(Expand)


# ---------------------------------------------------------------------------------------------- convolution
@aten_node("aten.convolution.default", "aten._convolution.default")
class Convolution(ATenNode):
    """
    ``aten.convolution(input, weight, bias?, stride, padding, dilation, transposed, output_padding, groups)``.

    Connectors ``input``, ``weight``, optional ``bias`` and ``output``; the remaining arguments are in
    :attr:`~ATenNode.arguments`. Implementations are those of :class:`dace.libraries.ml.Convolution`, including the
    fused :attr:`activation` (set by :class:`dace.libraries.ml.FuseConvolutionActivation`).
    """

    implementations = {}
    default_implementation = "pure"

    activation = properties.Property(
        dtype=str, default="none", choices=ml.ACTIVATIONS, desc="Activation fused into the convolution"
    )


@delegate(Convolution, ml.Convolution)
def _build_convolution(node: Convolution, sdfg: SDFG, state: SDFGState) -> list[nodes.LibraryNode]:
    args = node.resolved_arguments
    nd = len(sdfg.arrays["weight"].shape) - 2
    conv = ml.Convolution(
        node.name,
        strides=int_list(args.get("stride", 1), nd),
        pads=int_list(args.get("padding", 0), nd),
        dilations=int_list(args.get("dilation", 1), nd),
        output_padding=int_list(args.get("output_padding", 0), nd),
        groups=int(as_symbolic(args.get("groups", 1))),
        transposed=bool(args.get("transposed", False)),
        activation=node.activation,
    )
    connect(state, conv, {"input": "_x", "weight": "_w", "bias": "_b"}, {"output": "_y"})
    return [conv]


ml.FuseConvolutionActivation.fusable.add(Convolution)


# ---------------------------------------------------------------------------------------------- batch normalization
@aten_node(
    "aten.batch_norm.default",
    "aten.miopen_batch_norm.default",
    "aten.cudnn_batch_norm.default",
    "aten.native_batch_norm.default",
    "aten._native_batch_norm_legit.default",
    "aten._native_batch_norm_legit.no_stats",
    "aten._native_batch_norm_legit_no_training.default",
    "aten._native_batch_norm_legit_functional.default",
)
class BatchNormalization(ATenNode):
    """ATen batch-norm variants, all delegated to :class:`dace.libraries.ml.BatchNormalization`.

    Tuple outputs follow each operator's schema: normalized data, saved mean/inverse standard deviation, and
    (functional variant) updated running statistics. MIOpen and cuDNN inference return empty saved tensors;
    native GPU inference returns the running mean and inverse standard deviation.
    """

    implementations = {}
    default_implementation = "pure"
    activation = properties.Property(
        dtype=str, default="none", choices=ml.ACTIVATIONS, desc="Activation after batch norm"
    )


@delegate(BatchNormalization, ml.BatchNormalization)
def _build_batch_normalization(node, sdfg, state):
    args = node.resolved_arguments
    training = bool(args.get("training", False))
    bn = ml.BatchNormalization(
        node.name,
        training=training,
        epsilon=float(args.get("eps", args.get("epsilon", 1e-5))),
        momentum=float(args.get("momentum", args.get("exponential_average_factor", 0.1))),
        activation=node.activation,
    )
    # Empty inference saved tensors and cuDNN's empty reserve-space tensor need no writes.
    outputs = {"output" if "output" in sdfg.arrays else "output_0": "_y"}
    for i, conn in ((1, "_saved_mean"), (2, "_saved_invstd")):
        name = f"output_{i}"
        if name in sdfg.arrays and symbolic.equal(sdfg.arrays[name].shape[0], 0) is not True:
            outputs[name] = conn
    if node.target == "aten.cudnn_batch_norm.default" and training:
        raise NotImplementedError("cuDNN training batch norm requires an opaque reserve space for its backward")
    functional = node.target == "aten._native_batch_norm_legit_functional.default"
    for source, out, conn in (("running_mean", "output_3", "_out_mean"), ("running_var", "output_4", "_out_var")):
        if functional and out in sdfg.arrays:
            outputs[out] = conn
            if source in sdfg.arrays:
                # MIOpen updates the output statistics in place, so initialize functional outputs from their inputs.
                state.add_nedge(
                    state.add_read(source), state.add_write(out), Memlet.from_array(source, sdfg.arrays[source])
                )
        elif not functional and training and source in sdfg.arrays:
            outputs[source] = conn
    if functional:
        state = sdfg.add_state_after(state, "batch_norm")
    connect(
        state,
        bn,
        {"input": "_x", "weight": "_scale", "bias": "_bias", "running_mean": "_mean", "running_var": "_var"},
        outputs,
    )
    return [bn]


@aten_node()
class ConvolutionBatchNormalization(ATenNode):
    """Inference convolution + batch norm (+ activation), produced by the shared fusion transformation."""

    implementations = {}
    default_implementation = "pure"
    activation = properties.Property(
        dtype=str, default="none", choices=ml.ACTIVATIONS, desc="Activation after batch norm"
    )


@delegate(ConvolutionBatchNormalization, ml.ConvolutionBatchNormalization)
def _build_convolution_batch_normalization(node, sdfg, state):
    args = node.resolved_arguments
    nd = len(sdfg.arrays["weight"].shape) - 2
    conv = ml.ConvolutionBatchNormalization(
        node.name,
        strides=int_list(args.get("stride", 1), nd),
        pads=int_list(args.get("padding", 0), nd),
        dilations=int_list(args.get("dilation", 1), nd),
        output_padding=int_list(args.get("output_padding", 0), nd),
        groups=int(as_symbolic(args.get("groups", 1))),
        transposed=bool(args.get("transposed", False)),
        activation=node.activation,
    )
    conv.epsilon = float(args["bn_epsilon"])
    connect(
        state,
        conv,
        {
            "input": "_x",
            "weight": "_w",
            "bias": "_b",
            "bn_scale": "_bn_scale",
            "bn_bias": "_bn_bias",
            "bn_mean": "_bn_mean",
            "bn_var": "_bn_var",
        },
        {"output": "_y"},
    )
    return [conv]


ml.FuseConvolutionActivation.fusable.update({BatchNormalization, ConvolutionBatchNormalization})


# ---------------------------------------------------------------------------------------------- dropout
@aten_node("aten.native_dropout.default")
class NativeDropout(ATenNode):
    """
    ``aten.native_dropout(input, p, train) -> (output, mask)``.

    Connectors ``input``, ``output_0`` (the output) and ``output_1`` (the mask; absent when unused). The random
    numbers come from a counter-based generator keyed by :attr:`seed` (a symbol lets every call draw a fresh stream)
    and :attr:`offset` (distinct per node of a program). Implementations are those of
    :class:`dace.libraries.ml.Dropout`; with ``train=False`` the input is copied and the mask set.
    """

    implementations = {}
    default_implementation = "pure"

    seed = properties.SymbolicProperty(default=0, desc="Seed (key) of the random stream")
    offset = properties.SymbolicProperty(default=0, desc="Offset of this node in the random stream")

    def has_side_effects(self, sdfg) -> bool:
        # The seed and offset make the expansion a pure dataflow operation.
        return False


@delegate(NativeDropout, ml.Dropout)
def _build_native_dropout(node: NativeDropout, sdfg: SDFG, state: SDFGState) -> list[nodes.LibraryNode]:
    train = node.resolved_arguments.get("train", True)
    if train is not None and not train:
        desc = sdfg.arrays["input"]
        state.add_nedge(state.add_read("input"), state.add_write("output_0"), Memlet.from_array("input", desc))
        if "output_1" in sdfg.arrays:
            mask = sdfg.arrays["output_1"]
            params = {f"__i{k}": f"0:{s}" for k, s in enumerate(mask.shape)}
            index = ", ".join(params)
            state.add_mapped_tasklet(
                "mask", params, {}, "__out = 1", {"__out": Memlet(f"output_1[{index}]")}, external_edges=True
            )
        return []
    drop = ml.Dropout(node.name)
    drop.p = as_symbolic(node.resolved_arguments.get("p", 0.5))
    drop.seed = node.seed
    drop.offset = node.offset
    connect(state, drop, {"input": "_x"}, {"output_0": "_y", "output_1": "_mask"})
    return [drop]


# ---------------------------------------------------------------------------------------------- pooling
def _pool_params(args: dict, nd: int) -> tuple[list[int], list[int], list[int]]:
    """Normalizes ``kernel_size``, ``stride`` (empty means ``kernel_size``) and ``padding`` to lists of ``nd`` ints."""
    kernel = int_list(args.get("kernel_size", 1), nd)
    stride = args.get("stride", [])
    stride = list(kernel) if not stride else int_list(stride, nd)
    pads = int_list(args.get("padding", 0), nd)
    return kernel, stride, pads


@aten_node(
    "aten.max_pool1d_with_indices.default",
    "aten.max_pool2d_with_indices.default",
    "aten.max_pool3d_with_indices.default",
)
class MaxPoolWithIndices(ATenNode):
    """
    ``aten.max_poolNd_with_indices(self, kernel_size, stride, padding, dilation, ceil_mode) -> (values, indices)``.

    Connector ``self`` (input), ``output_0`` (values) and ``output_1`` (indices; absent when unused). Implementations
    are those of :class:`dace.libraries.ml.MaxPool`.
    """

    implementations = {}
    default_implementation = "pure"


@delegate(MaxPoolWithIndices, ml.MaxPool)
def _build_max_pool(node: MaxPoolWithIndices, sdfg: SDFG, state: SDFGState) -> list[nodes.LibraryNode]:
    args = node.resolved_arguments
    nd = len(sdfg.arrays["self"].shape) - 2
    kernel, stride, pads = _pool_params(args, nd)
    pool = ml.MaxPool(
        node.name,
        kernel_shape=kernel,
        strides=stride,
        pads=pads,
        dilations=int_list(args.get("dilation", 1), nd),
        ceil_mode=bool(args.get("ceil_mode", False)),
    )
    connect(state, pool, {"self": "_x"}, {"output_0": "_y", "output_1": "_indices"})
    return [pool]


@aten_node("aten.avg_pool1d.default", "aten.avg_pool2d.default", "aten.avg_pool3d.default")
class AvgPool(ATenNode):
    """
    ``aten.avg_poolNd(self, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override) -> output``.

    Connector ``self`` (input) and ``output``. Implementations are those of :class:`dace.libraries.ml.AvgPool`.
    """

    implementations = {}
    default_implementation = "pure"


@delegate(AvgPool, ml.AvgPool)
def _build_avg_pool(node: AvgPool, sdfg: SDFG, state: SDFGState) -> list[nodes.LibraryNode]:
    args = node.resolved_arguments
    nd = len(sdfg.arrays["self"].shape) - 2
    kernel, stride, pads = _pool_params(args, nd)
    divisor = args.get("divisor_override", None)
    pool = ml.AvgPool(node.name)
    pool.kernel_shape = kernel
    pool.strides = stride
    pool.pads = pads
    pool.ceil_mode = bool(args.get("ceil_mode", False))
    pool.count_include_pad = bool(args.get("count_include_pad", True))
    pool.divisor_override = int(as_symbolic(divisor)) if divisor is not None else 0
    connect(state, pool, {"self": "_x"}, {"output": "_y"})
    return [pool]


# ---------------------------------------------------------------------------------------------- max-pool backward
@aten_node("aten.max_pool2d_with_indices_backward.default", "aten.max_pool3d_with_indices_backward.default")
class MaxPoolWithIndicesBackward(ATenNode):
    """
    ``aten.max_poolNd_with_indices_backward(grad_output, self, kernel_size, stride, padding, dilation, ceil_mode,
    indices) -> grad_input``.

    Connectors ``grad_output``, ``self`` (shape only, unused), ``indices`` and ``output``. Implementations are those
    of :class:`dace.libraries.ml.MaxPoolBackward`.
    """

    implementations = {}
    default_implementation = "pure"


@delegate(MaxPoolWithIndicesBackward, ml.MaxPoolBackward)
def _build_max_pool_backward(node: MaxPoolWithIndicesBackward, sdfg: SDFG, state: SDFGState):
    bwd = ml.MaxPoolBackward(node.name)
    connect(state, bwd, {"grad_output": "_dy", "indices": "_indices"}, {"output": "_dx"})
    return [bwd]


# ---------------------------------------------------------------------------------------------- convolution backward
@aten_node("aten.convolution_backward.default")
class ConvolutionBackward(ATenNode):
    """
    ``aten.convolution_backward(grad_output, input, weight, bias_sizes, stride, padding, dilation, transposed,
    output_padding, groups, output_mask) -> (grad_input, grad_weight, grad_bias)``.

    Connectors ``grad_output``, ``input``, ``weight`` and ``output_0`` (grad_input), ``output_1`` (grad_weight),
    ``output_2`` (grad_bias); each output is absent when the corresponding gradient is not used. Expands to the
    :class:`dace.libraries.ml.ConvolutionBackwardData` and :class:`~dace.libraries.ml.ConvolutionBackwardFilter`
    nodes (whose implementations this node offers) and a ``Reduce`` for the bias, each built only when used.
    """

    implementations = {}
    default_implementation = "pure"


@delegate(ConvolutionBackward, ml.ConvolutionBackwardData)
def _build_convolution_backward(node: ConvolutionBackward, sdfg: SDFG, state: SDFGState) -> list[nodes.LibraryNode]:
    from dace.libraries.standard import Reduce

    args = node.resolved_arguments
    if bool(args.get("transposed", False)):
        raise NotImplementedError("Transposed convolution backward is not implemented")
    arrays = sdfg.arrays
    nd = len(arrays["weight"].shape) - 2
    params = dict(
        strides=int_list(args.get("stride", 1), nd),
        pads=int_list(args.get("padding", 0), nd),
        dilations=int_list(args.get("dilation", 1), nd),
        groups=int(as_symbolic(args.get("groups", 1))),
    )
    built = []
    if "output_0" in arrays:  # grad_input
        built.append(ml.ConvolutionBackwardData(node.name + "_data", **params))
        connect(state, built[-1], {"grad_output": "_dy", "weight": "_w"}, {"output_0": "_dx"})
    if "output_1" in arrays:  # grad_weight
        built.append(ml.ConvolutionBackwardFilter(node.name + "_filter", **params))
        connect(state, built[-1], {"input": "_x", "grad_output": "_dy"}, {"output_1": "_dw"})
    if "output_2" in arrays:  # grad_bias: sum of grad_output over all but the channel dimension
        g_rank = len(arrays["grad_output"].shape)
        built.append(Reduce(node.name + "_bias", "lambda a, b: a + b", tuple([0] + list(range(2, g_rank))), 0))
        connect(state, built[-1], {"grad_output": "_in"}, {"output_2": "_out"})
    return built
