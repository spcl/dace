# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Generic lowering of ATen operators to library nodes (:mod:`dace.libraries.torch.nodes.aten`).

Every ATen operator without a dedicated lowering becomes a library call: tensor operands are the node's input
connectors (named after the operator schema), the results are output containers shaped like ``node.meta['val']``,
and the remaining arguments are stored on the node. Whether DaCe can implement the operator is decided when the SDFG
is expanded, not while importing the graph.
"""

from collections.abc import Sequence
from typing import Any

import sympy
import torch
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

from dace import dtypes
from dace.frontend.ml.torch.dynamo.context import (
    RANDOM_SEED_SYMBOL,
    ConstValue,
    LoweringContext,
    SymValue,
    TensorValue,
    TupleValue,
    UnsupportedOpError,
    Value,
    sanitize_name,
)
from dace.libraries.torch import nodes as aten_nodes
from dace.memlet import Memlet

from . import register_lowering, resolve

#: Distance (in elements) between the random streams of two random operators of one program
RANDOM_STREAM_STRIDE = 1 << 40


def lower_aten_op(ctx: LoweringContext, node: torch.fx.Node, *args, **kwargs) -> Value:
    """Lowers an ATen operator call to the library node registered for it (``ATenOp`` by default)."""
    schema = node.target._schema
    effects = [a.name for a in schema.arguments if a.alias_info is not None and a.alias_info.is_write]
    if torch.Tag.nondeterministic_seeded in node.target.tags:
        effects.append("random")
    return _lower_call(ctx, node, str(node.target), _bind_arguments(schema, args, kwargs), effects)


@register_lowering(*resolve("higher_order.auto_functionalized", "higher_order.auto_functionalized_v2"))
def lower_functionalized(ctx, node, mutable_op, **kwargs):
    if isinstance(mutable_op, ConstValue):
        mutable_op = mutable_op.value
    if not isinstance(mutable_op, torch._ops.OpOverload):
        raise UnsupportedOpError(node.target, "expected a mutable operator overload")
    target = f"{node.target}:{mutable_op}"
    return _lower_call(ctx, node, target, kwargs, ["functionalized_write"])


def _lower_call(ctx, node, target, bound, effects):
    in_memlets: dict[str, Memlet] = {}
    arguments: dict[str, Any] = {}
    inputs: dict[str, Any] = {}
    expressions = []
    for name, value in bound.items():
        inputs[name] = _argument(ctx, value, sanitize_name(name), in_memlets, expressions)
        if not isinstance(value, TensorValue) and not _is_tensor_sequence(value):
            arguments[name] = inputs[name]

    out_memlets, assignments = {}, []
    result, result_tree = _output(ctx, node, node.meta.get("val"), "output", out_memlets, assignments)
    cls = aten_nodes.node_class(target)
    libnode = cls(sanitize_name(node.name), target=target, arguments=arguments)
    libnode.input_tree = inputs
    libnode.result_tree = {"value": result_tree}
    libnode.expressions = expressions
    libnode.effects = effects
    for symbol in sorted(free_unbacked_symbols(node.meta.get("val")), key=str):
        if not ctx.defines_unbacked(symbol.name) and symbol.name not in {s.name for s, _, _ in assignments}:
            libnode.produced_extents.append(ctx.symtab.get(symbol))
            ctx.opaque_extents.add(symbol.name)
    for conn in in_memlets:
        libnode.add_in_connector(conn)
    for conn in out_memlets:
        libnode.add_out_connector(conn)
    _configure(ctx, libnode)
    ctx.emit_library_call(libnode, in_memlets, out_memlets)
    for symbol, value, dtype in assignments:
        ctx.assign_symbol(symbol, f"{value.name}[0]", dtype)
    return result


def _configure(ctx: LoweringContext, libnode: aten_nodes.ATenOp) -> None:
    """Node-specific settings that are not operator arguments."""
    if isinstance(libnode, aten_nodes.NativeDropout):
        libnode.seed = ctx.symtab.define(RANDOM_SEED_SYMBOL, dtypes.int64)
        libnode.offset = ctx.random_streams * RANDOM_STREAM_STRIDE
        ctx.random_streams += 1


def _bind_arguments(schema, args: Sequence[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """The operator arguments by schema name, with defaults applied."""
    bound: dict[str, Any] = {}
    for i, arg in enumerate(schema.arguments):
        if arg.name in kwargs:
            bound[arg.name] = kwargs[arg.name]
        elif not arg.kwarg_only and i < len(args):
            bound[arg.name] = args[i]
        elif arg.has_default_value():
            bound[arg.name] = arg.default_value
        else:
            bound[arg.name] = None
    return bound


def _output(ctx, node, val, connector, memlets, assignments):
    if isinstance(val, torch.Tensor):
        out = ctx.add_tensor_like(f"t_{node.name}{connector.removeprefix('output')}", val)
        memlets[connector] = out.memlet()
        return out, {"tensor": connector}
    if isinstance(val, (tuple, list)):
        items = [_output(ctx, node, v, f"{connector}_{i}", memlets, assignments) for i, v in enumerate(val)]
        return TupleValue([v for v, _ in items]), {type(val).__name__: [leaf for _, leaf in items]}
    if val is None:
        return None, None
    for types, dtype, torch_dtype in (
        ((bool, torch.SymBool), dtypes.bool_, torch.bool),
        ((int, torch.SymInt), dtypes.int64, torch.int64),
        ((float, torch.SymFloat), dtypes.float64, torch.float64),
    ):
        if isinstance(val, types):
            symbol = ctx.unassigned_unbacked(val) or sympy.Symbol(ctx.new_name(f"{node.name}_{connector}_value"))
            out = ctx.add_array(f"t_{node.name}_{connector}", (), torch_dtype)
            memlets[connector] = out.memlet()
            assignments.append((symbol, out, dtype))
            return SymValue(ctx.symtab.define(symbol.name, dtype)), {"scalar": connector}
    raise UnsupportedOpError(node.target, f"the result is a {type(val).__name__}, not a tensor")


def _is_tensor_sequence(value: Any) -> bool:
    if isinstance(value, TupleValue):
        value = value.items
    return isinstance(value, (list, tuple)) and any(isinstance(v, TensorValue) for v in value)


def _argument(ctx, value, connector, memlets, expressions):
    """Encodes a schema argument and adds connectors for its tensor leaves."""
    if isinstance(value, ConstValue):
        value = value.value
    if isinstance(value, TensorValue):
        memlets[connector] = value.memlet()
        return {"tensor": connector}
    if isinstance(value, SymValue):
        value = value.expr
    if isinstance(value, TupleValue):
        value = value.items
    if isinstance(value, (list, tuple)):
        return [_argument(ctx, v, f"{connector}_{i}", memlets, expressions) for i, v in enumerate(value)]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        value = ctx.symtab.to_dace(value)
    if isinstance(value, sympy.Basic):
        if value.is_Integer:
            return int(value)
        if value.is_Float:
            return float(value)
        index = len(expressions)
        expressions.append(value)
        return {"expression": index}
    if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
        return {"type": type(value).__name__, "value": str(value)}
    if isinstance(value, dict):
        return {
            str(k): _argument(ctx, v, f"{connector}_{i}", memlets, expressions)
            for i, (k, v) in enumerate(value.items())
        }
    raise UnsupportedOpError("argument", f"cannot represent {type(value).__name__} for {connector}")
