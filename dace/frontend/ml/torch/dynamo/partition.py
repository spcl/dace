# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Split functional ATen graphs at operators that need the PyTorch dispatcher."""

from torch._functorch.aot_autograd import make_boxed_func
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.fx.passes.split_module import split_module


def compile_partitions(gm, opaque, compile_region, events):
    partitions = {}
    dispatcher = {}
    dynamic_results = set()
    partition = -1
    previous = None
    for node in gm.graph.nodes:
        if node.op in {"placeholder", "output", "get_attr"}:
            continue
        schema = getattr(node.target, "_schema", None)
        aliases_data = schema is not None and (
            any(arg.alias_info is not None and arg.alias_info.is_write for arg in schema.arguments)
            or any(result.alias_info is not None for result in schema.returns)
        )
        uses_dynamic_result = bool(free_unbacked_symbols(node.meta.get("val"))) or any(
            source in dynamic_results for source in node.all_input_nodes
        )
        structured_input = any(
            isinstance(source.meta.get("val"), (list, tuple, dict)) for source in node.all_input_nodes
        )
        eager = node.name in opaque or aliases_data or uses_dynamic_result or structured_input
        if uses_dynamic_result:
            dynamic_results.add(node)
        if eager != previous:
            partition += 1
            previous = eager
        partitions[node] = partition
        if eager:
            dispatcher.setdefault(partition, []).append(str(node.target))

    split = split_module(gm, gm, partitions.__getitem__, keep_original_order=True, keep_original_node_name=True)
    for node in split.graph.nodes:
        if node.op != "call_module":
            continue
        region_id = int(node.target.rsplit("_", 1)[-1])
        if region_id in dispatcher:
            events.append(tuple(dispatcher[region_id]))
            continue
        region = split.get_submodule(node.target)
        inputs = [n.meta["val"] for n in region.graph.nodes if n.op == "placeholder"]
        output = next(n for n in region.graph.nodes if n.op == "output").args[0]
        region.forward = _region_call(compile_region(region, inputs, region_id), output)
    return make_boxed_func(split.forward)


def _region_call(compiled, output):
    if isinstance(output, tuple):
        return lambda *xs: tuple(compiled(*xs))
    if isinstance(output, list):
        return compiled
    return lambda *xs: compiled(*xs)[0]
