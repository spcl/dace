# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Inventory ATen overloads and check representative PyTorch calls."""

import collections
import json

import torch

from dace import SDFG
from dace.frontend.ml.torch.dynamo import DaceBackend, capture


def sample_inputs():
    for dtype in (torch.float32, torch.float64):
        x = torch.randn(3, 4, dtype=dtype).T
        y = torch.randn(3, dtype=dtype)
        yield torch.ops.aten.add.Tensor, (x, y)
        yield torch.ops.aten.sin.default, (x,)
        yield torch.ops.aten.sum.dim_IntList, (x, [0])
        yield torch.ops.aten.mm.default, (x, x.T)
        yield torch.ops.aten.sigmoid_backward.default, (x, x.sigmoid())
        yield torch.ops.aten.nonzero.default, (x,)
        yield torch.ops.aten.rand_like.default, (x,)


def check_sample(op, inputs):
    def fn(*args):
        return op(*args)

    torch._dynamo.reset()
    stage = "capture"
    with torch.no_grad(), torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        try:
            program = capture(fn, *inputs)
            stage = "import"
            sdfg = SDFG.from_json(program.import_graph("operator_sample").sdfg.to_json())
            sdfg.validate()
            sdfg.simplify()
            stage = "execution"
            backend = DaceBackend()
            compiled = torch.compile(fn, backend=backend, fullgraph=True)
            torch.manual_seed(0)
            expected = fn(*inputs)
            torch.manual_seed(0)
            actual = compiled(*inputs)
            torch.testing.assert_close(actual, expected)
        except Exception as error:
            detail = getattr(error, "inner_exception", error)
            return {"operator": str(op), "failed_stage": stage, "reason": str(detail).splitlines()[0]}
    return {"operator": str(op), "native_graphs": backend.compile_count, "torch_partitions": backend.torch_partitions}


def main():
    schemas = sorted(
        f"{schema.name}.{schema.overload_name or 'default'}"
        for schema in torch._C._jit_get_all_schemas()
        if schema.name.startswith("aten::")
    )
    results = [check_sample(op, args) for op, args in sample_inputs()]
    print(
        json.dumps(
            {
                "pytorch_version": torch.__version__,
                "schemas": schemas,
                "sample_count": len(results),
                "stages": collections.Counter(result.get("failed_stage", "passed") for result in results),
                "results": results,
            },
            indent=2,
        )
    )
    return any("failed_stage" in result for result in results)


if __name__ == "__main__":
    raise SystemExit(main())
