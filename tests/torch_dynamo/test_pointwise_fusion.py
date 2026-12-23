# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU pointwise chains can fuse without executing a GPU program."""

import copy

import numpy as np
import pytest

pytest.importorskip("torch")

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import dace
from dace.codegen.common import get_gpu_backend
from dace.frontend.ml.torch.dynamo import capture
from dace.sdfg import nodes
from dace.transformation.passes import FullMapFusion


@pytest.mark.torch
@pytest.mark.parametrize("shape", [(1, 3, 4), (1, 3, 1, 4), (1, 1, 1, 1), (3, 4)])
def test_gpu_softplus_fuses_and_preserves_values(shape):
    """Retained singleton GPU map dimensions must not block serial fusion."""
    model = torch.nn.Softplus(beta=1.5, threshold=15)
    with FakeTensorMode():
        example = torch.empty(shape, device="cuda")
        program = capture(model, example, dynamic=False)
    result = program.import_graph("gpu_softplus_fusion")
    sdfg = result.sdfg
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert len(maps) == 6
    assert all(n.schedule == dace.ScheduleType.GPU_Device for n in maps)

    FullMapFusion(strict_dataflow=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert sum(isinstance(n, nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive()) == 1

    # Run the fused dataflow on the CPU to check values without requiring a GPU.
    cpu = copy.deepcopy(sdfg)
    for graph in cpu.all_sdfgs_recursive():
        for desc in graph.arrays.values():
            if desc.storage == dace.StorageType.GPU_Global:
                desc.storage = dace.StorageType.Default
        for node, _ in graph.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry):
                node.schedule = dace.ScheduleType.Default
    cpu.validate()
    compiled = cpu.compile()
    value = torch.linspace(-25, 25, int(np.prod(shape))).reshape(shape)
    actual = np.empty(shape, dtype=np.float32)
    compiled(**{result.inputs[0].name: value.numpy().copy(), result.outputs[0].name: actual})
    torch.testing.assert_close(torch.from_numpy(actual), model(value), rtol=1e-5, atol=1e-7)

    # The GPU graph should generate a single kernel for the entire expression.
    with dace.config.set_temporary("compiler", "cuda", "backend", value="hip"):
        get_gpu_backend.cache_clear()
        try:
            code = "\n".join(c.clean_code for c in sdfg.generate_code())
        finally:
            get_gpu_backend.cache_clear()
    assert code.count("__global__ void") == 1
