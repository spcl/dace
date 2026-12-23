# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Regression tests for runtime/lowering corner cases of the TorchDynamo frontend."""

import pytest

pytest.importorskip("torch", reason="PyTorch not installed. Please install with: pip install dace[ml]")

import torch  # noqa: E402

from dace.config import set_temporary  # noqa: E402
from dace.frontend.ml.torch.dynamo import DaceBackend  # noqa: E402


@pytest.mark.torch
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("layout", ["broadcast", "transpose", "offset", "empty", "scalar"])
def test_input_layout(backend, dynamic, layout):
    def add_one(x):
        return x + 1

    storage = torch.arange(24, dtype=torch.float32)
    examples = {
        "broadcast": storage.as_strided((4, 3), (0, 1)),
        "transpose": storage.reshape(4, 6).T,
        "offset": storage.reshape(4, 6)[1:, 1::2],
        "empty": storage[:0].reshape(0, 3),
        "scalar": storage[5],
    }
    x = examples[layout]
    compiled = torch.compile(add_one, backend=backend, dynamic=dynamic, fullgraph=True)
    torch.testing.assert_close(compiled(x), add_one(x))


@pytest.mark.torch
def test_bool_fill_constant(backend):
    """zeros_like of a bool scalar is constant-propagated; the numpy bool must unparse as a Python/C++ literal."""

    def f(x):
        return torch.zeros_like(x.sum() > 0) | (x.sum() > 1)

    compiled = torch.compile(f, backend=backend, dynamic=True)
    with torch.no_grad():
        for x in (torch.randn(4, 6), torch.ones(5, 7)):
            assert bool(compiled(x)) == bool(f(x))
    assert backend.compile_count == 1


@pytest.mark.torch
def test_rank0_inputs_and_outputs(backend):

    def f(x, s):
        return x * s, (x * s).sum()

    compiled = torch.compile(f, backend=backend, dynamic=True)
    with torch.no_grad():
        for x in (torch.randn(4, 6), torch.randn(5, 7)):
            out = compiled(x, torch.tensor(2.5))
            ref = f(x, torch.tensor(2.5))
            torch.testing.assert_close(out[0], ref[0])
            torch.testing.assert_close(out[1], ref[1])
    assert backend.compile_count == 1


@pytest.mark.torch
def test_name_cache_distinguishes_static_specializations(tmp_path):
    def f(x):
        return x.sin() + 4

    def run(rows):
        torch._dynamo.reset()
        backend = DaceBackend()
        compiled = torch.compile(f, backend=backend, dynamic=False, fullgraph=True)
        x = torch.ones(rows, 4)
        torch.testing.assert_close(compiled(x), f(x))
        return backend.last_sdfg

    with (
        set_temporary("cache", value="name"),
        set_temporary("compiler", "use_cache", value=True),
        set_temporary("default_build_folder", value=str(tmp_path)),
    ):
        small = run(3)
        large = run(5)
        assert small.name == large.name
        assert small.build_folder != large.build_folder
        assert run(3).build_folder == small.build_folder


@pytest.mark.torch
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an accelerator")
def test_torch_stream_producer_and_backward(backend):
    def f(x):
        return x[:, 1::2].sin()

    device = torch.device("cuda")
    stream = torch.cuda.Stream(device=device)
    compiled = torch.compile(f, backend=backend, dynamic=True, fullgraph=True)
    with torch.cuda.stream(stream):
        x = torch.arange(30, dtype=torch.float32, device=device).reshape(5, 6).requires_grad_()
        y = compiled(x)
        y.sum().backward()
        output, grad = y.clone(), x.grad.clone()
        done = stream.record_event()
    done.synchronize()
    ref = torch.arange(30, dtype=torch.float32, device=device).reshape(5, 6).requires_grad_()
    want = f(ref)
    want.sum().backward()
    torch.testing.assert_close(output, want)
    torch.testing.assert_close(grad, ref.grad)


if __name__ == "__main__":
    for test in (test_bool_fill_constant, test_rank0_inputs_and_outputs):
        torch._dynamo.reset()
        test(DaceBackend())
        print(test.__name__, "ok")
