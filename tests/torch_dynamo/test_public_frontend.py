# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Integration coverage of the public PyTorch frontend."""

import copy
import subprocess
import sys

import pytest
import torch

import dace
import dace.ml


@pytest.mark.torch
def test_public_import_without_optional_formats():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from importlib.machinery import PathFinder
import sys

find_spec = PathFinder.find_spec
def find(cls, fullname, path=None, target=None):
    if fullname.split(".")[0] in {"onnx", "onnxruntime", "onnxsim", "onnxscript"}:
        return None
    return find_spec(fullname, path, target)

PathFinder.find_spec = classmethod(find)
import dace
assert "torch" not in sys.modules
import dace.ml
assert callable(dace.ml.compile) and callable(dace.ml.DaceModule)
assert "onnx" not in sys.modules and "onnxruntime" not in sys.modules
assert "dace.frontend.ml.onnx" not in sys.modules
""",
        ],
        check=True,
    )


class _Trainable(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)
        self.register_buffer("updates", torch.zeros(()))

    def forward(self, x, *, scale=2):
        if self.training:
            self.updates.add_(1)
        return (self.linear(x) * scale, {"updates": self.updates.clone()})


@pytest.mark.torch
def test_public_module_optimizer_and_state():
    module = _Trainable()
    reference = copy.deepcopy(module)
    parameter = module.linear.weight
    compiled = dace.ml.DaceModule(module, fullgraph=True)
    hooks = []
    compiled.append_post_import_hook("import", lambda sdfg: hooks.append(("import", sdfg.name)))
    compiled.append_post_compile_hook("compile", lambda graph: hooks.append(("compile", graph.sdfg.name)))
    optimizer = torch.optim.SGD(compiled.parameters(), lr=0.05)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.05)
    assert list(compiled.parameters())[0] is parameter
    for n in (3, 7):
        x = torch.randn(n, 4)
        a, b = (x.clone().requires_grad_(True) for _ in range(2))
        got, want = compiled(a, scale=3), reference(b, scale=3)
        torch.testing.assert_close(got, want)
        tangent = torch.randn_like(got[0])
        got[0].backward(tangent)
        want[0].backward(tangent)
        torch.testing.assert_close(a.grad, b.grad)
        optimizer.step()
        reference_optimizer.step()
        optimizer.zero_grad()
        reference_optimizer.zero_grad()
        torch.testing.assert_close(module.state_dict(), reference.state_dict())
    assert compiled._dace_backend.compile_count == 2
    assert [stage for stage, _ in hooks] == ["import", "compile", "import", "compile"]
    assert hooks[0][1] == hooks[1][1] and hooks[2][1] == hooks[3][1]
    torch.testing.assert_close(compiled.eval()(x), reference.eval()(x))


@pytest.mark.torch
def test_module_decorator_selective_gradients():
    @dace.ml.module(inputs_to_skip=["x"], fullgraph=True)
    class Model(torch.nn.Module):
        def __init__(self, bias):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(bias))

        def forward(self, x):
            return x + self.bias

    x = torch.ones(5, requires_grad=True)
    model = Model(2.0)
    model(x=x).sum().backward()
    assert x.grad is None
    torch.testing.assert_close(model.model.bias.grad, torch.tensor(5.0))


@pytest.mark.torch
def test_keyword_only_descriptors():
    def f(*, x, bias):
        return x + bias

    n = dace.symbol("N")
    compiled = dace.ml.compile(f, x=dace.float32[n, 4], bias=dace.float32[4])
    x, bias = torch.randn(5, 4), torch.randn(4)
    torch.testing.assert_close(compiled(bias=bias, x=x), f(x=x, bias=bias))


@pytest.mark.torch
def test_conditional_training_uses_aot_backward():
    class Branch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, dtype=torch.double))

        def forward(self, x):
            y = x * self.weight
            return torch.cond(x.sum() > 0, lambda z: z.sin(), lambda z: z.square(), (y,))

    model = Branch()
    reference = copy.deepcopy(model)
    compiled = dace.ml.compile(model, fullgraph=True)
    for sign in (-1, 1):
        x = torch.full((3, 4), sign, dtype=torch.double, requires_grad=True)
        ref = x.detach().clone().requires_grad_()
        got, want = compiled(x), reference(ref)
        torch.testing.assert_close(got, want)
        tangent = torch.randn_like(got)
        got.backward(tangent)
        want.backward(tangent)
        torch.testing.assert_close(x.grad, ref.grad)
        torch.testing.assert_close(model.weight.grad, reference.weight.grad)
    assert compiled._dace_backend.compile_count == 2


@pytest.mark.torch
def test_exported_program_round_trip(tmp_path):
    model = _Trainable().eval()
    x = torch.randn(3, 4)
    batch = torch.export.Dim("batch", min=2, max=7)
    exported = torch.export.export(model, (x,), dynamic_shapes={"x": {0: batch}})
    path = tmp_path / "program.pt2"
    torch.export.save(exported, path)
    compiled = dace.ml.compile(torch.export.load(path), fullgraph=True)
    for n in (2, 7):
        x = torch.randn(n, 4)
        torch.testing.assert_close(compiled(x), model(x))
    assert dace.ml.sdfg_of(compiled) is not None
    with pytest.raises(RuntimeError, match="<= 7"):
        compiled(torch.randn(8, 4))
