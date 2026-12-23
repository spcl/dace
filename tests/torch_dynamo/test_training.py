# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Training through torch.compile: AOTAutograd's training graphs are compiled with DaCe, either jointly (one SDFG with a
forward and a backward phase) or as separate forward and backward SDFGs.
"""

import pytest

pytest.importorskip("torch", reason="PyTorch not installed. Please install with: pip install dace[ml]")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from dace.frontend.ml.torch.dynamo import DaceBackend  # noqa: E402
from dace.frontend.ml.torch.dynamo.cfg.blocks import ControlFlowBackend  # noqa: E402


@pytest.fixture(params=[True, False], ids=["joint", "separate"])
def backend(request):
    return DaceBackend(joint=request.param)


def _compiles(backend):
    """SDFGs compiled for one training graph."""
    return 1 if backend.options.joint else 2


@pytest.mark.torch
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_static_specializations_backward_order(backend, order):
    compiled = torch.compile(torch.sin, backend=backend, dynamic=False, fullgraph=True)
    inputs = [torch.randn(n, 4, requires_grad=True) for n in (3, 5)]
    outputs = [compiled(x) for x in inputs]
    assert backend.compile_count == 2
    for index in order:
        x, output = inputs[index], outputs[index]
        tangent = torch.randn_like(output)
        torch.testing.assert_close(output, x.sin())
        output.backward(tangent)
        torch.testing.assert_close(x.grad, x.detach().cos() * tangent)
    assert backend.compile_count == 2 * _compiles(backend)


@torch.library.custom_op("dace_test::gradient_square", mutates_args=())
def gradient_square(x: torch.Tensor) -> torch.Tensor:
    return x.square()


@gradient_square.register_fake
def _(x):
    return torch.empty_like(x)


def _square_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _square_backward(ctx, grad):
    return grad * 2 * ctx.saved_tensors[0]


gradient_square.register_autograd(_square_backward, setup_context=_square_setup)


@pytest.mark.torch
def test_cfg_with_custom_gradient_uses_aot():
    def f(x):
        result = x + 1
        for i in range(x.shape[0]):
            result = gradient_square(result) + i
        return result

    backend = ControlFlowBackend()
    compiled = torch.compile(f, backend=backend, dynamic=True, fullgraph=True)
    aot_eager = torch.compile(f, backend="aot_eager", dynamic=True, fullgraph=True)
    x = torch.rand(3, 4, dtype=torch.double, requires_grad=True)
    ref = x.detach().clone().requires_grad_()
    got, want = compiled(x), aot_eager(ref)
    torch.testing.assert_close(got, want)
    tangent = torch.randn_like(got)
    got.backward(tangent)
    want.backward(tangent)
    torch.testing.assert_close(x.grad, ref.grad)
    assert "aot" in backend.kinds() and "cfg" not in backend.kinds()
    assert backend.last_sdfg is not None and "backward" in backend.last_sdfg.name


def _check_gradients(backend, make_model, make_input, sizes):
    """Compares outputs and parameter/input gradients with eager PyTorch for several input sizes."""
    torch.manual_seed(0)
    model = make_model()
    reference = make_model()
    reference.load_state_dict(model.state_dict())
    compiled = torch.compile(model, backend=backend, dynamic=True)
    for size in sizes:
        x = make_input(size).requires_grad_(True)
        x_ref = x.detach().clone().requires_grad_(True)
        out, ref = compiled(x), reference(x_ref)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        out.square().sum().backward()
        ref.square().sum().backward()
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-4, atol=1e-5)
        for (name, p), p_ref in zip(model.named_parameters(), reference.parameters()):
            torch.testing.assert_close(p.grad, p_ref.grad, rtol=1e-4, atol=1e-5, msg=name)
        model.zero_grad()
        reference.zero_grad()
    assert backend.compile_count == _compiles(backend), f"expected {_compiles(backend)} compilations"


@pytest.mark.torch
def test_mlp_training(backend):
    _check_gradients(
        backend,
        lambda: nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)),
        lambda n: torch.randn(n, 8),
        (5, 9),
    )


@pytest.mark.torch
def test_tanh_sigmoid_training(backend):
    _check_gradients(
        backend,
        lambda: nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 3), nn.Sigmoid()),
        lambda n: torch.randn(n, 6),
        (4, 7),
    )


@pytest.mark.torch
def test_layernorm_softmax_training(backend):
    _check_gradients(
        backend,
        lambda: nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 8), nn.Softmax(-1)),
        lambda n: torch.randn(n, 8),
        (3, 6),
    )


class _TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.attention = nn.MultiheadAttention(16, 2, batch_first=True)
        self.feed_forward = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))

    def forward(self, x):
        h = self.norm(x)
        x = x + self.attention(h, h, h, need_weights=False)[0]
        return x + self.feed_forward(x)


class _Embedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 6)
        self.head = nn.Linear(6, 2)

    def forward(self, tokens):
        return self.head(self.embedding(tokens)).sum(dim=1)


@pytest.mark.torch
def test_cnn_training(backend):
    _check_gradients(
        backend,
        lambda: nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(4, 2, 3, stride=2, groups=2),
            nn.Flatten(),
            nn.Linear(2, 3),
        ),
        lambda n: torch.randn(n, 3, 8, 8),
        (2, 3),
    )


@pytest.mark.torch
def test_transformer_training(backend):
    _check_gradients(backend, _TinyTransformer, lambda n: torch.randn(2, n, 16), (5, 7))


@pytest.mark.torch
def test_embedding_training(backend):
    """Embedding gradients accumulate over repeated tokens (index_put with accumulate=True)."""
    torch.manual_seed(0)
    model, reference = _Embedding(), _Embedding()
    reference.load_state_dict(model.state_dict())
    compiled = torch.compile(model, backend=backend, dynamic=True)
    for length in (4, 6):
        tokens = torch.randint(0, 3, (2, length))  # Few distinct tokens: many repeats
        compiled(tokens).square().sum().backward()
        reference(tokens).square().sum().backward()
        for (name, p), p_ref in zip(model.named_parameters(), reference.parameters()):
            torch.testing.assert_close(p.grad, p_ref.grad, rtol=1e-4, atol=1e-5, msg=name)
        model.zero_grad()
        reference.zero_grad()
    assert backend.compile_count == _compiles(backend)


if __name__ == "__main__":
    for test in (
        test_mlp_training,
        test_tanh_sigmoid_training,
        test_layernorm_softmax_training,
        test_cnn_training,
        test_transformer_training,
        test_embedding_training,
    ):
        for joint in (True, False):
            torch._dynamo.reset()
            test(DaceBackend(joint=joint))
