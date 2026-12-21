# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared batch-norm nodes, running statistics, and convolution/activation fusion."""

import copy

import pytest

pytest.importorskip("torch", reason="PyTorch not installed. Please install with: pip install dace[ml]")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402

import dace  # noqa: E402
import dace.ml  # noqa: E402
from dace.frontend.ml.torch.dynamo import DaceBackend  # noqa: E402
from dace.frontend.ml.torch.dynamo.importer import GraphImporter  # noqa: E402
from dace.libraries.torch import BatchNormalization, ConvolutionBatchNormalization  # noqa: E402


def _norms(sdfg, kind=BatchNormalization):
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, kind)]


@pytest.mark.torch
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("nd", [1, 2, 3])
def test_batch_norm_cpu(backend, training, nd):
    torch.manual_seed(5)
    cls = getattr(nn, f"BatchNorm{nd}d")
    model = cls(3, eps=2e-3, momentum=0.3).train(training)
    with torch.no_grad():
        model.weight.copy_(torch.randn(3))
        model.bias.copy_(torch.randn(3))
        model.running_mean.copy_(torch.randn(3))
        model.running_var.copy_(torch.rand(3) + 0.5)
    reference = copy.deepcopy(model)
    compiled = torch.compile(model, backend=backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        for _ in range(2):
            x = torch.randn((2, 3) + (4, 5, 6)[:nd])
            torch.testing.assert_close(compiled(x), reference(x), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(model.running_mean, reference.running_mean)
            torch.testing.assert_close(model.running_var, reference.running_var)
    assert _norms(backend.last_sdfg)


@pytest.mark.torch
@pytest.mark.parametrize("track_running_stats", [False, True])
def test_batch_norm_optional_parameters(backend, track_running_stats):
    model = nn.BatchNorm2d(3, affine=False, track_running_stats=track_running_stats).eval()
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    torch.manual_seed(12)
    with torch.no_grad():
        x = torch.randn(2, 3, 4, 5)
        torch.testing.assert_close(compiled(x), model(x), rtol=1e-4, atol=1e-4)


@pytest.mark.torch
@pytest.mark.parametrize(
    "target", ["miopen_batch_norm", "cudnn_batch_norm", "native_batch_norm", "_native_batch_norm_legit"]
)
def test_batch_norm_variants_share_node(target):
    op = getattr(torch.ops.aten, target).default

    def f(x, weight, bias, mean, var):
        return op(x, weight, bias, mean, var, False, 0.3, 2e-3)[0]

    with FakeTensorMode():
        inputs = [torch.empty(2, 3, 4, 5, device="cuda"), *(torch.empty(3, device="cuda") for _ in range(4))]
        gm = make_fx(f)(*inputs)
    result = GraphImporter(DaceBackend(onnx_fallback=False).options).import_graph(gm, inputs, "batch_norm_variants")
    norms = _norms(result.sdfg)
    assert len(norms) == 1 and norms[0].target == str(op)


@pytest.mark.torch
@pytest.mark.parametrize("shared", [False, True])
def test_conv_batch_norm_fusion_cpu(shared):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 3, 3, padding=1)
            self.bn = nn.BatchNorm2d(3, eps=2e-3)

        def forward(self, x):
            y = self.conv(x)
            z = torch.relu(self.bn(y))
            return (z, y) if shared else z

    torch.manual_seed(6)
    model = Model().eval()
    with torch.no_grad():
        model.bn.weight.copy_(torch.randn(3))
        model.bn.bias.copy_(torch.randn(3))
        model.bn.running_mean.copy_(torch.randn(3))
        model.bn.running_var.copy_(torch.rand(3) + 0.5)
    compiled = dace.ml.compile(model, dynamic=False, fullgraph=True, fuse_activations=True, onnx_fallback=False)
    with torch.no_grad():
        x = torch.randn(2, 2, 4, 5)
        torch.testing.assert_close(compiled(x), model(x), rtol=1e-4, atol=1e-4)
    fused = _norms(compiled._dace_backend.last_sdfg, ConvolutionBatchNormalization)
    assert len(fused) == (0 if shared else 1)
    if fused:
        assert fused[0].activation == "relu"


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("nd", [2, 3])
def test_miopen_batch_norm_gpu(backend, training, nd):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a ROCm GPU")
    backend.options.sdfg_name = "miopen_batch_norm_gpu"

    def f(x, weight, bias, mean, var):
        return torch.ops.aten.miopen_batch_norm.default(x, weight, bias, mean, var, training, 0.3, 2e-3)

    torch.manual_seed(7)
    inputs = [
        torch.randn((2, 3) + (4, 5, 6)[:nd], device="cuda"),
        *(torch.randn(3, device="cuda") for _ in range(3)),
        torch.rand(3, device="cuda") + 0.5,
    ]
    references = [x.clone() for x in inputs]
    compiled = torch.compile(f, backend=backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(*inputs), f(*references), rtol=1e-4, atol=1e-4)
    for out, ref in zip(inputs, references):
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    norms = _norms(backend.last_sdfg)
    assert len(norms) == 1 and norms[0].implementation == "MIOpen"


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("nd", [2, 3])
def test_conv_batch_norm_fusion_gpu(nd):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a ROCm GPU")
    torch.manual_seed(8)
    conv, norm = getattr(nn, f"Conv{nd}d"), getattr(nn, f"BatchNorm{nd}d")
    model = nn.Sequential(conv(2, 3, 3, padding=1), norm(3, eps=2e-3), nn.ReLU()).eval().cuda()
    with torch.no_grad():
        model[1].weight.copy_(torch.randn(3, device="cuda"))
        model[1].bias.copy_(torch.randn(3, device="cuda"))
        model[1].running_mean.copy_(torch.randn(3, device="cuda"))
        model[1].running_var.copy_(torch.rand(3, device="cuda") + 0.5)
    compiled = dace.ml.compile(
        model, dynamic=False, fullgraph=True, fuse_activations=True, onnx_fallback=False,
        sdfg_name="conv_batch_norm_gpu",
    )
    with torch.no_grad():
        x = torch.randn((2, 2) + (4, 5, 6)[:nd], device="cuda")
        torch.testing.assert_close(compiled(x), model(x), rtol=1e-4, atol=1e-4)
    fused = _norms(compiled._dace_backend.last_sdfg, ConvolutionBatchNormalization)
    assert len(fused) == 1 and fused[0].implementation == "MIOpen" and fused[0].activation == "relu"
    code = "\n".join(c.clean_code for c in compiled._dace_backend.last_sdfg.generate_code())
    assert "miopenSetOpArgsBatchNormInference" in code and "miopenExecuteFusionPlan" in code


@pytest.mark.gpu
@pytest.mark.torch
def test_standalone_batch_norm_activation_gpu():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a ROCm GPU")
    torch.manual_seed(9)
    model = nn.Sequential(nn.BatchNorm2d(4, eps=2e-3), nn.ReLU()).eval().cuda()
    with torch.no_grad():
        model[0].weight.copy_(torch.randn(4, device="cuda"))
        model[0].bias.copy_(torch.randn(4, device="cuda"))
        model[0].running_mean.copy_(torch.randn(4, device="cuda"))
        model[0].running_var.copy_(torch.rand(4, device="cuda") + 0.5)
    compiled = dace.ml.compile(
        model, dynamic=False, fullgraph=True, fuse_activations=True,
        sdfg_name="standalone_bn_relu_gpu", onnx_fallback=False,
    )
    with torch.no_grad():
        x = torch.randn(2, 4, 8, 8, device="cuda")
        torch.testing.assert_close(compiled(x), model(x), rtol=1e-4, atol=1e-4)
    norms = _norms(compiled._dace_backend.last_sdfg)
    assert len(norms) == 1 and norms[0].activation == "relu" and norms[0].implementation == "MIOpen"
    code = "\n".join(c.clean_code for c in compiled._dace_backend.last_sdfg.generate_code())
    assert "normalize_map" in code
    assert "miopenBatchNormalizationForwardInference" not in code and "miopenExecuteFusionPlan" not in code


@pytest.mark.gpu
@pytest.mark.torch
def test_batch_norm_gpu_views(backend):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a ROCm GPU")
    backend.options.sdfg_name = "batch_norm_gpu_views"
    model = nn.BatchNorm3d(3).eval().cuda()

    def f(x, scale):
        y = model(x[:, :3])
        return y[:, 0] * scale[0]

    compiled = torch.compile(f, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        x, scale = torch.randn(1, 4, 4, 5, 6, device="cuda"), torch.randn(2, device="cuda")
        torch.testing.assert_close(compiled(x, scale), f(x, scale), rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.torch
def test_single_channel_conv_batch_norm_gpu():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a ROCm GPU")
    torch.manual_seed(11)
    model = nn.Sequential(nn.Conv3d(1, 1, 1, bias=False), nn.BatchNorm3d(1, eps=2e-3)).eval().cuda()
    with torch.no_grad():
        model[1].weight.fill_(-0.7)
        model[1].bias.fill_(0.2)
        model[1].running_mean.fill_(0.5)
        model[1].running_var.fill_(1.2)
        x = torch.randn(1, 1, 2, 3, 4, device="cuda")
        for fuse in (False, True):
            compiled = dace.ml.compile(
                model, dynamic=False, fullgraph=True, fuse_activations=fuse,
                sdfg_name=f"single_channel_bn_gpu_{int(fuse)}", onnx_fallback=False,
            )
            torch.testing.assert_close(compiled(x), model(x), rtol=1e-4, atol=1e-4)
