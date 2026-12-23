# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""ATen operators as library nodes: generic nodes for operators without a lowering, convolution, dropout."""

import pytest

pytest.importorskip("torch", reason="PyTorch not installed. Please install with: pip install dace[ml]")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import dace  # noqa: E402
from dace.frontend.ml.torch.dynamo import DaceBackend, capture  # noqa: E402
from dace.libraries.torch import ATenOp, Convolution, NativeDropout  # noqa: E402
from dace.sdfg import nodes  # noqa: E402


def _library_nodes(sdfg, kind):
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, kind)]


@torch.library.custom_op("dace_test::scaled_square", mutates_args=())
def scaled_square(x: torch.Tensor, scale: float) -> torch.Tensor:
    return x * x * scale


@scaled_square.register_fake
def _(x, scale):
    return torch.empty_like(x)


@pytest.mark.torch
def test_unknown_operator_becomes_library_node():
    """An operator DaCe has no lowering for is imported as an ``ATenOp`` and fails only at expansion, by name."""

    def f(x):
        return scaled_square(x + 1, 2.5)

    sdfg = capture(f, torch.randn(4, 6)).to_sdfg("unknown_operator")
    (node,) = _library_nodes(sdfg, ATenOp)
    assert node.target == "dace_test.scaled_square.default"
    assert node.arguments == {"scale": 2.5}
    assert set(node.in_connectors) == {"x"} and set(node.out_connectors) == {"output"}

    # The node survives serialization (also without torch: the node classes do not import it)
    restored = dace.SDFG.from_json(sdfg.to_json())
    (node,) = _library_nodes(restored, ATenOp)
    assert node.target == "dace_test.scaled_square.default" and node.arguments == {"scale": 2.5}

    with pytest.raises(NotImplementedError, match="dace_test.scaled_square.default"):
        sdfg.expand_library_nodes()


_schema_fixtures = torch.library.Library("dace_schema_test", "DEF")
_schema_fixtures.define("pick(Tensor?[] values, SymInt extent) -> Tensor")
_schema_fixtures.impl("pick", lambda values, extent: values[0].clone(), "CompositeExplicitAutograd")
torch.library.register_fake("dace_schema_test::pick", lambda values, extent: torch.empty_like(values[0]))


@pytest.mark.torch
@pytest.mark.parametrize("optional", [False, True])
def test_opaque_argument_trees_and_symbols(optional):
    def f(x, y):
        values = [x, None] if optional else [x]
        return torch.ops.dace_schema_test.pick(values, y.shape[0])

    program = capture(f, torch.ones(3, 4), torch.ones(5), dynamic_shapes={"y": {0: "extent"}})
    sdfg = dace.SDFG.from_json(program.to_sdfg().to_json())
    sdfg.validate()
    sdfg.simplify()
    sdfg.replace("extent", "renamed")
    sdfg.validate()
    (node,) = _library_nodes(sdfg, ATenOp)
    assert node.input_tree["values"] == ([{"tensor": "values_0"}, None] if optional else [{"tensor": "values_0"}])
    assert str(node.resolved_arguments["extent"]) == "renamed"
    assert "renamed" in sdfg.free_symbols


@pytest.mark.torch
def test_dispatcher_partitions_with_native_neighbors():
    def f(x):
        return scaled_square(x + 1, 2.5).sin()

    backend = DaceBackend()
    compiled = torch.compile(f, backend=backend, fullgraph=True, dynamic=True)
    for n in (3, 7):
        x = torch.randn(n, 5)
        torch.testing.assert_close(compiled(x), f(x))
    assert backend.compile_count == 2
    assert backend.torch_partitions == [("dace_test.scaled_square.default",)]


@torch.library.custom_op("dace_test::add_in_place", mutates_args={"x"})
def add_in_place(x: torch.Tensor) -> None:
    x.add_(3)


@add_in_place.register_fake
def _(x):
    return None


@pytest.mark.torch
def test_dispatcher_preserves_functionalized_mutation():
    def f(x):
        before = x * 2
        add_in_place(x)
        return before + x

    x = torch.randn(4, 3)
    p = capture(f, x)
    sdfg = dace.SDFG.from_json(p.import_graph("functionalized_mutation").sdfg.to_json())
    sdfg.validate()
    assert any("add_in_place" in n.target and n.effects for n in _library_nodes(sdfg, ATenOp))
    backend = DaceBackend()
    compiled = torch.compile(f, backend=backend, fullgraph=True, dynamic=True)
    ref = x.clone()
    torch.testing.assert_close(compiled(x), f(ref))
    torch.testing.assert_close(x, ref)
    assert backend.compile_count > 0 and backend.torch_partitions


@pytest.mark.torch
@pytest.mark.parametrize("op", ["aten.nonzero.default", "aten.index.Tensor"])
def test_runtime_sized_opaque_output(op):
    def f(x, mask):
        y = x + 1
        if op == "aten.index.Tensor":
            return y[mask]
        return torch.nonzero(y)

    x = torch.tensor([[-1, 0], [2, -1]], dtype=torch.float32)
    mask = torch.tensor([True, False])
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        sdfg = capture(f, x, mask).to_sdfg("runtime_sized_output")
        sdfg.validate()
        deepcopy = dace.SDFG.from_json(sdfg.to_json())
        deepcopy.validate()
        (node,) = _library_nodes(deepcopy, ATenOp)
        assert node.target == op and len(node.produced_extents) == 1
        if op == "aten.index.Tensor":
            assert node.input_tree["indices"] == [{"tensor": "indices_0"}]
        with pytest.raises(NotImplementedError, match=op):
            deepcopy.expand_library_nodes()
        backend = DaceBackend()
        compiled = torch.compile(f, backend=backend, fullgraph=True)
        torch.testing.assert_close(compiled(x, mask), f(x, mask))
        if op == "aten.index.Tensor":
            mask.fill_(False)
            torch.testing.assert_close(compiled(x, mask), f(x, mask))
        assert backend.compile_count == 1
        assert any(op in partition for partition in backend.torch_partitions)


@pytest.mark.torch
def test_convolution_node():
    """Convolutions are ``Convolution`` nodes carrying the operator arguments (no padding or maps in the SDFG)."""
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 5, 3, stride=2, padding=1, dilation=1, groups=1, bias=True).eval()
    sdfg = capture(conv, torch.randn(2, 3, 9, 11), dynamic_shapes={"input": {0: "N"}}).to_sdfg("conv_node")
    (node,) = _library_nodes(sdfg, Convolution)
    assert node.target == "aten.convolution.default"
    assert node.arguments["stride"] == [2, 2] and node.arguments["padding"] == [1, 1]
    assert node.arguments["groups"] == 1 and node.arguments["transposed"] is False
    assert set(node.in_connectors) == {"input", "weight", "bias"} and set(node.out_connectors) == {"output"}
    assert not any(isinstance(n, nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive())


@pytest.mark.torch
def test_dropout_node():
    """Training-mode dropout is a ``NativeDropout`` node seeded by the program's random seed symbol."""
    drop = nn.Dropout(0.3).train()
    sdfg = capture(drop, torch.randn(4, 6)).to_sdfg("dropout_node")
    (node,) = _library_nodes(sdfg, NativeDropout)
    assert node.arguments["p"] == 0.3 and node.arguments["train"] is True
    assert str(node.seed) == "dace_random_seed" and "dace_random_seed" in sdfg.symbols
    # The mask is not used by the module, so simplification drops that output
    assert "output_0" in node.out_connectors


@pytest.mark.torch
def test_dropout_eval_is_identity():
    drop = nn.Dropout(0.3).eval()
    sdfg = capture(drop, torch.randn(4, 6)).to_sdfg("dropout_eval")
    assert not _library_nodes(sdfg, NativeDropout)


# ----------------------------------------------------------------------- execution (needs dace.libraries.ml)
def _ml_available() -> bool:
    try:
        import dace.libraries.ml  # noqa: F401
    except ImportError:
        return False
    return True


needs_ml = pytest.mark.skipif(not _ml_available(), reason="dace.libraries.ml is not available")


@pytest.mark.torch
@needs_ml
def test_convolution_runs():
    torch.manual_seed(0)
    conv = nn.Conv2d(4, 6, 3, padding=2, dilation=2, groups=2, bias=True).eval()
    backend = DaceBackend()
    compiled = torch.compile(conv, backend=backend, dynamic=True)
    with torch.no_grad():
        for x in (torch.randn(2, 4, 10, 12), torch.randn(3, 4, 7, 13)):
            torch.testing.assert_close(compiled(x), conv(x), rtol=1e-4, atol=1e-4)
    assert backend.compile_count == 1
    assert _library_nodes(backend.last_sdfg, Convolution)


@pytest.mark.torch
@needs_ml
def test_dropout_runs():
    p = 0.3
    drop = nn.Dropout(p).train()
    backend = DaceBackend()
    compiled = torch.compile(drop, backend=backend, dynamic=True)
    x = torch.rand(64, 1000) + 0.5
    with torch.no_grad():
        y1 = compiled(x)
        y2 = compiled(x)
    kept = y1 != 0
    assert abs(kept.float().mean().item() - (1 - p)) < 0.02
    torch.testing.assert_close(y1[kept], x[kept] / (1 - p))
    assert not torch.equal(y1, y2), "two calls must draw different masks"
    torch.manual_seed(5)
    with torch.no_grad():
        a = compiled(x)
    torch.manual_seed(5)
    with torch.no_grad():
        b = compiled(x)
    assert torch.equal(a, b), "the mask must follow torch's generator"


@pytest.mark.torch
@needs_ml
def test_dropout_backward():
    p = 0.4
    drop = nn.Dropout(p).train()
    backend = DaceBackend()
    compiled = torch.compile(drop, backend=backend, dynamic=True)
    x = torch.randn(8, 50, requires_grad=True)
    y = compiled(x)
    y.sum().backward()
    expected = torch.where(y != 0, torch.full_like(x, 1 / (1 - p)), torch.zeros_like(x))
    torch.testing.assert_close(x.grad, expected)


if __name__ == "__main__":
    test_unknown_operator_becomes_library_node()
    test_convolution_node()
    test_dropout_node()
    test_dropout_eval_is_identity()
    if _ml_available():
        test_convolution_runs()
        test_dropout_runs()
        test_dropout_backward()
