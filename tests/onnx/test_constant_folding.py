# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import pytest

pytest.importorskip("onnx")
pytest.importorskip("torch")

import torch
from onnx import TensorProto, helper

from dace.libraries.onnx.nodes.onnx_op import ONNXOp
from dace.ml import ONNXModel


def _operators(model):
    return [n.schema.name for state in model.sdfg.states() for n in state.nodes() if isinstance(n, ONNXOp)]


@pytest.mark.onnx
def test_fold_reduction_axes():
    """ReduceSum needs its axes to be constant before expansion."""
    graph = helper.make_graph(
        [
            helper.make_node(
                "ConstantOfShape", ["length"], ["two"], value=helper.make_tensor("fill", TensorProto.INT64, [1], [2])
            ),
            helper.make_node("Constant", [], ["minus_one"], value_ints=[-1]),
            helper.make_node("Add", ["two", "minus_one"], ["axes"]),
            helper.make_node("ReduceSum", ["X", "axes"], ["Y"], keepdims=0),
        ],
        "computed_axes",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
        initializer=[helper.make_tensor("length", TensorProto.INT64, [1], [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10)
    dace_model = ONNXModel("computed_axes", model)
    assert dace_model.model.graph.node == graph.node
    assert _operators(dace_model) == ["ReduceSum"]
    assert set(dace_model.weights) == {"axes"}
    unfolded = ONNXModel("unfolded_axes", model, onnx_simplify=False)
    assert _operators(unfolded) == ["ConstantOfShape", "Add", "ReduceSum"]
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.testing.assert_close(dace_model(x), x.sum(dim=1))


@pytest.mark.onnx
def test_folded_shape_outputs():
    """Folded graph outputs must be passed to the SDFG even when no computation remains."""
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["X"], ["tmp"]),
            helper.make_node("Shape", ["tmp"], ["dims"], start=-1),
            helper.make_node("Size", ["X"], ["size"]),
        ],
        "shape_outputs",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
        [
            helper.make_tensor_value_info("dims", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("size", TensorProto.INT64, []),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)], ir_version=10)
    dace_model = ONNXModel("shape_outputs", model)
    assert not _operators(dace_model)  # Relu is dead once Shape folds.
    dims, size = dace_model(torch.empty(2, 3))
    torch.testing.assert_close(dims, torch.tensor([3]))
    torch.testing.assert_close(size, torch.tensor(6))


@pytest.mark.onnx
def test_shared_weight():
    """Both the initializer and the folded output have runtime consumers."""
    graph = helper.make_graph(
        [
            helper.make_node("Add", ["w", "w"], ["layer.bias"]),
            helper.make_node("Mul", ["X", "w"], ["scaled"]),
            helper.make_node("Add", ["scaled", "layer.bias"], ["Y"]),
        ],
        "shared_weight",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
        initializer=[helper.make_tensor("w", TensorProto.FLOAT, [2], [1, 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    imported = ONNXModel("shared_weight", model)
    assert set(imported.weights) == {"w", "layer.bias"}
    torch.testing.assert_close(imported(torch.tensor([3.0, 4.0])), torch.tensor([5.0, 12.0]))


@pytest.mark.onnx
def test_bernoulli_is_random():
    graph = helper.make_graph(
        [helper.make_node("Bernoulli", ["p"], ["result"])],
        "random",
        [],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1])],
        initializer=[helper.make_tensor("p", TensorProto.FLOAT, [1], [0.5])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    imported = ONNXModel("random", model)
    imported.sdfg.validate()
    assert _operators(imported) == ["Bernoulli"]
