# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import pytest

pytest.importorskip("onnx")
pytest.importorskip("torch")

import torch
from onnx import TensorProto, helper

from dace.ml import ONNXModel


@pytest.mark.onnx
def test_fold_reduction_axes():
    """ReduceSum needs its axes to be constant before expansion."""
    graph = helper.make_graph(
        [
            helper.make_node(
                "ConstantOfShape", ["length"], ["two"], value=helper.make_tensor("fill", TensorProto.INT64, [1], [2])
            ),
            helper.make_node("Add", ["two", "minus_one"], ["axes"]),
            helper.make_node("ReduceSum", ["X", "axes"], ["Y"], keepdims=0),
        ],
        "computed_axes",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
        initializer=[
            helper.make_tensor("length", TensorProto.INT64, [1], [1]),
            helper.make_tensor("minus_one", TensorProto.INT64, [1], [-1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10)
    dace_model = ONNXModel("computed_axes", model)
    assert "axes" in dace_model.weights
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.testing.assert_close(dace_model(x), x.sum(dim=1))


@pytest.mark.onnx
def test_folded_shape_outputs():
    """Folded graph outputs must be passed to the SDFG even when no computation remains."""
    graph = helper.make_graph(
        [helper.make_node("Shape", ["X"], ["dims"]), helper.make_node("Size", ["X"], ["size"])],
        "shape_outputs",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
        [
            helper.make_tensor_value_info("dims", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("size", TensorProto.INT64, []),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10)
    dace_model = ONNXModel("shape_outputs", model)
    dims, size = dace_model(torch.empty(2, 3))
    torch.testing.assert_close(dims, torch.tensor([2, 3]))
    torch.testing.assert_close(size, torch.tensor(6))
