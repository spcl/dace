# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.

"""Public interfaces for compiling and differentiating PyTorch programs."""

from dace.frontend.ml.torch.dynamo import (
    DaceBackend,
    compile,
    dace_backend,
    differentiable,
    sdfg_of,
    to_sdfg,
    training_step,
)
from dace.frontend.ml.torch.dynamo.module import DaceModule, module

__all__ = [
    "compile",
    "to_sdfg",
    "sdfg_of",
    "DaceBackend",
    "dace_backend",
    "training_step",
    "differentiable",
    "DaceModule",
    "module",
]


def __getattr__(name):
    if name == "ONNXModel":
        from dace.frontend.ml.onnx import ONNXModel

        return ONNXModel
    raise AttributeError(name)
