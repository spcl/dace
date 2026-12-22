# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.

__all__ = ["DaceModule", "ONNXModel"]


def __getattr__(name):
    if name == "DaceModule":
        from .torch import DaceModule

        return DaceModule
    if name == "ONNXModel":
        from .onnx import ONNXModel

        return ONNXModel
    raise AttributeError(name)
