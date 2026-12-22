# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.

from .interface import module

__all__ = ["DaceModule", "module"]


def __getattr__(name):
    if name == "DaceModule":
        from .interface import module as decorator
        from .module import DaceModule

        globals()["module"] = decorator
        return DaceModule
    raise AttributeError(name)
