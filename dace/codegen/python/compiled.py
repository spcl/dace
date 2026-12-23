# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Load and call the module the Python backend writes."""

import pathlib
import types
from typing import Any

import numpy as np

from dace import SDFG, data, symbolic
from dace.codegen.python import CUPY_STORAGES, arguments
from dace.sdfg.symbol_repo import broken_assumption, program_assumptions, relation_holds

__all__ = ["PythonCompiledSDFG", "array_types", "cupy_module", "float_pairs"]


def cupy_module():
    import cupy

    return cupy


def float_pairs(value: Any, desc: data.Data) -> Any:
    """A complex array passed for the float pairs ``ComplexToRealPairs`` made of it: the same buffer, viewed as its
    components along a trailing dimension of 2."""
    if not isinstance(desc, data.Array) or desc.dtype.is_complex() or not isinstance(value, array_types()):
        return value
    if value.dtype.kind != "c" or np.finfo(value.dtype).dtype != desc.dtype.as_numpy_dtype():
        return value
    return value[..., None].view(np.finfo(value.dtype).dtype)


def array_types() -> tuple[type, ...]:
    """NumPy's array type, and CuPy's when CuPy is installed."""
    try:
        return (np.ndarray, cupy_module().ndarray)
    except ImportError:
        return (np.ndarray,)


class PythonCompiledSDFG:
    """A callable over the function of a generated module, with the calling convention of ``CompiledSDFG``.

    Arguments bind by keyword or in ``argnames`` order. The ``__return`` arrays are allocated per call unless passed,
    and returned: one array alone, several as a tuple; a scalar is a one-element array.
    """

    __slots__ = ("sdfg", "path", "function", "argnames", "assumptions")

    def __init__(self, sdfg: SDFG, path: pathlib.Path):
        self.sdfg = sdfg
        self.path = pathlib.Path(path)
        #: What is assumed of the symbols, checked against their values on every call
        self.assumptions = program_assumptions(sdfg)
        module = types.ModuleType(f"dace_python_{sdfg.name}")
        module.__file__ = str(self.path)
        # From the text, not ``__pycache__``: bytecode is keyed by mtime and size, so a same-size rewrite within one
        # timestamp tick would run the previous module
        exec(compile(self.path.read_text(), str(self.path), "exec"), module.__dict__)
        self.function = module.__dict__[sdfg.name]
        # The order a positional call binds in, as ``CompiledSDFG`` binds it; an SDFG built by hand has none
        names = sdfg.arg_names or list(arguments(sdfg))
        self.argnames = [name for name in names if not name.startswith("__return")]

    def return_names(self) -> list[str]:
        if "__return" in self.sdfg.arrays:
            return ["__return"]
        count = sum(1 for name in self.sdfg.arrays if name.startswith("__return_"))
        return [f"__return_{i}" for i in range(count)]

    def __call__(self, *args, **kwargs) -> Any:
        if len(args) > len(self.argnames):
            raise TypeError(f"{self.sdfg.name} takes {len(self.argnames)} arguments, got {len(args)}")
        kwargs = dict(zip(self.argnames, args)) | kwargs
        symbols = {name: value for name, value in kwargs.items() if name not in self.sdfg.arrays}
        symbols |= self.sdfg.constants
        returns = self.return_names()
        for name in returns:
            if name not in kwargs:
                desc = self.sdfg.arrays[name]
                shape = tuple(int(symbolic.evaluate(s, symbols)) for s in desc.shape)
                xp = cupy_module() if desc.storage in CUPY_STORAGES else np
                kwargs[name] = xp.empty(shape, desc.dtype.as_numpy_dtype())
        arglist = arguments(self.sdfg)
        missing = [name for name in arglist if name not in kwargs]
        if missing:
            raise TypeError(f"{self.sdfg.name}: missing arguments {missing}")
        for relation in self.assumptions:
            if not relation_holds(relation, kwargs):
                raise broken_assumption(self.sdfg.name, relation, kwargs)
        self.function(**{name: float_pairs(kwargs[name], desc) for name, desc in arglist.items()})
        values = [kwargs[name] for name in returns]
        if not values:
            return None
        return values[0] if len(values) == 1 else tuple(values)
