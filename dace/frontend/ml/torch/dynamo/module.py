# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""PyTorch module wrapper and class decorator."""

import functools
import inspect

import torch
from torch.utils._pytree import tree_map_only

from dace.dtypes import paramdec
from dace.frontend.python.common import SDFGConvertible

from .convertible import as_sdfg_convertible
from .interface import compile


class DaceModule(torch.nn.Module, SDFGConvertible):
    """Wraps a PyTorch module with the DaCe backend, retaining its parameters and buffers."""

    def __init__(self, module, *, training=None, backward=True, inputs_to_skip=(), **options):
        super().__init__()
        legacy = options.keys() & {
            "onnx_simplify",
            "compile_torch_extension",
            "debug_transients",
            "cuda",
            "dummy_inputs",
        }
        if legacy:
            raise TypeError(f"Options from the legacy frontend are unavailable: {', '.join(sorted(legacy))}")
        self.model = module
        self.train(module.training if training is None else training)
        self.backward = backward
        self._signature = inspect.signature(module.forward)
        self._skip = set(inputs_to_skip or ())
        if unknown := self._skip - self._signature.parameters.keys():
            raise ValueError(f"Unknown forward inputs to detach: {', '.join(sorted(unknown))}")
        compiled = compile(module, **options)
        self._run_compiled = compiled.__call__
        self._dace_backend = compiled._dace_backend

    @property
    def sdfg(self):
        """The most recently compiled graph."""
        return self._dace_backend.last_sdfg

    def append_post_import_hook(self, name, hook):
        """Calls ``hook(sdfg)`` for each imported graph before compilation."""
        self._dace_backend.post_import_hooks[name] = hook

    def append_post_compile_hook(self, name, hook):
        """Calls ``hook(compiled_sdfg)`` after each native compilation."""
        self._dace_backend.post_compile_hooks[name] = hook

    def forward(self, *args, **kwargs):
        if self._skip:
            bound = self._signature.bind(*args, **kwargs)
            bound.apply_defaults()
            for name in self._skip:
                bound.arguments[name] = tree_map_only(torch.Tensor, torch.Tensor.detach, bound.arguments[name])
            args, kwargs = bound.args, bound.kwargs
        with torch.set_grad_enabled(self.backward and torch.is_grad_enabled()):
            return self._run_compiled(*args, **kwargs)

    def __sdfg__(self, *args, **kwargs):
        return as_sdfg_convertible(self.model).__sdfg__(*args, **kwargs)

    def __sdfg_signature__(self):
        return as_sdfg_convertible(self.model).__sdfg_signature__()

    def __sdfg_closure__(self, reevaluate=None):
        return as_sdfg_convertible(self.model).__sdfg_closure__(reevaluate)

    def __sdfg_guards__(self):
        return as_sdfg_convertible(self.model).__sdfg_guards__()

    def closure_resolver(self, constant_args, given_args, parent_closure=None):
        return as_sdfg_convertible(self.model).closure_resolver(constant_args, given_args, parent_closure)


@paramdec
def module(moduleclass, **options):
    """Decorates a PyTorch module class so its constructor returns a DaCe module."""

    @functools.wraps(moduleclass)
    def construct(*args, **kwargs):
        return DaceModule(moduleclass(*args, **kwargs), **options)

    return construct
