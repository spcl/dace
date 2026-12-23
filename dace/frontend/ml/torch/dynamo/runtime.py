# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Runtime wrapper: calls a compiled SDFG with torch tensors and SymInt arguments supplied by AOTAutograd."""

from threading import Lock
from types import SimpleNamespace
from typing import Any

import sympy
import torch

from dace import symbolic
from dace.codegen.compiled_sdfg import CompiledSDFG
from dace.frontend.python.parser import infer_symbols_from_datadescriptor

from . import distributed
from .context import RANDOM_SEED_SYMBOL
from .training import CompiledTwoPhase, TwoPhaseFunction


def _evaluate(expr, symvals: dict[str, int]) -> int:
    if isinstance(expr, (int, bool)):
        return int(expr)
    if isinstance(expr, sympy.Basic) and expr.is_Integer:
        return int(expr)
    return int(symbolic.evaluate(expr, symvals))


class CompiledGraph:
    """
    Callable returned to AOTAutograd for one captured graph.

    The inputs follow the FX placeholder order (SymInt sizes as Python ints, tensors). They are given either positionally
    or, in AOTAutograd's boxed calling convention, as one list that the call empties so that AOTAutograd can free saved
    activations as early as possible. Outputs are allocated as torch tensors (so torch owns the memory and the device) and passed to
    the SDFG as arguments.
    """

    def __init__(
        self,
        csdfg: CompiledSDFG,
        inputs: list[Any],
        outputs: list[Any],
        fixed_arguments: dict[str, Any] | None = None,
        communicators: dict[str, tuple[str, str]] | None = None,
    ):
        """
        :param csdfg: The compiled SDFG.
        :param inputs: How the placeholders map to containers and symbols (``InputSpec`` list of the importer).
        :param outputs: How the outputs are produced (``OutputSpec`` list of the importer).
        :param fixed_arguments: Further SDFG arguments passed on every call, e.g., the phase of a joint SDFG and
                                the (``None``) arrays of the other phase.
        :param communicators: Communicator arguments of the SDFG: name -> (process group name, implementation),
                              filled in on every call (see :mod:`.distributed`).
        """
        # Tells AOTAutograd to pass the inputs as one list. An instance attribute, so that it survives the
        # ``functools.wraps`` wrappers AOTAutograd puts around compiled functions (they copy ``__dict__`` only).
        self._boxed_call = True
        self.csdfg = csdfg
        self.inputs = inputs
        self.outputs = outputs
        self.fixed_arguments = dict(fixed_arguments or {})
        self.communicators = dict(communicators or {})
        self.name = csdfg.sdfg.name
        #: Whether the program has random operators, which draw a fresh seed from torch's generator on every call
        self.random = RANDOM_SEED_SYMBOL in csdfg.sdfg.arglist()
        provided = self.fixed_arguments.keys() | {spec.name for spec in inputs if spec.kind == "sym"}
        self.inferred_symbols = (csdfg.sdfg.free_symbols - provided) - {RANDOM_SEED_SYMBOL}
        self._lock = Lock()
        self._completion = None

    def __call__(self, *args, symbols: dict[str, int] | None = None) -> list[Any]:
        if len(args) == 1 and isinstance(args[0], list):  # Boxed: graph inputs are tensors and numbers, never lists
            inputs = args[0]
            args = tuple(inputs)
            inputs.clear()
        kwargs: dict[str, Any] = dict(self.fixed_arguments)
        if self.random:
            kwargs[RANDOM_SEED_SYMBOL] = int(torch.randint(0, 2**31 - 1, (), dtype=torch.int64))
        for name, (group, implementation) in self.communicators.items():
            kwargs[name] = distributed.communicator(group, implementation)
        symvals = dict(symbols or {})
        for spec in self.inputs:
            if spec.kind == "sym":
                symvals[spec.name] = int(args[spec.position])
            elif spec.kind == "tensor":
                t = args[spec.position]
                if t.requires_grad:
                    t = t.detach()
                if t.dim() == 0:
                    t = t.reshape(1)  # rank-0 tensors are shape-(1,) containers in the SDFG
                kwargs[spec.name] = t
        if self.inferred_symbols - symvals.keys():
            layouts = {
                spec.name: SimpleNamespace(shape=tuple(kwargs[spec.name].shape), strides=kwargs[spec.name].stride())
                for spec in self.inputs
                if spec.kind == "tensor"
            }
            inferred = infer_symbols_from_datadescriptor(self.csdfg.sdfg, {**layouts, **symvals}, strict=True)
            symvals.update({name: int(value) for name, value in inferred.items()})
            if missing := self.inferred_symbols - symvals.keys():
                raise ValueError(f"No runtime binding for {', '.join(sorted(missing))}")

        results: list[Any] = []
        scalars: list[Any] = []  #: (index, buffer) of outputs only known after the call
        for out in self.outputs:
            if out.kind == "tensor":
                shape = [_evaluate(s, symvals) for s in out.tshape]
                strides = [_evaluate(s, symvals) for s in out.tstrides]
                if len(shape) == 0:
                    buf = torch.empty(1, dtype=out.torch_dtype, device=out.device)
                    kwargs[out.name] = buf
                    results.append(buf.reshape(()))
                    continue
                t = torch.empty_strided(shape, strides, dtype=out.torch_dtype, device=out.device)
                kwargs[out.name] = t
                results.append(t)
            elif out.kind == "input":
                t = args[out.position]
                results.append(t)
            elif out.kind == "sym":
                results.append(_evaluate(out.expr, symvals))
            elif out.kind == "scalar":
                buf = torch.empty(1, dtype=out.torch_dtype, device=out.device)
                kwargs[out.name] = buf
                scalars.append((len(results), buf))
                results.append(None)
            elif out.kind == "const":
                results.append(out.value)
            else:
                results.append(None)

        kwargs.update({name: value for name, value in symvals.items() if name in self.csdfg.sdfg.symbols})
        device = next((t.device for t in kwargs.values() if isinstance(t, torch.Tensor) and t.is_cuda), None)
        with self._lock:
            if device is None:
                self.csdfg(**kwargs)
            else:
                with torch.cuda.device(device):
                    stream = torch.cuda.current_stream(device)
                    if self._completion is not None:
                        stream.wait_event(self._completion)
                    self.csdfg.call_with_stream(stream.cuda_stream, **kwargs)
                    self._completion = stream.record_event(self._completion)
        for index, buf in scalars:
            results[index] = buf.item()
        return results


class DifferentiableGraph:
    """
    Callable returned to Dynamo for a training graph differentiated by DaCe (see
    :meth:`~.backend.DaceBackend._compile_with_dace_autodiff`): it runs the forward phase of the SDFG as a PyTorch
    autograd function whose backward runs the backward phase.
    """

    def __init__(self, compiled: CompiledTwoPhase, inputs: list[Any], outputs: list[Any]):
        self.compiled = compiled
        self.inputs = inputs
        self.outputs = outputs

    def __call__(self, *args) -> list[Any]:
        if len(args) == 1 and isinstance(args[0], list):  # Boxed calling convention
            args = tuple(args[0])
        call: dict[str, Any] = {}
        tensors: dict[str, torch.Tensor] = {}
        for spec in self.inputs:
            if spec.kind == "sym":
                call[spec.name] = int(args[spec.position])
            elif spec.kind == "tensor":
                tensor = args[spec.position]
                tensors[spec.name] = tensor
                tensor = tensor.detach()
                call[spec.name] = tensor.reshape(1) if tensor.dim() == 0 else tensor
        results = TwoPhaseFunction.apply(self.compiled, call, *[tensors[name] for name in self.compiled.differentiated])
        # Rank-0 tensors are shape-(1,) containers in the SDFG
        return [r.reshape(()) if len(spec.tshape) == 0 else r for r, spec in zip(results, self.outputs)]
