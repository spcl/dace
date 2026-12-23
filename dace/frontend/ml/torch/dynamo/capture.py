# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Graph capture: the functional ATen graph that TorchDynamo and AOTAutograd produce for a module or function, together
with where every graph input comes from and which assumptions (guards) Dynamo made, without compiling anything.

:func:`capture` is the entry point for consumers that build their own SDFG from the graph (e.g., a ``torch.nn.Module``
used inside a ``@dace.program``). The ``dace`` ``torch.compile`` backend describes its graphs the same way
(:func:`.sources.describe_graph`), so its SDFG arguments are named after the arguments, parameters, and buffers they
come from.
"""

import contextlib
import dataclasses
import inspect
import re
import traceback
from collections.abc import Callable, Iterator, Sequence
from types import SimpleNamespace
from typing import Any

import sympy
import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch._guards import TracingContext
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental import _config as symbolic_shapes_config
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from dace.frontend.python.parser import infer_symbols_from_datadescriptor
from dace.libraries.torch.nodes.aten import ATenNode
from dace.sdfg import SDFG

from . import distributed, shapes
from .backend import CAPTURE_CONFIG, DaceBackend, DaceBackendOptions, _AOTCompilation, select_implementations
from .importer import GraphImporter, ImportResult
from .runtime import CompiledGraph
from .sources import (
    CapturedGuard,
    GraphDescription,
    ShapeAssumption,
    SourceRef,
    Specialization,
    shape_assumptions,
    specializations,
    symbol_names_from_sources,
)


class CaptureError(RuntimeError):
    """
    TorchDynamo or AOTAutograd could not trace the callable given to :func:`capture`.

    The message states the failing condition with concrete sizes and the user's symbol names in place of Dynamo's
    symbols (``s53``), followed by the lines of the model's code that led to it. The exception Dynamo raised is
    chained as the cause; its internal stack trace is only kept with ``TORCHDYNAMO_VERBOSE=1``.
    """


@dataclasses.dataclass
class CapturedProgram:
    """The result of :func:`capture`."""

    graph: torch.fx.GraphModule  #: Functional ATen graph (AOTAutograd forward graph, inference)
    example_inputs: list[Any]  #: Fake inputs of ``graph`` in placeholder order
    inputs: list[SourceRef]  #: Source of each placeholder of ``graph``
    symbol_names: dict[str, str]  #: Dynamo symbol name -> DaCe symbol name
    guards: list[CapturedGuard]  #: Dynamo guards on arguments, module state, and global state
    shape_guards: list[Any]  #: Relations between symbols that Dynamo assumed (DaCe expressions or strings)
    symbol_ranges: dict[str, tuple[Any, Any]]  #: DaCe symbol name -> (lower, upper) value range
    dynamo_graph: torch.fx.GraphModule  #: The graph as Dynamo traced it (torch-level operators)
    options: DaceBackendOptions = dataclasses.field(default_factory=DaceBackendOptions)
    owner: Any = None  #: The captured module, if a module was captured
    signature: inspect.Signature | None = None  #: Signature of the captured callable (``forward`` for modules)
    global_vars: dict[str, Any] = dataclasses.field(default_factory=dict)  #: Globals of the captured callable
    import_result: ImportResult | None = None  #: The most recent result of :meth:`import_graph`
    #: :attr:`shape_guards` with the location (model line and torch function) that introduced each of them
    assumptions: list[ShapeAssumption] = dataclasses.field(default_factory=list)
    #: Named dimensions Dynamo specialized to a constant while tracing (legitimate only under ``dynamic_shapes='all'``)
    specializations: list[Specialization] = dataclasses.field(default_factory=list)
    input_descriptors: dict[int, Any] = dataclasses.field(default_factory=dict)
    guard_checks: list[tuple[str, Callable, Any]] = dataclasses.field(default_factory=list)
    argument_guards: list[tuple[SourceRef, Callable, Any]] = dataclasses.field(default_factory=list)
    replay: Callable | None = None

    def input_names(self) -> list[str | None]:
        return GraphDescription(self.inputs, self.symbol_names, self.guards).input_names()

    def compile(self, name: str = "captured") -> Callable[..., list[Any]]:
        """
        Compiles the graph and returns a function with the signature of the captured callable that returns the flat
        list of graph outputs. Every call checks the shape :attr:`assumptions` against the argument sizes and raises
        ``ValueError`` when one does not hold (the graph was specialized to sizes it is not called with); the other
        :attr:`guards` (dtypes, devices, module state) are not checked and must be respected by the caller.
        """
        result = self.import_graph(name)
        select_implementations(result.sdfg)
        csdfg = distributed.compile_sdfg(result.sdfg, self.options.distributed_compilation)
        compiled = CompiledGraph(csdfg, result.inputs, result.outputs, communicators=result.communicators)

        def call(*args, **kwargs) -> list[Any]:
            values = self.bind(*args, **kwargs)
            with torch.no_grad():
                return compiled(*values, symbols=self.check_call(values))

        return call

    def import_graph(self, name: str, return_arrays: bool = False) -> ImportResult:
        """
        Lowers the graph to an SDFG (simplified and validated according to the capture options).

        :param name: Name of the SDFG.
        :param return_arrays: Name the outputs ``__return``/``__return_<i>``, as for an SDFG called from a
                              ``@dace.program``.
        """
        importer = GraphImporter(self.options)
        self.import_result = importer.import_graph(
            self.graph,
            self.example_inputs,
            name,
            symbol_names=self.symbol_names,
            input_names=self.input_names(),
            return_arrays=return_arrays,
            input_descriptors=self.input_descriptors,
        )
        return self.import_result

    def set_descriptors(self, arguments: dict[str, Any]) -> None:
        for position, source in enumerate(self.inputs):
            if source.kind == "argument" and source.root in arguments:
                self.input_descriptors[position] = source.evaluate(None, arguments, {})

    def to_sdfg(self, name: str = "captured") -> SDFG:
        result = self.import_graph(name)
        self.require_exportable()
        return result.sdfg

    def bind(self, *args, **kwargs) -> list[Any]:
        """
        Evaluates the graph inputs for a call of the captured callable with ``args`` and ``kwargs`` from their sources
        (arguments, current parameter/buffer/attribute values of the module, globals), in placeholder order.

        :return: The positional inputs of :attr:`graph`.
        """
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        shapes.check_export_dimensions(bound, self.options.dynamic_shapes)
        for name, evaluate, captured in self.guard_checks:
            if evaluate() != captured:
                raise ValueError(f"{name}: callable state has changed since capture")
        for source, project, captured in self.argument_guards:
            if project(source.evaluate(self.owner, bound.arguments, self.global_vars)) != captured:
                raise ValueError(f"{source.qualname}: argument does not satisfy its capture guard")
        values = []
        for ref, example in zip(self.inputs, self.example_inputs):
            value = ref.evaluate(self.owner, bound.arguments, self.global_vars)
            if isinstance(example, torch.Tensor) and not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value, dtype=example.dtype)  # Python scalars traced as 0-d tensors
            values.append(value)
        return values

    def symbol_values(self, values: list[Any]) -> dict[str, int]:
        """
        The values of the DaCe symbols for one call, read from the bound graph inputs ``values`` (see :meth:`bind`).
        Requires the graph to be imported (:meth:`import_graph`), which decides where each symbol comes from.
        """
        if self.import_result is None:
            raise RuntimeError("import the graph (import_graph/compile) before evaluating its symbols")
        bindings = {}
        for example, value in zip(self.example_inputs, values):
            if isinstance(example, torch.SymInt) and example.node.expr.is_Symbol:
                name = self.symbol_names.get(str(example.node.expr), str(example.node.expr))
                binding = int(value)
                if name in bindings and bindings[name] != binding:
                    raise ValueError(f"{name}: inconsistent values for the same captured symbol")
                bindings[name] = binding
        return bindings

    def check_call(self, values: list[Any]) -> dict[str, int]:
        """Validates the fixed capture before constructing native call arguments."""
        result = self.import_result
        bindings = {spec.name: int(values[spec.position]) for spec in result.inputs if spec.kind == "sym"}
        layouts = {}
        for spec in result.inputs:
            if spec.kind != "tensor":
                continue
            value = values[spec.position]
            example = self.example_inputs[spec.position]
            if not isinstance(value, torch.Tensor) or (value.dim(), value.dtype, value.device, value.layout) != (
                example.dim(),
                example.dtype,
                example.device,
                example.layout,
            ):
                raise ValueError(f"{spec.name}: tensor metadata differs from the capture")
            if value.storage_offset() != example.storage_offset():
                raise ValueError(f"{spec.name}: storage offset differs from the capture")
            layouts[spec.name] = SimpleNamespace(shape=tuple(value.shape) or (1,), strides=value.stride() or (1,))
        inferred = infer_symbols_from_datadescriptor(result.sdfg, {**layouts, **bindings}, strict=True)
        bindings.update({name: int(value) for name, value in inferred.items()})
        violated = self.violated_assumptions(values)
        if violated:
            raise ValueError(
                "The captured graph does not apply to these arguments: it assumes "
                + "; ".join(_assumption_text(a) for a in violated)
            )
        return bindings

    def violated_assumptions(self, values: list[Any]) -> list[ShapeAssumption]:
        """
        The shape :attr:`assumptions` that do not hold for the bound graph inputs ``values`` (see :meth:`bind`): the
        graph was traced for sizes with a property (e.g., a chunk count, or a loop range that became a Python list)
        that these sizes lack, so running it on them is undefined. Assumptions that cannot be decided from the symbol
        values (untranslatable relations, symbols without a graph input) are not reported.
        """
        symvals = self.symbol_values(values)
        violated = []
        for assumption in self.assumptions:
            relation = assumption.relation
            if assumption.torch_relation is not None:
                relation = assumption.torch_relation
            if isinstance(relation, sympy.Basic):
                substitution = {
                    sym: symvals[name]
                    for sym in relation.free_symbols
                    if (name := self.symbol_names.get(str(sym), str(sym))) in symvals
                }
                if relation.subs(substitution) == sympy.true:
                    continue
            if relation != sympy.true:
                violated.append(assumption)
        for name, (lower, upper) in self.symbol_ranges.items():
            if name not in symvals:
                continue
            value = symvals[name]
            if (lower is not None and value < lower) or (upper is not None and value > upper):
                violated.append(ShapeAssumption(f"{name} in [{lower}, {upper}]", "TorchDynamo shape range"))
        return violated

    def require_exportable(self) -> None:
        """Rejects shape specializations that require the Python capture wrapper to enforce."""
        # Opaque operators own the bounds of the data-dependent extents they produce.
        produced_extents = set()
        if self.import_result is not None:
            produced_extents = {
                str(symbol)
                for node, _ in self.import_result.sdfg.all_nodes_recursive()
                if isinstance(node, ATenNode)
                for symbol in node.produced_extents
            }
        restricted = [a for a in self.assumptions if a.relation != sympy.true]
        for name, (lower, upper) in self.symbol_ranges.items():
            if name not in produced_extents and (upper is not None or (lower is not None and lower > 0)):
                restricted.append(ShapeAssumption(f"{name} in [{lower}, {upper}]", "TorchDynamo shape range"))
        if restricted:
            raise ValueError(
                "Cannot export a standalone SDFG that assumes " + "; ".join(_assumption_text(a) for a in restricted)
            )


def _assumption_text(assumption: ShapeAssumption) -> str:
    text = str(assumption.relation)
    if assumption.origin:
        text += f" (introduced by {assumption.origin})"
    return text


class _CaptureComplete(Exception):
    """Raised by the capturing backend once the graph is captured, so that nothing is executed."""

    def __init__(self, program: CapturedProgram):
        super().__init__("graph captured")
        self.program = program


class _CaptureBackend(DaceBackend):
    """A ``DaceBackend`` that stops after AOTAutograd produced the forward graph and returns it instead."""

    def __init__(self, retain_callable: bool = False, **options):
        super().__init__(**options)
        self.shape_env: ShapeEnv | None = None  #: Shape environment of the most recent Dynamo-level graph
        self.retain_callable = retain_callable
        self.program: CapturedProgram | None = None
        self.runtime: CompiledGraph | None = None

    def __call__(self, gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable:
        if self.runtime is not None:
            raise CaptureError("The descriptor call missed a Dynamo guard from its fixed capture")
        context = TracingContext.try_get()
        if context is not None and context.fake_mode is not None:
            self.shape_env = context.fake_mode.shape_env
        return super().__call__(gm, example_inputs)

    def _compile_forward(
        self, gm: torch.fx.GraphModule, example_inputs: list[Any], *, compilation: _AOTCompilation
    ) -> Callable:
        description = compilation.description
        inputs = description.inputs
        if len(inputs) != len(example_inputs):
            # AOTAutograd changed the inputs (e.g., deduplicated aliased arguments): sources are not positional
            inputs = [SourceRef("unknown", None, (), node.name) for node in gm.graph.nodes if node.op == "placeholder"]
        assumptions, ranges = shape_assumptions(description.symbol_names)
        self.program = CapturedProgram(
            gm,
            list(example_inputs),
            inputs,
            description.symbol_names,
            description.guards,
            [assumption.relation for assumption in assumptions],
            ranges,
            self.last_dynamo_graph,
            self.options,
            assumptions=assumptions,
        )
        if not self.retain_callable:
            raise _CaptureComplete(self.program)
        # Let PyTorch build its output and mutation wrappers for the captured graph.
        from torch._functorch.aot_autograd import make_boxed_func

        def run(*values):
            if self.runtime is None:
                raise _CaptureComplete(self.program)
            return self.runtime(*values, symbols=self.program.check_call(list(values)))

        return make_boxed_func(run)


def capture(
    fn: Callable,
    *args,
    dynamic: bool | None = True,
    dynamic_shapes: Any = None,
    extra_decompositions: Sequence | None = None,
    native_ops: Sequence | None = None,
    simplify: bool = True,
    specialize_float: bool = False,
    fuse_activations: bool = False,
    control_flow: bool = False,
    symbolic_branches: bool = False,
    capture_loops: str = "symbolic",
    _retain_callable: bool = False,
    **kwargs,
) -> CapturedProgram:
    """
    Captures the functional ATen graph of ``fn(*args, **kwargs)`` (a ``torch.nn.Module`` or function) as TorchDynamo
    and AOTAutograd produce it with the DaCe decomposition table, without compiling or executing it.

    The whole call must be captured into one graph: graph breaks raise Dynamo's error, as with ``fullgraph=True``.
    Gradients are not recorded (inference graph).

    With a per-argument ``dynamic_shapes`` specification, only the named dimensions are symbolic: every other
    dimension of the tensor arguments is marked static, so that it is a plain integer in the graph, in the shape
    guards, and in error messages (integer arguments stay symbolic). ``'all'`` and ``None`` leave the decision to
    ``dynamic``.

    :param fn: The module or function.
    :param args: Example arguments. Only their metadata (shapes, strides, dtypes, devices) is used.
    :param dynamic: Passed to ``torch.compile``; ``True`` makes sizes symbolic.
    :param dynamic_shapes: ``'all'`` or a per-argument specification of symbolic dimensions and their names (see
                           :func:`dace.frontend.ml.torch.dynamo.compile`).
    :param extra_decompositions: Additional ATen operators to decompose.
    :param native_ops: ATen operators that must not be decomposed.
    :param simplify: Whether SDFGs built from the capture are simplified.
    :param specialize_float: Treat Python floats (arguments, module attributes) as constants guarded by value, instead
                             of tracing them as 0-d tensor inputs.
    :param fuse_activations: Fold ReLU maps into the convolution nodes feeding them (see
                             :class:`dace.libraries.ml.FuseConvolutionActivation`).
    :param control_flow: Capture Python control flow on tensor data and ``for`` loops over symbolic ranges and
                         tensors as control flow of the graph (see :func:`dace.frontend.ml.torch.dynamo.compile`).
    :param symbolic_branches: With ``control_flow``, capture branches on symbolic sizes as control flow.
    :param capture_loops: With ``control_flow``, ``'symbolic'`` or ``'all'`` (see
                          :func:`dace.frontend.ml.torch.dynamo.compile`).
    :param kwargs: Example keyword arguments.
    :return: The captured program.
    :raises CaptureError: If TorchDynamo or AOTAutograd cannot trace the call.
    """
    target = fn.forward if isinstance(fn, torch.nn.Module) else fn
    signature = inspect.signature(target)
    spec = shapes.normalize(dynamic_shapes, signature)
    if spec is not None and dynamic is False:
        raise ValueError("dynamic_shapes requires dynamic=True (or None)")
    backend = _CaptureBackend(
        retain_callable=_retain_callable,
        dynamic_shapes=spec,
        signature=signature,
        extra_decompositions=extra_decompositions,
        native_ops=native_ops,
        simplify=simplify,
        fuse_activations=fuse_activations,
        control_flow=control_flow,
        symbolic_branches=symbolic_branches,
        capture_loops=capture_loops,
    )
    compiled = torch.compile(fn, backend=backend, dynamic=dynamic, fullgraph=True)
    if spec is not None:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        shapes.check_export_dimensions(bound, spec)
        shapes.mark_arguments(bound, spec, static_by_default=spec != shapes.ALL)

    def invoke(*call_args, **call_kwargs):
        with (
            torch.no_grad(),
            torch._dynamo.config.patch(specialize_float=specialize_float, **CAPTURE_CONFIG),
            # Keep zero and one in the symbolic size range so branches that
            # exclude them leave explicit guards for standalone export to see.
            symbolic_shapes_config.patch(backed_size_oblivious=True),
            without_conv_backend_guards(),
        ):
            return compiled(*call_args, **call_kwargs)

    try:
        invoke(*args, **kwargs)
    except Exception as ex:
        error = ex.inner_exception if isinstance(ex, BackendCompilerFailed) else ex
        complete = next((e for e in _exception_chain(error) if isinstance(e, _CaptureComplete)), None)
        if complete is None:
            raise _capture_error(fn, ex, backend, spec, signature) from _without_internal_frames(ex)
        program = complete.program
    else:
        raise RuntimeError("TorchDynamo did not compile the callable (it may have been skipped); nothing was captured")

    program.owner = fn if isinstance(fn, torch.nn.Module) else None
    program.signature = signature
    program.global_vars = target.__globals__
    from .convertible import _GUARD_PROJECTIONS, guard_evaluators

    evaluators, _ = guard_evaluators(program, program.owner, "capture")
    program.guard_checks = [(name, evaluate, evaluate()) for name, evaluate in evaluators.items()]
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    for guard in program.guards:
        source = guard.source
        project = _GUARD_PROJECTIONS.get(guard.kind)
        if source is not None and source.kind == "argument" and source.root in bound.arguments and project is not None:
            captured = project(source.evaluate(program.owner, bound.arguments, program.global_vars))
            program.argument_guards.append((source, project, captured))
    program.specializations = specializations(backend.shape_env, spec, signature)
    strict = [s for s in program.specializations if s.strict]
    if strict:
        raise _specialization_error(strict) from None

    if _retain_callable:

        def replay(runtime, *call_args, **call_kwargs):
            backend.runtime = runtime
            program.check_call(program.bind(*call_args, **call_kwargs))
            if spec is not None:
                bound = signature.bind(*call_args, **call_kwargs)
                bound.apply_defaults()
                shapes.mark_arguments(bound, spec, static_by_default=spec != shapes.ALL)
            return invoke(*call_args, **call_kwargs)

        program.replay = replay
    return program


# ---------------------------------------------------------------------------------------------- tracing heuristics
@contextlib.contextmanager
def without_conv_backend_guards() -> Iterator[None]:
    """
    Keeps ATen's convolution backend selection from recording shape guards while tracing.

    ``FakeTensorMode`` runs ``torch._C._select_conv_backend`` on the fake operands of every convolution, only to infer
    the memory format of the output. The CPU heuristics of the selection (``ConvParams::use_mkldnn`` in ATen's
    ``Convolution.cpp``) compare the batch size with constants (``input.size(0) >= 16``), so a symbolic batch turns the
    comparison into a shape guard that specializes the traced graph (``N < 16``) and narrows the symbol's value range,
    although every backend computes the same values and, for operands that are not channels-last, the same memory
    format. The selection therefore runs with guards suppressed. Nothing is lost: the shape checks it performs are
    repeated by the meta kernel of the convolution (``calc_conv_nd_return_shape``), which records them, and a check
    that fails for the example sizes still raises.
    """
    original = torch._C._select_conv_backend
    if getattr(original, "__wrapped__", None) is not None:  # Nested use
        yield
        return

    def select(input, weight, *args, **kwargs):
        shape_env = _shape_env_of(input)
        if shape_env is None:
            return original(input, weight, *args, **kwargs)
        with shape_env.suppress_guards():
            return original(input, weight, *args, **kwargs)

    select.__wrapped__ = original
    torch._C._select_conv_backend = select
    try:
        yield
    finally:
        torch._C._select_conv_backend = original


# ---------------------------------------------------------------------------------------------- error reporting
_DYNAMO_SYMBOL = re.compile(r"\bs\d+\b")
#: Dynamo appends the user frames and its own hints to the message; they are reported separately
_DYNAMO_MESSAGE_SUFFIXES = ("\nfrom user code:", "\nSet TORCHDYNAMO_VERBOSE=1")


def _specialization_error(specs: Sequence[Specialization]) -> CaptureError:
    """
    Builds the error raised when a strictly named ``dynamic_shapes`` dimension was specialized to a constant while
    tracing (see :class:`.sources.Specialization`). The capture otherwise succeeds, so the message explains what to
    change rather than reporting a torch failure.
    """
    lines = []
    for spec in specs:
        where = f" ({spec.origin})" if spec.origin else ""
        lines.append(
            f"{spec.name} was specialized to {spec.value} while tracing{where}; the graph is only valid for "
            f"{spec.name} == {spec.value}. Rewrite the loop/branch as a torch op / enable control_flow=True, or mark "
            f"the dimension static."
        )
    return CaptureError("\n".join(lines))


def _capture_error(fn: Callable, ex: BaseException, backend: _CaptureBackend, spec: Any, signature) -> CaptureError:
    """Translates an exception of ``torch.compile`` into a :class:`CaptureError` (see its documentation)."""
    what = type(fn).__name__ if isinstance(fn, torch.nn.Module) else getattr(fn, "__qualname__", repr(fn))
    innermost = list(_exception_chain(ex))[-1]
    message = str(innermost)
    for suffix in _DYNAMO_MESSAGE_SUFFIXES:
        message = message.split(suffix)[0]
    message = message.strip()
    shape_env = backend.shape_env or _shape_env_in(ex)
    if shape_env is not None:
        names = symbol_names_from_sources(shape_env, spec, signature)
        if backend.last_description is not None:
            names.update(backend.last_description.symbol_names)
        message = _substitute_symbols(message, shape_env, names)
    lines = [f"Capturing {what} failed: {type(innermost).__name__}: {message}"]
    frames = next((e.real_stack for e in _exception_chain(ex) if getattr(e, "real_stack", None)), None)
    if frames:
        lines.append("from user code:")
        lines.append("".join(traceback.format_list(frames)).rstrip())
    lines.append("Set TORCHDYNAMO_VERBOSE=1 for the complete stack trace.")
    return CaptureError("\n".join(lines))


def _exception_chain(ex: BaseException) -> Iterator[BaseException]:
    """The exception and the exceptions it was raised from (or during), outermost first."""
    seen = set()
    while ex is not None and id(ex) not in seen:
        seen.add(id(ex))
        yield ex
        ex = ex.__cause__ or ex.__context__


def _without_internal_frames(ex: BaseException) -> BaseException:
    """
    Drops the stack traces of ``ex`` and the exceptions it was raised from unless ``TORCHDYNAMO_VERBOSE=1`` (Dynamo's
    own convention): without it, the traceback consists of Dynamo's internals.
    """
    if not torch._dynamo.config.verbose:
        for e in _exception_chain(ex):
            e.__traceback__ = None
    return ex


def _shape_env_in(ex: BaseException) -> ShapeEnv | None:
    """The shape environment of the fake tensors and symbolic scalars in the frames the exception passed through."""
    for e in _exception_chain(ex):
        tb = e.__traceback__
        while tb is not None:
            for value in list(tb.tb_frame.f_locals.values()):
                shape_env = _shape_env_of(value)
                if shape_env is not None:
                    return shape_env
            tb = tb.tb_next
    return None


def _shape_env_of(value: Any) -> ShapeEnv | None:
    if isinstance(value, ShapeEnv):
        return value
    if isinstance(value, FakeTensorMode):
        return value.shape_env
    if isinstance(value, FakeTensor):
        return value.fake_mode.shape_env
    if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return value.node.shape_env
    return None


def _substitute_symbols(message: str, shape_env: ShapeEnv, names: dict[str, str]) -> str:
    """Replaces Dynamo's symbols in ``message`` by the user's names, or by their example values (hints) if unnamed."""
    hints = getattr(shape_env, "backed_var_to_val", None)
    if hints is None:  # pragma: no cover - older torch
        hints = shape_env.var_to_val
    spelling = {str(sym): names.get(str(sym), str(value)) for sym, value in hints.items()}
    return _DYNAMO_SYMBOL.sub(lambda match: spelling.get(match.group(0), match.group(0)), message)
