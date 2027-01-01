# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering rule for :class:`OpaqueStmt` markers: statements that must execute in the Python interpreter become
:class:`PythonCallbackNode`\\ s.

The statements become the body of a function, with every name that they read as a parameter:

- A name that refers to a container is an input of the callback, and a name that the statements bind is an output.
  As the value can have another type than the previous one of the name, each output has a new container. Without a
  declared type, it is a ``pyobject`` scalar, which later callbacks can use (see :func:`_replace_container`).
- Symbols, such as loop variables, are passed by value.
- Names of compile-time values and sequences are assigned at the start of the function.
- Other objects of the calling program, such as functions and modules, become constants of the program as well.

Arrays are passed by reference and the called functions may modify them and keep a reference to them, unless all of them
are marked with ``dace.readonly`` or known not to (see :mod:`~..mechanisms.kept_arrays`).
"""

import ast
import builtins
import collections
import inspect
import operator
import types
import typing
from collections.abc import Callable, Iterable
from typing import Any

import numpy

from dace import data, dtypes, symbolic
from dace.config import Config
from dace.frontend.python import astutils, iterators, rebound_values, return_hints
from dace.frontend.python.common import DaceSyntaxError, DaceUsageError, InvalidProgram
from dace.frontend.python.nextgen.canonical.cpa import OpaqueStmt
from dace.frontend.python.nextgen.canonical.effects import MODIFYING_METHODS
from dace.frontend.python.nextgen.canonical.name_flow import NameFlow, name_flow
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.access import DataAccess
from dace.frontend.python.nextgen.lowering.mechanisms import iteration, kept_arrays, numpy_scalars
from dace.frontend.python.nextgen.lowering.registry import LoweringState, rule
from dace.frontend.python.nextgen.provenance import describe_statement
from dace.frontend.python.nextgen.semantics import none_tests
from dace.frontend.python.nextgen.semantics.indexing import NEWAXIS, AxisKind
from dace.frontend.python.nextgen.semantics.type_hints import hint_descriptor, is_declaration, item_hint, return_hint
from dace.frontend.python.preprocessing import python_function
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Functions that do not modify their arguments, unless they call another function (``key=f``). Functions of ``math`` do
#: not either, as they only use numbers. All other functions may modify their arguments.
READONLY_FUNCTIONS = frozenset(
    {abs, all, any, bool, complex, dict, divmod, float, hash, id, int, isinstance, len, list, max, min, pow, print}
    | {range, repr, round, set, sorted, str, sum, tuple, type, zip, enumerate, reversed}
)
#: Functions of ``numpy`` that do not modify their arguments (without an ``out`` argument) and do not return views of
#: them. The same applies to NumPy universal functions.
READONLY_NUMPY_FUNCTIONS = frozenset(
    # Creation
    "arange array copy empty empty_like eye full full_like geomspace identity indices linspace logspace ones ones_like "
    "tri tril triu vander zeros zeros_like diag_indices tril_indices triu_indices "
    # Reductions and statistics
    "all allclose any argmax argmin argwhere array_equal array_equiv average bincount corrcoef correlate "
    "count_nonzero cov cumprod cumsum digitize histogram histogram2d histogram_bin_edges histogramdd amax amin max min "
    "mean median nanargmax nanargmin nancumprod nancumsum nanmax nanmean nanmedian nanmin nanpercentile nanprod "
    "nanquantile nanstd nansum nanvar percentile prod ptp quantile std sum trace trapezoid trapz var "
    # Element-wise functions
    "angle around clip convolve diff ediff1d fix gradient i0 interp isclose iscomplex isneginf isposinf isreal "
    "real_if_close round sinc unwrap where "
    # Combining and reordering, which copy their arguments
    "append argpartition argsort block choose column_stack compress concatenate delete dstack extract flatnonzero "
    "hstack insert lexsort nonzero pad partition repeat resize roll searchsorted select setdiff1d setxor1d intersect1d "
    "in1d isin sort sort_complex stack take take_along_axis tile union1d unique vstack row_stack "
    # Linear algebra
    "cross dot einsum inner kron outer tensordot vdot linalg.cholesky linalg.cond linalg.det linalg.eig linalg.eigh "
    "linalg.eigvals linalg.eigvalsh linalg.inv linalg.lstsq linalg.matrix_norm linalg.matrix_power linalg.matrix_rank "
    "linalg.multi_dot linalg.norm linalg.pinv linalg.qr linalg.slogdet linalg.solve linalg.svd linalg.svdvals "
    "linalg.tensorinv linalg.tensorsolve linalg.vector_norm "
    "fft.fft fft.fft2 fft.fftfreq fft.fftn fft.fftshift fft.hfft fft.ifft fft.ifft2 fft.ifftn fft.ifftshift fft.ihfft "
    "fft.irfft fft.irfft2 fft.irfftn fft.rfft fft.rfft2 fft.rfftfreq fft.rfftn "
    "poly polyadd polyder polydiv polyfit polyint polymul polysub polyval roots "
    # Properties and output
    "array2string array_repr array_str can_cast isscalar may_share_memory min_scalar_type ndim promote_types "
    "result_type save savetxt savez savez_compressed shape shares_memory size "
    # Random numbers
    "random.choice random.normal random.permutation random.poisson random.rand random.randint random.randn "
    "random.random random.random_sample random.seed random.standard_normal random.uniform".split()
)

#: In classes, Python changes names that start with two underscores, unless they end with them as well. In callbacks,
#: names of the frontend have this suffix in classes, and refer to the same object as the name without it.
_NAME_IN_CLASS = "_in_class__"

#: What Python calls for augmented assignments
_IN_PLACE_OPERATORS = {
    ast.Add: operator.iadd,
    ast.Sub: operator.isub,
    ast.Mult: operator.imul,
    ast.MatMult: operator.imatmul,
    ast.Div: operator.itruediv,
    ast.FloorDiv: operator.ifloordiv,
    ast.Mod: operator.imod,
    ast.Pow: operator.ipow,
    ast.LShift: operator.ilshift,
    ast.RShift: operator.irshift,
    ast.BitOr: operator.ior,
    ast.BitXor: operator.ixor,
    ast.BitAnd: operator.iand,
}


@rule(OpaqueStmt)
def lower_opaque(statement: OpaqueStmt, state: LoweringState) -> None:
    if statement.native is not None and iteration.collect_items(statement.native, state):
        return
    if statement.always_raises:
        from dace.frontend.python.nextgen.lowering.rules.raises import lower_raise  # Uses functions of this module

        if lower_raise(statement, state):
            _leave_program(state)
            return
    _report_callback(statement, state)
    statements = [*_passed_functions(statement), *statement.originals]
    statements = [_reconstitute_source(original, state) for original in statements]
    flow = name_flow(statements)

    # Conditionally assigned names keep their value, or are None if they had none
    unassigned = flow.bound - _always_bound(statements)
    _create_modified_lists(statements, flow, statement, state)
    inputs = _CallbackInputs(statement, flow, state)
    kept = _names_with_same_type(statements, flow, state)
    objects = _kept_results(kept, statements, flow, state)
    kept -= objects
    shared = {
        name
        for name in flow.bound - kept
        if name in state.context.bindings
        and state.context.bindings[name].kind == "container"
        and state.context.is_captured(name, flow.reads)
    }
    for name in sorted(kept - flow.modified):
        _separate_array(name, name in flow.reads | unassigned, flow.reads, statement, state)
    live = state.context.live_names
    for name in unassigned - flow.reads - kept:
        if not live.contains(name, live.current()):  # Nothing uses the value, which may be a symbol of an earlier loop
            inputs.values[name] = ast.Constant(value=None)
    # The inputs must be known before the names refer to the results
    for name in sorted(flow.reads | unassigned):
        inputs.add(name)
    for name in sorted(flow.bound - kept):
        _replace_container(name, name in shared, inputs, statement, state, is_object=name in objects)
    for each in statements:
        for node in ast.walk(each):
            inputs.unify_compared_arrays(node)
    initialized = [
        ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value) for name, value in inputs.values.items()
    ]
    names = {**inputs.containers, **inputs.symbols}

    for name in sorted(flow.bound):
        names[name] = state.context.container_of(name)
    _record_references(flow.bound, inputs, state)
    _record_stored_arrays(statements, flow, inputs, state)

    node = tn.PythonCallbackNode(
        code=CodeBlock([ast.fix_missing_locations(each) for each in (*initialized, *statements)]),
        reason=statement.reason,
        names=names,
        inputs=list(inputs.containers),
        outputs=sorted(flow.bound),
        symbols=list(inputs.symbols),
        numpy_scalars=inputs.numpy_scalars,
        result_hints=_result_hints(flow.bound, statement, state),
        modifies_arrays=not all(_is_readonly_call(call, state) for call in _calls(statements)) or bool(flow.modified),
    )

    node.reachable_arrays = _arrays_of_objects(inputs, state)

    # Extend a callback that runs directly before this one, instead of calling the interpreter twice
    previous = _previous_node(statement, state)
    received = _kept_by_callback(statements, flow, inputs, statement, state)
    is_separate = isinstance(previous, tn.PythonCallbackNode) and _receives_result(previous, node, received, state)
    accesses = [call.closure_arrays for each in statement.originals for call in _calls([each]) if _has_accesses(call)]
    if (
        not isinstance(previous, tn.PythonCallbackNode)
        or Config.get_bool("frontend", "dont_fuse_callbacks")
        and not _is_check_of_call(previous, node, state)
        or is_separate
        or not _merge(previous, node, state)
    ):
        node.outlined_function_name = state.context.fresh_callback_name()
        state.emitter.root.callback_mapping[node.outlined_function_name] = node.outlined_function_name
        state.emitter.emit(node)
        previous = node
    for name in node.outputs:
        state.context.record_value(node.names[name])
        state.context.numpy_scalars[node.names[name]] = False
    if accesses:
        state.context.callback_accesses.append((previous, accesses))
    for container, receiver in received.items():
        record_received(container, receiver, state)

    if statement.always_raises:
        _leave_program(state)


def _kept_by_callback(
    statements: list[ast.stmt], flow: NameFlow, inputs: "_CallbackInputs", statement: OpaqueStmt, state: LoweringState
) -> dict[str, kept_arrays.KeptArray]:
    """The arrays that a callback receives and that Python may still refer to afterwards, and who may keep them."""
    context = state.context

    def is_native(name: str) -> bool:
        binding = context.resolve(name)
        container = inputs.containers.get(name) or (binding.container if binding is not None else None)
        return container is not None and not isinstance(context.containers[container].dtype, dtypes.pyobject)

    calls = []
    if Config.get_bool("frontend", "callbacks_may_keep_arrays"):
        calls = [call for call in _calls(statements) if not _is_readonly_call(call, state)]
    if not calls:  # ``values["a"] = A`` stores the array, but ``A[0] = 1`` and ``A += 1`` only change numbers
        objects = [name for name in (*inputs.containers, *flow.modified) if not is_native(name)]
        if not flow.modified or not objects:
            return {}
    copied = {
        value.func.value.id
        for value in inputs.values.values()
        if isinstance(value, ast.Call) and getattr(value.func, "attr", None) == "copy"
        if isinstance(value.func.value, ast.Name)
    }
    # The previous value of a name that the callback assigns has a generated name
    names = {value.id: name for name, value in inputs.values.items() if isinstance(value, ast.Name)}
    result = {}
    for name, container in inputs.containers.items():
        if name not in copied and isinstance(context.containers[container], data.Array):
            name = names.get(name, name) if name.startswith("__previous") else name
            if not _may_reach(name, calls, statements, is_native):
                continue
            result[container] = kept_arrays.describe(name, calls, statement.originals[0], state)
    return result


def _may_reach(name: str, calls: list[ast.Call], statements: list[ast.stmt], is_native: Callable[[str], bool]) -> bool:
    """
    Whether an array can reach one of the given calls, or an object that exists after the statements.

    :param name: The name of the array.
    :param is_native: Whether a name refers to numbers or arrays of numbers.
    """
    aliases, count = {name}, 0
    nodes = [node for statement in statements for node in ast.walk(statement)]
    while len(aliases) > count:  # Names of objects that can refer to the array
        count = len(aliases)
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                sources, targets = [node.body], [ast.Name(node.name, ast.Store())]
            elif isinstance(node, ast.Assign):
                sources, targets = [node.value], node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
                sources, targets = [node.value or ast.Constant(None)], [node.target]
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                sources, targets = [node.iter], [node.target]
            elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                sources, targets = [node.context_expr], [node.optional_vars]
            elif isinstance(node, ast.Match):
                sources, targets = [node.subject], [each for case in node.cases for each in [case.pattern]]
            else:
                continue
            if any(not aliases.isdisjoint(name_flow(source).reads) for source in sources):
                for target in targets:
                    aliases |= {each.id for each in ast.walk(target) if isinstance(each, ast.Name)}
                    aliases |= {each.name for each in ast.walk(target) if getattr(each, "name", None) is not None}
    if any(not aliases.isdisjoint(name_flow(ast.Expr(call)).reads) for call in calls):
        return True
    return any(not is_native(each) for each in aliases & name_flow(statements).modified)


def record_received(container: str, receiver: kept_arrays.KeptArray, state: LoweringState) -> None:
    """Records that Python may refer to an array from now on, and reports the arrays that DaCe allocates."""
    context = state.context
    context.aliases.record_received(container, receiver)
    roots = [root for root in context.aliases.roots(container) if root in context.containers]
    if any(context.containers[root].transient for root in roots):
        state.emitter.report_kept(
            receiver, f'the memory of "{receiver.array}" stays allocated for as long as Python refers to it'
        )


def _receives_result(
    previous: tn.PythonCallbackNode,
    node: tn.PythonCallbackNode,
    received: dict[str, kept_arrays.KeptArray],
    state: LoweringState,
) -> bool:
    """
    Whether a callback may keep an array that the one before it computes. In one callback, it would receive the object
    that the interpreter assigned, instead of the array of the program, which contains a copy of it.
    """
    results = set(previous.output_names) & received.keys()
    for container in results:
        if not Config.get_bool("frontend", "dont_fuse_callbacks"):
            receiver = received[container]
            state.emitter.report_kept(
                receiver,
                f'the call is not combined with the one that computes "{receiver.array}", which needs one more call of '
                "the Python interpreter",
            )
    return bool(results)


def _record_references(results: set[str], inputs: "_CallbackInputs", state: LoweringState) -> None:
    """Records that the objects that a callback assigns can refer to the arrays and objects that it receives."""
    context = state.context

    def is_object(container: str) -> bool:
        return isinstance(context.containers[container].dtype, dtypes.pyobject)

    given = [
        each
        for each in inputs.containers.values()
        if isinstance(context.containers[each], data.Array) or is_object(each)
    ]
    for name in results:
        container = context.container_of(name)
        if given and is_object(container):
            context.aliases.record_reference(container, *given)


def _record_stored_arrays(
    statements: list[ast.stmt], flow: NameFlow, inputs: "_CallbackInputs", state: LoweringState
) -> None:
    """
    Records the arrays that a callback stores in Python lists (``values = [A]``, ``values.append(A)``). The lists refer to
    the arrays, and other objects can refer to the lists, so that later assignments must not overwrite the arrays.
    """
    context = state.context

    def containers_of(name: str) -> set[str]:
        if name in inputs.containers:
            return {inputs.containers[name]}
        return context.containers_of(name)

    def is_object(container: str) -> bool:
        return isinstance(context.containers[container].dtype, dtypes.pyobject)

    given = [*inputs.containers.values()]
    if not any(isinstance(context.containers[each], data.Array) for each in given):
        return
    lists = {name for name in flow.bound if context.sequences.is_owned(name)}
    stored = flow.reads if lists else set()
    if any(map(is_object, given)):  # The analysis includes the arguments of functions that may keep them
        modified = context.sequences.modified_lists(statements)
        lists, stored = lists | modified, stored | modified
    lists = {each for name in lists for each in containers_of(name) if is_object(each)}
    names = {container: name for name in sorted(stored) for container in containers_of(name)}
    stored = {each for name in stored for each in containers_of(name)}
    arrays = sorted(each for each in stored if isinstance(context.containers[each], data.Array))
    if not lists or not arrays:
        return
    for container in lists:
        context.aliases.record_reference(container, *arrays)
    for container in arrays:
        receiver = kept_arrays.describe(names[container], [], statements[0], state)
        context.aliases.record_escape(container, receiver)


def _arrays_of_objects(inputs: "_CallbackInputs", state: LoweringState) -> list[str]:
    """The arrays that a callback can access through its other inputs, which earlier callbacks created."""
    context = state.context
    given = set(inputs.containers.values())
    objects = [each for each in given if isinstance(context.containers[each].dtype, dtypes.pyobject)]
    roots = set().union(*(context.aliases.roots(each) for each in objects)) - given
    return sorted(
        each
        for each in roots
        if each in context.containers
        and isinstance(context.containers[each], data.Array)
        and not isinstance(context.containers[each].dtype, dtypes.pyobject)
    )


def _leave_program(state: LoweringState) -> None:
    """
    Ends the program after an exception, which is raised once the program returns. Maps cannot be left early, and in
    inlined functions, the call rule moves the statements that must not run to other branches.
    """
    if not state.emitter.in_dataflow_scope and not state.context.return_prefix:
        state.emitter.emit(tn.ReturnNode())


def _separate_array(name: str, is_read: bool, used: set[str], statement: OpaqueStmt, state: LoweringState) -> None:
    """
    Gives a name that a callback assigns its own array, if it refers to an array that must not change, such as an
    argument or a part of another array.

    :param name: The name.
    :param is_read: Whether the callback uses the previous value as well.
    :param used: All names that the callback reads.
    :param statement: The statement that runs in the callback.
    :param state: The active lowering state.
    """
    binding = state.context.resolve(name)
    if binding is None or binding.kind != "container" or binding.container in state.context.aliases.reversed:
        return
    descriptor = state.context.containers[binding.container]
    if type(descriptor) not in (data.Array, data.ArrayView, data.ArrayReference) or not state.context.is_captured(
        name, used
    ):
        return
    report_new_array(name, statement, used, state)
    container = state.context.add_container(name, data.Array(descriptor.dtype, descriptor.shape))
    if is_read:
        memlet = Memlet.from_array(binding.container, descriptor)
        state.emitter.emit(tn.CopyNode(target=container, memlet=memlet))
    state.context.bind(name, container)


def report_new_array(name: str, statement: ast.stmt, used: set[str], state: LoweringState) -> None:
    """
    Reports that an assignment to a name does not use the memory of its previous array, if this is only because Python may
    keep the array.
    """
    for receiver in state.context.receivers_capturing(name, used):
        state.emitter.report_kept(
            receiver,
            f'the new value of "{receiver.array}" at line {getattr(statement, "lineno", 0)} needs another array, instead '
            "of the memory of the previous value",
        )


#: Functions with a number as the result, and its type
_NUMBER_FUNCTIONS = types.MappingProxyType({int: int, float: float, bool: bool, len: int})

#: Expressions whose type is not looked up in the statements of a callback
_COMPLEX_EXPRESSIONS = (ast.Call, ast.IfExp, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _names_with_same_type(statements: list[ast.stmt], flow: NameFlow, state: LoweringState) -> set[str]:
    """
    Finds the names that a callback binds, but whose container it can write, because it fits every value that the
    statements assign: The type of the container is declared, or was inferred for the current statement, or the values
    in the statements have the same type.

    :param statements: The statements that run in the callback.
    :param flow: The names that they use.
    """
    context = state.context
    result: set[str] = set()
    candidates: dict[str, dtypes.typeclass] = {}
    for name in flow.bound:
        binding = context.resolve(name)
        if binding is None or binding.kind != "container" or binding.container in context.aliases.reversed:
            continue  # Reversed views only exist in the frontend
        descriptor = context.containers[binding.container]
        if binding.declared or state.typed_targets.get(name) == binding.container:
            result.add(name)
        elif isinstance(descriptor, data.Scalar) and not isinstance(descriptor.dtype, dtypes.pyobject):
            candidates[name] = descriptor.dtype

    values, only_updated = _assigned_values(statements, flow, state)
    for name in only_updated - candidates.keys():  # ``x += y`` changes an array in place
        binding = context.resolve(name)
        if binding is not None and binding.kind == "container" and binding.container not in context.aliases.reversed:
            result.add(name)

    # The type of a value can depend on names that the statements assign as well
    while others := {
        name
        for name, dtype in candidates.items()
        if name not in values
        or any(
            name_flow(value).reads & (flow.bound - candidates.keys() - result) or not _has_type(value, dtype, state)
            for value in values[name]
        )
    }:
        candidates = {name: dtype for name, dtype in candidates.items() if name not in others}
    return result | candidates.keys()


def _kept_results(names: set[str], statements: list[ast.stmt], flow: NameFlow, state: LoweringState) -> set[str]:
    """
    Finds the arrays that a callback both creates and passes to a function that may keep them. If the declared container
    of the name received a copy of the result, the kept array would miss later changes. The name refers to the object.

    :param names: The names whose container the callback could write.
    """
    if not Config.get_bool("frontend", "callbacks_may_keep_arrays"):
        return set()
    context, live = state.context, state.context.live_names.current()
    calls = [call for call in _calls(statements) if not _is_readonly_call(call, state)]
    _, only_updated = _assigned_values(statements, flow, state)
    result = set()
    for name in names - only_updated:
        if not isinstance(context.containers[context.container_of(name)], data.Array):
            continue
        first = next((i for i, each in enumerate(statements) if name in name_flow(each).bound), 0)
        if isinstance(statements[first], ast.Assign):  # Reads the previous value (``x = f(x)``)
            first += 1
        received = [call for call in calls if any(call is each for each in _calls(statements[first:]))]
        if received and (live is None or name in live) and _may_reach(name, received, statements, lambda _: True):
            result.add(name)
            receiver = kept_arrays.describe(name, calls, statements[0], state)
            state.emitter.report_kept(
                receiver,
                f'the statements after line {getattr(statements[0], "lineno", 0)} access "{receiver.array}" in the '
                "Python interpreter, although its type is declared, since they must use the same array as the function",
            )
    return result


def _assigned_values(
    statements: list[ast.stmt], flow: NameFlow, state: LoweringState
) -> tuple[dict[str, list[ast.expr]], set[str]]:
    """
    The values that statements assign to names.

    :return: A tuple of the values of all names for which every assignment shows the value, and the names that are only
        targets of augmented assignments (``x += y``).
    """
    values: dict[str, list[ast.expr]] = {}
    updated: set[str] = set()
    visible: set[int] = set()  # The targets of the assignments below
    nodes = [node for statement in statements for node in ast.walk(statement)]
    for node in nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        elif isinstance(node, ast.For) and iterators.iteration_callable(node.iter, state.context.globals) is range:
            target, value = node.target, ast.Constant(0)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            target = node.target
            value = ast.BinOp(left=ast.Name(target.id, ast.Load()), op=node.op, right=node.value)
            updated.add(target.id)
        else:
            continue
        if isinstance(target, ast.Name):
            values.setdefault(target.id, []).append(value)
            visible.add(id(target))
    others = {
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and id(node) not in visible
    }
    # Names that do not appear as targets are bound by other means, such as an exception handler or import
    result = {name: each for name, each in values.items() if name not in others and name in flow.bound}
    assignments = {
        node.targets[0].id for node in nodes if isinstance(node, ast.Assign) and id(node.targets[0]) in visible
    }
    assignments |= {node.target.id for node in nodes if isinstance(node, ast.AnnAssign) and id(node.target) in visible}
    return result, (updated & flow.bound) - assignments - others


def _has_type(value: ast.expr, dtype: dtypes.typeclass, state: LoweringState) -> bool:
    """Whether an expression is known to have a scalar value of the given type."""
    if isinstance(value, ast.IfExp):
        return _has_type(value.body, dtype, state) and _has_type(value.orelse, dtype, state)
    if isinstance(value, ast.Call):
        _, callee = state.inference.calls.resolve_callee(value.func)
        if callee is None and isinstance(value.func, ast.Name) and state.context.resolve(value.func.id) is None:
            callee = vars(builtins).get(value.func.id)
        return any(
            callee is function and dtypes.typeclass(number) == dtype for function, number in _NUMBER_FUNCTIONS.items()
        )
    if any(isinstance(node, _COMPLEX_EXPRESSIONS) for node in ast.walk(value)):
        return False
    try:
        inferred = state.inference.infer(value)
    except (UnsupportedFeatureError, DaceSyntaxError, InvalidProgram):
        return False
    if inferred.kind == "static" or (inferred.is_data and not isinstance(inferred.descriptor, data.Scalar)):
        return False
    value_type = state.inference.dtype_of(inferred)
    return value_type is not None and value_type == dtype


def _replace_container(
    name: str,
    is_shared: bool,
    inputs: "_CallbackInputs",
    statement: OpaqueStmt,
    state: LoweringState,
    is_object: bool = False,
) -> None:
    """
    Gives a name that a callback assigns a new container, since the previous one of the name can only store values of
    the same type and shape. A container with a Python object can store all values, so it does not change.

    :param name: The name.
    :param is_shared: Whether something else refers to the array as well.
    :param inputs: The inputs of the callback, which include the previous value if the callback uses it.
    :param statement: The statement that runs in the callback.
    :param state: The active lowering state.
    :param is_object: Whether the name must refer to the Python object, although its type is declared.
    """
    context = state.context
    binding = context.resolve(name)
    descriptor = context.containers[binding.container] if binding is not None and binding.container else None
    inferred_container = state.typed_targets.get(name) if not is_object else None
    result = _declared_descriptor(name, statement, state) if not is_object else None
    if descriptor is None or inferred_container is not None:
        pass
    elif isinstance(descriptor.dtype, dtypes.pyobject) and isinstance(descriptor, data.Scalar) and result is None:
        return
    elif isinstance(descriptor, data.Scalar) and isinstance(result, data.Scalar) and descriptor.dtype == result.dtype:
        return
    if name in inputs.containers or name in inputs.symbols:
        # The argument of the callback needs another name than the result, which is another container
        previous = context.fresh_name(f"__previous_{name}")
        inputs.rename(name, previous)
        code = previous
        # The object must not refer to memory of the program, unless something else refers to the array as well
        is_array = descriptor is not None and not isinstance(descriptor, data.Scalar)
        is_untyped = inferred_container is None and result is None
        if is_array and is_untyped and not is_shared:
            code = f"{previous}.copy()"
        inputs.values[name] = ast.parse(code, mode="eval").body
    if inferred_container is not None:
        context.bind(name, inferred_container)
    else:
        _add_result(name, result, statement, state)


def _create_modified_lists(
    statements: list[ast.stmt], flow: NameFlow, statement: OpaqueStmt, state: LoweringState
) -> None:
    """
    Creates the lists that a callback modifies in the interpreter, if they only exist at compile time. The frontend
    usually knows about these lists before (see :mod:`~dace.frontend.python.nextgen.semantics.list_ownership`), so this
    only happens for lists that lowering creates itself.

    :param statements: The code of the callback.
    :param flow: The names that the callback uses.
    :param statement: The statement that runs in the callback.
    :param state: The active lowering state.
    """
    context = state.context
    lists = {name: context.static_value_of(name) for name in flow.reads}
    lists = {name: value for name, value in lists.items() if value is not None and value.kind == "list"}
    if not lists:
        return
    modified = context.sequences.modified_lists(statements)
    for name in sorted(lists.keys() & modified):
        value = lists[name]
        if context.static_value_of(name) is not value or context.sequences.is_argument(name):
            continue  # Another name of a list that was just created, or a list that only the callback uses
        names = [each for each in context.static_values if context.static_value_of(each) is value]
        display = ast.List([astutils.copy_tree(element) for element in value.elements], ast.Load())
        creation = ast.Assign(targets=[ast.Name(name, ast.Store())], value=display)
        ast.fix_missing_locations(ast.copy_location(creation, statement))
        reads = name_flow(display).reads
        lower_opaque(OpaqueStmt(creation, statement.reason, reads, {name}), state)
        for other in names:
            if other != name:
                context.bind(other, context.container_of(name))


def _add_result(name: str, descriptor: data.Data | None, statement: OpaqueStmt, state: LoweringState) -> None:
    """
    Adds a container for a name that a callback defines.

    :param name: The name.
    :param descriptor: The type of the value, or None if nothing declares it, so that it is a Python object.
    :param statement: The statement that runs in the callback.
    :param state: The active lowering state.
    """
    is_typed = descriptor is not None
    if not is_typed:
        _report_untyped_result(name, statement, state)
        descriptor = data.Scalar(dtypes.pyobject())
    container = state.context.add_container(name, descriptor)
    state.context.bind(name, container)
    if not is_typed and _callee_name(statement) is not None:
        _record_object_type(container, statement, state)


def _previous_node(statement: OpaqueStmt, state: LoweringState) -> tn.ScheduleTreeNode | None:
    """
    The node that runs directly before a statement. A check of values and the call that it belongs to can be in one
    callback, although one of them is in the scope of a called function.
    """

    def last_node(children: list[tn.ScheduleTreeNode]) -> tn.ScheduleTreeNode | None:
        for child in reversed(children):
            if not isinstance(child, tn.FunctionCallScope):
                return child
            if child.children:
                has_return = any(isinstance(node, tn.ReturnNode) for node in child.preorder_traversal())
                return None if has_return else last_node(child.children)
        return None

    scope = state.emitter.current_scope
    if all(map(_is_refresh, statement.originals)):
        return last_node(scope.children)
    if scope.children:
        return scope.children[-1]
    while isinstance(scope, tn.FunctionCallScope) and len(scope.parent.children) == 1:
        scope = scope.parent
    previous = scope.parent.children[-2] if isinstance(scope, tn.FunctionCallScope) else None
    if not isinstance(previous, tn.PythonCallbackNode):
        return None
    last = rebound_values.called_function(previous.code.code[-1], state.context.callback_callables)
    return previous if rebound_values.is_start_of_check(last) else None


def _is_check_of_call(previous: tn.PythonCallbackNode, node: tn.PythonCallbackNode, state: LoweringState) -> bool:
    """Whether one of two callbacks only checks the values of attributes before or after the call in the other one."""
    callables = state.context.callback_callables
    first, last = (
        rebound_values.called_function(each, callables) for each in (previous.code.code[-1], node.code.code[0])
    )
    return rebound_values.is_start_of_check(first) or rebound_values.is_end_of_check(last)


def _merge(previous: tn.PythonCallbackNode, node: tn.PythonCallbackNode, state: LoweringState) -> bool:
    """
    Appends a callback to the one that runs directly before it.

    :param previous: The callback to extend.
    :param node: The callback to append.
    :param state: The active lowering state.
    :return: True if the callbacks were merged, or False if they refer to one container with different names, or to
             different containers or values with one name.
    """
    names = {**previous.names, **node.names}
    # Names of compile-time values are local to each callback
    if (name_flow(previous.code.code).bound - set(previous.outputs)) & node.names.keys():
        return False
    if (name_flow(node.code.code).bound - set(node.outputs)) & previous.names.keys():
        return False
    if any(node.names.get(name, container) != container for name, container in previous.names.items()):
        return False
    if len(set(names.values())) != len(names) and (previous.outputs or node.outputs):
        return False
    attributes = ("names", "inputs", "outputs", "symbols", "modifies_arrays", "reachable_arrays", "code", "reason")
    state.context.revision.record_attributes(previous, *attributes, "result_hints", "numpy_scalars")
    # The interpreter already has the object if both callbacks use a name
    scalars = {name: each for name, each in node.numpy_scalars.items() if name not in previous.names}
    previous.numpy_scalars = {**previous.numpy_scalars, **scalars}
    previous.names = names
    previous.inputs += [name for name in node.inputs if name not in previous.outputs and name not in previous.inputs]
    previous.outputs += [name for name in node.outputs if name not in previous.outputs]
    previous.symbols += [name for name in node.symbols if name not in previous.symbols]
    hints = {name: hint for name, hint in previous.result_hints.items() if name not in node.outputs}
    previous.result_hints = {**hints, **node.result_hints}
    previous.modifies_arrays |= node.modifies_arrays
    previous.reachable_arrays = list(dict.fromkeys(previous.reachable_arrays + node.reachable_arrays))
    previous.code = CodeBlock(previous.code.code + node.code.code)
    previous.reason = "; ".join(dict.fromkeys([previous.reason, node.reason]))
    return True


def _always_bound(statements: list[ast.stmt]) -> set[str]:
    """The names that statements bind on every path."""
    result: set[str] = set()
    for statement in statements:
        if isinstance(statement, ast.With):
            result |= _always_bound(statement.body)
        elif not isinstance(statement, (ast.If, ast.For, ast.While, ast.Try, ast.Match, ast.Delete)):
            result |= name_flow(statement).bound
    return result


def _calls(statements: list[ast.stmt]) -> list[ast.Call]:
    return [node for statement in statements for node in ast.walk(statement) if isinstance(node, ast.Call)]


def _has_accesses(call: ast.Call) -> bool:
    """Whether preprocessing found out which arrays a function can access, apart from its arguments."""
    return hasattr(call, "closure_arrays")


def _is_readonly_call(call: ast.Call, state: LoweringState) -> bool:
    """
    Checks whether a call is known neither to modify its arguments, nor to keep a reference to them after it returned,
    except in its result.

    :param call: The call.
    :param state: The active lowering state.
    """
    from dace.frontend.python.interface import is_readonly  # Avoid import loop

    if hasattr(call, "is_readonly"):  # ``dace.readonly(f)(x)``
        return True
    keywords = {keyword.arg for keyword in call.keywords}
    if "out" in keywords or None in keywords:  # ``**arguments`` can contain any argument
        return False
    if isinstance(call.func, ast.Name):
        callee = _global_value(call.func.id, state)
        if callee is None:
            callee = vars(builtins).get(call.func.id)
        name, _ = state.inference.calls.resolve_callee(ast.Constant(value=callee))
    else:
        name, callee = state.inference.calls.resolve_callee(call.func)
    if is_readonly(callee):
        return True
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and len(call.args) <= 1:
        binding, method = state.context.resolve(call.func.value.id), call.func.attr
        descriptor = state.context.containers.get(binding.container) if binding is not None else None
        if isinstance(descriptor, data.Array) and not isinstance(descriptor.dtype, dtypes.pyobject):
            return hasattr(numpy.ndarray, method) and method not in MODIFYING_METHODS  # For example, ``x.tolist()``
    try:
        if callee in READONLY_FUNCTIONS:
            return "key" not in keywords and "default" not in keywords
    except TypeError:  # Unhashable
        return False
    module, _, function = (name or "").partition(".")
    if module == "math":
        return True
    if module != "numpy" or any(isinstance(argument, ast.Starred) for argument in call.args):
        return False
    if isinstance(callee, numpy.ufunc):
        return len(call.args) <= callee.nin
    if function not in READONLY_NUMPY_FUNCTIONS or "copy" in keywords:
        return False
    return len(call.args) <= _position_of_out(callee)


def _position_of_out(function: Any) -> float:
    """Returns the number of positional arguments of a NumPy function that come before its ``out`` argument, if any."""
    try:
        parameters = list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError):  # A few functions in C, which describe their arguments in the documentation
        return 2
    names = [each.name for each in parameters if each.kind is not inspect.Parameter.KEYWORD_ONLY]
    return names.index("out") if "out" in names else float("inf")


def _global_value(name: str, state: LoweringState) -> Any:
    """
    The object that a name refers to outside of the program, or None. Callables that preprocessing detected have
    precedence, since it wraps some of them (e.g., ``async`` functions).
    """
    return state.context.callback_callables.get(name, state.context.globals.get(name))


class _CallbackInputs:
    """
    Finds out how a callback receives the value of each name that it reads.
    """

    def __init__(self, statement: OpaqueStmt, flow: NameFlow, state: LoweringState) -> None:
        """
        :param statement: The statement that runs in the callback, for error messages.
        :param flow: The names that the callback uses.
        :param state: The active lowering state.
        """
        self.statement = statement
        self.flow = flow
        self.state = state
        self.containers: dict[str, str] = {}  #: Names that are passed as an argument, and their containers
        self.symbols: dict[str, str] = {}  #: Names that are passed as an argument, and their symbols
        self.numpy_scalars: dict[str, str] = {}  #: Names of containers that are NumPy scalars, and their types
        #: Names that are assigned at the start of the callback, in this order
        self.values: dict[str, ast.expr] = {}

    def add(self, name: str) -> None:
        """
        Adds a name that the callback reads.

        :param name: The name.
        :raises UnsupportedFeatureError: If the program defines the name, but its value cannot be passed to a callback.
        """
        if name in self.containers or name in self.symbols or name in self.values:
            return
        if name.endswith(_NAME_IN_CLASS):
            source = name.removesuffix(_NAME_IN_CLASS)
            self.add(source)
            self.values[name] = ast.Name(id=source, ctx=ast.Load())
            return
        context = self.state.context
        binding = context.resolve(name)
        if binding is None:
            self._add_global(name)
        elif binding.kind == "container" and binding.container in context.aliases.reversed:
            self._add_reversed_view(name, context.aliases.reversed[binding.container])
        elif binding.kind == "container" and isinstance(context.containers[binding.container], data.Stream):
            # Reading a stream would remove its elements. Operators do not need them, since Python has none for its object.
            if not _only_in_operators(name, self.statement.originals):
                self._fail(f'uses the elements of the stream "{name}", which only its methods can access')
            stream = ast.Name(id=_constant_reference(collections.deque, self.state), ctx=ast.Load())
            self.values[name] = ast.Call(func=stream, args=[], keywords=[])
        elif binding.kind == "container":
            self.add_container(name, binding.container)
        elif binding.kind == "symbol":
            self.symbols[name] = str(context.symbol_of(name))
        elif binding.kind == "constant":
            self._add_value(name, context.constant_values[name])
        else:
            sequence = context.static_values[name]
            for element in sequence.elements:
                self._add_names_of(element)
            display = ast.Tuple if sequence.kind == "tuple" else ast.List
            elements = [astutils.copy_tree(element) for element in sequence.elements]
            self.values[name] = display(elts=elements, ctx=ast.Load())

    def add_container(self, name: str, container: str) -> None:
        """Adds a name that refers to a container. An array with several names is one object (``a is b``)."""
        if isinstance(self.state.context.containers[container], data.Array):
            existing = next((each for each, other in self.containers.items() if other == container), None)
            if existing is not None:
                self.values[name] = ast.Name(id=existing, ctx=ast.Load())
                return
        self.containers[name] = container
        scalar_type = numpy_scalars.scalar_type(container, self.state)
        if scalar_type is not None:
            self.numpy_scalars[name] = scalar_type

    def rename(self, name: str, new_name: str) -> None:
        """Changes the name of an argument, also where the values of other names use it."""
        for arguments in (self.containers, self.symbols, self.numpy_scalars):
            if name in arguments:
                arguments[new_name] = arguments.pop(name)
        replacement = astutils.ASTFindReplace({name: ast.Name(new_name, ast.Load())})
        self.values = {each: replacement.visit(astutils.copy_tree(value)) for each, value in self.values.items()}

    def unify_compared_arrays(self, node: ast.AST) -> None:
        """
        Makes the operands of ``a is b`` the same object if they are the same array. A callback receives a new object
        for each container, although references and arguments can refer to the same array.
        """
        operands = none_tests.identity_operands(node)
        if operands is None or not all(isinstance(operand, ast.Name) for operand in operands):
            return
        names = [operand.id for operand in operands]
        parameters = [self.values.get(name, ast.Name(id=name)) for name in names]
        if not all(isinstance(each, ast.Name) and each.id in self.containers for each in parameters):
            return
        first, second = (each.id for each in parameters)
        descriptors = [self.state.context.containers[self.containers[each]] for each in (first, second)]
        if first == second or not any(isinstance(each, data.Array) for each in descriptors):
            return
        layouts = [f"getattr({each}, '__array_interface__', None)" for each in (first, second)]
        code = f"{first} if {layouts[0]} == {layouts[1]} else {second}"
        self.values.pop(names[1], None)  # Follows the values that it uses
        self.values[names[1]] = ast.parse(code, mode="eval").body

    def _add_reversed_view(self, name: str, view: DataAccess) -> None:
        """Adds a name that refers to an array in the opposite direction, which is a view in Python as well."""
        base = self.state.context.fresh_name(f"__base_{name}")
        self.containers[base] = view.container
        kinds = {slot.axis: slot.kind for slot in view.plan.slots}
        # The first index selects the elements, and the second one defines the order of the axes
        elements = [
            begin if kinds[axis] is AxisKind.DROP else f"({begin}):({end}) + 1:({step})"
            for axis, (begin, end, step) in enumerate(
                [astutils.unparse(astutils.symbolic_ast(each)) for each in bounds] for bounds in view.subset.ranges
            )
        ]
        layout = [
            "None" if entry.kind == NEWAXIS else "::-1" if entry.axis in view.reversed_axes else ":"
            for entry in view.plan.result_layout()
        ]
        value = ast.parse(f"{base}[{', '.join(elements)}][{', '.join(layout)}]", mode="eval").body
        self._add_names_of(value)
        self.values[name] = value

    def _add_global(self, name: str) -> None:
        """Adds a name that the program does not define before this point."""
        context = self.state.context
        value = _global_value(name, self.state)
        if isinstance(value, symbolic.symbol):
            self.symbols[name] = str(value)
        elif isinstance(value, slice):
            self._add_value(name, value)
        elif isinstance(value, ast.FunctionDef):  # The caller has to run this call in a callback
            self._fail(f'uses "{name}", which is a nested function of the caller')
        elif value is not None:
            constant = _constant_reference(value, self.state, name)
            if constant != name:
                self.values[name] = ast.Name(id=constant, ctx=ast.Load())
        elif name in self.flow.bound:
            self.values[name] = ast.Constant(value=None)
        elif name in ("Min", "Max"):  # Functions in symbolic expressions, such as the size of ``A[:n] + A[:m]``
            function = _constant_reference(min if name == "Min" else max, self.state)
            self.values[name] = ast.Name(id=function, ctx=ast.Load())
        elif name in context.symbols:  # For example, the loop variable of a caller in an argument
            self.symbols[name] = name
        elif name in context.constants:  # An object that ``_constant_reference`` added
            pass
        elif name.startswith("__") or name in context.assigned_source_names:
            self._fail(f'uses "{name}", which has no value there')

    def _add_value(self, name: str, value: Any) -> None:
        """Adds a name that refers to a compile-time value, which can be an expression."""
        from dace.frontend.python.nextgen.semantics.inferred import (  # Avoid import loop
            is_literal_constant,
            is_symbolic_slice,
        )

        if symbolic.issymbolic(value):
            value = astutils.symbolic_ast(value)  # The callback receives the values of the symbols
        elif is_symbolic_slice(value):
            function = ast.Name(id=_constant_reference(slice, self.state), ctx=ast.Load())
            parts = [astutils.symbolic_ast(each) for each in (value.start, value.stop, value.step)]
            value = ast.Call(func=function, args=parts, keywords=[])
        if isinstance(value, ast.expr):
            self._add_names_of(value)
            self.values[name] = astutils.copy_tree(value)
        elif is_literal_constant(value):
            self.values[name] = ast.Constant(value=value)
        else:
            self.values[name] = ast.Name(id=_constant_reference(value, self.state), ctx=ast.Load())

    def _add_names_of(self, expression: ast.expr) -> None:
        for name in sorted(name_flow(expression).reads):
            self.add(name)

    def _fail(self, problem: str) -> None:
        raise self.state.context.unsupported(f"A Python callback {problem}", self.statement, "callback-input")


def _declared_descriptor(name: str, statement: OpaqueStmt, state: LoweringState) -> data.Data | None:
    """
    Returns the descriptor that the program declares for a result of the statement, or None. It can be declared by an
    annotation with a DaCe type (``a: dace.float64[20] = f(b)``), also of another assignment to the name, or by the
    return type hint of the called function, which can be any type.
    """
    from dace.frontend.python.nextgen.lowering.rules.assign import annotation_descriptor

    for original in statement.originals:
        for node in ast.walk(original):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if isinstance(target, ast.Tuple):
                # The hint of a tuple declares each of its elements (``x, y = f()`` with ``def f() -> tuple[int, float]``)
                descriptor = _element_hint_descriptor(name, target, node.value, state)
                if descriptor is not None:
                    return descriptor
            if not isinstance(target, ast.Name) or target.id != name:
                continue
            descriptor = annotation_descriptor(getattr(node, "annotation", None), state, declarations_only=True)
            if descriptor is not None:
                return descriptor
            descriptor = _return_hint_descriptor(node.value, state)
            if descriptor is not None:
                return descriptor
    # An annotation applies to the variable, and not only to one assignment (``x: dace.float64 = 0`` before ``x, y = f()``)
    return annotation_descriptor(state.context.name_facts.annotations.get(name), state, declarations_only=True)


def _return_hint_descriptor(value: ast.expr, state: LoweringState) -> data.Data | None:
    """Returns the descriptor from the return type hint of the function that a value calls, or None if there is none."""
    return hint_descriptor(_hint_of_call(value, state))


def _element_hint_descriptor(name: str, target: ast.Tuple, value: ast.expr, state: LoweringState) -> data.Data | None:
    """
    Returns the descriptor of a name in a tuple that is assigned the result of a function, from the return type hint of
    the function (``tuple[int, float]``), or None if the hint does not define it.
    """
    hint = _hint_of_call(value, state)
    if typing.get_origin(hint) is not tuple or len(typing.get_args(hint)) != len(target.elts):
        return None
    for element, element_hint in zip(target.elts, typing.get_args(hint)):
        if isinstance(element, ast.Name) and element.id == name:
            return hint_descriptor(element_hint)
    return None


def _hint_of_call(value: ast.expr, state: LoweringState) -> Any | None:
    """Returns the return type hint of the function that a value calls, or None if there is none."""
    if not isinstance(value, ast.Call):
        return None
    try:
        _, callee = state.inference.calls.resolve_callee(value.func)
    except Exception:
        return None
    if isinstance(value.func, ast.Name) and (callee is None or hasattr(value.func, "rebound_value")):
        callee = _global_value(value.func.id, state)  # Also a method of an object, which preprocessing gave a name
    if callee is len:
        return dtypes.int64
    if callee is next and value.args:
        return item_hint(iteration.object_hint(value.args[0], state))
    return return_hint(callee)


def _result_hints(names: Iterable[str], statement: OpaqueStmt, state: LoweringState) -> dict[str, tuple[str, str]]:
    """
    Finds the results whose type is defined by a return type hint that is not a DaCe type.

    :param names: The names that the statement binds.
    :param statement: The statement that runs in the callback.
    :param state: The active lowering state.
    :return: The function and the hint of each of these results, for error messages.
    """
    from dace.frontend.python.nextgen.lowering.rules.assign import annotation_descriptor

    result: dict[str, tuple[str, str]] = {}
    for assignment in (node for original in statement.originals for node in ast.walk(original)):
        if not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1:
            continue
        if annotation_descriptor(getattr(assignment, "annotation", None), state, declarations_only=True) is not None:
            continue  # The declaration of the variable defines the type instead
        hint, target = _hint_of_call(assignment.value, state), assignment.targets[0]
        pairs = [(target, hint)]
        if isinstance(target, ast.Tuple) and typing.get_origin(hint) is tuple:
            pairs = list(zip(target.elts, typing.get_args(hint)))
        for each, element_hint in pairs:
            if not isinstance(each, ast.Name) or each.id not in names or is_declaration(element_hint):
                continue
            if hint_descriptor(element_hint) is not None:
                function = getattr(assignment.value.func, "qualname", None) or astutils.rname(assignment.value.func)
                result[each.id] = function, getattr(element_hint, "__name__", str(element_hint))
    return result


def _record_object_type(container: str, statement: OpaqueStmt, state: LoweringState) -> None:
    """Records the type of a container with the result of a call, if it is known."""
    value = statement.original.value if isinstance(statement.original, (ast.Assign, ast.AnnAssign)) else None
    if not isinstance(value, ast.Call):
        return
    _, callee = state.inference.calls.resolve_callee(value.func)
    if callee is iter and value.args:
        hint = iteration.object_hint(value.args[0], state)
    else:
        hint = callee if isinstance(callee, type) else return_hint(callee)
    if hint is not None:
        state.context.object_types[container] = hint


def _callee_name(statement: OpaqueStmt) -> str | None:
    """Returns the name of the function that the statement calls, or None if it does not call exactly one function."""
    names = set()
    for original in statement.originals:
        for node in ast.walk(original):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Lambda):
                names.add("lambda")
            elif isinstance(node, ast.Call) and not hasattr(node, "described_as"):
                names.add(getattr(node.func, "qualname", None) or astutils.rname(node.func))
    return next(iter(names)) if len(names) == 1 else None


def _program_without_callbacks(statement: OpaqueStmt, state: LoweringState) -> str | None:
    """
    Returns the name of the program with ``no_callbacks=True`` that a callback would run a part of, or None. This is the
    current program or one of its callers, or a program that the statement calls, which would run in Python as well.
    """
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    if state.context.no_callbacks is not None:
        return state.context.no_callbacks
    for call in _calls(statement.originals):
        _, callee = state.inference.calls.resolve_callee(call.func)
        if isinstance(callee, DaceProgram) and callee.no_callbacks:
            return callee.name
    return None


def _report_callback(statement: OpaqueStmt, state: LoweringState) -> None:
    """
    Warns that a statement will run in the Python interpreter, and names the expression, the reason, and what the user
    can do about it. This is the only sign of a callback, which can slow the program down considerably. There is no
    warning for statements that raise an exception, as they run at most once.

    In programs with ``no_callbacks=True``, each callback is an error instead.
    """
    if any(_is_refresh(original) for original in statement.originals):
        return
    program = _program_without_callbacks(statement, state)
    if statement.always_raises and program is None:
        return
    callee = _callee_name(statement)
    subject = f'from function "{callee}"' if callee else "for a statement"
    line = getattr(statement, "lineno", 0)
    sources = state.context.expression_sources
    # Statements that only exist in this frontend, such as tasklets, are restored to print them
    simple = (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)
    originals = [
        each if isinstance(each, simple) else _reconstitute_source(each, state) for each in statement.originals
    ]
    code = "; ".join(dict.fromkeys(describe_statement(original, sources) for original in originals))
    if statement.always_raises:
        subject = "for a statement that raises an exception"
        advice = (
            "To compile it, only use numbers, array elements and sizes of arrays in the exception. To skip such "
            'statements, set the configuration entry "frontend.raise_statements" to "ignore_all".'
        )
    elif statement.reason.startswith("[pyobject-propagation]"):
        advice = (
            "To compile it, declare the type of the object, for example with an annotation (a: dace.float64[20] = f(b)) "
            "or a return type hint of the function that creates it."
        )
    elif statement.reason.startswith("[rebound-value]"):
        subject = "for a value that a called function may have assigned"
        advice = "To avoid it, use the value before the call, or return it from the function."
    elif callee and not statement.reason.startswith("[forced-callback]"):
        advice = (
            "To compile it, place a @dace.program decorator on the function, or register a replacement through "
            '"dace.frontend.common.op_repository".'
        )
    else:
        advice = ""
    description = (
        f"{subject}\n"
        f'  in File "{state.context.filename}", line {line}\n'
        f"  code: {code}\n"
        f"  reason: {statement.reason}\n{advice}".rstrip()
    )
    if program is not None:
        state.emitter.reject_callback(program, description)
        return
    state.emitter.warn(f"Performance warning: Automatically creating callback to the Python interpreter {description}")


def _is_refresh(statement: ast.stmt) -> bool:
    """Whether a statement was added after a function call, to read values again or to check that they are the same."""
    value = statement.value if isinstance(statement, (ast.Assign, ast.Expr)) else None
    return isinstance(value, ast.Call) and (hasattr(value.func, "is_refresh") or hasattr(value.func, "guard"))


def _report_untyped_result(name: str, statement: OpaqueStmt, state: LoweringState) -> None:
    """
    Warns about a callback result without a declared type, which becomes an opaque Python object.

    :raises DaceUsageError: If the ``frontend.typed_callbacks_only`` configuration entry is set.
    """
    if _program_without_callbacks(statement, state) is not None:
        return  # The callback itself is an error
    callee = _callee_name(statement)
    subject = f'of function call "{callee}"' if callee else f'of the value assigned to "{name}"'
    line = getattr(statement, "lineno", 0)
    if statement.reason.startswith("[rebound-value]"):
        value = state.context.describe_expression(statement.original.value)
        subject = f'of "{value}"'
    message = (
        f"Cannot infer return type {subject}:\n"
        f'  in File "{state.context.filename}", line {line}\n'
        "To ensure that the return types can be inferred, try to extract the call to a "
        "separate statement and annotate the return values. For example: "
        "a: dace.int32 = call(b, c).\n"
        "The type of an attribute can also be declared in its class or constructor (self.a: float = 1).\n"
        "To enforce only callbacks with explicit return types, set the "
        "`frontend.typed_callbacks_only` configuration entry to True."
    )
    if Config.get_bool("frontend", "typed_callbacks_only"):
        raise DaceUsageError(None, statement, message)
    state.emitter.warn(message)


def _constant_reference(value: object, state: LoweringState, name: str | None = None) -> str:
    """
    Registers an object as a constant of the program, which callbacks can use.

    :param value: The object.
    :param state: The active lowering state.
    :param name: The preferred name, which is used if it does not refer to another object.
    :return: The name of the constant.
    """
    value = python_function(value)
    constants = state.context.constants
    if name is not None and (name not in constants or _is_same_object(constants[name][1], value)):
        constants.setdefault(name, (data.Scalar(dtypes.pyobject()), value))
        return name
    for existing_name, (_, existing) in constants.items():
        if _is_same_object(existing, value):
            return existing_name
    name = state.context.fresh_name("__nextgen_object")
    constants[name] = (data.Scalar(dtypes.pyobject()), value)
    return name


def _is_same_object(first: object, second: object) -> bool:
    """Whether two objects are the same, including those that are created again each time they are accessed."""
    if first is second:
        return True
    created = (types.MethodType, return_hints.CheckedFunction, return_hints.ReturnCheck, return_hints.TupleCheck)
    return isinstance(first, created) and type(first) is type(second) and first == second


def _passed_functions(statement: OpaqueStmt) -> list[ast.stmt]:
    """The nested functions that a statement contains as arguments, where preprocessing inserts their definitions."""
    nodes = (node for original in statement.originals for node in ast.walk(original))
    values = [node.value for node in nodes if isinstance(node, ast.Constant)]
    return list({value.name: value for value in values if isinstance(value, ast.FunctionDef)}.values())


def _only_in_operators(name: str, statements: list[ast.stmt]) -> bool:
    """Whether all uses of a name are operands of binary operators, or calls of the object itself."""
    nodes = [node for statement in statements for node in ast.walk(statement)]
    operands = [each for node in nodes if isinstance(node, ast.BinOp) for each in (node.left, node.right)]
    operands += [node.func for node in nodes if isinstance(node, ast.Call)]
    allowed = {id(each) for each in operands}
    return all(id(node) in allowed for node in nodes if isinstance(node, ast.Name) and node.id == name)


def _has_object_operand(node: ast.BinOp, state: LoweringState) -> bool:
    """Whether an operand is a Python object, which can define the operator."""
    for operand in (node.left, node.right):
        try:
            inferred = state.inference.infer(operand)
        except (UnsupportedFeatureError, DaceSyntaxError):
            continue
        if inferred.is_pyobject or inferred.has_operator_methods:
            return True
    return False


def _is_struct_field(node: ast.Attribute, state: LoweringState) -> bool:
    """Whether an attribute access names a field of a struct-typed container."""
    if not isinstance(node.value, ast.Name):
        return False
    binding = state.context.resolve(node.value.id)
    if binding is None or binding.kind != "container":
        return False
    descriptor = state.context.containers.get(binding.container)
    dtype = getattr(descriptor, "dtype", None)
    return isinstance(dtype, dtypes.struct) and node.attr in dtype.fields


def _reconstitute_source(statement: ast.stmt, state: LoweringState) -> ast.stmt:
    """
    Copies a statement and restores a form that the Python interpreter can run:

    - Objects that preprocessing embedded as constants become names again.
    - Markers of canonicalization, such as :class:`OpaqueStmt`, become their original statements.
    - Names that the frontend created are changed in classes (see :data:`_NAME_IN_CLASS`).
    - Fields of containers with a struct type (``a.x``) become subscripts (``a['x']``), as in NumPy.
    - ``A = A + b`` becomes ``A += b`` if it was one, since Python updates an array ``A`` in place. If canonicalization
      had to read ``A`` before (``t = A; A = t + b``), it becomes ``A = operator.iadd(t, b)``.
    """
    from dace.frontend.python.nextgen.canonical.cpa import ExplicitTasklet, NamedRegionStmt, OpaqueStmt
    from dace.frontend.python.nextgen.semantics.inferred import is_literal_constant

    class _Restorer(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.stmt:
            update, value = getattr(node, "augmented_op", None), node.value
            self.generic_visit(node)
            separate = getattr(node, "separate_update", None)
            # Otherwise, it is not an augmented assignment in the program (``A = A + x``)
            is_update = isinstance(value, ast.BinOp) and type(value.op) is type(update)
            is_update = is_update and not hasattr(node, "accumulator_side")
            if is_update and astutils.unparse(value.left) != astutils.unparse(node.targets[0]):
                if isinstance(value.left, ast.Name) and isinstance(node.targets[0], ast.Name):
                    separate = update  # The target refers to a new container (see ``_assign_new_container``)
                is_update = False
            if separate is not None and isinstance(value, ast.BinOp):
                # The previous value has another name, and may be an object that changes in place
                function = _constant_reference(_IN_PLACE_OPERATORS[type(separate)], state)
                arguments = [value.left, value.right]
                node.value = ast.Call(func=ast.Name(id=function, ctx=ast.Load()), args=arguments, keywords=[])
                return node
            if not is_update:
                return node
            return ast.copy_location(ast.AugAssign(target=node.targets[0], op=update, value=value.right), node)

        def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
            # In Python, fields of these containers are not attributes, and the error could not leave the callback
            self.generic_visit(node)
            if not _is_struct_field(node, state):
                return node
            subscript = ast.Subscript(value=node.value, slice=ast.Constant(value=node.attr), ctx=node.ctx)
            return ast.copy_location(subscript, node)

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.stmt:
            self.generic_visit(node)
            flow = name_flow(node.body)
            names = {name for name in flow.reads - flow.bound if name.startswith("__") and not name.endswith("__")}
            for each in (each for part in node.body for each in ast.walk(part)):
                if isinstance(each, ast.Name) and each.id in names:
                    each.id += _NAME_IN_CLASS
            return node

        def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
            # The method of an object can keep or change the other operand, as any function that the program calls
            is_call = isinstance(node.op, (ast.LShift, ast.RShift)) and _has_object_operand(node, state)
            self.generic_visit(node)
            if not is_call:
                return node
            shift = operator.lshift if isinstance(node.op, ast.LShift) else operator.rshift
            function = ast.Name(id=_constant_reference(shift, state), ctx=ast.Load())
            return ast.copy_location(ast.Call(func=function, args=[node.left, node.right], keywords=[]), node)

        def visit_Call(self, node: ast.Call) -> ast.expr:
            # The name of an embedded callable can be the whole call expression. Only the function is needed here.
            restored = self._restore_constant(node.func)
            if restored is not None:
                if isinstance(restored, ast.Call):
                    restored = restored.func
                program = node.func.value
                if not isinstance(restored, ast.Name) and python_function(program) is not program:
                    # The attribute ``self.method`` is the compiled program instead of the original function
                    restored = ast.Name(id=_constant_reference(program, state), ctx=ast.Load())
                node.func = ast.copy_location(restored, node.func)
            return self.generic_visit(node)

        def visit_Constant(self, node: ast.Constant) -> ast.expr:
            restored = self._restore_constant(node)
            if restored is None:
                return node
            return ast.copy_location(restored, node)

        def _restore_constant(self, node: ast.expr) -> ast.expr | None:
            """Returns the source expression of an embedded object, or None for literals and other expressions."""
            if not isinstance(node, ast.Constant) or is_literal_constant(node.value):
                return None
            if isinstance(node.value, ast.FunctionDef):
                return ast.Name(id=node.value.name, ctx=ast.Load())
            qualname = getattr(node, "qualname", None)
            if qualname is not None:
                try:
                    return ast.parse(qualname, mode="eval").body
                except SyntaxError:
                    pass
            # There is no source expression, so refer to the object as a constant of the program
            return ast.Name(id=_constant_reference(node.value, state), ctx=ast.Load())

        def visit_OpaqueStmt(self, node: OpaqueStmt) -> ast.stmt | list[ast.stmt]:
            originals = [self.visit(original) for original in node.originals]
            return originals[0] if len(originals) == 1 else originals

        def visit_NamedRegionStmt(self, node: NamedRegionStmt) -> ast.stmt:
            return self._with_block("named", [ast.Constant(node.label)], node.body, node)

        def visit_ExplicitTasklet(self, node: ExplicitTasklet) -> ast.stmt:
            # The interpreter supports ``with dace.tasklet:``. The bodies of ``@dace.map`` functions have no original
            # statement.
            if node.original is not None:
                return self.visit(node.original)
            return self._with_block("tasklet", [], node.statements, node)

        def _with_block(self, name: str, arguments: list[ast.expr], body: list[ast.stmt], node: ast.stmt) -> ast.With:
            """Creates a ``with dace.<name>:`` statement."""
            context = ast.Attribute(value=ast.Name(id="dace", ctx=ast.Load()), attr=name, ctx=ast.Load())
            if arguments:
                context = ast.Call(func=context, args=arguments, keywords=[])
            block = ast.With(items=[ast.withitem(context_expr=context, optional_vars=None)], body=body)
            return ast.copy_location(self.generic_visit(block), node)

        def visit_ExplicitConsume(self, node) -> ast.stmt:
            # Canonicalization always stores the original function
            return self.visit(node.original)

    return ast.fix_missing_locations(_Restorer().visit(astutils.copy_tree(statement)))
