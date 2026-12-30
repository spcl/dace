# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Selects how a call is lowered, from its callee and the types of its arguments.

Calls to DaCe programs are inlined, and functions with a replacement use the mechanism that fits them best: operations
on each element, the creation of arrays, or the replacement itself. All other calls run in the Python interpreter.
"""

import ast
from typing import Any

import numpy

from dace import data, dtypes, symbolic
from dace.frontend.python import astutils, preprocessing
from dace.frontend.python.common import DaceSyntaxError, DaceUsageError
from dace.frontend.python.nextgen.lowering import dispatch, fallback, replacement_calls
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
    resolve_access,
    scalar_read_expression,
)
from dace.frontend.python.nextgen.lowering.mechanisms import (
    creation,
    elementwise,
    streams,
)
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement
from dace.frontend.python.nextgen.semantics.inferred import Inferred
from dace.frontend.python.nextgen.semantics.replacement_results import MissingLibraryError
from dace.frontend.python.nextgen.semantics.values import value_expression


def lower_call(target: ast.expr | None, call: ast.Call, statement: ast.stmt, state: LoweringState) -> None:
    """
    Lowers a canonical call, or runs it in the interpreter if it has no native form.

    :param target: The assignment target expression, or None for a bare call.
    """
    from dace.frontend.python.nextgen.lowering.rules import assign, calls  # Deferred: rules import this module

    qualname, callee = state.inference.calls.resolve_callee(call.func)
    if hasattr(call.func, "rebound_value"):
        if call.func.rebound_value is not None:
            reason = f'"{astutils.unparse(call.func.rebound_value)}" can change while the program runs'
        else:
            reason = "checks that a function call does not replace values that the program uses"
        fallback.fallback_to_callback(statement, state, reason, category="rebound-value")
        return
    if _is_forced_callback(call, qualname, callee):
        # The compiled function has a known type, which the program can continue to use
        result = state.inference.calls.infer_call(call)
        if result is None:
            _declare_result_of_missing_library(target, qualname, statement, state)
        elif result.is_data:
            _declare_result(target, result.descriptor, statement)
        reason = f'"frontend.force_callbacks" contains "{state.context.describe_expression(call.func)}"'
        fallback.fallback_to_callback(statement, state, reason, category="forced-callback")
        return
    creation.check_sizes(call, qualname, state)
    if calls.is_sdfg_convertible(callee):
        calls.lower_nested_call(target, call, callee, statement, state)
        return
    with state.attempt(statement, keep_type=True) as attempt:
        if target is None and assign.lower_ufunc_at(call, statement, state):
            return
        if _lower_registry_call(target, call, qualname, statement, state):
            return
        attempt.rollback()
    if attempt.failed:
        return
    category = _call_gap_category(call, qualname, state)
    error = state.context.replacement_results.errors.get(qualname)
    if isinstance(call.func, ast.Attribute):
        receiver = state.inference.calls.bound_descriptor_of(call.func.value)
        if isinstance(receiver, data.Stream):  # Errors of methods are recorded without the name of the object
            error = state.context.replacement_results.errors.get(call.func.attr)
    if isinstance(error, DaceUsageError) or error is not None and qualname.startswith("dace."):
        # There is no Python function to call instead
        message = error.message if isinstance(error, DaceSyntaxError) else str(error)
        raise DaceUsageError(None, statement, f'Invalid call to "{qualname}": {message}') from error
    _declare_result_of_missing_library(target, qualname, statement, state)
    if category == "detected-callback":
        message = f'call to Python callback "{qualname}"'
    else:
        message = f'no lowering for call "{qualname}"' + (f": {error}" if error is not None else "")
    fallback.fallback_to_callback(statement, state, message, category=category)


def _declare_result(target: ast.expr | None, descriptor: data.Data, statement: ast.stmt) -> None:
    """Declares the type of the variable that a callback assigns, unless the program does."""
    if isinstance(target, ast.Name) and getattr(statement, "annotation", None) is None:
        statement.annotation = ast.Constant(value=descriptor)


def _declare_result_of_missing_library(
    target: ast.expr | None, qualname: str, statement: ast.stmt, state: LoweringState
) -> None:
    """Declares the result of a function that only runs in Python because a library such as LAPACK is not installed."""
    error = state.context.replacement_results.errors.get(qualname)
    if isinstance(error, MissingLibraryError) and error.descriptor is not None:
        _declare_result(target, error.descriptor, statement)


def _is_forced_callback(call: ast.Call, qualname: str, callee: Any | None) -> bool:
    """Checks whether the configuration selects a function that can be compiled to run in the interpreter instead."""
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    names = [qualname, astutils.rname(call.func)]
    if isinstance(callee, DaceProgram):
        names += [callee.f.__qualname__, f"{callee.f.__module__}.{callee.f.__qualname__}"]
    elif isinstance(call.func, ast.Attribute) and callee is None:
        names.append(f"numpy.ndarray.{call.func.attr}")
    return preprocessing.is_forced_callback(names)


def _call_gap_category(call: ast.Call, qualname: str, state: LoweringState) -> str:
    """The category of a callback for a call that has no native form (see :mod:`.fallback`)."""
    callback_mapping = state.emitter.root.callback_mapping
    # Preprocessing stores the name of a callback in the call or uses it as the callee
    detected_names = {astutils.rname(call.func), getattr(call.func, "qualname", None), getattr(call, "qualname", None)}
    if detected_names & set(callback_mapping):
        return "detected-callback"
    if isinstance(call.func, ast.Name):
        binding = state.context.resolve(call.func.id)
        if binding is not None and binding.kind == "container":
            descriptor = state.context.containers[binding.container]
            if isinstance(descriptor.dtype, dtypes.pyobject):
                return "pyobject-propagation"
    return f"unknown-call:{qualname}"


def _promote_scalar_arguments(call: ast.Call, state: LoweringState) -> Inferred | None:
    """
    Defines symbols from the integer scalars in the arguments of a call, and infers the type of the call with them.

    Shapes, bounds and axes consist of symbols (see ``doc/extensions/symbolic.rst``, "Symbolic types vs. scalars"), but
    canonicalization stores each compound argument in a container of its own, and the value of a container may only be
    known at run time (``n = counts[0]`` before ``numpy.zeros((n, ))``). The names refer to the symbols until the end of
    the statement (see ``LoweringState.promoted_scalars``).

    :return: The inferred type, or None if symbols do not help. In this case, the program does not change.
    """
    if state.emitter.in_dataflow_scope:
        return None  # Symbols cannot be assigned in a map
    candidates = _promotable_scalar_arguments(call, state)
    if not candidates:
        return None

    with state.transaction() as transaction:
        inferred = _infer_with_symbols(call, candidates, state)
        if inferred is None:
            transaction.rollback()
        return inferred


def _infer_with_symbols(
    call: ast.Call, candidates: list[tuple[str, DataAccess]], state: LoweringState
) -> Inferred | None:
    """Defines a symbol for each candidate (see :func:`_promote_scalar_arguments`)."""
    promoted = False
    for name, access in candidates:
        read = scalar_read_expression(access, state)
        if read is None:
            continue
        symbol_name = state.reusable_index_symbol(read)
        if symbol_name is None:
            symbol_name = state.context.fresh_name(f"__sym_{name.lstrip('_')}_")
            # Containers with this size cannot be returned. The description is part of the error message
            state.context.deferred_symbols[symbol_name] = f'the value of "{state.context.describe_expression(read)}"'
            state.emitter.define_symbol(symbol_name, read, access.descriptor.dtype)
            state.record_index_symbol(read, symbol_name, (access.container,))
        previous = state.context.bindings.get(name)
        state.context.bind_symbol(name, access.descriptor.dtype, symbol_name=symbol_name)
        state.promoted_scalars.append((name, previous, state.context.bindings[name]))
        promoted = True

    inferred = state.inference.calls.infer_call(call) if promoted else None
    if inferred is not None and not _undefined_result_symbols(inferred, state):
        return inferred
    return None


def _undefined_result_symbols(inferred: Inferred, state: LoweringState) -> set[str]:
    """
    The symbols in the shape of a result that nothing defines.

    A replacement may name a symbol after a scalar whose value it needs, such as ``stop`` in ``numpy.arange(stop)``.
    Unless the program assigns the symbol, it would become an argument of the program.
    """
    descriptors: tuple[data.Data, ...] = ()
    if inferred.is_data_tuple:
        descriptors = inferred.descriptors or ()
    elif inferred.is_data and inferred.descriptor is not None:
        descriptors = (inferred.descriptor,)
    undefined: set[str] = set()
    for descriptor in descriptors:
        for size in descriptor.shape:
            undefined |= {name for name in symbolic.symlist(size) if name not in state.context.symbols}
    return undefined


def _promotable_scalar_arguments(call: ast.Call, state: LoweringState) -> list[tuple[str, DataAccess]]:
    """The integer scalars in the arguments of a call, including those in tuples and lists, in their order."""
    found: dict[str, DataAccess] = {}

    def collect(expression: ast.expr) -> None:
        if not isinstance(expression, ast.Name):
            return
        binding = state.context.resolve(expression.id)
        if binding is None:
            return
        if binding.kind == "static":
            for element in state.context.static_values[expression.id].elements:
                collect(element)
            return
        if binding.kind != "container" or expression.id in found:
            return
        if binding.container in state.context.symbolic_scalar_values:
            # Already resolvable as a compile-time expression; inference reads
            # the value straight off the name, so there is nothing to promote.
            return
        descriptor = state.context.containers[binding.container]
        if not isinstance(descriptor, data.Scalar) and tuple(descriptor.shape) != (1,):
            return
        try:
            integral = numpy.issubdtype(descriptor.dtype.type, numpy.integer)
        except TypeError:
            return
        if not integral:
            return  # A non-integer scalar is not a symbol; the ordinary paths report it
        found[expression.id] = DataAccess.whole(binding.container, descriptor)

    for argument in call.args:
        collect(argument)
    for keyword in call.keywords:
        collect(keyword.value)
    return list(found.items())


def _lower_registry_call(
    target: ast.expr | None, call: ast.Call, qualname: str, statement: ast.stmt, state: LoweringState
) -> bool:
    """
    Lowers a call to a function that has a replacement or a more specific mechanism.

    :return: False if there is neither.
    """
    inferred = state.inference.calls.infer_call(call)
    if inferred is None or _undefined_result_symbols(inferred, state):
        inferred = _promote_scalar_arguments(call, state)
    if inferred is None:
        return False
    if inferred.kind in ("constant", "symbolic"):  # The replacement only computes a value, such as ``len(A)``
        if isinstance(target, ast.Name):
            state.context.bind_constant(target.id, inferred.value)
        elif target is not None:
            access = replacement_calls.target_access(target, inferred, statement, state)
            dispatch.compute(access, value_expression(inferred.value), statement, state)
        return True
    if inferred.is_none_output and target is not None:
        return False  # Assigns ``None``
    output = _output_argument(call, state) if inferred.is_data else None

    assigned = replacement_calls.assigned_target
    # Operations on scalars that also have to work in dataflow scopes, where replacements cannot be used
    if target is not None and not call.keywords:
        if qualname == "abs" and len(call.args) == 1:
            operand = call.args[0]
            is_boolean = inferred.is_data and inferred.descriptor.dtype in (dtypes.bool, dtypes.bool_)
            if is_boolean and state.inference.is_python_number(operand):
                result = ast.Assign(targets=[target], value=ast.UnaryOp(op=ast.UAdd(), operand=operand))  # An integer
                lower_statement(ast.fix_missing_locations(ast.copy_location(result, statement)), state)
                return True
            with assigned(target, call, inferred, statement, state) as (target_access, call):
                elementwise.emit_ufunc(target_access, "absolute", call.args, statement, state)
            return True
        if qualname in ("min", "max") and len(call.args) > 1:
            with assigned(target, call, inferred, statement, state) as (target_access, call):
                elementwise.emit_computation(target_access, _nested_extremum(qualname, call), statement, state)
            return True

        # Modulo functions with explicit semantics are operators in tasklet code
        if qualname in symbolic.MODULO_FUNCTIONS and len(call.args) == 2:
            with assigned(target, call, inferred, statement, state) as (target_access, call):
                elementwise.emit_computation(target_access, call, statement, state)
            return True

        if len(call.args) == 1 and state.emitter.in_dataflow_scope:
            cast_dtype = _converter_dtype(qualname)
            if cast_dtype is not None:
                with assigned(target, call, inferred, statement, state) as (target_access, call):
                    elementwise.emit_cast(target_access, cast_dtype, call.args[0], statement, state)
                return True

    power = state.inference.calls.power_operator(call)
    if power is not None and target is not None:
        dispatch.compute(replacement_calls.target_access(target, inferred, statement, state), power, statement, state)
        return True

    # Universal functions are operations on each element, unless they are called through a method
    # (``numpy.add.reduce``) or with arguments such as ``where=``, which replacements implement
    ufunc_form = state.inference.calls.resolve_ufunc_call(call)
    if ufunc_form is not None:
        ufunc, ufunc_method = ufunc_form
        keywords = [keyword.arg for keyword in call.keywords]
        out_access = resolve_access(output, state) if output is not None else None
        if (
            ufunc_method is None
            and keywords == (["out"] if out_access is not None and len(call.args) <= ufunc.nin else [])
            and not inferred.is_data_tuple
            and (target is not None or out_access is not None)
        ):
            if out_access is not None:
                _check_output_type(call, ufunc.nin, out_access, statement, state)
            with assigned(out_access or target, call, inferred, statement, state) as (target_access, value):
                elementwise.emit_ufunc(target_access, ufunc.__name__, value.args[: ufunc.nin], statement, state)
            if out_access is not None and target is not None:  # The call returns its output argument
                result = ast.Assign(targets=[target], value=output)
                lower_statement(ast.fix_missing_locations(ast.copy_location(result, statement)), state)
            return True

    if target is not None and qualname in creation.CREATION_CALLS:
        # Any other argument would be ignored
        if any(
            keyword.arg not in ("dtype", "fill_value", "shape", "strides", "storage", "lifetime", "buffer_size")
            for keyword in call.keywords
        ):
            return False
        with assigned(target, call, inferred, statement, state) as (target_access, call):
            creation.lower_creation(qualname, target_access, call, statement, state)
        return True

    if streams.lower_stream_push(call, statement, state):
        return True

    return replacement_calls.lower_replacement(target, call, inferred, statement, state)


def _nested_extremum(name: str, call: ast.Call) -> ast.expr:
    """
    Returns the code of ``min`` or ``max`` as calls with two arguments: ``max(c, max(b, a))`` for ``max(a, b, c)``. The
    program can call the function by another name.

    Python returns the first argument unless another one is larger, whereas the C++ functions return the last argument
    unless another one is larger. This matters for NaN, which is not larger than any other value.
    """
    result = call.args[0]
    for argument in call.args[1:]:
        function = ast.Name(id=name, ctx=ast.Load())
        result = ast.copy_location(ast.Call(func=function, args=[argument, result], keywords=[]), call)
    return ast.fix_missing_locations(result)


def _converter_dtype(qualname: str) -> dtypes.typeclass | None:
    """The type that a conversion such as ``dace.int64`` or ``float`` returns, or None for any other function."""
    from dace.frontend.python.replacements.array_manipulation import _resolve_converter_dtype

    name = qualname.rsplit(".", 1)[-1]
    if name not in dtypes.TYPECLASS_STRINGS:
        return None
    try:
        return _resolve_converter_dtype(name)
    except Exception:
        return None


def _output_argument(call: ast.Call, state: LoweringState) -> ast.expr | None:
    """
    The output argument of a call, which is either ``out=`` or follows the inputs of a NumPy universal function
    (``numpy.add(A, B, C)``). Returns None if there is none.
    """
    for keyword in call.keywords:
        if keyword.arg == "out":
            return keyword.value
    ufunc_form = state.inference.calls.resolve_ufunc_call(call)
    if ufunc_form is not None:
        ufunc, ufunc_method = ufunc_form
        if ufunc_method is None and len(call.args) > ufunc.nin:
            return call.args[ufunc.nin]
    return None


def _check_output_type(
    call: ast.Call, inputs: int, output: DataAccess, statement: ast.stmt, state: LoweringState
) -> None:
    """
    Checks that a NumPy universal function can store its result in an output argument.

    :param inputs: The number of inputs of the function, which are its first arguments.
    :raises UnsupportedFeatureError: If it cannot, so that NumPy raises its own error.
    """
    result = state.inference.calls.infer_call(ast.Call(func=call.func, args=call.args[:inputs], keywords=[]))
    dtype = result.descriptor.dtype if result is not None and result.is_data else output.descriptor.dtype
    if not numpy.can_cast(dtype.type, output.descriptor.dtype.type, casting="same_kind"):
        message = f"Cannot store {dtype} values in an array of {output.descriptor.dtype}"
        raise state.context.unsupported(message, statement, "ufunc")
