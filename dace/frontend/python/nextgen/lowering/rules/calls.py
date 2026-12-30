# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering rules for canonical calls, either in an assignment or as a statement.

:func:`~dace.frontend.python.nextgen.lowering.call_dispatch.lower_call` chooses how a call is lowered. This module inlines
nested ``@dace.program`` functions and creates calls to objects that can be converted to an SDFG.
"""

import ast
import builtins
import contextlib
import copy
import dataclasses
import dis
import functools
import inspect
import textwrap
import types
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import sympy

from dace import data, dtypes, symbolic
from dace.config import Config
from dace.frontend.python import astutils, parse_session, preprocessing
from dace.frontend.python.call_analysis import static_attribute
from dace.frontend.python.common import (
    DaceSyntaxError,
    DaceUsageError,
    InvalidProgram,
    SDFGConvertible,
    closure_array_identities,
    closure_constant_descriptor,
    containers_of_keywords,
    interpreter_callable,
)
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import (
    CallerVisibleError,
    RuntimeSizeError,
    UnsupportedFeatureError,
    sdfg_expression,
)
from dace.frontend.python.nextgen.lowering import call_dispatch, fallback, parse_cache
from dace.frontend.python.nextgen.lowering.access import DataAccess, indirect_index_reads, resolve_access
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise, kept_arrays, overlap, streams
from dace.frontend.python.nextgen.lowering.registry import (
    LoweringState,
    RecordedCall,
    internal_error,
    lower_statement,
    rule,
)
from dace.frontend.python.nextgen.lowering.rules.dataflow_explicit import lower_container_memlet
from dace.frontend.python.nextgen.lowering.rules.returns import (
    always_returns,
    check_return_statements,
    check_returned,
    is_none_constant,
    returns_in,
)
from dace.frontend.python.nextgen.provenance import EXPRESSION_SOURCE_ATTRIBUTE
from dace.frontend.python.nextgen.semantics.inferred import is_symbolic_slice
from dace.frontend.python.nextgen.semantics.values import StaticSequence
from dace.frontend.python.return_hints import ReturnHint
from dace.sdfg.analysis.schedule_tree import frontend_nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.copying import copy_sdfg
from dace.sdfg.replace import replace_properties_dict
from dace.utils import find_new_name, prod


def lower_call_assign(statement: ast.Assign, state: LoweringState) -> None:
    """Lowers ``target = f(args...)``."""

    target = statement.targets[0]
    if (
        isinstance(target, ast.Subscript)
        and indirect_index_reads(target, state)
        and state.inference.calls.infer_call(statement.value) is not None
    ):
        # Only assignments of computed values support an index that depends on data (``x[columns[j]] = f(y)``)
        name = state.context.fresh_name("__call")
        for assigned, value in (
            (ast.Name(id=name, ctx=ast.Store()), statement.value),
            (target, ast.Name(id=name, ctx=ast.Load())),
        ):
            step = ast.copy_location(ast.Assign(targets=[assigned], value=value), statement)
            lower_statement(ast.fix_missing_locations(step), state)
        return

    call_dispatch.lower_call(statement.targets[0], statement.value, statement, state)


@rule(ast.Expr)
def lower_expression_statement(statement: ast.Expr, state: LoweringState) -> None:
    """Lowers a call without a result, or a memlet between two containers (``tmp << A``, ``A[i] >> stream(-1)``)."""

    if isinstance(statement.value, ast.Call):
        call_dispatch.lower_call(None, statement.value, statement, state)
        return
    if cpa.is_shift_statement(statement):
        if not lower_container_memlet(statement, state):
            fallback.fallback_to_callback(statement, state, "Expression statement")
        return
    raise UnsupportedFeatureError("Unsupported expression statement", node=statement, category="opaque-syntax:Expr")


def is_sdfg_convertible(callee: Any) -> bool:
    """Whether a resolved callee is a nested DaCe program, an SDFG, or any object with an ``__sdfg__`` attribute."""
    if callee is None:
        return False
    from dace.sdfg import SDFG  # Avoid import loop

    return isinstance(callee, SDFG) or hasattr(callee, "__sdfg__")


def is_inlined(callee: Any) -> bool:
    """Whether calls to an object are inlined, which only applies to nested DaCe programs without ``inline=False``."""
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    return isinstance(callee, DaceProgram) and callee.inline and Config.get_bool("frontend", "function_call_regions")


def can_parse_in_worker(callee: Any) -> bool:
    """Whether the SDFG of a called object can be created in another thread or process."""
    if isinstance(callee, SDFGConvertible):
        return callee.can_parse_in_worker
    # As everywhere in the frontend, other classes only need to define ``__sdfg__``
    return hasattr(callee, "__sdfg__") and getattr(callee, "can_parse_in_worker", True)


def _creates_new_sdfg(callee: Any) -> bool:
    """Whether the SDFG of a call belongs to the call, so that it does not need to be copied."""
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    if isinstance(callee, (DaceProgram, SDFGConvertible)):
        return isinstance(callee, DaceProgram) or callee.creates_new_sdfg
    return static_attribute(type(callee), "creates_new_sdfg", False) is True  # See ``can_parse_in_worker``


def _record_call(callee: Any, call: ast.Call, state: LoweringState) -> None:
    """Records a call for a worker, which creates its SDFG."""
    given = sdfg_call_arguments(call, state) if can_parse_in_worker(callee) else None
    if given is not None:
        convert = functools.partial(create_callee_sdfg, callee, *given)
        state.recorded_calls.append(RecordedCall(callee, *given, convert))


def lower_nested_call(
    target: ast.expr | None, call: ast.Call, callee: Any, statement: ast.stmt, state: LoweringState
) -> None:
    """
    Lowers a call to a nested ``@dace.program``, which is inlined into a :class:`FunctionCallScope`, or to an SDFG
    (:class:`SDFGCallNode`).

    An inlined callee uses the containers of the caller directly, and its own containers receive unique names in the
    shared repository. Calls that cannot be inlined (recursion, unsupported arguments, or callees that cannot be parsed)
    become callbacks before any node is emitted.
    """
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop
    from dace.sdfg import SDFG

    if is_inlined(callee):
        _inline_nested_call(target, call, callee, statement, state)
        return
    if state.recorded_calls is not None:
        _record_call(callee, call, state)
        return
    session = parse_session.current_session()
    with session.lock_of(callee) if session is not None else contextlib.nullcontext():
        # ``to_sdfg`` of a DaCe program creates a new SDFG, but other objects can return the same one for each call
        sdfg, owns_sdfg = callee, False
        if not isinstance(callee, SDFG):
            sdfg, owns_sdfg = _convertible_to_sdfg(callee, call, state)
        if sdfg is not None:
            _lower_sdfg_call(target, call, sdfg, statement, state, callee, owns_sdfg)
            return
    if isinstance(callee, DaceProgram) and callee.inline:
        _inline_nested_call(target, call, callee, statement, state)
        return
    fallback.fallback_to_callback(
        statement,
        state,
        "SDFG-convertible callee could not produce an SDFG",
        category="inline-fallback:no-sdfg",
    )


def _inline_nested_call(
    target: ast.expr | None, call: ast.Call, callee: Any, statement: ast.stmt, state: LoweringState
) -> None:
    """
    Lowers a call to a nested ``@dace.program`` to a :class:`FunctionCallScope` with the body of the program. If this
    fails, the interpreter runs the original function of the program.
    """
    if isinstance(target, ast.Name) and state.context.sequences.receives_list(target.id):
        fallback.fallback_to_callback(
            statement,
            state,
            f'the program modifies the list that "{callee.name}" returns',
            category="interpreter-list",
        )
        return

    _check_argument_sizes(call, callee, state)

    if callee.f in state.context.inline_stack:
        fallback.fallback_to_callback(
            statement, state, "recursive @dace.program call", category="inline-fallback:recursion"
        )
        return

    prepared, reason = None, None
    with state.transaction() as transaction:
        try:
            prepared = _prepare_callee(call, callee, state)
        except DaceUsageError:
            raise
        except Exception as error:  # For example, a callee that cannot be parsed, or an unsupported argument
            transaction.rollback()
            # Preprocessing reports unsupported programs with various exceptions, but not with these
            is_bug = isinstance(error, (AssertionError, AttributeError, LookupError, NameError, RecursionError))
            reason = internal_error(error) if is_bug else error
    if prepared is None:
        fallback.fallback_to_callback(
            statement,
            state,
            f'cannot inline call to "{callee.name}": {reason}',
            category=getattr(reason, "category", None) or "inline-fallback:parse-failure",
        )
        return
    callee_body, *arguments = prepared
    hint = _return_hint(callee, arguments[1], state)
    with _return_hint_of(callee, hint, state):
        check_return_statements(callee_body, state)
    unsupported = _unsupported_return_shape(callee_body)
    if unsupported is None and hint is not None and not hint.is_none and not always_returns(callee_body):
        unsupported = "missing return statement"
    if unsupported is not None:
        fallback.fallback_to_callback(
            statement,
            state,
            f'{unsupported} in nested dace program "{callee.name}"',
            category="inline-fallback:return-shape",
        )
        return

    callee_body = _replace_returns_in_loops(callee_body, state)
    # Move the statements after a branch that returns to the other branch, so that every return ends the scope
    callee_body = _normalize_early_returns(callee_body)
    if _has_non_tail_return(callee_body):
        fallback.fallback_to_callback(
            statement,
            state,
            f'early return that cannot be restructured in nested dace program "{callee.name}"',
            category="inline-fallback:early-return",
        )
        return
    callee_body = _merge_returns(callee_body, _annotated_return_dtype(callee), state, hint)

    try:
        _inline_body(target, callee, callee_body, arguments, hint, statement, state)
    except DaceUsageError:
        raise
    except (UnsupportedFeatureError, DaceSyntaxError, InvalidProgram) as error:
        if not _can_call_in_python(callee, error, state):
            raise
        # The attempt to lower the statement discards the code, and creates the callback
        category = getattr(error, "category", None) or "error"
        raise state.context.unsupported(
            f'cannot compile the function "{callee.name}", which runs in the Python interpreter instead: '
            f"{type(error).__name__}: {error}",
            statement,
            category if category.startswith("inline-fallback:") else f"inline-fallback:{category}",
        ) from error


def _can_call_in_python(callee: Any, reason: Exception, state: LoweringState) -> bool:
    """
    Whether a callback can replace a called program that cannot be lowered.

    :param callee: The program.
    :param reason: The error that lowering the program raised.
    :param state: The active lowering state.
    """
    from dace.frontend.python.parser import is_fallback_strict  # Avoid import loop

    if isinstance(reason, CallerVisibleError) or state.context.no_callbacks is not None or callee.no_callbacks:
        return False
    if isinstance(reason, RuntimeSizeError) and reason.symbolic_arguments:
        return False  # The frontend converts the program again
    if Config.get_bool("frontend", "typed_callbacks_only") or not callee.is_valid_python:
        return False
    return not is_fallback_strict() or isinstance(reason, (UnsupportedFeatureError, DaceSyntaxError))


def _inline_body(
    target: ast.expr | None,
    callee: Any,
    callee_body: list[ast.stmt],
    arguments: Sequence[Any],
    hint: ReturnHint | None,
    statement: ast.stmt,
    state: LoweringState,
) -> None:
    """
    Lowers the body of a called program into a new scope, and assigns its results.

    :param target: The target of the assignment that contains the call, if any.
    :param callee: The program.
    :param callee_body: Its canonical body.
    :param arguments: The other results of :func:`_prepare_callee`.
    :param hint: The type hint of its result.
    :param statement: The statement that contains the call.
    :param state: The active lowering state.
    """
    parameter_bindings, callee_globals, argument_labels, pending_views, pending_symbols = arguments

    # The symbols and argument views of the callee must be defined before the scope, whose
    # contents use them (see ``_map_symbol_keywords`` and ``_reshape_view_descriptor``).
    for symbol_name, source_container in pending_symbols:
        # Generated code passes scalars by value, so they cannot be indexed
        source_descriptor = state.context.containers.get(source_container)
        if isinstance(source_descriptor, data.Scalar):
            assignment = source_container
        else:
            assignment = f"{source_container}[0]"
        state.emitter.define_symbol(symbol_name, assignment)
    for view_container, source_container in pending_views:
        state.emitter.emit_view(view_container, source_container)
        aliases = state.context.aliases
        aliases.same_object[view_container] = aliases.same_object.get(source_container, source_container)

    return_prefix = state.context.fresh_name(f"__call_{callee.name}_ret")
    scope = tn.FunctionCallScope(
        call=tn.FrontendFunctionCall(callee_name=callee.name, arguments=argument_labels), children=[]
    )
    with state.context.inline_scope(
        callee.f,
        parameter_bindings,
        callee_globals,
        return_prefix,
        _annotated_return_dtype(callee),
        hint,
        callee_body,
        no_callbacks=callee.name if callee.no_callbacks else None,
    ) as return_names:
        with state.emitter.scope(scope):
            state.lower_body(callee_body)
        returns = returns_in(callee_body)
        if hint is not None and returns:
            check_returned(list(return_names), returns[-1], state)
        _strip_tail_returns(scope)  # The end of the scope has the same effect
        disagree = state.context.return_form.changed
        returned = list(return_names)
    if disagree:
        # The result is a Python object, so the interpreter runs the function
        raise state.context.unsupported(
            f'the return statements in nested dace program "{callee.name}" have different types or shapes',
            statement,
            "inline-fallback:return-shape",
        )
    _bind_call_results(target, returned, statement, state)


def _return_hint(callee: Any, callee_globals: dict[str, Any], state: LoweringState) -> ReturnHint | None:
    """
    The return type hint of an inlined program, which applies in the same way as if the program were called on its own.

    :param callee_globals: The global names of the program, which contain the sizes of the arguments.
    """
    hint = callee.return_hint()
    if hint is None:
        return None
    names = {each.name: name for name, each in callee.global_vars.items() if isinstance(each, symbolic.symbol)}

    def size_of(symbol: str) -> Any | None:
        value = callee_globals.get(names.get(symbol, symbol))
        if value is None or isinstance(value, symbolic.symbol) and value.name not in state.context.symbols:
            return None
        return value

    return hint.with_symbols(size_of)


@contextmanager
def _return_hint_of(callee: Any, hint: ReturnHint | None, state: LoweringState) -> Iterator[None]:
    """Reports errors about ``return`` statements as in the given program."""
    context = state.context
    outer, context.return_hint = context.return_hint, hint
    context.inline_stack.append(callee.f)
    try:
        yield
    finally:
        context.inline_stack.pop()
        context.return_hint = outer


def _annotated_return_dtype(callee: Any) -> dtypes.typeclass | None:
    """
    Returns the element type of the ``-> dtype`` annotation of an inlined callee, or None.

    The type matters for results such as ``return 5`` in a function that returns ``dace.int32``. Tuple annotations are
    ignored, as each value can have a different type.
    """
    signature = getattr(callee, "signature", None)
    if signature is None or getattr(callee, "ignore_type_hints", False):
        return None
    annotation = signature.return_annotation
    if annotation is inspect.Signature.empty or annotation is None or isinstance(annotation, tuple):
        return None
    try:
        return data.create_datadescriptor(annotation).dtype
    except (TypeError, ValueError):
        return None


def _prepare_callee(
    call: ast.Call, callee: Any, state: LoweringState
) -> tuple[
    list[ast.stmt], dict[str, str], dict[str, Any], dict[str, str], list[tuple[str, str]], list[tuple[str, str]]
]:
    """
    Maps the arguments of a call to parameters, and returns the canonical body of the callee, which is parsed once for
    each specialization.

    Parameters for data refer to the containers of the caller, or to a view if the callee declares another shape. Other
    arguments (constants, symbolic expressions, and compile-time sequences) become globals of the callee.

    :return: A tuple of the canonical body (a copy, as lowering changes it), the container of each parameter, the
        globals of the callee, the argument labels, the views to emit as pairs of (view, source container), and the
        symbols to define as pairs of (symbol name, source container).
    """
    (
        argtypes,
        callee_globals,
        parameter_bindings,
        argument_labels,
        injected_defaults,
        spec_key,
        pending_views,
        pending_symbols,
        names,
    ) = _map_arguments(call, callee, state)

    # The bound object is part of the key, because its attribute values affect the parse
    key = (id(callee), callee.resolve_functions, id(callee.methodobj), spec_key)
    parse = state.context.parse_cache.get_or_parse(
        key, lambda: _parse_callee(callee, argtypes, callee_globals, injected_defaults, names)
    )

    # Merge the closure, which all calls share, into the shared repository. Merging it again has no effect.
    closure = parse.closure
    # Closures can use the same name for different callbacks, e.g., for functions defined in two factory functions. In
    # this case, the callback receives another name, which is replaced in the body of the callee.
    callback_renames: dict[str, str] = {}
    for callback_name, (original, function, _) in closure.callbacks.items():
        callable_object = interpreter_callable(function)
        existing = state.context.callback_callables.get(callback_name)
        # Bound methods are new objects each time they are accessed, so compare by equality and not by identity
        if existing is not None and existing != callable_object:
            # The closure of the program contains the callbacks of nested callees as well, and compiled SDFGs are called
            # with its names. Use the same name if the function is already registered.
            reused = next(
                (name for name, value in state.context.callback_callables.items() if value == callable_object), None
            )
            renamed = reused or find_new_name(callback_name, state.context.callback_callables)
            callback_renames[callback_name] = renamed
            callback_name = renamed
        state.emitter.root.callback_mapping.setdefault(callback_name, original)
        state.context.callback_callables.setdefault(callback_name, callable_object)
    for constant_name, value in closure.closure_constants.items():
        descriptor = closure_constant_descriptor(value)
        if descriptor is not None:
            state.context.constants.setdefault(constant_name, (descriptor, value))
            state.context.folded_constants.add(constant_name)
    # Arrays are identified by the array object, as names such as ``self.q`` refer to another array in each object
    identities = closure_array_identities(closure)
    for reference_name, (qualified_name, descriptor, _, _) in closure.closure_arrays.items():
        container = state.context.register_closure_array(
            reference_name, qualified_name, descriptor, identities.get(reference_name)
        )
        parameter_bindings[reference_name] = container

    # Lowering changes the body, so every call needs a copy. ``copy_tree`` keeps the identity of embedded objects
    # (programs, SDFGs, constants), on which resolution and the parse cache depend.
    body = astutils.copy_tree(parse.canonical_body)
    if callback_renames:
        body = [astutils.ASTFindReplace(callback_renames).visit(statement) for statement in body]
    return body, parameter_bindings, parse.program_globals, argument_labels, pending_views, pending_symbols


def _declared_parameter_descriptor(callee: Any, parameter: str) -> data.Data | None:
    """Returns the data descriptor in the type hint of a parameter, or None if there is none or if hints are ignored."""
    if callee.ignore_type_hints:
        return None
    parameter_info = callee.signature.parameters.get(parameter)
    if parameter_info is None:
        return None
    annotation = parameter_info.annotation
    return annotation if isinstance(annotation, data.Data) else None


def _check_argument_sizes(call: ast.Call, callee: Any, state: LoweringState) -> None:
    """
    Checks that no array argument has fewer elements than the callee declares. Other differences in shape are allowed.

    :raises DaceUsageError: If an argument is too small.
    """
    for parameter, argument in [*zip(callee.argnames, call.args), *((node.arg, node.value) for node in call.keywords)]:
        declared = _declared_parameter_descriptor(callee, parameter)
        given = state.inference.infer(argument).descriptor
        if not isinstance(declared, data.Array) or not isinstance(given, data.Array):
            continue
        declared_size, given_size = prod(declared.shape), prod(given.shape)
        # Symbols of the callee are defined by the argument
        if not symbolic.issymbolic(declared_size) and (declared_size > given_size) == True:
            raise DaceUsageError(
                None,
                call,
                f'Argument "{parameter}" in call to "{callee.name}" is declared with {declared_size} elements '
                f"(shape {tuple(declared.shape)}), but the given argument only has {given_size} elements "
                f"(shape {tuple(given.shape)})",
            )


def _reshape_view_descriptor(caller_descriptor: data.Data, declared: data.Data | None) -> data.Data | None:
    """
    Creates a view that gives an argument the shape that the callee declares, if their types match and the argument has
    at least as many elements.

    The number of elements is the product of the shape, because ``total_size`` includes the padding between elements.

    :return: The view descriptor, or None if the shapes are equal or no view is possible. The parameter then refers to
        the argument directly.
    """
    if (
        declared is None
        or not isinstance(declared, data.Array)
        or not isinstance(caller_descriptor, data.Array)
        or tuple(caller_descriptor.shape) == tuple(declared.shape)
    ):
        return None
    if caller_descriptor.dtype != declared.dtype:
        return None
    try:
        given_size, declared_size = prod(caller_descriptor.shape), prod(declared.shape)
        # The callee can access the first elements of a larger array
        is_part = not symbolic.issymbolic(declared_size) and (given_size > declared_size) == True
        if not is_part and bool(given_size != declared_size):
            return None
    except Exception:
        return None  # Unknown whether the symbolic sizes are equal
    has_same_dimensions = is_part and len(caller_descriptor.shape) == len(declared.shape)
    strides = list(caller_descriptor.strides) if has_same_dimensions else None
    return data.ArrayView(declared.dtype, list(declared.shape), strides=strides)


def _map_arguments(
    call: ast.Call, callee: Any, state: LoweringState
) -> tuple[
    dict[str, data.Data],
    dict[str, Any],
    dict[str, str],
    dict[str, str],
    set,
    tuple,
    list[tuple[str, str]],
    list[tuple[str, str]],
    preprocessing.LocalNames,
]:
    """
    Maps the arguments of a call to the parameters of the callee. This depends on the caller, so it runs for every call,
    unlike the parse.

    :return: A tuple of the argument descriptors by parameter, the globals of the callee with specialized values, the
        container of each parameter, the argument labels, the parameters that use their default value, a hashable key of
        the specialization, the views to emit as pairs of (view, source container), the symbols to define (see
        :func:`_map_symbol_keywords`), and the new names of the local variables, which the other results already use.
    """
    parameter_names = list(callee.argnames)
    if len(call.args) > len(parameter_names):
        raise state.context.unsupported(
            f'Too many arguments in call to "{callee.name}"', call, "inline-fallback:arguments"
        )
    provided: dict[str, ast.expr] = dict(zip(parameter_names, call.args))
    symbol_keywords: dict[str, ast.expr] = {}
    for keyword in call.keywords:
        if keyword.arg is None or keyword.arg in provided:
            raise state.context.unsupported(
                f'Unsupported keyword argument in call to "{callee.name}"', call, "inline-fallback:arguments"
            )
        if keyword.arg not in parameter_names:
            # Keywords can also define a free symbol of the callee (``inner(A=A, N=size)``)
            if not _names_callee_symbol(callee, keyword.arg):
                raise state.context.unsupported(
                    f'Unsupported keyword argument in call to "{callee.name}"', call, "inline-fallback:arguments"
                )
            symbol_keywords[keyword.arg] = keyword.value
            continue
        provided[keyword.arg] = keyword.value

    callee_globals = callee.current_global_vars()
    # The object of a bound method is part of the closure instead of the arguments
    if callee.methodobj is not None and callee.objname is not None:
        callee_globals[callee.objname] = callee.methodobj
    injected_defaults = set()
    argtypes: dict[str, data.Data] = {}
    parameter_bindings: dict[str, str] = {}
    argument_labels: dict[str, str] = {}
    pending_views: list[tuple[str, str]] = []
    specialization = []
    shape_symbols: dict[str, Any] = {}
    for parameter in parameter_names:
        if parameter not in provided:
            if parameter not in callee.default_args:
                raise state.context.unsupported(
                    f'Missing argument "{parameter}" in call to "{callee.name}"', call, "inline-fallback:arguments"
                )
            default_value = callee.default_args[parameter]
            callee_globals[parameter] = default_value
            injected_defaults.add(parameter)
            specialization.append((parameter, "default", repr(default_value)))
            continue
        argument = provided[parameter]
        argument_labels[parameter] = astutils.unparse(argument)
        inferred = state.inference.infer(argument)
        if inferred.is_pyobject:
            raise state.context.unsupported(
                f'Opaque Python object passed to "{callee.name}"', argument, "pyobject-propagation"
            )
        if inferred.is_data:
            if not isinstance(argument, ast.Name):
                raise state.context.unsupported(
                    f'Unsupported data argument form in call to "{callee.name}"', argument, "inline-fallback:arguments"
                )
            container = state.context.container_of(argument.id, argument)
            caller_descriptor = state.context.containers[container]  # By reference: shared repository
            view_descriptor = _reshape_view_descriptor(
                caller_descriptor, _declared_parameter_descriptor(callee, parameter)
            )
            if view_descriptor is not None:
                view_container = state.context.add_container(f"{container}_view", view_descriptor)
                pending_views.append((view_container, container))
                container = view_container
                argtypes[parameter] = view_descriptor
            else:
                argtypes[parameter] = caller_descriptor
            parameter_bindings[parameter] = container
            specialization.append((parameter, "descriptor", repr(argtypes[parameter])))
            _collect_shape_symbols(
                _declared_parameter_descriptor(callee, parameter), argtypes[parameter], callee, shape_symbols
            )
        elif inferred.kind in ("constant", "symbolic"):
            callee_globals[parameter] = inferred.value
            specialization.append((parameter, type(inferred.value).__name__, repr(inferred.value)))
        elif inferred.kind == "static":
            constants = state.inference.sequence_constants(inferred.value)
            if any(map(is_symbolic_slice, constants)):
                raise state.context.unsupported(
                    f'Slice object in an argument of "{callee.name}"', argument, "inline-fallback:arguments"
                )
            callee_globals[parameter] = tuple(constants) if inferred.value.kind == "tuple" else constants
            specialization.append((parameter, "static", repr(callee_globals[parameter])))
        else:
            raise state.context.unsupported(
                f'Unsupported argument kind in call to "{callee.name}"', argument, "inline-fallback:arguments"
            )
    # Explicit ``SYMBOL=value`` keywords follow, as they take precedence over symbols from shapes
    for name, value in shape_symbols.items():
        if value is _CONFLICTING:
            continue
        callee_globals[name] = value
        specialization.append((name, "symbol", repr(value)))
    pending_symbols = _map_symbol_keywords(symbol_keywords, callee, callee_globals, specialization, call, state)

    values = [callee_globals[name] for name in (*parameter_names, *shape_symbols) if name in callee_globals]
    used_symbols = {name for value in values if symbolic.issymbolic(value) for name in symbolic.symlist(value)}
    used_symbols |= {str(symbol) for descriptor in argtypes.values() for symbol in descriptor.free_symbols}
    names = _callee_names(callee, used_symbols.union(state.context.active_symbols))
    specialization.append(("names", repr(names)))
    for parameter in parameter_names:
        if parameter in callee_globals:
            callee_globals[names.parameter(parameter)] = callee_globals.pop(parameter)
    return (
        {names.parameter(name): descriptor for name, descriptor in argtypes.items()},
        callee_globals,
        {names.parameter(name): container for name, container in parameter_bindings.items()},
        argument_labels,
        {names.parameter(name) for name in injected_defaults},
        tuple(specialization),
        pending_views,
        pending_symbols,
        names,
    )


def _callee_names(callee: Any, used_symbols: set[str]) -> preprocessing.LocalNames:
    """
    Finds new names for local variables of a callee that would be confused with a symbol of the caller, and for
    parameters that the callee assigns, because the assignment does not change the argument of the caller.
    """
    code = callee.f.__code__
    local_variables = {*code.co_varnames, *code.co_cellvars}
    taken = used_symbols | local_variables | callee.global_vars.keys()
    renamed: dict[str, str] = {}
    for name in sorted(local_variables & used_symbols):
        renamed[name] = find_new_name(name, taken)
        taken.add(renamed[name])
    assigned: dict[str, str] = {}
    for name in _assigned_parameters(callee.f):
        assigned[name] = find_new_name(f"__argument_{name}", taken)
        taken.add(assigned[name])
    return preprocessing.LocalNames(renamed, assigned)


@functools.lru_cache(maxsize=1024)
def _assigned_parameters(function: types.FunctionType) -> tuple[str, ...]:
    """The parameters that a function assigns another value to."""
    try:
        tree = astutils.function_to_ast(function)[0].body[0]
    except (OSError, TypeError):  # No source code
        return ()
    parameters = {node.arg for node in (*tree.args.posonlyargs, *tree.args.args, *tree.args.kwonlyargs)}
    return tuple(sorted(parameters & name_flow(tree.body).bound))


#: Marks a symbol of a callee for which two arguments have different sizes. The symbol then stays free.
_CONFLICTING = object()


def _collect_shape_symbols(
    declared: data.Data | None, actual: data.Data, callee: Any, collected: dict[str, Any]
) -> None:
    """
    Collects the symbols of the callee that are defined by the shape of an argument: If an array of size ``k`` is passed
    to a parameter ``A: dace.float64[M]``, ``M`` is ``k`` everywhere in the callee, including the shapes of its results.

    The result maps names in the globals of the callee to sizes, or to :data:`_CONFLICTING`.
    """
    if declared is None or not isinstance(declared, data.Array) or not isinstance(actual, data.Array):
        return
    if len(declared.shape) != len(actual.shape):
        return
    callee_names: dict[str, list[str]] = {}
    for name, value in getattr(callee, "global_vars", {}).items():
        if isinstance(value, symbolic.symbol):
            callee_names.setdefault(value.name, []).append(name)
    for declared_size, actual_size in zip(declared.shape, actual.shape):
        for symbol_name, value in _pinned_by_dimension(declared_size, actual_size):
            for name in callee_names.get(symbol_name, ()):
                existing = collected.get(name)
                if existing is not None and existing != value:
                    collected[name] = _CONFLICTING
                elif existing is None:
                    collected[name] = value


def _pinned_by_dimension(declared_size: Any, actual_size: Any) -> list[tuple[str, Any]]:
    """
    Determines the value of the symbol in a declared dimension as a list with one pair of name and value.

    The dimension can be an expression with exactly one symbol: ``bins + 1`` with a size of ``n + 1`` results in
    ``bins = n``. The list is empty if there is no unique solution, as for ``rows * cols`` with a size of 100.
    """
    if isinstance(declared_size, symbolic.symbol):
        return [(declared_size.name, actual_size)]
    if not symbolic.issymbolic(declared_size):
        return []
    unknowns = list(declared_size.free_symbols)
    if len(unknowns) != 1:
        return []
    unknown = unknowns[0]
    try:
        solutions = sympy.solve(sympy.Eq(declared_size, actual_size), unknown)
    except Exception:
        return []
    if len(solutions) != 1 or unknown in solutions[0].free_symbols:
        return []
    return [(unknown.name, solutions[0])]


def _names_callee_symbol(callee: Any, name: str) -> bool:
    """Whether a keyword names a free symbol of the callee, or the global variable that contains the symbol."""
    if name in getattr(callee, "symbols", ()):
        return True
    return isinstance(getattr(callee, "global_vars", {}).get(name), symbolic.symbol)


def _map_symbol_keywords(
    symbol_keywords: dict[str, ast.expr],
    callee: Any,
    callee_globals: dict[str, Any],
    specialization: list,
    call: ast.Call,
    state: LoweringState,
) -> list[tuple[str, str]]:
    """
    Specializes the free symbols of a callee using ``SYMBOL=value`` keywords.

    Compile-time values replace the symbol in the globals of the callee. For scalars that are computed at runtime, a new
    symbol is defined before the call. Its name is unique to the call, as containers that were allocated in an earlier
    call still depend on the symbol of that call.

    :return: Pairs of (symbol name, source container) for the symbols that the caller of this function has to define.
    """
    pending_symbols: list[tuple[str, str]] = []
    for name, argument in symbol_keywords.items():
        inferred = state.inference.infer(argument)
        if inferred.kind in ("constant", "symbolic"):
            callee_globals[name] = inferred.value
            specialization.append((name, "symbol", repr(inferred.value)))
            continue
        if not inferred.is_data or not isinstance(argument, ast.Name):
            raise state.context.unsupported(
                f'Unsupported symbol argument "{name}" in call to "{callee.name}"',
                argument,
                "inline-fallback:arguments",
            )
        container = state.context.container_of(argument.id, argument)
        descriptor = state.context.containers[container]
        if data._prod(descriptor.shape) != 1:
            raise state.context.unsupported(
                f'Symbol argument "{name}" in call to "{callee.name}" is not a scalar',
                argument,
                "inline-fallback:arguments",
            )
        symbol_name = f"__sym_{name}_{call.lineno}_{call.col_offset}"
        state.context.symbols.setdefault(symbol_name, symbolic.symbol(symbol_name, descriptor.dtype))
        callee_globals[name] = state.context.symbols[symbol_name]
        specialization.append((name, "symbol", symbol_name))
        pending_symbols.append((symbol_name, container))
    return pending_symbols


def _parse_callee(
    callee: Any,
    argtypes: dict[str, data.Data],
    callee_globals: dict[str, Any],
    injected_defaults: set,
    local_names: preprocessing.LocalNames,
) -> parse_cache.CalleeParse:
    """
    Preprocesses and canonicalizes a callee. The result must not depend on the lowering state, because it is cached.
    """
    from dace.frontend.python.nextgen.canonical.passes import default_passes
    from dace.frontend.python.nextgen.lowering import parse_cache
    from dace.frontend.python.nextgen.pipeline import CanonicalizationPipeline, PipelineContext

    modules = {key: value.__name__ for key, value in callee_globals.items() if isinstance(value, types.ModuleType)}
    modules["builtins"] = ""
    parsed_ast, closure = preprocessing.preprocess_dace_program(
        callee.f,
        argtypes,
        callee_globals,
        modules,
        resolve_functions=callee.resolve_functions,
        default_args=injected_defaults,
        **preprocessing.next_frontend_options(),
        local_names=local_names,
        rebound_values=callee.rebound_values,
        constant_names=(*callee.argnames, *([] if callee.objname is None else [callee.objname])),
    )

    program_ast = parsed_ast.preprocessed_ast
    program_node = program_ast.body[0] if isinstance(program_ast, ast.Module) else program_ast
    if not isinstance(program_node, ast.FunctionDef):
        raise UnsupportedFeatureError(f'Preprocessing "{callee.name}" did not produce a function', parsed_ast.filename)
    pipeline_context = PipelineContext(callee.name, parsed_ast.filename, parsed_ast.program_globals, argtypes)
    program = CanonicalizationPipeline(default_passes()).run(program_node, pipeline_context)
    return parse_cache.CalleeParse(
        canonical_body=program.body,
        program_globals=parsed_ast.program_globals,
        closure=closure,
        filename=parsed_ast.filename,
    )


def _unsupported_return_shape(body: list[ast.stmt]) -> str | None:
    """
    Checks for ``return`` statements that cannot be inlined: in opaque statements (as a callback cannot leave the
    callee), with different numbers of values, or only on some paths of a function that returns a value.

    :return: The reason why the callee cannot be inlined, or None if it can.
    """
    arities: set = set()

    def _scan(statements: list[ast.stmt]) -> str | None:
        for node in statements:
            if isinstance(node, ast.Return):
                if node.value is None or is_none_constant(node.value):
                    arities.add(0)
                elif isinstance(node.value, ast.Tuple):
                    arities.add(len(node.value.elts))
                else:
                    arities.add(1)
                continue
            if isinstance(node, cpa.OpaqueStmt):
                for original in (node.original, *node.originals):
                    if any(isinstance(inner, ast.Return) for inner in ast.walk(original)):
                        return "return inside an interpreter-fallback region"
                continue
            for field in ("body", "orelse"):
                child = getattr(node, field, None)
                if child:
                    reason = _scan(child)
                    if reason is not None:
                        return reason
        return None

    reason = _scan(body)
    if reason is not None:
        return reason
    if len(arities) > 1:
        return "inconsistent return arities"
    if arities and 0 not in arities and not always_returns(body):
        return "control may fall through without returning"
    return None


def _replace_returns_in_loops(body: list[ast.stmt], state: LoweringState) -> list[ast.stmt]:
    """
    Replaces ``return`` in loops by ``break``: the loop stores the result, and the statement after it returns the
    result.

    :param body: The canonical body of a callee, which is changed in place.
    :param state: The lowering state.
    :return: The new body.
    """
    result: list[ast.stmt] = []
    for statement in body:
        if isinstance(statement, ast.If):
            statement.body = _replace_returns_in_loops(statement.body, state)
            statement.orelse = _replace_returns_in_loops(statement.orelse, state)
        is_loop = isinstance(statement, ast.While)
        if isinstance(statement, ast.For):
            is_loop = not cpa.is_dace_map_iterator(statement.iter, state.context.globals)
        returns = [node for node in ast.walk(statement) if isinstance(node, ast.Return)]
        if not is_loop or not returns:
            result.append(statement)
            continue

        found = state.context.fresh_name("__returned")
        value = returns[0].value
        elements = value.elts if isinstance(value, ast.Tuple) else [value] if value is not None else []
        names = [state.context.fresh_name("__result") for _ in elements]
        state.context.loop_results.update(names)
        statement.body = _LoopReturnReplacer(found, names).replace(statement.body)
        loads: list[ast.expr] = [ast.Name(name, ast.Load()) for name in names]
        if value is not None:
            value = ast.Tuple(loads, ast.Load()) if isinstance(value, ast.Tuple) else loads[0]
        start = ast.Assign(targets=[ast.Name(found, ast.Store())], value=ast.Constant(False))
        stop = ast.If(test=ast.Name(found, ast.Load()), body=[ast.Return(value)], orelse=[])
        for node in (start, stop):
            ast.fix_missing_locations(ast.copy_location(node, statement))
        if len(returns) == 1:
            ast.copy_location(stop.body[0], returns[0])
        result += [start, statement, stop]
    return result


class _LoopReturnReplacer(ast.NodeTransformer):
    """Replaces ``return`` in the body of a loop (see :func:`_replace_returns_in_loops`)."""

    def __init__(self, found: str, names: list[str]):
        """
        :param found: The name of a boolean variable that is set before leaving the loop.
        :param names: The names of variables that store the result.
        """
        self.found = found
        self.names = names

    def replace(self, body: list[ast.stmt]) -> list[ast.stmt]:
        """Transforms a list of statements."""
        result: list[ast.stmt] = []
        for statement in body:
            transformed = self.visit(statement)
            result += transformed if isinstance(transformed, list) else [transformed]
        return result

    def visit_Return(self, node: ast.Return) -> list[ast.stmt]:
        elements = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
        assignments = [
            ast.Assign(targets=[ast.Name(name, ast.Store())], value=element)
            for name, element in zip(self.names, elements)
        ]
        for assignment in assignments:  # For error messages
            setattr(assignment.targets[0], EXPRESSION_SOURCE_ATTRIBUTE, assignment.value)
        found = ast.Assign(targets=[ast.Name(self.found, ast.Store())], value=ast.Constant(True))
        return [
            ast.fix_missing_locations(ast.copy_location(statement, node))
            for statement in (*assignments, found, ast.Break())
        ]

    def _visit_loop(self, node: ast.For | ast.While) -> list[ast.stmt]:
        has_return = any(isinstance(child, ast.Return) for child in ast.walk(node))
        self.generic_visit(node)
        if not has_return:
            return [node]
        stop = ast.If(test=ast.Name(self.found, ast.Load()), body=[ast.Break()], orelse=[])
        return [node, ast.fix_missing_locations(ast.copy_location(stop, node))]

    visit_For = _visit_loop
    visit_While = _visit_loop


def _normalize_early_returns(body: list[ast.stmt]) -> list[ast.stmt]:
    """
    Moves every ``return`` to the end of its control path: The statements after an ``if`` statement of which one branch
    always returns move to the other branch, and statements after a ``return`` are removed.

    Returns in loops, which can only be in maps at this point, stay in place and are rejected by
    :func:`_has_non_tail_return`.
    """
    body = list(body)
    for index, node in enumerate(body):
        if isinstance(node, ast.Return) or (isinstance(node, cpa.OpaqueStmt) and node.always_raises):
            return body[: index + 1]  # Anything after this statement is dead code
        if isinstance(node, ast.If):
            node.body = _normalize_early_returns(node.body)
            node.orelse = _normalize_early_returns(node.orelse)
            rest = body[index + 1 :]
            body_returns = always_returns(node.body)
            orelse_returns = bool(node.orelse) and always_returns(node.orelse)
            if body_returns and orelse_returns:
                return body[: index + 1]  # Both branches return, so the rest is dead code
            if rest and (body_returns or orelse_returns):
                if body_returns:
                    node.orelse = _normalize_early_returns(list(node.orelse) + rest)
                else:
                    node.body = _normalize_early_returns(list(node.body) + rest)
                return body[: index + 1]
    return body


def _has_non_tail_return(body: list[ast.stmt]) -> bool:
    """Whether any ``return`` is not at the end of its control path after :func:`_normalize_early_returns`."""
    for index, node in enumerate(body):
        in_tail = index == len(body) - 1
        if isinstance(node, ast.Return):
            if not in_tail:
                return True
        elif isinstance(node, ast.If):
            if in_tail:
                if _has_non_tail_return(node.body) or _has_non_tail_return(node.orelse):
                    return True
            elif any(isinstance(inner, ast.Return) for child in node.body + node.orelse for inner in ast.walk(child)):
                return True
        elif any(isinstance(inner, ast.Return) for inner in ast.walk(node)):
            return True  # In a loop or another compound statement
    return False


def _merge_returns(
    body: list[ast.stmt], dtype: dtypes.typeclass | None, state: LoweringState, hint: ReturnHint | None = None
) -> list[ast.stmt]:
    """
    Replaces several ``return`` statements by assignments to the same names, and one ``return`` statement for them. The
    result is then merged like any other name that branches assign, so that it can be the same array as in Python.

    :param body: The canonical body of a callee, in which every ``return`` is at the end of its control path. It is
        changed in place.
    :param dtype: The element type in the return type annotation, if any.
    :param state: The lowering state.
    :param hint: The return type annotation. The assignments check that the values fit, also of a single ``return``.
    :return: The new body.
    """
    returns: list[tuple[list[ast.stmt], ast.Return]] = []

    def find(statements: list[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(statement, ast.Return) and statement.value is not None:
                returns.append((statements, statement))
            find(getattr(statement, "body", []))
            find(getattr(statement, "orelse", []))

    find(body)
    values = [statement.value for _, statement in returns]
    is_checked = hint is not None and not hint.is_none
    if is_checked and hint.is_tuple:  # The number of other values is checked afterwards
        is_checked = all(isinstance(value, ast.Tuple) for value in values)
    if len(returns) < (1 if is_checked else 2):
        return body
    is_tuple = all(isinstance(value, (ast.Tuple, ast.List)) for value in values)
    is_tuple = is_tuple and len({len(value.elts) for value in values}) == 1
    names = [state.context.fresh_name("__result") for _ in (values[0].elts if is_tuple else values[:1])]
    for statements, statement in returns:
        assignments = []
        for i, (name, value) in enumerate(zip(names, statement.value.elts if is_tuple else [statement.value])):
            assignment = ast.Assign(targets=[ast.Name(name, ast.Store())], value=value)
            assignment.is_result = True
            if is_checked:
                assignment.declared_result, assignment.returned = i, statement
            elif dtype is not None and not isinstance(value, (ast.Name, ast.Subscript, ast.Attribute)):
                assignment.annotation = ast.Constant(dtype)
            assignments.append(ast.fix_missing_locations(ast.copy_location(assignment, statement)))
        statements[-1:] = assignments
    loads: list[ast.expr] = [ast.Name(name, ast.Load()) for name in names]
    result = ast.Return(ast.Tuple(loads, ast.Load()) if is_tuple else loads[0])
    return [*body, ast.fix_missing_locations(ast.copy_location(result, returns[-1][1]))]


def _strip_tail_returns(scope: tn.ScheduleTreeScope) -> None:
    """Removes :class:`ReturnNode` at the end of an inlined callee scope and of its branches, where it has no effect."""
    children = scope.children
    while children and isinstance(children[-1], tn.ReturnNode):
        children.pop()
    index = len(children) - 1
    while index >= 0 and isinstance(children[index], (tn.ElifScope, tn.ElseScope)):
        _strip_tail_returns(children[index])
        index -= 1
    if index >= 0 and isinstance(children[index], tn.IfScope):
        _strip_tail_returns(children[index])


def _bind_call_results(target: ast.expr | None, returned: list[str], statement: ast.stmt, state: LoweringState) -> None:
    """
    Assigns the results of an inlined callee to the target, after leaving the scope of the callee.

    :param returned: The containers of the results. An array that the callee did not create is not copied.
    """
    if target is None:
        return
    if not returned and isinstance(target, ast.Name):
        state.context.bind_constant(target.id, None)
        return

    if isinstance(target, ast.Name):
        if len(returned) == 1:
            state.context.bind(target.id, returned[0])
        else:
            # Tuples are compile-time sequences of containers, so that reading an element is a direct access
            elements = []
            for container in returned:  # Which can be an array of the caller that now has another name
                name = state.context.fresh_name("__result")
                state.context.bind(name, container)
                state.context.live_names.add_temporary(name)
                elements.append(ast.copy_location(ast.Name(id=name, ctx=ast.Load()), statement))
            state.context.bind_static(target.id, StaticSequence(elements=elements, kind="tuple"))
        return

    if isinstance(target, ast.Subscript) and len(returned) == 1:
        target_access = resolve_access(target, state)
        source_access = DataAccess.whole(returned[0], state.context.containers[returned[0]])
        is_object = isinstance(source_access.descriptor.dtype, dtypes.pyobject)
        if is_object and target_access is not None and not isinstance(target_access.descriptor.dtype, dtypes.pyobject):
            raise state.context.unsupported(
                "The type of the result is not known, so that only Python can convert it",
                statement,
                "pyobject-propagation",
            )
        if target_access is not None:
            if overlap.may_overlap(source_access, target_access, state):
                source_access = overlap.copy_to_temporary(source_access, state)
            elementwise.emit_copy(target_access, source_access, statement, state)
            return

    raise state.context.unsupported(
        "Unsupported assignment target for a nested program call", statement, "inline-fallback:result-binding"
    )


def _convertible_to_sdfg(callee: Any, call: ast.Call, state: LoweringState) -> tuple[Any | None, bool]:
    """
    Calls ``__sdfg__`` of an object with the descriptors and compile-time values of the arguments.

    :return: The SDFG, and whether only this call uses it. The SDFG is None if the arguments are unsupported or the
        method does not return an SDFG. Errors in ``__sdfg__`` propagate to the user.
    """
    from dace.sdfg import SDFG  # Avoid import loop

    given = sdfg_call_arguments(call, state)
    if given is None:
        return None, False
    session = parse_session.current_session()
    if session is not None and session.calls:
        result = session.take_call(callee, parse_session.arguments_key(*given))
        if result is not None and result.sdfg is not None:
            return result.sdfg.load(), True
    sdfg = create_callee_sdfg(callee, *given)
    return (sdfg, _creates_new_sdfg(callee)) if isinstance(sdfg, SDFG) else (None, False)


def sdfg_call_arguments(call: ast.Call, state: LoweringState) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """
    Returns the data descriptors or compile-time values that a call passes to ``__sdfg__``.

    :return: The arguments and keywords, or None if ``__sdfg__`` does not support them. This is not an error of the
        callee, so the call becomes a callback.
    """
    try:
        arguments = [_sdfg_convertible_argument(argument, state) for argument in call.args]
        keywords = {
            keyword.arg: _sdfg_convertible_argument(keyword.value, state)
            for keyword in call.keywords
            if keyword.arg is not None
        }
    except Exception:
        return None
    return tuple(arguments), keywords


def create_callee_sdfg(callee: Any, arguments: tuple[Any, ...], keywords: dict[str, Any]) -> Any:
    """Converts a called object to an SDFG. Errors must reach the user rather than turn into a callback."""
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    try:
        if isinstance(callee, DaceProgram):
            # ``__sdfg__`` would simplify the callee, but only the simplification of the caller should decide this
            return callee.to_sdfg(*arguments, simplify=False, save=False, **keywords)
        return callee.__sdfg__(*arguments, **keywords)
    except Exception as error:
        error.__noskipcall__ = True  # See ``LoweringState.speculate``
        raise


def _sdfg_convertible_argument(argument: ast.expr, state: LoweringState) -> Any:
    """Returns the data descriptor or compile-time value that is passed to ``__sdfg__`` for an argument."""
    inferred = state.inference.infer(argument)
    if inferred.is_data:
        return inferred.descriptor
    return inferred.value


def _sdfg_call_argument(name: str, argument: ast.expr, sdfg: Any, statement: ast.stmt, state: LoweringState) -> str:
    """
    Returns the text of an argument in an SDFG call, which is the container for names of data.

    The name can differ from the container (after ``b = A``), and the conversion to an SDFG would treat an unknown name
    as a symbol. Compile-time values (``f(A, 3)``) are stored in a new container if the SDFG expects one.
    """
    if isinstance(argument, ast.Name):
        binding = state.context.resolve(argument.id)
        if binding is not None and binding.kind == "container" and binding.container in state.context.containers:
            return binding.container
    if isinstance(sdfg.arrays.get(name), data.Scalar) and not state.inference.infer(argument).is_data:
        descriptor = data.Scalar(sdfg.arrays[name].dtype)
        container = state.context.add_container(f"__{sdfg.name}_{name}", descriptor)
        elementwise.emit_computation(DataAccess.whole(container, descriptor), argument, statement, state)
        return container
    return sdfg_expression(argument)


def _sdfg_positional_parameters(callee: Any, sdfg: Any) -> tuple[list[str | None], set[str]]:
    """
    Returns the parameter names for the positional arguments of a call to an SDFG, and the names of constant parameters.

    Constant parameters (see ``__sdfg_signature__``) are not arguments of the SDFG but still have a position in the
    call, so they are None in the list.
    """
    constants: set[str] = set()
    signature = getattr(callee, "__sdfg_signature__", None)
    if signature is not None:
        try:
            names, constant_names = signature()
        except Exception:
            names, constant_names = None, None
        if names is not None:
            constants = set(constant_names or ())
            return [None if name in constants else name for name in names], constants
    return list(getattr(sdfg, "arg_names", None) or []), constants


def _with_unique_callbacks(sdfg: Any, state: LoweringState, owns_sdfg: bool) -> tuple[Any, bool]:
    """
    Gives the callbacks that this frontend created in an SDFG other names if the caller uses the names for other
    functions.

    The source code of a callback is only used if the program is loaded from a file. The functions that it calls are
    renamed to the names that they have in the closure of the caller, as two objects can have methods with one name.

    :param sdfg: The called SDFG.
    :param state: The lowering state of the caller.
    :param owns_sdfg: Whether only this call uses the SDFG. It is copied otherwise, if it has such callbacks.
    :return: The SDFG or its copy, and whether only this call uses it.
    """
    if not sdfg.callback_objects:
        return sdfg, owns_sdfg
    if not owns_sdfg:
        sdfg = copy_sdfg(sdfg)
    callables = state.context.callback_callables
    known = state.context.callback_functions
    for name, function in sdfg.callback_objects.items():
        known.setdefault(name, function)
    objects, sources, mapping, names = {}, {}, dict(sdfg.callback_mapping), {}
    for name, function in sdfg.callback_objects.items():
        new_name = name
        if not _is_same_function(known[name], function):
            names[name] = new_name = state.context.fresh_callback_name(function)
        mapping.pop(name, None)
        mapping[new_name] = new_name
        objects[new_name] = function
        if name not in sdfg.callback_sources:
            continue
        replacements = {name: new_name}
        # In the order of use, so that the names are the same in every run
        used_names = dict.fromkeys(
            each.argval for each in dis.get_instructions(function) if each.opname == "LOAD_GLOBAL"
        )
        for used in used_names:
            value = function.__globals__.get(used)
            if callable(value) and not hasattr(builtins, used):
                in_caller = (each for each, other in callables.items() if other == interpreter_callable(value))
                replacements[used] = next(in_caller, None) or state.context.fresh_name(used)
        source = ast.parse(sdfg.callback_sources[name])
        source.body[0].name = new_name
        sources[new_name] = ast.unparse(astutils.ASTFindReplace(replacements).visit(source))
    for each in sdfg.all_sdfgs_recursive() if names else ():
        each.replace_dict(names)
        node = each.parent_nsdfg_node
        if node is not None:
            node.symbol_mapping = {names.get(symbol, symbol): value for symbol, value in node.symbol_mapping.items()}
    sdfg.callback_objects, sdfg.callback_sources, sdfg.callback_mapping = objects, sources, mapping
    return sdfg, True


def _is_same_function(first: types.FunctionType | None, second: types.FunctionType) -> bool:
    """
    Whether two callbacks have the same code and use the same objects. The same program can be parsed more than once,
    for example in different processes.
    """
    if first is None or first.__code__ != second.__code__ or first.__defaults__ != second.__defaults__:
        return first is second
    return all(
        parse_session.value_key(first.__globals__.get(name)) == parse_session.value_key(second.__globals__.get(name))
        for name in parse_session.global_names(first.__code__)
    )


def _reject_callbacks_of_sdfg(sdfg: Any, statement: ast.stmt, state: LoweringState) -> None:
    """Reports the callbacks that a frontend created in a called SDFG, if the program does not allow them."""
    program = state.context.no_callbacks
    if program is None:
        return
    for name, symbol_type in sdfg.symbols.items():
        # Callbacks that the user declared (``dace.callback``) are not in the mapping. Exceptions are not callbacks
        if not isinstance(symbol_type, dtypes.callback) or symbol_type.deferred or name not in sdfg.callback_mapping:
            continue
        code = sdfg.callback_sources.get(name, sdfg.callback_mapping[name])
        state.emitter.reject_callback(
            program,
            f'in the called SDFG "{sdfg.name}"\n'
            f'  in File "{state.context.filename}", line {getattr(statement, "lineno", 0)}\n'
            f"  code of the callback:\n{textwrap.indent(code, '    ')}",
        )


def _record_kept_arrays(
    call: ast.Call, sdfg: Any, arguments: dict[str, str], statement: ast.stmt, state: LoweringState
) -> None:
    """Records the arrays that functions in the callbacks of a called SDFG may keep."""
    from dace.frontend.python.nextgen.lowering.rules.callbacks import record_received  # Avoid import loop

    if not Config.get_bool("frontend", "callbacks_may_keep_arrays"):
        return
    received, internal = kept_arrays.kept_by_nested_sdfg(sdfg)
    context = state.context
    for argument, function in received.items():
        container = arguments.get(argument)
        if not isinstance(context.containers.get(container), data.Array):
            continue
        name = next((name for name, each in context.bindings.items() if each.container == container), container)
        receiver = kept_arrays.describe(name, [call], statement, state)
        receiver = dataclasses.replace(receiver, function=function, caller=receiver.function)
        record_received(container, receiver, state)
    if internal is not None:  # Calls in different iterations of a loop use the same memory
        receiver = kept_arrays.describe("a local array", [call], statement, state)
        receiver = dataclasses.replace(receiver, function=internal, caller=receiver.function)
        key = context.fresh_name(f"__kept_in_{sdfg.name}")
        state.emitter.nested_kept.append(key)
        context.aliases.record_received(key, receiver)


def _result_descriptor_of_sdfg(
    sdfg: Any, name: str, arguments: dict[str, str], statement: ast.stmt, state: LoweringState
) -> data.Data:
    """
    The type of a result of an SDFG call. The sizes of the arguments replace the symbols of the SDFG, as in
    ``return A + 1`` with ``A: dace.float64[N]``.
    """
    context, mapping = state.context, {}
    result = copy.deepcopy(sdfg.arrays[name])
    for parameter, argument in arguments.items():
        if argument in context.containers and parameter in sdfg.arrays:
            frontend_nodes.bind_descriptor_symbols(sdfg.arrays[parameter], context.containers[argument], mapping)
        elif parameter in sdfg.symbols:
            mapping[parameter] = symbolic.pystr_to_symbolic(argument)
    symbolic.safe_replace(mapping, lambda replaced: replace_properties_dict(result, replaced))
    unknown = {str(symbol) for symbol in result.free_symbols} - context.symbols.keys() - context.constants.keys()
    if unknown:
        raise context.unsupported(
            f'The size of the result of "{sdfg.name}" depends on {sorted(unknown)}, which only it defines',
            statement,
            "inline-fallback",
        )
    return result


def _lower_sdfg_call(
    target: ast.expr | None,
    call: ast.Call,
    sdfg: Any,
    statement: ast.stmt,
    state: LoweringState,
    callee: Any,
    owns_sdfg: bool,
) -> None:
    """
    Emits an :class:`SDFGCallNode`, which does not inspect the SDFG. Its return containers are registered with the caller.
    """
    _reject_callbacks_of_sdfg(sdfg, statement, state)
    sdfg, owns_sdfg = _with_unique_callbacks(sdfg, state, owns_sdfg)
    arguments: dict[str, str] = {}
    argument_names, constant_names = _sdfg_positional_parameters(callee, sdfg)
    containers = containers_of_keywords([name for name in argument_names if name is not None])
    for name, argument in zip(argument_names, call.args):
        if name is None:  # Compile-time argument, which is part of the SDFG
            continue
        name = containers.get(name, name)
        arguments[name] = _sdfg_call_argument(name, argument, sdfg, statement, state)
    for keyword in call.keywords:
        if keyword.arg is not None and keyword.arg not in constant_names:
            name = containers.get(keyword.arg, keyword.arg)
            arguments[name] = _sdfg_call_argument(name, keyword.value, sdfg, statement, state)
    # Global arrays of the callee, which can have another name in this program
    closure = callee.__sdfg_closure__() if hasattr(callee, "__sdfg_closure__") else {}
    for name, array in closure.items():
        descriptor = sdfg.arrays.get(name)
        if name not in arguments and descriptor is not None and not descriptor.transient:
            descriptor = copy.deepcopy(descriptor)
            arguments[name] = state.context.register_closure_array(name, name, descriptor, id(array))
            state.context.closure_objects.append(array)

    # Results that the caller ignores need a container as well. The caller can also pass one (``__return=result``).
    return_targets: list[str] = []
    returned = [name for name, each in sdfg.arrays.items() if name.startswith("__return") and not each.transient]
    for name in sorted(returned, key=lambda name: (len(name), name)):  # ``__return_10`` follows ``__return_9``
        if name in arguments:
            return_targets.append(arguments.pop(name))
            continue
        hint = target.id if isinstance(target, ast.Name) and len(returned) == 1 else f"__{sdfg.name}_result"
        descriptor = _result_descriptor_of_sdfg(sdfg, name, arguments, statement, state)
        return_targets.append(state.context.add_container(hint, descriptor))

    state.emitter.emit(
        tn.SDFGCallNode(
            sdfg=sdfg,
            call=tn.FrontendFunctionCall(callee_name=sdfg.name, arguments=arguments),
            return_targets=return_targets,
            owns_sdfg=owns_sdfg,
        )
    )
    _record_kept_arrays(call, sdfg, arguments, statement, state)
    _bind_call_results(target, return_targets, statement, state)
