# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering rules for canonical ``return`` statements.

Return values are stored in containers named ``__return``, or ``__return_<index>`` for tuples, followed by a
:class:`ReturnNode`. In an inlined ``@dace.program``, computed values are stored in transients whose names start with
:attr:`ProgramContext.return_prefix`. Arrays that already exist are returned without a copy, since Python returns the
same object. The call rule reads the containers from :attr:`ProgramContext.return_names`.

The caller allocates one container for each value before the call. A value that is the same type of array with the same
shape on all paths is stored there directly. Any other value is returned as a Python object, for which a callback stores
a reference in the container (see :class:`~dace.frontend.python.nextgen.semantics.return_form.ReturnForm`).

If the function has a type hint for its result, every value must fit it (see :mod:`dace.frontend.python.return_hints`). A
value that is known not to fit is a :class:`~dace.frontend.python.common.DaceUsageError`. If this depends on values that
are only known when the program runs, a callback checks the value, and raises a ``TypeError``.
"""

import ast
import warnings
from typing import Any

import numpy

from dace import data, dtypes, subsets, symbolic
from dace.config import Config
from dace.frontend.python import astutils, return_hints
from dace.frontend.python.common import DaceUsageError
from dace.frontend.python.nextgen.canonical.cpa import NamedRegionStmt, OpaqueStmt
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import RuntimeSizeError, UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering import dispatch, replacement_calls
from dace.frontend.python.nextgen.lowering.access import DataAccess, resolve_access, resolve_symbol_names
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise, static_values
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement, rule
from dace.frontend.python.nextgen.semantics.context import ProgramContext
from dace.frontend.python.nextgen.semantics.joins import promoted_scalar_type
from dace.frontend.python.nextgen.semantics.return_form import ReturnForm
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn


@rule(ast.Return)
def lower_return(statement: ast.Return, state: LoweringState) -> None:
    form = state.context.return_form
    if state.context.return_hint is not None and not state.context.return_prefix:
        checked = _fit_to_hint(statement, state)
        if checked is not None:
            statement = checked
    if not form.whole:
        kind, values = _returned_values(statement.value, state)
        form.join_kind(kind, len(values))
    if form.whole:
        kind, values = "value", [statement.value or ast.copy_location(ast.Constant(value=None), statement)]

    names: list[str] = []
    for index, value in enumerate(values):
        # Containers with an index make the program return a tuple, even if it has one element (``return (x, )``)
        name = f"{state.context.return_prefix}__return" + ("" if kind == "value" else f"_{index}")
        names.append(_store_result(name, index, value, statement, state))
    # The node of an inlined function is removed, and only the call rule uses the names, which can be reversed views
    is_inlined = bool(state.context.return_prefix)
    is_node_removed = is_inlined and any(name in state.context.aliases.reversed for name in names)
    state.emitter.emit(tn.ReturnNode(values=[] if is_node_removed else names))
    state.context.return_names.extend(names)


def return_objects(
    statement: ast.Return, state: LoweringState, reason: str, results: dict[str, data.Data] | None = None
) -> None:
    """
    Computes all values of a statement in the interpreter, if the rule for ``return`` failed, and returns them as if the
    program computed them. Values of unknown type are Python objects.

    :param reason: The reason for the callback, including its category.
    :param results: The descriptors of the return containers that are known, by their name without the prefix of the
        function.
    """
    from dace.frontend.python.nextgen.lowering.fallback import local_descriptor  # Avoid import loop
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque

    kind, values = _returned_values(statement.value, state)
    if state.context.return_form.whole or kind == "value":
        kind, values = "value", [statement.value or ast.copy_location(ast.Constant(value=None), statement)]
    names: list[ast.expr] = [ast.Name(state.context.fresh_name("__result"), ast.Load()) for _ in values]
    code: list[ast.stmt] = []
    for index, (name, value) in enumerate(zip(names, values)):
        assignment = ast.Assign(targets=[ast.Name(name.id, ast.Store())], value=value)
        descriptor = (results or {}).get("__return" if kind == "value" else f"__return_{index}")
        if descriptor is not None:
            assignment.annotation = ast.Constant(local_descriptor(descriptor))
        code.append(ast.fix_missing_locations(ast.copy_location(assignment, statement)))
    if code:
        flow = name_flow(code)
        lower_opaque(OpaqueStmt(statement, reason, flow.reads, flow.writes, originals=code), state)
    sequence = ast.List if kind == "list" else ast.Tuple
    returned = ast.Return(names[0] if kind == "value" else sequence(names, ast.Load()))
    state.lower_body([ast.fix_missing_locations(ast.copy_location(returned, statement))])


def _returned_values(value: ast.expr | None, state: LoweringState) -> tuple[str, list[ast.expr]]:
    """
    Finds the values that a statement returns, each of which has its own container.

    :param value: The returned expression, if any.
    :param state: The lowering state.
    :return: The type (see :attr:`ReturnForm.kind`) and the values, of which there are none for the result ``None``.
    """
    if value is None or _is_none(value, state):
        return "value", []
    if isinstance(value, (ast.Tuple, ast.List)):
        if not value.elts:  # There is no container that shows that the result is a sequence
            return "value", [value]
        return "tuple" if isinstance(value, ast.Tuple) else "list", value.elts
    if isinstance(value, ast.Name):
        sequence = state.context.static_value_of(value.id)
        # Lists of numbers that are known at compile time are returned as an array
        if sequence is not None and (
            sequence.kind == "tuple"
            or state.inference.has_runtime_elements(sequence)
            or any(_is_sequence(element, state) for element in sequence.elements)
        ):
            if not sequence.elements:
                return "value", [ast.copy_location(ast.Tuple(elts=[], ctx=ast.Load()), value)]
            return sequence.kind, list(sequence.elements)
    elif isinstance(value, ast.Attribute):  # For example, the shape of an array
        try:
            inferred = state.inference.infer(value)
        except UnsupportedFeatureError:  # An attribute of a Python object
            return "value", [value]
        if inferred.kind == "constant" and isinstance(inferred.value, tuple):
            return "tuple", [astutils.symbolic_ast(element) for element in inferred.value]
    return "value", [value]


def _is_none(value: ast.expr, state: LoweringState) -> bool:
    """Whether an expression is always None."""
    if isinstance(value, ast.Constant):
        return value.value is None
    if not isinstance(value, ast.Name):
        return False
    binding = state.context.resolve(value.id)
    return binding is not None and binding.kind == "constant" and state.context.constant_values[value.id] is None


def _is_sequence(value: ast.expr, state: LoweringState) -> bool:
    """Whether an expression is a list or tuple that only exists at compile time."""
    is_name = isinstance(value, ast.Name)
    return isinstance(value, (ast.Tuple, ast.List)) or is_name and state.context.static_value_of(value.id) is not None


# Type hints


def _hint_error(problem: str, value: ast.expr | None, statement: ast.stmt, state: LoweringState) -> DaceUsageError:
    """
    :param problem: What is wrong with the value, as the end of a sentence.
    """
    hint, location = state.context.return_hint, _location_of(statement, state)
    subject = "None" if value is None else f'"{state.context.describe_expression(value)}"'
    return DaceUsageError(
        None,
        statement,
        f'The value of {location} does not fit the return type hint "{hint.text}" of "{hint.program}": {subject} '
        f"{problem}. Change the hint or the returned value, or remove the hint to return any Python object.",
    )


def _location_of(statement: ast.stmt, state: LoweringState) -> str:
    """Describes a ``return`` statement for error messages."""
    statement = getattr(statement, "returned", statement)  # The assignment of a result in an inlined function
    functions = state.context.inline_stack
    filename = functions[-1].__code__.co_filename if functions else state.context.filename
    value = getattr(statement, "value", None)
    code = "return" if value is None else f"return {state.context.describe_expression(value)}"
    return f'"{code}" (File "{filename}", line {statement.lineno})'


#: Expressions whose value is always an object that no type hint of a number or array describes
_OBJECTS = (ast.Dict, ast.Set, ast.Lambda, ast.JoinedStr, ast.DictComp, ast.SetComp, ast.GeneratorExp)


def check_return_statements(body: list[ast.stmt], state: LoweringState) -> None:
    """
    Checks the form of all ``return`` statements of a function with a type hint before it is lowered.

    :param body: The canonical body of the function.
    :param state: The lowering state, in which the hint is the one of the function.
    :raises DaceUsageError: If a statement cannot fit the hint.
    """
    hint = state.context.return_hint
    if hint is None:
        return
    # Canonicalization stores objects in temporary variables, which it assigns once
    temporaries: dict[str, ast.expr] = {}
    for node in (node for each in body for node in ast.walk(each)):
        for assignment in node.originals if isinstance(node, OpaqueStmt) else [node]:
            if isinstance(assignment, ast.Assign) and isinstance(assignment.targets[0], ast.Name):
                name = assignment.targets[0].id
                if name.startswith("__"):
                    temporaries[name] = assignment.value
    for statement in returns_in(body):
        value = statement.value
        if value is None or is_none_constant(value):
            if not hint.is_none:
                raise _hint_error("is a Python object", None, statement, state)
            continue
        elements = value.elts if isinstance(value, (ast.Tuple, ast.List)) else None
        if hint.is_none and not isinstance(value, (ast.Name, ast.Call)):  # Which can be None
            raise _hint_error("is not None", value, statement, state)
        if hint.is_tuple and elements is not None:
            if isinstance(value, ast.List) or len(elements) != len(hint.types):
                kind = "list" if isinstance(value, ast.List) else "tuple"
                raise _hint_error(f"is a {kind} with {len(elements)} elements", value, statement, state)
        elif elements is not None and not hint.is_none:
            kind = "list" if isinstance(value, ast.List) else "tuple"
            raise _hint_error(f"is a {kind}", value, statement, state)
        for each in elements if hint.is_tuple and elements is not None else [value]:
            stored = temporaries.get(each.id) if isinstance(each, ast.Name) else each
            is_text = isinstance(stored, ast.Constant) and isinstance(stored.value, (str, bytes))
            if not hint.is_none and (is_text or isinstance(stored, _OBJECTS)):
                if stored is not each:
                    state.context.expression_sources[each.id] = stored
                raise _hint_error("is a Python object", stored, statement, state)


def _fit_to_hint(statement: ast.Return, state: LoweringState) -> ast.Return | None:
    """
    Checks the values of a ``return`` statement of the program, and converts those that have another type.

    :return: The statement that returns the converted values, or None if the hint does not define their types.
    :raises DaceUsageError: If a value does not fit.
    """
    hint = state.context.return_hint
    kind, values = _returned_values(statement.value, state)
    if hint.is_none:
        if _is_none(statement.value, state) if statement.value is not None else True:
            return None
        raise _hint_error("is not None", statement.value, statement, state)
    if kind == "value" and not values:
        raise _hint_error("is a Python object", None, statement, state)
    if hint.is_tuple and kind == "value":
        if _type_of(values[0], state) is not None:
            raise _hint_error("is not a tuple", values[0], statement, state)
        results = [state.context.fresh_name("__result") for _ in hint.types]
        _unpack_checked(values[0], results, statement, state)
    elif hint.is_tuple:
        if kind != "tuple" or len(values) != len(hint.types):
            raise _hint_error(f"is a {kind} with {len(values)} elements", statement.value, statement, state)
        results = [
            _fit_value(value, expected, statement, state, is_program=True)
            for value, expected in zip(values, hint.types)
        ]
    elif kind != "value":
        raise _hint_error(f"is a {kind}", statement.value, statement, state)
    else:
        results = [_fit_value(values[0], hint.types[0], statement, state, is_program=True)]
    names = [ast.Name(each, ast.Load()) if isinstance(each, str) else each for each in results]
    result = ast.Return(ast.Tuple(names, ast.Load()) if hint.is_tuple else names[0])
    return ast.fix_missing_locations(ast.copy_location(result, statement))


def _type_of(value: ast.expr, state: LoweringState) -> tuple[Any, list[Any], Any] | None:
    """
    The type of a value: its element type, its shape, and the value itself if it is a constant number. None if the type is
    not known, for example for an object that a callback returned.
    """
    context = state.context
    if isinstance(value, ast.Name):
        binding = context.resolve(value.id)
        if binding is not None and binding.kind == "container":
            descriptor = context.containers[binding.container]
            shape = list(descriptor.shape) if isinstance(descriptor, data.Array) else []
            is_array = isinstance(descriptor, (data.Array, data.Scalar))
            return (descriptor.dtype, shape, None) if is_array and return_hints.is_numeric(descriptor.dtype) else None
    inferred = state.inference.infer(value)
    if inferred.is_data:
        descriptor = inferred.descriptor
        if not isinstance(descriptor, (data.Array, data.Scalar)) or not return_hints.is_numeric(descriptor.dtype):
            return None
        return descriptor.dtype, list(descriptor.shape) if isinstance(descriptor, data.Array) else [], None
    if inferred.kind == "static":
        if inferred.value.kind == "tuple":
            raise return_hints.ReturnMismatch("is a tuple")
        return None
    dtype = state.inference.dtype_of(inferred)
    if inferred.kind == "constant" and not isinstance(inferred.value, (bool, int, float, complex, numpy.number)):
        if inferred.value is None or isinstance(inferred.value, (str, bytes)):
            raise return_hints.ReturnMismatch("is a Python object")
        return None
    if not return_hints.is_numeric(dtype):
        return None
    return dtype, [], inferred.value if inferred.kind == "constant" else None


def _fit_value(
    value: ast.expr, expected: data.Data | None, statement: ast.stmt, state: LoweringState, is_program: bool = False
) -> str | ast.expr:
    """
    Checks and converts one value of a ``return`` statement.

    :param expected: The type in the hint, or None if it can be anything.
    :param is_program: Whether an expression that fits can be returned as it is, instead of storing it first.
    :return: The name of a variable that contains the value with the type in the hint, or the expression itself.
    :raises DaceUsageError: If the value does not fit.
    """
    context = state.context
    name = context.fresh_name("__result")
    context.expression_sources[name] = value
    if expected is None:
        if is_program:
            return value
        _assign(name, value, None, statement, state)
        return name
    is_simple = is_program or isinstance(value, ast.Constant)

    def fit(each: ast.expr) -> str:
        known = _type_of(each, state)
        return "unknown" if known is None else return_hints.fit(expected, *known)

    try:
        result = None
        with state.speculate() as inferred:  # Does not emit anything
            result = fit(value)
        if not inferred.failed and result == "same" and is_program:
            return value
        if inferred.failed or not is_simple:
            result = None
            with state.speculate() as native:
                _assign(name, value, None, statement, state, is_attempt=True)
                result = fit(ast.Name(name, ast.Load()))
                if result == "unknown":
                    native.rollback()
            if native.failed:
                result = "unknown"
            elif result == "same":
                return name
            elif result == "convert":
                value = ast.Name(name, ast.Load())
    except return_hints.ReturnMismatch as error:
        raise _hint_error(str(error), value, statement, state) from None
    if result == "unknown":
        _check_at_run_time(name, value, expected, statement, state)
        return name
    converted = context.fresh_name("__result")
    context.expression_sources[converted] = value
    if isinstance(expected, data.Array) and _type_of(value, state)[1]:
        function = ast.Attribute(value=value, attr="astype", ctx=ast.Load())
        _assign(converted, ast.Call(function, [ast.Constant(expected.dtype)], []), None, statement, state)
    else:
        context.bind(converted, context.add_container(converted, data.Scalar(expected.dtype)), declared=True)
        _assign(converted, value, data.Scalar(expected.dtype), statement, state)
    return converted


def _assign(
    name: str,
    value: ast.expr,
    descriptor: data.Data | None,
    statement: ast.stmt,
    state: LoweringState,
    is_attempt: bool = False,
) -> None:
    """
    Assigns a value to a new variable.

    :param descriptor: The declared type of the variable, if any.
    :param is_attempt: Whether to raise errors instead of creating a callback for the statement.
    """
    from dace.frontend.python.nextgen.lowering.rules.assign import lower_assign  # Avoid import loop

    assignment = ast.Assign(targets=[ast.Name(name, ast.Store())], value=value)
    assignment.is_result = True
    if descriptor is not None:
        assignment.annotation = ast.Constant(descriptor)
    ast.fix_missing_locations(ast.copy_location(assignment, statement))
    if is_attempt:
        lower_assign(assignment, state)
    else:
        lower_statement(assignment, state)


def _check_call(value: ast.expr, expected: data.Data, statement: ast.stmt, state: LoweringState) -> ast.Call:
    """The call that checks a value in a callback (see :class:`~dace.frontend.python.return_hints.ReturnCheck`)."""
    from dace.frontend.python.nextgen.lowering.rules.callbacks import _constant_reference  # Avoid import loop

    location = _location_of(statement, state)
    check = return_hints.ReturnCheck.create(state.context.return_hint, expected, location)
    shape = ast.Tuple([astutils.symbolic_ast(size) for size in _array_shape(expected)], ast.Load())
    result = ast.Call(ast.Name(_constant_reference(check, state), ast.Load()), [value, shape], [])
    result.is_readonly, result.described_as = True, value
    return result


def _array_shape(expected: data.Data) -> list[Any]:
    return list(expected.shape) if isinstance(expected, data.Array) else []


def _local_type(expected: data.Data, statement: ast.stmt, state: LoweringState) -> data.Data:
    """
    The type of a variable for a value that fits a hint.

    :raises UnsupportedFeatureError: If the size of the array is not known in this function. Its caller can call it in a
        callback.
    """
    shape = _array_shape(expected)
    if any(isinstance(symbol, symbolic.UndefinedSymbol) for size in shape for symbol in symbolic.symlist(size).values()):
        raise state.context.unsupported("The size in the return type hint is not known", statement, "return-value")
    return data.Array(expected.dtype, shape) if shape and shape != [1] else data.Scalar(expected.dtype)


def _check_at_run_time(
    name: str, value: ast.expr, expected: data.Data, statement: ast.stmt, state: LoweringState
) -> None:
    """Assigns a value to a variable of the type in the hint in a callback, which raises an error if it does not fit."""
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque  # Avoid import loop

    descriptor = _local_type(expected, statement, state)
    code = ast.Assign(targets=[ast.Name(name, ast.Store())], value=_check_call(value, expected, statement, state))
    code.annotation = ast.Constant(descriptor)
    ast.fix_missing_locations(ast.copy_location(code, statement))
    flow = name_flow(code)
    text = state.context.describe_expression(value)
    reason = f'[return-value] whether "{text}" fits the return type hint is only known while the program runs'
    lower_opaque(OpaqueStmt(code, reason, flow.reads, flow.writes), state)


def _unpack_checked(value: ast.expr, names: list[str], statement: ast.stmt, state: LoweringState) -> None:
    """The same as :func:`_check_at_run_time` for a value that has to be a tuple, whose elements are assigned to names."""
    from dace.frontend.python.nextgen.lowering.rules.callbacks import _constant_reference, lower_opaque

    hint, location = state.context.return_hint, _location_of(statement, state)
    count = _constant_reference(return_hints.TupleCheck(hint.text, hint.program, location, len(hint.types)), state)
    result = state.context.fresh_name("__results")
    call = ast.Call(ast.Name(count, ast.Load()), [value], [])
    call.is_readonly, call.described_as = True, value
    code = [ast.Assign(targets=[ast.Name(result, ast.Store())], value=call)]
    for i, (name, expected) in enumerate(zip(names, hint.types)):
        element: ast.expr = ast.Subscript(ast.Name(result, ast.Load()), ast.Constant(i), ast.Load())
        state.context.expression_sources[name] = value
        assignment = ast.Assign(targets=[ast.Name(name, ast.Store())], value=element)
        if expected is not None:
            assignment.annotation = ast.Constant(_local_type(expected, statement, state))
            assignment.value = _check_call(element, expected, statement, state)
        code.append(assignment)
    for each in code:
        ast.fix_missing_locations(ast.copy_location(each, statement))
    flow = name_flow(code)
    reason = "[return-value] whether the result fits the return type hint is only known while the program runs"
    lower_opaque(OpaqueStmt(code[0], reason, flow.reads, flow.writes, originals=code), state)


def check_returned(returned: list[str], statement: ast.Return, state: LoweringState) -> None:
    """
    Checks the containers of the results of an inlined function, for ``return`` statements that do not show whether they
    return None or a tuple.

    :raises DaceUsageError: If a result does not fit the type hint.
    :raises UnsupportedFeatureError: If only Python can check or convert the results, so that it has to run the function.
    """
    hint, value = state.context.return_hint, statement.value
    descriptors = [state.context.containers[name] for name in returned]
    is_known = all(return_hints.is_numeric(each.dtype) for each in descriptors)
    if hint.is_none:
        if returned and is_known:
            raise _hint_error("is not None", value, statement, state)
        is_same = not returned
    elif not hint.is_tuple:
        return
    elif is_known and len(returned) != len(hint.types):
        raise _hint_error(f"has {len(returned)} elements", value, statement, state)
    else:
        is_same = is_known
        for descriptor, expected in zip(descriptors, hint.types) if is_known else ():
            shape = list(descriptor.shape) if isinstance(descriptor, data.Array) else []
            try:
                fits = "same" if expected is None else return_hints.fit(expected, descriptor.dtype, shape)
            except return_hints.ReturnMismatch as error:
                raise _hint_error(f"contains an element that {error}", value, statement, state) from None
            is_same &= fits == "same"
    if not is_same:
        raise state.context.unsupported(
            f'the result of "{hint.program}" may not fit its return type hint',
            statement,
            "inline-fallback:return-shape",
        )


def lower_declared_result(statement: ast.Assign, state: LoweringState) -> None:
    """
    Lowers the assignment of a result of an inlined function with a return type hint, which replaces a ``return``
    statement (see ``rules.calls._merge_returns``).
    """
    expected = state.context.return_hint.types[statement.declared_result]
    result = _fit_value(statement.value, expected, statement, state)
    state.context.bind(statement.targets[0].id, state.context.container_of(result))


# Results


class _DisagreementError(UnsupportedFeatureError):
    """Raised if a value cannot be stored in a return container, because of another ``return`` or a type hint."""


def _disagreement(message: str, statement: ast.Return, state: LoweringState) -> _DisagreementError:
    return _DisagreementError(message, state.context.filename, statement, "return-value")


def _store_result(name: str, index: int, value: ast.expr, statement: ast.Return, state: LoweringState) -> str:
    """
    Stores one result of the function.

    :param name: The name of the return container.
    :param index: The position of the value in the results.
    :param value: The returned value.
    :param statement: The statement that returns the value.
    :param state: The lowering state.
    :return: The name of the return container, or in an inlined function, that of an array that already exists.
    """
    context = state.context
    form = context.return_form
    if form.is_object(index):
        if _is_none(value, state):
            reason = ""
        else:
            reason = f'[return-value] "{context.describe_expression(value)}" is returned as a Python object, because '
            reason += "the program does not return the same type and shape on every path"
        _store_object(name, value, statement, state, reason)
        return name

    with state.speculate() as native:
        if _is_none(value, state):
            raise _disagreement("None is a Python object", statement, state)
        if _is_sequence(value, state) and (form.kind[0] != "value" or isinstance(value, (ast.Tuple, ast.List))):
            raise _disagreement("A sequence in another one, or without elements, is a Python object", statement, state)
        container = _store_array(name, value, statement, state)
        form.stored.add(index)
    if not native.failed:
        return container
    error = native.reason
    reason = f"[{error.category or 'uncategorized'}] {error}"
    is_declared = name in context.containers and name not in context.untyped_returns and index not in form.stored
    if is_declared and not context.return_prefix and not isinstance(error, _DisagreementError):
        # The type hint of the program defines the type of a value that is only known to Python
        _store_declared(name, value, statement, state, reason)
        form.stored.add(index)
        return name
    form.widen(index)
    _store_object(name, value, statement, state, reason)
    return name


def _store_object(name: str, value: ast.expr, statement: ast.Return, state: LoweringState, reason: str) -> None:
    """
    Stores a result as a Python object.

    :param name: The name of the return container, which may exist with another type.
    :param value: The returned value.
    :param statement: The statement that returns the value.
    :param state: The lowering state.
    :param reason: The reason for the callback, including its category.
    """
    context = state.context
    is_inlined = bool(context.return_prefix)
    descriptor = context.containers.get(name)
    if descriptor is None or not isinstance(descriptor.dtype, dtypes.pyobject):
        # Other statements may have stored an array, but then the function is lowered again
        descriptor = data.Scalar(dtypes.pyobject()) if is_inlined else data.Array(dtypes.pyobject(), [1])
        descriptor.transient = is_inlined
        context.containers[name] = descriptor
    target = DataAccess.whole(name, descriptor)

    if _is_none(value, state) and not is_inlined:
        # NumPy arrays represent None as a null pointer
        tasklet = nodes.Tasklet("return_none", {}, {"__out"}, "__out = nullptr;", dtypes.Language.CPP)
        output = Memlet(data=name, subset=target.subset)
        state.emitter.emit(tn.TaskletNode(node=tasklet, in_memlets={}, out_memlets={"__out": output}))
        return

    # The program computes the value if it can. The callback only creates the object.
    if isinstance(value, (ast.Tuple, ast.List)):
        value = type(value)(elts=[_evaluate(each, statement, state) for each in value.elts], ctx=ast.Load())
    else:
        value = _evaluate(value, statement, state)
    if isinstance(value, ast.Name):
        access = resolve_access(value, state)
        if access is not None and isinstance(access.descriptor.dtype, dtypes.pyobject):
            _copy_object(target, access, statement, state)
            return
    result = context.fresh_name("__returned_object")
    context.bind(result, context.add_container(result, data.Scalar(dtypes.pyobject())), declared=True)
    _assign_in_callback(result, value, statement, state, reason)
    container = context.container_of(result)
    _copy_object(target, DataAccess.whole(container, context.containers[container]), statement, state)


def _copy_object(target: DataAccess, source: DataAccess, statement: ast.Return, state: LoweringState) -> None:
    """Copies the reference to a Python object. The caller of an inlined function can use the arrays in the object."""
    elementwise.emit_copy(target, source, statement, state)
    if state.context.return_prefix:
        state.context.aliases.record_reference(target.container, source.container)


def _store_declared(name: str, value: ast.expr, statement: ast.Return, state: LoweringState, reason: str) -> None:
    """Stores a result of unknown type in a container whose type the program declares."""
    descriptor = state.context.containers[name]
    if isinstance(descriptor, data.Scalar):  # Programs can only return arrays
        descriptor = data.Array(descriptor.dtype, [1])
        descriptor.transient = False
        state.context.containers[name] = descriptor
    result = state.context.fresh_name("__returned_value")
    container = state.context.add_container(result, data.Array(descriptor.dtype, descriptor.shape))
    state.context.bind(result, container, declared=True)
    _assign_in_callback(result, value, statement, state, reason)
    source = DataAccess.whole(container, state.context.containers[container])
    elementwise.emit_copy(DataAccess.whole(name, descriptor), source, statement, state)


def _evaluate(value: ast.expr, statement: ast.Return, state: LoweringState) -> ast.expr:
    """Computes an expression, natively if possible, and returns the name of the result."""
    if isinstance(value, (ast.Name, ast.Constant)):
        return value
    context = state.context
    name = context.fresh_name("__result")
    context.expression_sources[name] = value
    assignment = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)
    lower_statement(ast.fix_missing_locations(ast.copy_location(assignment, statement)), state)
    return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), value)


def _assign_in_callback(name: str, value: ast.expr, statement: ast.Return, state: LoweringState, reason: str) -> None:
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque  # Avoid import loop

    assignment = ast.copy_location(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value), statement)
    ast.fix_missing_locations(assignment)
    flow = name_flow(assignment)
    lower_opaque(OpaqueStmt(assignment, reason, flow.reads, flow.writes), state)


def _check_deferred_size(shape, value: ast.expr, statement: ast.Return, state: LoweringState) -> None:
    """
    Raises an error if the size of a return value is only known while the program runs, as for ``B = A[mask]``, since
    the caller allocates the return value before the call.

    :raises RuntimeSizeError: If the size may depend on integer arguments. The frontend converts the program again with
        symbols for them.
    :raises UnsupportedFeatureError: If the size is only known while the program runs.
    """
    deferred = {
        symbol.name
        for size in shape
        if hasattr(size, "free_symbols")
        for symbol in size.free_symbols
        if symbol.name in state.context.deferred_symbols
    }
    if not deferred:
        return
    sizes = ", ".join(dict.fromkeys(state.context.deferred_symbols[name] or name for name in sorted(deferred)))
    message = f'The size of "{state.context.describe_expression(value)}" ({sizes}) is only known while the program runs'
    arguments = state.context.constant_integer_arguments()
    if arguments:
        raise RuntimeSizeError(message, statement, arguments)
    raise _disagreement(message, statement, state)


def _check_shape(name: str, shape, value: ast.expr, statement: ast.Return, state: LoweringState) -> None:
    """
    Raises an error if a ``return`` statement has a different shape than an earlier one, since the caller allocates one
    container before the call and a larger value would be written out of bounds.
    """
    existing = state.context.containers.get(name)
    if existing is not None and list(existing.shape) != list(shape):
        raise _disagreement(
            f'"{state.context.describe_expression(value)}" has shape {tuple(shape)}, but another return or the type '
            f"hint of the program has shape {tuple(existing.shape)}",
            statement,
            state,
        )


def _add_return_container(return_name: str, descriptor: data.Data, state: LoweringState) -> str:
    """Adds the container that stores a result of the program, or of an inlined function."""
    container = state.context.add_container(return_name, descriptor, transient=bool(state.context.return_prefix))
    if state.context.return_dtype is None:
        state.context.untyped_returns.add(container)
    return container


def _set_common_type(
    return_name: str, dtype: dtypes.typeclass, value: ast.expr, statement: ast.Return, state: LoweringState
) -> None:
    """
    Changes the type of a return container so that it can store the scalar values of all ``return`` statements, such as
    an integer and a floating-point number, unless a type hint declares the type.

    :param return_name: The name of the container, which may not exist yet.
    :param dtype: The type of another value.
    :param value: The value, for error messages.
    :param statement: The statement that returns the value.
    :param state: The lowering state.
    :raises UnsupportedFeatureError: If the statements return arrays of different types.
    """
    descriptor = state.context.containers.get(return_name)
    if descriptor is None or return_name not in state.context.untyped_returns or descriptor.dtype == dtype:
        return
    promoted = promoted_scalar_type([descriptor, data.Scalar(dtype)], [False, False])
    if promoted is None or tuple(descriptor.shape) != (1,):
        raise _disagreement(
            f'"{state.context.describe_expression(value)}" has type {dtype}, but another return in the same program '
            f"has type {descriptor.dtype}",
            statement,
            state,
        )
    state.context.revision.record_attributes(descriptor, "dtype")
    descriptor.dtype = promoted


def always_returns(body: list[ast.stmt]) -> bool:
    """
    Whether every path through canonical statements ends with a ``return`` statement or an exception. Loops may not
    have any iterations, unless their condition is always true.
    """
    for node in body:
        if isinstance(node, ast.Return) or (isinstance(node, OpaqueStmt) and node.always_raises):
            return True
        if isinstance(node, ast.If) and node.orelse and always_returns(node.body) and always_returns(node.orelse):
            return True
        if isinstance(node, NamedRegionStmt) and always_returns(node.body):
            return True
        if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value:
            if not any(isinstance(child, ast.Break) for child in ast.walk(node)):
                return True
    return False


def add_missing_return(program: ast.FunctionDef, form: ReturnForm, hint: return_hints.ReturnHint | None = None) -> None:
    """
    Adds the ``return None`` that Python runs at the end of a function, if other paths return a value. If the function has
    a type hint for its result, reaching the end is an error instead.

    :param program: The canonical program, which is modified in place.
    :param form: The form of the results, which is a Python object if some paths return None.
    :param hint: The type hint of the result.
    """
    returns = returns_in(program.body)
    if hint is not None and not hint.is_none:
        if not always_returns(program.body):
            message = (
                f'"{hint.program}" has the return type hint "{hint.text}", but reached its end without a "return" '
                "statement, which returns None."
            )
            error = ast.parse(f"raise TypeError({message!r})").body[0]
            for node in ast.walk(error):
                ast.copy_location(node, program.body[-1])
            flow = name_flow(error)
            program.body.append(OpaqueStmt(error, "[return-value] missing return", flow.reads, flow.writes))
        return
    with_value = [node for node in returns if node.value is not None and not is_none_constant(node.value)]
    if not with_value:
        return
    ends = always_returns(program.body)
    if not ends:
        program.body.append(ast.copy_location(ast.Return(value=None), program.body[-1]))
    if not ends or len(with_value) < len(returns):
        form.whole = True


def is_none_constant(value: ast.expr) -> bool:
    return isinstance(value, ast.Constant) and value.value is None


def returns_in(body: list[ast.stmt]) -> list[ast.Return]:
    """The ``return`` statements of a function, except for those in code that Python runs."""
    result = []
    for node in body:
        if isinstance(node, ast.Return):
            result.append(node)
        elif not isinstance(node, OpaqueStmt):
            result += returns_in([*getattr(node, "body", ()), *getattr(node, "orelse", ())])
    return result


def warn_about_missing_results(program: ast.FunctionDef, context: ProgramContext, is_hinted: bool = False) -> None:
    """
    Warns about results that Python and compiled programs treat differently: paths without a ``return`` statement if
    other paths return a value, and new values for the names of arguments, which do not change the arguments.

    :param program: The canonical program.
    :param context: The context of the program, before lowering.
    :param is_hinted: Whether the program has a type hint for its result, so that a missing one is an error.
    """
    nodes = list(ast.walk(program))
    if any(isinstance(node, ast.Return) and node.value is not None for node in nodes):
        if not is_hinted and not always_returns(program.body):
            warnings.warn(
                f'{context.filename}:{program.lineno}: "{program.name}" does not return a value on every path. It '
                "returns a Python object, which is None on the other paths, instead of an array. This needs a callback."
            )
    names = [node for node in nodes if isinstance(node, ast.Name)]
    for statement in program.body:
        if not isinstance(statement, ast.Assign) or not isinstance(statement.targets[0], ast.Name):
            continue
        name = statement.targets[0].id
        if not isinstance(context.containers.get(name), data.Array):
            continue
        if not any(node.id == name and node.lineno > statement.lineno for node in names):
            warnings.warn(
                f'{context.filename}:{statement.lineno}: The new value of "{name}" is not used. As in Python, assigning '
                f'to the name of an argument does not change the argument. To change its elements, use "{name}[:] = ...".'
            )


def convert_return_values(root: tn.ScheduleTreeRoot, return_names: set[str]) -> None:
    """
    Replaces copies to return containers by conversions, if the type of the container was changed to store the values
    of other ``return`` statements as well.

    :param root: The complete schedule tree, which is modified in place.
    :param return_names: The return containers.
    """
    for scope in [node for node in root.preorder_traversal() if isinstance(node, tn.ScheduleTreeScope)]:
        for i, node in enumerate(scope.children):
            if not isinstance(node, tn.CopyNode) or node.target not in return_names:
                continue
            if root.containers[node.memlet.data].dtype == root.containers[node.target].dtype:
                continue
            tasklet = nodes.Tasklet("convert_return_value", {"__value"}, {"__result"}, "__result = __value")
            source = Memlet(data=node.memlet.data, subset=node.memlet.subset)
            target = Memlet(data=node.target, subset="0")
            conversion = tn.TaskletNode(tasklet, {"__value": source}, {"__result": target})
            conversion.parent = scope
            scope.children[i] = conversion


def remove_unused_results(root: tn.ScheduleTreeRoot) -> None:
    """
    Removes return containers that a type hint declares, but that no ``return`` statement uses.

    :param root: The complete schedule tree, which is modified in place.
    """
    used = {name for node in root.preorder_traversal() if isinstance(node, tn.ReturnNode) for name in node.values}
    for name in list(root.containers):
        if (name == "__return" or name.startswith("__return_")) and name not in used:
            del root.containers[name]


def own_returned_arrays(root: tn.ScheduleTreeRoot, state: LoweringState) -> None:
    """
    Copies arrays in returned Python objects that refer to memory of the program, which does not exist anymore after the
    program returned (``b = np.zeros(4); return {"b": b}``).

    :param root: The complete schedule tree, which is modified in place.
    :param state: The lowering state.
    """
    callbacks = [node for node in root.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]
    inputs = {container for node in callbacks for container in node.input_names}
    if not any(root.containers[name].transient and _has_memory(root.containers[name]) for name in inputs):
        return
    from dace.frontend.python.nextgen.lowering.rules.callbacks import _merge  # Avoid import loop

    for scope in [node for node in root.preorder_traversal() if isinstance(node, tn.ScheduleTreeScope)]:
        for copy in list(scope.children):
            if not isinstance(copy, tn.CopyNode) or not _returns_object(copy, root):
                continue
            source = copy.memlet.data
            result = state.context.add_container("__owned_object", data.Scalar(dtypes.pyobject()))
            state.context.aliases.record_reference(result, source)
            code = ast.parse(f"{result} = {tn.OWN_ARRAYS}(__value)").body
            names = {"__value": source, result: result}
            node = tn.PythonCallbackNode(
                CodeBlock(code), "[return-value] memory of the program", names, ["__value"], [result], []
            )
            node.modifies_arrays = False
            copy.memlet = Memlet(data=result, subset="0")
            position = next(i for i, each in enumerate(scope.children) if each is copy)
            previous = scope.children[position - 1] if position > 0 else None
            if isinstance(previous, tn.PythonCallbackNode) and not Config.get_bool("frontend", "dont_fuse_callbacks"):
                # Refer to the object by the name that the previous callback uses
                local = next((name for name, container in previous.names.items() if container == source), None)
                if local is not None:
                    node.code = CodeBlock(ast.parse(f"{result} = {tn.OWN_ARRAYS}({local})").body)
                    node.names, node.inputs = {local: source, result: result}, [local]
                if _merge(previous, node, state):
                    continue
            node.outlined_function_name = state.context.fresh_callback_name()
            root.callback_mapping[node.outlined_function_name] = node.outlined_function_name
            node.parent = scope
            scope.children.insert(position, node)


def _has_memory(descriptor: data.Data) -> bool:
    return isinstance(descriptor, data.Array) and not isinstance(descriptor.dtype, dtypes.pyobject)


def _returns_object(copy: tn.CopyNode, root: tn.ScheduleTreeRoot) -> bool:
    """Whether a node copies a Python object to a result of the program."""
    is_result = copy.target == "__return" or copy.target.startswith("__return_")
    is_result = is_result and not root.containers[copy.target].transient
    return is_result and isinstance(root.containers[copy.target].dtype, dtypes.pyobject)


def _alias_of(value: ast.expr, statement: ast.Return, state: LoweringState) -> str:
    """
    Returns the container of an array that an inlined function returns. The caller receives the same array or a view of
    it, as if it had assigned the value to a name itself.
    """
    name = state.context.fresh_name("__result")
    assignment = ast.Assign(targets=[ast.Name(name, ast.Store())], value=value)
    lower_statement(ast.fix_missing_locations(ast.copy_location(assignment, statement)), state)
    return state.context.container_of(name)


def _store_array(return_name: str, value: ast.expr, statement: ast.Return, state: LoweringState) -> str:
    """
    Stores a result in an array, or in a scalar for inlined functions. These return an array that already exists without
    a copy.

    :return: The container of the result.
    :raises UnsupportedFeatureError: If the value has another type or shape than the container, or an unknown type.
    """
    context = state.context
    hinted = context.containers.get(return_name)
    if isinstance(hinted, data.Scalar) and not hinted.transient:
        # The type hint of the program defines a scalar, but programs can only return arrays
        context.containers[return_name] = data.Array(hinted.dtype, [1], transient=False)

    # Compile-time sequences are stored in a constant container first
    if isinstance(value, ast.Name):
        sequence = context.static_value_of(value.id)
        if sequence is not None:
            access = static_values.materialize(sequence, state)
            value = ast.copy_location(ast.Name(id=access.container, ctx=ast.Load()), value)

    # The results of inlined functions are internal, as opposed to those of the program
    transient = bool(context.return_prefix)

    access = None
    if isinstance(value, (ast.Name, ast.Subscript)):
        access = resolve_access(value, state)
    elif isinstance(value, ast.Attribute):
        access = resolve_access(value, state) or replacement_calls.read_attribute(value, state)
    if access is not None and transient and access.numpy_shape and isinstance(access.descriptor, data.Array):
        if isinstance(value, ast.Attribute):
            return access.container
        return _alias_of(value, statement, state)
    if access is not None:
        source = access.descriptor
        existing = context.containers.get(return_name)
        if isinstance(source.dtype, dtypes.pyobject) and existing is not None:
            if not isinstance(existing.dtype, dtypes.pyobject):
                description = context.describe_expression(value)
                raise context.unsupported(f'The type of "{description}" is not known', statement, "pyobject-propagation")
        # As in NumPy, ``A[0:1]`` keeps its dimension of size 1
        shape = access.numpy_shape or [1]
        if not transient:
            _check_deferred_size(shape, value, statement, state)
        _check_shape(return_name, shape, value, statement, state)
        _set_common_type(return_name, source.dtype, value, statement, state)
        if return_name not in context.containers:
            if transient and (isinstance(source.dtype, dtypes.pyobject) or not access.numpy_shape):
                descriptor = data.Scalar(source.dtype)
            elif (
                isinstance(source, data.Array)
                and list(source.shape) == list(shape)
                and access.container not in state.emitter.transposed_views
            ):
                # Returning an array in Python returns the same object, so keep its strides
                descriptor = data.Array(source.dtype, shape, strides=list(source.strides))
            else:
                descriptor = data.Array(source.dtype, shape)
            return_name = _add_return_container(return_name, descriptor, state)
        descriptor = context.containers[return_name]
        target = DataAccess.whole(return_name, descriptor)
        if isinstance(source.dtype, dtypes.pyobject):
            _copy_object(target, access, statement, state)
        else:
            elementwise.emit_copy(target, access, statement, state)
        return return_name

    inferred = state.inference.infer(value)
    if inferred.is_data:
        # An expression such as ``return -A``, which is canonical. The tasklet below only supports scalar values.
        source = inferred.descriptor
        shape = list(source.shape) if isinstance(source, data.Array) else [1]
        if not transient:
            _check_deferred_size(shape, value, statement, state)
        _check_shape(return_name, shape, value, statement, state)
        _set_common_type(return_name, source.dtype, value, statement, state)
        if return_name not in context.containers:
            dtype = context.return_dtype or source.dtype
            is_scalar = transient and not isinstance(source, data.Array)
            descriptor = data.Scalar(dtype) if is_scalar else data.Array(dtype, shape)
            return_name = _add_return_container(return_name, descriptor, state)
        descriptor = context.containers[return_name]
        # Raises an error instead of creating a callback, which only this value needs
        dispatch.lower_computation(DataAccess.whole(return_name, descriptor), value, statement, state)
        return return_name

    dtype = state.inference.dtype_of(inferred)
    if dtype is None:
        raise context.unsupported(
            f"Cannot determine return value type: {context.describe_expression(value)}", statement, "type-inference"
        )
    _check_shape(return_name, [1], value, statement, state)
    _set_common_type(return_name, dtype, value, statement, state)
    if return_name not in context.containers:
        # The declared return type of an inlined function takes precedence over the type of the value (``return 5``)
        dtype = context.return_dtype or dtype
        descriptor = data.Scalar(dtype) if transient else data.Array(dtype, [1])
        return_name = _add_return_container(return_name, descriptor, state)
    expression = astutils.unparse(resolve_symbol_names(value, state))
    target = Memlet(data=return_name, subset=subsets.Range([(0, 0, 1)]))
    state.emitter.emit_tasklet(f"return_{statement.lineno}", f"__out = {expression}", {}, {"__out": target})
    return return_name
