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
"""

import ast
import warnings
from typing import Any

from dace import data, dtypes, subsets
from dace.config import Config
from dace.frontend.python import astutils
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


def add_missing_return(program: ast.FunctionDef, form: ReturnForm) -> None:
    """
    Adds the ``return None`` that Python runs at the end of a function, if other paths return a value.

    :param program: The canonical program, which is modified in place.
    :param form: The form of the results, which is a Python object if some paths return None.
    """
    returns = _returns_in(program.body)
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


def _returns_in(body: list[ast.stmt]) -> list[ast.Return]:
    """The ``return`` statements of a function, except for those in code that Python runs."""
    result = []
    for node in body:
        if isinstance(node, ast.Return):
            result.append(node)
        elif not isinstance(node, OpaqueStmt):
            result += _returns_in([*getattr(node, "body", ()), *getattr(node, "orelse", ())])
    return result


def warn_about_missing_results(program: ast.FunctionDef, context: ProgramContext) -> None:
    """
    Warns about results that Python and compiled programs treat differently: paths without a ``return`` statement if
    other paths return a value, and new values for the names of arguments, which do not change the arguments.

    :param program: The canonical program.
    :param context: The context of the program, before lowering.
    """
    nodes = list(ast.walk(program))
    if any(isinstance(node, ast.Return) and node.value is not None for node in nodes):
        if not always_returns(program.body):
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
