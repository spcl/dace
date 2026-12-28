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

Arrays are passed by reference and the called functions may modify them, unless all of them are marked with
``dace.readonly`` or known not to.
"""

import ast
import builtins
import types
from typing import Any

from dace import data, dtypes, symbolic
from dace.config import Config
from dace.frontend.python import astutils, iterators, rebound_values
from dace.frontend.python.common import DaceSyntaxError, InvalidProgram
from dace.frontend.python.nextgen.canonical.cpa import OpaqueStmt
from dace.frontend.python.nextgen.canonical.name_flow import NameFlow, name_flow
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.mechanisms import iteration
from dace.frontend.python.nextgen.lowering.registry import LoweringState, rule
from dace.frontend.python.nextgen.provenance import describe_statement
from dace.frontend.python.nextgen.semantics.type_hints import hint_descriptor, item_hint, return_hint
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Functions that do not modify their arguments. Functions of ``numpy`` and ``math`` do not either, except for
#: ``MODIFYING_FUNCTIONS`` and calls with an ``out`` argument.
READONLY_FUNCTIONS = frozenset(
    {abs, all, any, bool, complex, dict, divmod, float, hash, id, int, isinstance, len, list, max, min, pow, print}
    | {range, repr, round, set, sorted, str, sum, tuple, type, zip, enumerate, reversed}
)
MODIFYING_FUNCTIONS = frozenset(
    {"copyto", "fill_diagonal", "place", "put", "put_along_axis", "putmask", "shuffle", "asarray", "ravel"}
)

#: Names in explicit dataflow, which has a different meaning if Python runs it
_EXPLICIT_DATAFLOW = frozenset({"tasklet", "consume", "mapscope", "consumescope"})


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
    statements = [_check_length(_reconstitute_source(original, state)) for original in statement.originals]
    flow = name_flow(statements)

    # Conditionally assigned names keep their value, or are None if they had none
    unassigned = flow.bound - _always_bound(statements)
    inputs = _CallbackInputs(statement, flow, state)
    kept = _names_with_same_type(statements, flow, state)
    for name in sorted(flow.bound):
        is_read = name in flow.reads | unassigned
        if name in kept:
            if name not in flow.modified:
                _separate_array(name, is_read, state)
        else:
            _replace_container(name, is_read, inputs, statement, state)
    for name in sorted((flow.reads | unassigned) - (flow.bound - kept)):
        inputs.add(name)
    initialized = [
        ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value) for name, value in inputs.values.items()
    ]
    names = {**inputs.containers, **inputs.symbols}

    for name in sorted(flow.bound):
        names[name] = state.context.container_of(name)

    node = tn.PythonCallbackNode(
        code=CodeBlock([ast.fix_missing_locations(each) for each in (*initialized, *statements)]),
        reason=statement.reason,
        names=names,
        inputs=list(inputs.containers),
        outputs=sorted(flow.bound),
        symbols=list(inputs.symbols),
        modifies_arrays=not all(_is_readonly_call(call, state) for call in _calls(statements)) or bool(flow.modified),
    )

    # Extend a callback that runs directly before this one, instead of calling the interpreter twice
    children = state.emitter.current_scope.children
    previous = children[-1] if children else None
    accesses = [call.closure_arrays for each in statement.originals for call in _calls([each]) if _has_accesses(call)]
    if (
        not isinstance(previous, tn.PythonCallbackNode)
        or Config.get_bool("frontend", "dont_fuse_callbacks")
        and not _is_check_of_call(previous, node, state)
        or not _merge(previous, node)
    ):
        node.outlined_function_name = state.context.fresh_callback_name()
        state.emitter.root.callback_mapping[node.outlined_function_name] = node.outlined_function_name
        state.emitter.emit(node)
        previous = node
    for name in node.outputs:
        state.context.record_value(node.names[name])
    if accesses:
        state.context.callback_accesses.append((previous, accesses))

    if statement.always_raises:
        _leave_program(state)


def _leave_program(state: LoweringState) -> None:
    """
    Ends the program after an exception, which is raised once the program returns. Maps cannot be left early, and in
    inlined functions, the call rule moves the statements that must not run to other branches.
    """
    if not state.emitter.in_dataflow_scope and not state.context.return_prefix:
        state.emitter.emit(tn.ReturnNode())


def _check_length(statement: ast.stmt) -> ast.stmt:
    """Raises an exception in a callback if a sequence to unpack (``a, b = f()``) does not have the right length."""
    length = getattr(statement, "unpacked_length", None)
    if length is None:
        return statement
    names = [f"__element{i}" for i in range(length)]
    code = f"[({', '.join(names)},) for ({', '.join(names)},) in (__value,)][0]"
    value = ast.parse(code, mode="eval").body
    statement.value = astutils.ASTFindReplace({"__value": statement.value}).visit(value)
    return ast.fix_missing_locations(statement)


def _separate_array(name: str, is_read: bool, state: LoweringState) -> None:
    """
    Gives a name that a callback assigns its own array, if it refers to an array that must not change, such as an
    argument.

    :param name: The name.
    :param is_read: Whether the callback uses the previous value as well.
    :param state: The active lowering state.
    """
    binding = state.context.resolve(name)
    if binding is None or binding.kind != "container" or not state.context.is_shared_array(name):
        return
    descriptor = state.context.containers[binding.container]
    if type(descriptor) is not data.Array:
        return
    container = state.context.add_container(name, data.Array(descriptor.dtype, descriptor.shape))
    if is_read:
        memlet = Memlet.from_array(binding.container, descriptor)
        state.emitter.emit(tn.CopyNode(target=container, memlet=memlet))
    state.context.bind(name, container)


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
        if binding is None or binding.kind != "container":
            continue
        descriptor = context.containers[binding.container]
        is_typed = binding.declared or state.typed_targets.get(name) == binding.container
        # TODO(WP9): All ``return`` statements share one container
        if is_typed or name.startswith(f"{context.return_prefix}__return"):
            result.add(name)
        elif isinstance(descriptor, data.Scalar) and not isinstance(descriptor.dtype, dtypes.pyobject):
            candidates[name] = descriptor.dtype

    values, only_updated = _assigned_values(statements, flow, state)
    for name in only_updated - candidates.keys():  # ``x += y`` changes an array in place
        binding = context.resolve(name)
        if binding is not None and binding.kind == "container":
            result.add(name)

    # The type of a value can depend on names that the statements assign as well
    while others := {
        name
        for name, dtype in candidates.items()
        if name not in values
        or any(
            name_flow(value).reads & (flow.bound - candidates.keys() - result)
            or not _has_type(value, dtype, state)
            for value in values[name]
        )
    }:
        candidates = {name: dtype for name, dtype in candidates.items() if name not in others}
    return result | candidates.keys()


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
    assignments = {node.targets[0].id for node in nodes if isinstance(node, ast.Assign) and id(node.targets[0]) in visible}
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
    name: str, is_read: bool, inputs: "_CallbackInputs", statement: OpaqueStmt, state: LoweringState
) -> None:
    """
    Gives a name that a callback assigns a new container, since the previous one of the name can only store values of
    the same type and shape. A container with a Python object can store all values, so it does not change.

    :param name: The name.
    :param is_read: Whether the callback uses the previous value as well.
    :param inputs: The inputs of the callback, which receive the previous value.
    :param statement: The statement that runs in the callback.
    :param state: The active lowering state.
    """
    context = state.context
    binding = context.resolve(name)
    if is_read:
        inputs.add(name)
    descriptor = context.containers[binding.container] if binding is not None and binding.container else None
    inferred_container = state.typed_targets.get(name)
    result = _declared_descriptor(name, statement, state)
    if descriptor is None or inferred_container is not None:
        pass
    elif isinstance(descriptor.dtype, dtypes.pyobject) and isinstance(descriptor, data.Scalar) and result is None:
        return
    elif isinstance(descriptor, data.Scalar) and isinstance(result, data.Scalar) and descriptor.dtype == result.dtype:
        return
    if name in inputs.containers or name in inputs.symbols:
        # The argument of the callback needs another name than the result, which is another container
        previous = context.fresh_name(f"__previous_{name}")
        code = previous
        if name in inputs.symbols:
            inputs.symbols[previous] = inputs.symbols.pop(name)
        else:
            inputs.containers[previous] = inputs.containers.pop(name)
            # An object must not refer to memory of the program, unless the callback modifies an array with another name
            is_array = descriptor is not None and not isinstance(descriptor, data.Scalar)
            is_object = inferred_container is None and result is None
            if is_array and is_object and not context.is_shared_array(name):
                code = f"{previous}.copy()"
        inputs.values[name] = ast.parse(code, mode="eval").body
    if inferred_container is not None:
        context.bind(name, inferred_container)
    else:
        _add_result(name, result, statement, state)
        if descriptor is not None:
            # The program did not depend on the type of the result, so that other callbacks can use it like any object
            context.untyped_call_results.discard(context.container_of(name))


def _add_result(
    name: str, descriptor: data.Data | None, statement: OpaqueStmt, state: LoweringState
) -> None:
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
    # Only the result of a call can be typed by the user, through an annotation or a return type hint
    if not is_typed and _callee_name(statement) is not None:
        if not name.startswith("__unpack"):  # The elements of an unpacked result (``a, b = f()``) are objects as well
            state.context.untyped_call_results.add(container)
        _record_object_type(container, statement, state)


def _is_check_of_call(previous: tn.PythonCallbackNode, node: tn.PythonCallbackNode, state: LoweringState) -> bool:
    """Whether one of two callbacks only checks the values of attributes before or after the call in the other one."""

    def function_of(statement: ast.stmt) -> Any:
        call = statement.value if isinstance(statement, ast.Expr) else None
        is_name = isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        return state.context.callback_callables.get(call.func.id) if is_name else None

    is_start = rebound_values.is_start_of_check(function_of(previous.code.code[-1]))
    return is_start or rebound_values.is_end_of_check(function_of(node.code.code[0]))


def _merge(previous: tn.PythonCallbackNode, node: tn.PythonCallbackNode) -> bool:
    """
    Appends a callback to the one that runs directly before it.

    :param previous: The callback to extend.
    :param node: The callback to append.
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
    previous.names = names
    previous.inputs += [name for name in node.inputs if name not in previous.outputs and name not in previous.inputs]
    previous.outputs += [name for name in node.outputs if name not in previous.outputs]
    previous.symbols += [name for name in node.symbols if name not in previous.symbols]
    previous.modifies_arrays |= node.modifies_arrays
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
    """Checks whether a call is known not to modify its arguments."""
    from dace.frontend.python.interface import is_readonly  # Avoid import loop

    if any(keyword.arg == "out" for keyword in call.keywords):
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
    try:
        if callee in READONLY_FUNCTIONS:
            return True
    except TypeError:  # Unhashable
        return False
    module, _, function = (name or "").rpartition(".")
    return module.split(".")[0] in ("numpy", "math") and function not in MODIFYING_FUNCTIONS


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
        context = self.state.context
        binding = context.resolve(name)
        if binding is None:
            self._add_global(name)
        elif binding.kind == "container":
            self.containers[name] = binding.container
        elif binding.kind == "symbol":
            self.symbols[name] = str(context.symbol_of(name))
        elif binding.kind == "constant":
            self._add_value(name, context.constant_values[name])
        else:
            if name in self.flow.modified:
                self._fail(f'modifies the sequence "{name}", whose contents are only known at compile time')
            sequence = context.static_values[name]
            for element in sequence.elements:
                self._add_names_of(element)
            display = ast.Tuple if sequence.kind == "tuple" else ast.List
            elements = [astutils.copy_tree(element) for element in sequence.elements]
            self.values[name] = display(elts=elements, ctx=ast.Load())

    def _add_global(self, name: str) -> None:
        """Adds a name that the program does not define before this point."""
        context = self.state.context
        value = _global_value(name, self.state)
        if isinstance(value, symbolic.symbol):
            self.symbols[name] = str(value)
        elif value is not None:
            constant = _constant_reference(value, self.state, name)
            if constant != name:
                self.values[name] = ast.Name(id=constant, ctx=ast.Load())
        elif name in self.flow.bound:
            self.values[name] = ast.Constant(value=None)
        elif name in context.symbols:  # For example, the loop variable of a caller in an argument
            self.symbols[name] = name
        elif name in context.constants:  # An object that ``_constant_reference`` added
            pass
        elif name.startswith("__") or name in context.assigned_source_names:
            self._fail(f'uses "{name}", which has no value there')

    def _add_value(self, name: str, value: Any) -> None:
        """Adds a name that refers to a compile-time value, which can be an expression."""
        from dace.frontend.python.nextgen.semantics.inferred import is_literal_constant  # Avoid import loop

        if symbolic.issymbolic(value):
            value = astutils.symbolic_ast(value)  # The callback receives the values of the symbols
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
    annotation (``a: dace.float64[20] = f(b)``), also of another assignment to the name, or by the return type hint of
    the called function.
    """
    from dace.frontend.python.nextgen.lowering.rules.assign import annotation_descriptor

    for original in statement.originals:
        for node in ast.walk(original):
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name
            ):
                continue
            descriptor = annotation_descriptor(getattr(node, "annotation", None), state)
            if descriptor is not None:
                return descriptor
            descriptor = _return_hint_descriptor(node.value, state)
            if descriptor is not None:
                return descriptor
    # An annotation applies to the variable, and not only to one assignment (``x: float = 0`` before ``x, y = f()``)
    return annotation_descriptor(state.context.name_facts.annotations.get(name), state)


def _return_hint_descriptor(value: ast.expr, state: LoweringState) -> data.Data | None:
    """Returns the descriptor from the return type hint of the function that a value calls, or None if there is none."""
    if not isinstance(value, ast.Call):
        return None
    try:
        _, callee = state.inference.calls.resolve_callee(value.func)
    except Exception:
        return None
    if hasattr(value.func, "rebound_value"):
        callee = _global_value(value.func.id, state)
    if callee is next and value.args:
        return hint_descriptor(item_hint(iteration.object_hint(value.args[0], state)))
    return hint_descriptor(return_hint(callee))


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
            elif isinstance(node, ast.Call):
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

    :raises DaceSyntaxError: If the ``frontend.typed_callbacks_only`` configuration entry is set.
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
        raise DaceSyntaxError(None, statement, message)
    state.emitter.warn(message)


def _python_function(value: object) -> object:
    """
    The original function of a DaCe program, which callbacks call instead of the compiled program: it accepts any
    argument, and does not need to be compiled. Other objects, and programs that Python cannot or must not run, are not
    changed.
    """
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    if not isinstance(value, DaceProgram) or value.no_callbacks:
        return value
    if not _EXPLICIT_DATAFLOW.isdisjoint(value.f.__code__.co_names):
        return value
    return value.f if value.methodobj is None else types.MethodType(value.f, value.methodobj)


def _constant_reference(value: object, state: LoweringState, name: str | None = None) -> str:
    """
    Registers an object as a constant of the program, which callbacks can use.

    :param value: The object.
    :param state: The active lowering state.
    :param name: The preferred name, which is used if it does not refer to another object.
    :return: The name of the constant.
    """
    value = _python_function(value)
    constants = state.context.constants
    if name is not None and (name not in constants or constants[name][1] is value):
        constants.setdefault(name, (data.Scalar(dtypes.pyobject()), value))
        return name
    for existing_name, (_, existing) in constants.items():
        if existing is value:
            return existing_name
    name = state.context.fresh_name("__nextgen_object")
    constants[name] = (data.Scalar(dtypes.pyobject()), value)
    return name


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
    - Fields of containers with a struct type (``a.x``) become subscripts (``a['x']``), as in NumPy.
    - ``A = A + b`` becomes ``A += b`` if it was one, since Python updates an array ``A`` in place.
    """
    from dace.frontend.python.nextgen.canonical.cpa import ExplicitTasklet, NamedRegionStmt, OpaqueStmt
    from dace.frontend.python.nextgen.semantics.inferred import is_literal_constant

    class _Restorer(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.stmt:
            operator, value = getattr(node, "augmented_op", None), node.value
            self.generic_visit(node)
            if operator is None or hasattr(node, "accumulator_side"):
                return node  # Not an augmented assignment in the program (``A = A + x``)
            if not isinstance(value, ast.BinOp) or type(value.op) is not type(operator):
                return node
            if astutils.unparse(value.left) != astutils.unparse(node.targets[0]):
                return node
            return ast.copy_location(ast.AugAssign(target=node.targets[0], op=operator, value=value.right), node)

        def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
            # In Python, fields of these containers are not attributes, and the error could not leave the callback
            self.generic_visit(node)
            if not _is_struct_field(node, state):
                return node
            subscript = ast.Subscript(value=node.value, slice=ast.Constant(value=node.attr), ctx=node.ctx)
            return ast.copy_location(subscript, node)

        def visit_Call(self, node: ast.Call) -> ast.expr:
            # The name of an embedded callable can be the whole call expression. Only the function is needed here.
            restored = self._restore_constant(node.func)
            if restored is not None:
                if isinstance(restored, ast.Call):
                    restored = restored.func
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
