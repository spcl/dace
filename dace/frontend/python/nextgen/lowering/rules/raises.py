# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowers ``raise`` statements to :class:`~dace.sdfg.analysis.schedule_tree.treenodes.RaiseNode`, which does not need a
callback to the Python interpreter.

The program stores the values that the exception contains and returns. Python creates the exception afterwards, so
that it can have any class, and its message can use formatted strings. For this reason, the statement can only use

- numbers, symbols, compile-time values, and sizes of arrays;
- elements of arrays, which are copied when the program raises the exception, as the array may change or be freed;
- built-in functions that do not modify their arguments.

Statements that use other values, such as entire arrays or Python objects, run in a callback.
"""

import ast
import builtins
import types
from typing import Any

import numpy

from dace import data, dtypes
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError, InvalidProgram
from dace.frontend.python.nextgen.canonical.cpa import OpaqueStmt
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement
from dace.frontend.python.nextgen.lowering.rules import callbacks
from dace.frontend.python.nextgen.provenance import describe_statement
from dace.frontend.python.nextgen.semantics.values import value_expression
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def lower_raise(statement: OpaqueStmt, state: LoweringState) -> bool:
    """
    Raises an exception without a callback.

    :param statement: The ``raise`` statement, after any number of other statements.
    :param state: The active lowering state.
    :return: False if this is not possible. Nothing changes in that case.
    """
    setup = statement.originals[:-1]
    # Statements that create the message (``message = f"..."``). Their results are not available to the program, which
    # does not end in a map
    if setup and state.emitter.in_dataflow_scope:
        return False
    if not all(isinstance(each, ast.Assign) and isinstance(each.targets[0], ast.Name) for each in setup):
        return False
    mark, before = state.emitter.checkpoint(), state.context.snapshot()
    try:
        node = _raise_node(statement, state)
    except (UnsupportedFeatureError, DaceSyntaxError, InvalidProgram):  # Python reports an error in the message itself
        node = None
    emitted = state.emitter.current_scope.children[mark.position :]
    if node is None or any(
        isinstance(each, tn.PythonCallbackNode) for new in emitted for each in new.preorder_traversal()
    ):
        state.emitter.rollback(mark)
        state.forget_index_symbols_after(mark)
        state.context.restore(before)
        return False
    node.outlined_function_name = state.context.fresh_callback_name()
    state.emitter.root.callback_mapping[node.outlined_function_name] = node.outlined_function_name
    state.emitter.emit(node)
    return True


def _raise_node(statement: OpaqueStmt, state: LoweringState) -> tn.RaiseNode | None:
    """Creates the node and computes its inputs, or returns None if they are not all scalars."""
    calls, raised = callbacks._calls(statement.originals), statement.originals[-1]
    if not all(_is_builtin_call(call, state) for call in calls if call not in (raised.exc, raised.cause)):
        return None
    copies = _ValueCopies(state)
    statements = [
        callbacks._reconstitute_source(copies.visit(astutils.copy_tree(each)), state) for each in statement.originals
    ]
    _use_builtin_names(statements, state)

    flow = name_flow(statements)
    inputs = callbacks._CallbackInputs(statement, flow, state)
    for name in sorted(flow.reads):
        inputs.add(name)
    if not all(_is_number(state.context.containers[container]) for container in inputs.containers.values()):
        return None
    initialized = [
        ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value) for name, value in inputs.values.items()
    ]
    return tn.RaiseNode(
        code=CodeBlock([ast.fix_missing_locations(each) for each in (*initialized, *statements)]),
        reason=statement.reason,
        names={**inputs.containers, **inputs.symbols},
        inputs=list(inputs.containers),
        symbols=list(inputs.symbols),
        modifies_arrays=False,
        description=f'File "{state.context.filename}", line {raised.lineno}: '
        + describe_statement(raised, state.context.expression_sources),
    )


class _ValueCopies(ast.NodeTransformer):
    """
    Replaces array elements by new scalars, which the program computes when it raises the exception, and sizes by their
    symbolic expressions.
    """

    def __init__(self, state: LoweringState) -> None:
        self.state = state

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        return self._compute(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        return self._compute(node)

    def visit_Call(self, node: ast.Call) -> ast.expr:
        if isinstance(node.func, ast.Name) and node.func.id == "len":
            return self._compute(node)
        return self.generic_visit(node)

    def _leave(self, node: ast.expr) -> ast.expr:
        return node

    # Python may not evaluate the parts of these expressions, or more than once
    visit_IfExp = visit_BoolOp = visit_Lambda = _leave
    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _leave

    def _compute(self, node: ast.expr) -> ast.expr:
        try:
            inferred = self.state.inference.infer(node)
        except UnsupportedFeatureError:
            return self.generic_visit(node)
        if inferred.kind == "static" or inferred.kind == "symbolic" or isinstance(inferred.value, (int, tuple)):
            value = value_expression(inferred.value)
            return self.generic_visit(node) if value is None else ast.copy_location(value, node)
        if not inferred.is_data:
            return self.generic_visit(node)
        if not _is_number(inferred.descriptor):
            return self.generic_visit(node)
        name = self.state.context.fresh_name("__raised_value")
        assignment = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=node)
        lower_statement(ast.fix_missing_locations(ast.copy_location(assignment, node)), self.state)
        # Elements of arrays are NumPy objects, which Python prints depending on their type
        module = callbacks._constant_reference(numpy, self.state, "numpy")
        scalar_type = inferred.descriptor.dtype.type.__name__
        return ast.copy_location(ast.parse(f"{module}.{scalar_type}({name})", mode="eval").body, node)


def _is_number(descriptor: data.Data) -> bool:
    """Whether a program can store the value of a container for later."""
    return isinstance(descriptor, data.Scalar) and descriptor.dtype in dtypes.TYPECLASS_TO_STRING


def _is_builtin_call(call: ast.Call, state: LoweringState) -> bool:
    """Whether a call only depends on its arguments and does not change them."""
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Constant):
        return isinstance(call.func.value.value, str)  # For example, ``"{}".format(x)``
    return callbacks._is_readonly_call(call, state)


def _use_builtin_names(statements: list[ast.stmt], state: LoweringState) -> None:
    """
    Uses built-in classes and functions by their own name instead of a constant of the program (``ValueError_0``), so
    that programs that are loaded from a file can raise the exception.
    """
    for node in (each for statement in statements for each in ast.walk(statement)):
        if not isinstance(node, ast.Name) or state.context.resolve(node.id) is not None:
            continue
        value: Any = callbacks._global_value(node.id, state)
        if isinstance(value, (type, types.BuiltinFunctionType)) and vars(builtins).get(value.__name__) is value:
            node.id = value.__name__
