# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Loops over arrays and other iterable Python objects.

If the items of an object can be computed from their position (arrays, ranges, and ``enumerate``, ``zip`` or
``reversed`` of them), the loop becomes a loop over positions. Otherwise, the Python interpreter provides one item at a
time. The body is only lowered if a type hint defines the type of the items, as otherwise only the interpreter could
work with them.
"""

import ast
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dace import data, dtypes
from dace.frontend.python import astutils, iterators
from dace.frontend.python.nextgen.canonical.cpa import CollectedItems, OpaqueStmt, exits_loop
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.lowering.mechanisms import static_values
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement
from dace.frontend.python.nextgen.semantics.context import BindingSnapshot
from dace.frontend.python.nextgen.semantics.liveness import inherit_liveness
from dace.frontend.python.nextgen.semantics.type_hints import hint_descriptor, item_hint
from dace.sdfg.analysis.schedule_tree import treenodes as tn


#: The prefix of names for the arrays that loops iterate over
ITERABLE_PREFIX = "__iterable"


@dataclass
class _Items:
    """
    The items of an iterable object.

    :param length: The number of items.
    :param item: Creates the expression of an item from the expression of its position.
    :param is_unrolled: Whether the positions must be constants, as each item is another object, such as an array.
    """

    length: ast.expr
    item: Callable[[ast.expr], ast.expr]
    is_unrolled: bool = False


def simplify_loop(statement: ast.For, state: LoweringState) -> tuple[list[ast.stmt], ast.For | ast.While | None]:
    """
    Converts a loop over an iterable object to a loop over a range, or a ``while`` loop.

    :param statement: The loop, whose iterator is an iterable expression (see ``cpa.is_iterable``).
    :param state: The lowering state.
    :return: A tuple of the statements that run before the loop, and the loop. If the number of items is known but
             their type differs, the statements contain the body for each item, and the loop is None.
    :raises UnsupportedFeatureError: If only the interpreter can run the loop.
    """
    sequence = _sequence(statement.iter, state)
    if sequence is not None and not exits_loop(statement.body):
        unrolled = [[*_bind(statement.target, item, statement, state), *statement.body] for item in sequence]
        return [each for statements in unrolled for each in statements], None

    items = _indexable_items(statement.iter, state)
    if items is None:
        return _loop_over_iterator(statement, state)
    if items.is_unrolled:
        if not isinstance(items.length, ast.Constant) or exits_loop(statement.body):
            raise state.context.unsupported("Cannot unroll a loop over several arrays", statement, "iteration")
        elements = [items.item(ast.Constant(i)) for i in range(items.length.value)]
        unrolled = [[*_bind(statement.target, item, statement, state), *statement.body] for item in elements]
        return [each for statements in unrolled for each in statements], None

    position = ast.Name(state.context.fresh_name("__position"), ast.Load())
    item = items.item(position)
    # If possible, the loop defines the name of the position itself (``for i, value in enumerate(...)``)
    if isinstance(statement.target, ast.Tuple) and isinstance(item, ast.Tuple):
        for target, value in zip(statement.target.elts, item.elts):
            if value is position and isinstance(target, ast.Name):
                position.id = target.id
                break
    header = ast.Call(ast.Name("range", ast.Load()), [ast.Constant(0), items.length, ast.Constant(1)], [])
    body = [*_bind(statement.target, item, statement, state), *statement.body]
    loop = ast.For(ast.Name(position.id, ast.Store()), header, body, [])
    return [], inherit_liveness(ast.fix_missing_locations(ast.copy_location(loop, statement)), statement)


def _bind(target: ast.expr, value: ast.expr, statement: ast.For, state: LoweringState) -> list[ast.stmt]:
    """Creates assignments of an item of a loop to the target of the loop."""
    if isinstance(target, (ast.Tuple, ast.List)):
        values = value.elts if isinstance(value, (ast.Tuple, ast.List)) else _unpack(value, len(target.elts), state)
        if len(values) != len(target.elts) or any(isinstance(element, ast.Starred) for element in target.elts):
            raise state.context.unsupported("Cannot unpack the items of a loop", statement, "iteration")
        return [each for pair in zip(target.elts, values) for each in _bind(*pair, statement, state)]
    if isinstance(target, ast.Name) and isinstance(value, ast.Name) and target.id == value.id:
        return []
    assignment = ast.Assign(targets=[target], value=astutils.copy_tree(value))
    return [ast.fix_missing_locations(ast.copy_location(assignment, statement))]


def _unpack(value: ast.expr, count: int, state: LoweringState) -> list[ast.expr]:
    """The elements of an item, if it is a compile-time sequence, or a row of an array with the given size."""
    sequence = state.context.static_value_of(value.id) if isinstance(value, ast.Name) else None
    if sequence is not None:
        return sequence.elements
    if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name):
        shape = state.context.containers[state.context.container_of(value.value.id)].shape
        if len(shape) > 1 and shape[1] == count:
            return [
                ast.Subscript(value.value, ast.Tuple([value.slice, ast.Constant(i)], ast.Load()), ast.Load())
                for i in range(count)
            ]
    return []


def forget_iterables(before: BindingSnapshot, state: LoweringState) -> None:
    """Removes the names of the arrays that a loop iterated over, as nothing uses them after the loop."""
    names = [name for name in state.context.bindings if name.startswith(ITERABLE_PREFIX)]
    for name in names:
        if name not in before.bindings:
            del state.context.bindings[name]


def collect_items(comprehension: CollectedItems, state: LoweringState) -> bool:
    """
    Creates an array with the items of a list comprehension.

    :param comprehension: The loop that computes the items.
    :param state: The lowering state.
    :return: False if only the interpreter can create the list. Nothing changes in that case.
    """
    if state.context.sequences.is_owned(comprehension.name):
        return False  # The program modifies the list
    before = state.context.snapshot()
    with state.speculate() as attempt:
        *setup, loop = comprehension.statements
        state.lower_body(setup)
        setup, loop = simplify_loop(loop, state)
        state.lower_body(setup)
        size = state.inference.infer(loop.iter.args[1]) if isinstance(loop, ast.For) else None
        if size is None or size.kind not in ("constant", "symbolic"):
            raise state.context.unsupported("The size of a list is only known at run time", loop, "iteration")

        # Lowers the loop once to find the type of the items
        with state.transaction() as trial:
            _lower_natively([loop], state)
            item = state.context.containers[state.context.container_of(comprehension.item)]
            trial.rollback()

        shape = [size.value, *(item.shape if isinstance(item, data.Array) else ())]
        container = state.context.add_container(comprehension.name, data.Array(item.dtype, shape))
        state.context.bind(comprehension.name, container)
        element = ast.Subscript(ast.Name(comprehension.name, ast.Load()), ast.Name(loop.target.id, ast.Load()))
        element.ctx = ast.Store()
        store = ast.Assign(targets=[element], value=ast.Name(comprehension.item, ast.Load()))
        loop.body = [*loop.body, ast.fix_missing_locations(ast.copy_location(store, loop))]
        _lower_natively([loop], state)
        forget_iterables(before, state)
    return not attempt.failed


def _lower_natively(body: list[ast.stmt], state: LoweringState) -> None:
    """
    Lowers statements.

    :raises UnsupportedFeatureError: If they need the interpreter.
    """
    position = state.emitter.position
    state.lower_body(body)
    for node in state.emitter.current_scope.children[position:]:
        if any(isinstance(child, tn.PythonCallbackNode) for child in node.preorder_traversal()):
            raise state.context.unsupported("Needs the interpreter", body[0], "iteration")


# Items with a known position


def _sequence(node: ast.expr, state: LoweringState) -> list[ast.expr] | None:
    """The elements of a compile-time sequence that cannot be an array, e.g., because its elements are arrays."""
    if not isinstance(node, ast.Name):
        return None
    value = state.context.static_value_of(node.id)
    if value is None or all(isinstance(element, ast.Constant) for element in value.elements):
        return None
    return value.elements


def _indexable_items(node: ast.expr, state: LoweringState) -> _Items | None:
    """The items of an expression, or None if they cannot be computed from their position."""
    function = iterators.iteration_function(node, state.context.globals)
    if function is None:
        elements = _sequence(node, state)
        if elements is not None:  # The body can modify an array in a list, so the list must not become an array
            return _Items(ast.Constant(len(elements)), lambda i: elements[i.value], is_unrolled=True)
        return _array_items(node, state)
    if function is range:
        return _range_items(*node.args)

    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
    arguments = list(node.args)
    start: ast.expr = ast.Constant(0)
    if function is enumerate:
        start = arguments.pop() if len(arguments) == 2 else keywords.pop("start", start)
    items = [_indexable_items(argument, state) for argument in arguments]
    if not items or None in items or keywords:
        return None
    first = items[0]
    if function is iter:
        return first
    if function is reversed:
        last = _binary(first.length, ast.Sub(), ast.Constant(1))
        return _Items(first.length, lambda i: first.item(_binary(last, ast.Sub(), i)), first.is_unrolled)
    if function is enumerate:
        return _Items(
            first.length,
            lambda i: ast.Tuple([_binary(start, ast.Add(), i), first.item(i)], ast.Load()),
            first.is_unrolled,
        )
    length = first.length
    for each in items[1:]:
        if ast.unparse(each.length) != ast.unparse(length):
            length = _evaluate(ast.Call(ast.Name("min", ast.Load()), [length, each.length], []))
    is_unrolled = any(each.is_unrolled for each in items)
    return _Items(length, lambda i: ast.Tuple([each.item(i) for each in items], ast.Load()), is_unrolled)


def _array_items(node: ast.expr, state: LoweringState) -> _Items | None:
    """The elements of an array along its first dimension."""
    name = state.context.fresh_name(ITERABLE_PREFIX)
    binding = state.context.resolve(node.id) if isinstance(node, ast.Name) else None
    if binding is not None and binding.kind == "container":
        state.context.bindings[name] = binding  # The loop may assign another object to the original name
    elif binding is not None and binding.kind == "static":
        state.context.bind(name, static_values.materialize(state.context.static_values[node.id], state).container)
    elif isinstance(node, ast.Attribute):
        assignment = ast.Assign(targets=[ast.Name(name, ast.Store())], value=node)
        lower_statement(ast.fix_missing_locations(ast.copy_location(assignment, node)), state)
        if state.context.bindings[name].kind != "container":
            return None
    else:
        return None
    descriptor = state.context.containers[state.context.container_of(name)]
    if not isinstance(descriptor, data.Array):
        return None
    length = astutils.symbolic_ast(descriptor.shape[0])
    return _Items(length, lambda i: ast.Subscript(ast.Name(name, ast.Load()), i, ast.Load()))


def _range_items(start: ast.expr, stop: ast.expr, step: ast.expr) -> _Items | None:
    """The items of a range."""
    step = _evaluate(step)
    if not isinstance(step, ast.Constant) or not step.value:
        return None
    # The size is rounded up
    size = _binary(stop, ast.Sub(), start)
    if step.value != 1:
        size = _binary(size, ast.Add(), ast.Constant(step.value - (1 if step.value > 0 else -1)))
        size = _binary(size, ast.FloorDiv(), step)
    return _Items(size, lambda i: _binary(start, ast.Add(), _binary(i, ast.Mult(), step)))


def _binary(left: ast.expr, operator: ast.operator, right: ast.expr) -> ast.expr:
    """Creates a binary operation, or returns the only operand that matters."""
    zero, one = [[isinstance(node, ast.Constant) and node.value == value for node in (left, right)] for value in (0, 1)]
    if zero[1] and isinstance(operator, (ast.Add, ast.Sub)) or one[1] and isinstance(operator, ast.Mult):
        return left
    if zero[0] and isinstance(operator, ast.Add) or one[0] and isinstance(operator, ast.Mult):
        return right
    return _evaluate(ast.BinOp(left, operator, right))


def _evaluate(node: ast.expr) -> ast.expr:
    """Replaces an expression by its value if it is constant."""
    try:
        return ast.Constant(astutils.evalnode(node, {"min": min}))
    except SyntaxError:
        return node


# Items that the interpreter provides


def _loop_over_iterator(statement: ast.For, state: LoweringState) -> tuple[list[ast.stmt], ast.While]:
    """Converts a loop over an object whose type hints define the type of its items."""
    hint = item_hint(object_hint(statement.iter, state))
    is_tuple = typing.get_origin(hint) is tuple
    descriptors = [hint_descriptor(each) for each in (typing.get_args(hint) if is_tuple else (hint,))]
    if None in descriptors:
        raise state.context.unsupported(
            f'The type of the items of "{astutils.unparse(statement.iter)}" is not known. Type hints of the object, '
            "for example of the result of __next__, allow compiling the loop",
            statement,
            "iteration",
        )

    iterator, found = state.context.fresh_name("__iterator"), state.context.fresh_name("__found")
    names = [state.context.fresh_name("__item") for _ in descriptors]
    items = ", ".join(names)
    create, advance, stop = ast.parse(
        f"""
{iterator} = iter({astutils.unparse(statement.iter)})
try:
    {found} = True
    {items} = next({iterator})
except StopIteration:
    {found} = False
if not {found}:
    break
"""
    ).body
    for name, descriptor in zip([found, *names], [data.Scalar(dtypes.bool), *descriptors]):
        container = state.context.add_container(name, descriptor)
        state.context.bind(name, container, declared=True)
    elements = [ast.Name(name, ast.Load()) for name in names]
    item = ast.Tuple(elements, ast.Load()) if is_tuple else elements[0]
    body = [_python(advance, statement), stop, *_bind(statement.target, item, statement, state), *statement.body]
    loop = ast.While(ast.Constant(True), body, [])
    loop = inherit_liveness(ast.fix_missing_locations(ast.copy_location(loop, statement)), statement)
    return [_python(create, statement)], loop


def _python(code: ast.stmt, statement: ast.For) -> OpaqueStmt:
    """Marks a statement to run in the interpreter."""
    for node in ast.walk(code):
        ast.copy_location(node, statement)
    flow = name_flow(code)
    return OpaqueStmt(code, "[iteration] the interpreter provides the items of a loop", flow.reads, flow.writes)


def object_hint(node: ast.expr, state: LoweringState) -> Any | None:
    """The type of an object in the interpreter, or None if it is not known."""
    if isinstance(node, ast.Call) and iterators.iteration_function(node, state.context.globals) is iter:
        return object_hint(node.args[0], state)
    if isinstance(node, ast.Constant):
        return type(node.value)
    binding = state.context.resolve(node.id) if isinstance(node, ast.Name) else None
    if binding is None:
        return None
    if binding.kind == "constant":
        return type(state.context.constant_values[node.id])
    return state.context.object_types.get(binding.container)
