# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Handles attributes and global variables that change while a program runs.

Preprocessing replaces attributes (``self.scale``) and global variables by their values. This is wrong after a call to a
function that assigns them:

.. code-block:: python

    def set_scale(self, value):
        self.scale = value

    @dace.method
    def run(self, value, array):
        self.set_scale(value)
        array *= self.scale  # Must be the new value

:mod:`dace.frontend.python.call_analysis` finds what a called function assigns. This module looks for uses of these values
after the call:

- Numbers are read again after the call, together with the call if it runs in the Python interpreter.
- Other values, such as arrays and objects, are a fixed part of the program. The statements that use them after the call
  run in the Python interpreter, which reads the new value.
- If it is not known what the function assigns, numbers are read again as well, unless they are not expected to change
  (see :mod:`dace.frontend.python.constant_attributes`). For those and all other values that the program uses later, it is
  checked after the call that they did not change.

Values that a program does not use, for example those for debugging, have no effect. Uses before the first such call are
still replaced by their values.
"""

import ast
import collections
import enum
import numbers
import re
import sys
import threading
import types
import typing
import weakref
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy
import sympy

import dace
from dace import dtypes, symbolic, utils
from dace.config import Config
from dace.frontend.python import astutils, constant_attributes, folding
from dace.frontend.python.call_analysis import (
    ANY_OBJECT,
    ANYTHING,
    CONTAINERS,
    PLAIN,
    UNKNOWN,
    CallAnalysis,
    ReboundValue,
    Scope,
    Source,
    Uses,
    current_value,
    is_array,
    is_evaluated_when_parsing,
    leads_to_objects,
    static_attribute,
)
from dace.frontend.python.common import DaceSyntaxError, DaceUsageError, SDFGClosure


def _is_number(value: Any) -> bool:
    """Whether a value is a number that a program can read when it runs."""
    types_of_numbers = (bool, int, float, complex, numpy.number, numpy.bool_)
    return isinstance(value, types_of_numbers) and not isinstance(value, enum.Enum)


# ---- Functions that a program calls


#: The functions that read values, so that all closures of a program refer to the same function
_READERS: "weakref.WeakValueDictionary[tuple, Callable[[], Any]]" = weakref.WeakValueDictionary()


def _reader(expression: ast.expr, root: str, scope: Scope, number_type: Any) -> Callable[[], Any]:
    """
    Creates a function that evaluates an attribute, subscript or name.

    :param expression: The expression.
    :param root: The only name in the expression, which refers to one known object.
    :param scope: The scope of the program.
    :param number_type: The type of the value if it is a number, or None.
    """
    from dace.frontend.python.interface import readonly  # Avoid import loop

    variable = scope.value_of_name(root)
    if variable is None:  # The same object in the entire program, such as ``self``
        (owner,) = scope.objects(ast.Name(id=root, ctx=ast.Load()))
    else:
        owner = variable.owner
    source = ast.unparse(expression)
    key = source, id(owner), repr(number_type)
    result = _READERS.get(key)
    if result is None:
        code = compile(source, f"<{source}>", "eval")

        @readonly
        def read():
            if variable is None:
                value = owner
            else:
                value = owner.cell_contents if variable.name is None else owner[root]
            value = eval(code, {root: value})
            if number_type is not None and not _fits(value, number_type):
                raise TypeError(
                    f'"{source}" has the value {value!r}, but the program was compiled for the type '
                    f"{dtypes.typeclass(number_type)}. Declare the type of the attribute in its class or constructor, "
                    "for example with self.a: float = 1."
                )
            return value

        if number_type is not None:
            read.__annotations__ = {"return": dtypes.typeclass(number_type)}  # Declares the type (see ``type_hints``)
        _READERS[key] = result = read
    return result


def _fits(value: Any, number_type: Any) -> bool:
    """Whether a value can be converted to a type of numbers without losing a part of it."""
    if not _is_number(value):
        return False
    kinds = {"b": (bool, numpy.bool_), "i": (numbers.Integral, numpy.bool_), "f": (numbers.Real, numpy.bool_)}
    kinds["u"] = kinds["i"]
    kind = numpy.dtype(dtypes.typeclass(number_type).type).kind
    return isinstance(value, kinds.get(kind, object))


class _SavedValues(threading.local):
    """The values before each function call that is currently checked."""

    def __init__(self) -> None:
        self.stack: list[dict[ReboundValue, Any]] = []


_SAVED = _SavedValues()


class ValueGuard:
    """Checks that a function call does not replace arrays and other values that are a fixed part of a program."""

    def __init__(self, program: str) -> None:
        self.program = program
        #: The values that the program uses after the call, and their descriptions
        self.values: dict[ReboundValue, str] = {}
        self.remember = _GuardFunction(self, _remember)  #: Runs before the call
        self.check = _GuardFunction(self, _check)  #: Runs after the call


class _GuardFunction:
    """
    A function that runs before or after a call. The same program can be parsed several times, so that functions for the
    same values are equal.
    """

    def __init__(self, guard: ValueGuard, function: Callable[[ValueGuard], None]) -> None:
        self.guard = guard
        self.function = function
        self.__name__ = self.__qualname__ = f"{function.__name__.strip('_')}_values"

    def __call__(self) -> None:
        self.function(self.guard)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _GuardFunction) or self.function is not other.function:
            return False
        return self.guard.program == other.guard.program and self.guard.values == other.guard.values

    def __hash__(self) -> int:
        return hash((self.function, self.guard.program))


def is_start_of_check(function: Any) -> bool:
    """Whether a function saves values directly before a call, so that they can be compared afterwards."""
    return isinstance(function, _GuardFunction) and function.function is _remember


def is_end_of_check(function: Any) -> bool:
    """Whether a function compares values directly after a call."""
    return isinstance(function, _GuardFunction) and function.function is _check


def called_function(statement: ast.stmt, callables: dict[str, Any]) -> Any:
    """The function that a statement calls without using its result, or None for other statements."""
    call = statement.value if isinstance(statement, ast.Expr) else None
    is_name = isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    return callables.get(call.func.id) if is_name else None


def guard_of(function: Any) -> ValueGuard | None:
    """The guard whose values a function saves or compares, or None for other functions."""
    return function.guard if isinstance(function, _GuardFunction) else None


def _remember(guard: ValueGuard) -> None:
    _SAVED.stack.append({value: current_value(value) for value in guard.values})


def _check(guard: ValueGuard) -> None:
    """
    Compares the values with those before the call.

    :raises RuntimeError: If a value changed.
    """
    for value, before in _SAVED.stack.pop().items():
        if not _is_same(before, current_value(value)):
            raise RuntimeError(
                f'A function that the program "{guard.program}" calls assigned {guard.values[value]}, which the program '
                f"uses afterwards. {_advice(before)}"
            )


class AnalyzedValue:
    """
    An object that the analysis of called functions found through an attribute or variable. An entry of the cache key, see
    :class:`dace.frontend.python.folding.FoldedValue`.
    """

    def __init__(self, value: ReboundValue, has_contents: bool) -> None:
        """
        :param has_contents: Whether the functions use the contents of a container, or only store something in it.
        """
        self.value = value
        self.identify = folding.contents_fingerprint if has_contents else folding.fingerprint
        self.key = "analyzed", has_contents, id(value.owner), value.name

    def __deepcopy__(self, memo: dict) -> "AnalyzedValue":
        return self

    def fingerprint(self, constants: dict[str, Any] | None = None) -> Any:
        try:
            return self.identify(current_value(self.value))
        except Exception as error:  # A cell without a value
            return "error", type(error)


def _advice(value: Any) -> str:
    if _is_number(value):
        return (
            "The program was compiled with its previous value, because it is only assigned when its object is created, "
            "or it is marked as constant. Assign it in a method of its class if it can change."
        )
    return (
        "Only numbers can change while a program runs. Modify the contents of arrays instead of replacing them, or move "
        "the call out of the program."
    )


def _is_same(first: Any, second: Any) -> bool:
    if first is second:
        return True
    if type(first) is not type(second):
        return False
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(map(_is_same, first, second))
    if isinstance(first, types.MethodType):  # Python creates a new object for each access
        return first == second
    if not isinstance(first, (str, bytes, numbers.Number)):
        return False
    return bool(first == second) or bool(first != first and second != second)  # NaN is not equal to itself


# ---- Types


def _number_type(node: ast.expr, scope: Scope, value: Any, default: Any) -> Any:
    """
    The type of an attribute or global variable that is a number: its type hint, or the given default.

    :param node: The expression that reads the attribute or variable.
    :param scope: The scope of the program.
    :param value: The current value.
    :param default: The type if there is no type hint.
    """
    hints: dict[str, Any] = {}
    name = None
    if isinstance(node, ast.Attribute):
        (owner,) = scope.objects(node.value)
        name = node.attr
    elif isinstance(node, ast.Name) and scope.value_of_name(node.id) == ReboundValue(scope.globals, node.id):
        owner, name = sys.modules.get(scope.globals.get("__name__")), node.id
    if name is not None:
        try:
            hints = typing.get_type_hints(owner if isinstance(owner, types.ModuleType) else type(owner))
        except Exception:  # The hints refer to names that are not defined, for example
            pass
        if name not in hints and not isinstance(owner, types.ModuleType):
            hints = constant_attributes.constructor_hints(type(owner))
    hint = hints.get(name)
    try:
        # Python does not check type hints
        if hint is not None and hint is not type(None) and _fits(value, hint):
            return hint
    except (KeyError, TypeError, AttributeError):  # Not a type of numbers
        pass
    return default


# ---- Changes to the program


class _Point:
    """A statement that may assign values. The program reads or checks the values that it uses later on after it."""

    def __init__(self, program: str) -> None:
        self.guard = ValueGuard(program)
        self.variables: dict[str, ast.stmt] = {}  #: Statements that read numbers, by the name of their variable


class _Placeholder(ast.Pass):
    """The position of the statements that belong to a :class:`_Point`."""

    point: _Point
    is_before: bool


class ReboundValueReader(ast.NodeTransformer):
    """
    Finds uses of values that a called function may have assigned.

    The program is visited in the order in which it runs, as uses before the first such call do not change.
    """

    def __init__(
        self,
        function: types.FunctionType,
        values: dict[str, Any],
        closure: SDFGClosure,
        rebound: frozenset[ReboundValue],
        analysis: CallAnalysis,
        objects: Iterable[str] = (),
    ) -> None:
        """
        :param function: The function of the program.
        :param values: The compile-time values of names in the program.
        :param closure: The closure of the program, to which the functions are added.
        :param rebound: The values that may have changed before the program is called by another one.
        :param analysis: The analysis of called functions, which several programs can share.
        :param objects: The names of parameters that are Python objects, instead of numbers and arrays.
        """
        self.function = function
        self.values = values
        self.closure = closure
        self.initial = dict.fromkeys(rebound, "a function that runs before this one")
        self.analysis = analysis
        analysis.add_program(function)
        self.objects = frozenset(objects)
        hints = function.__annotations__ if hasattr(function, "__annotations__") else {}
        #: Arguments that the user declared as constant
        self.constant_parameters = {
            name for name, hint in hints.items() if constant_attributes.is_compiletime_hint(hint)
        }
        #: Variables that need a value before the first point
        self.initialized: dict[str, ast.stmt] = {}

        # State while visiting the program
        self.has_operators = False  #: Whether operators in the program call methods written in Python
        self.rebound: dict[ReboundValue, str] = {}  #: What may have changed, and why
        self.assigned_here: set[ReboundValue] = set()  #: What the program itself assigns
        self.points: dict[_Point, None] = {}  #: The points that may have run since the values were read
        self.is_refreshed = False  #: Whether one of the points always runs before the current statement
        self.statement: ast.stmt | None = None  #: The statement to which the point of a call belongs
        self.has_changed = False  #: Whether a call in the current statement may have changed something
        self.reads_directly = False  #: Whether values are read where they are used, instead of at the points
        self.is_fixed = False  #: Whether numbers must be constants as well
        self.is_condition = False  #: Whether the current expression is a condition
        #: Conditions that are evaluated when the program runs, because a value in them could change, and the reason
        self.conditions: dict[tuple[int, str], str] = {}

    def apply(self, tree: ast.Module) -> ast.Module:
        """Replaces the uses in a program. The tree is modified. This may run several times."""
        function = tree.body[0]
        self.source = Source.of(function, self.function.__code__)
        self.function_body = function.body
        values = {name: (UNKNOWN if name in self.objects else PLAIN,) for name in self.source.parameters}
        values.update((name, (value,)) for name, value in self.values.items())
        self.scope = Scope(self.function, self.source, values, self.analysis, is_program=True)
        self.rebound, self.points, self.is_refreshed = dict(self.initial), {}, False
        uses = self.analysis.assigned(function.body, self.scope)
        self.has_operators = self.analysis.has_operators(function.body, self.scope)
        self.assigned_here = set(uses.assigned)
        if self.initial or uses.assigned or uses.callees:
            function.body = self._visit_body(function.body)
        return tree

    def insert_reads(self, tree: ast.Module) -> ast.Module:
        """Adds the statements that read and check values. This runs once, after all changes to the program."""
        if self.conditions and Config.get_bool("debugprint"):
            for (line, value), reason in self.conditions.items():
                print(
                    f'{self.function.__qualname__}:{line}: The value of "{value}" in a condition is read when the program '
                    f"runs: {reason}"
                )
        _PlaceholderExpander(self).visit(tree)
        body = tree.body[0].body
        body[:0] = [astutils.copy_tree(statement) for statement in self.initialized.values()]
        return tree

    def remove_unused_checks(self, tree: ast.Module) -> ast.Module:
        """Removes checks without values. This runs after resolving the called programs, which also use values."""
        removed: set[str] = set()
        for node in ast.walk(tree):
            for name in ("body", "orelse"):
                statements = getattr(node, name, None)
                if not isinstance(statements, list):
                    continue
                unused = [each for each in statements if _guard_of(each) is not None and not _guard_of(each).values]
                removed.update(each.value.func.id for each in unused)
                if unused:
                    statements[:] = [each for each in statements if each not in unused] or [ast.Pass()]
        for name in removed:
            self.closure.callbacks.pop(name, None)
        return ast.fix_missing_locations(tree)

    def _assigned_in(self, nodes: Iterable[ast.AST]) -> dict[ReboundValue, str]:
        """What a part of the program may assign, including called functions."""
        uses = self.analysis.assigned(nodes, self.scope)
        return self.analysis.total(uses).assigned

    # Statements, in the order in which their parts run

    def _visit_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for statement in body:
            result += self._visit_statement(statement)
        return result

    def _visit_statement(self, node: ast.stmt) -> list[ast.stmt]:
        if isinstance(node, _Placeholder):
            return [node]
        if self.reads_directly:  # Within a statement that has a point itself
            return [self.visit(node)]
        self.statement, self.has_changed = node, False
        is_compound = isinstance(node, (ast.If, ast.While, ast.With))
        is_compound |= isinstance(node, ast.For) and not self._is_map(node)
        has_implicit_calls = isinstance(node, (ast.If, ast.While, ast.For)) and self._has_implicit_calls(node)
        if is_compound and not has_implicit_calls:
            return self._visit_compound(node)
        if has_implicit_calls or isinstance(node, (ast.For, ast.Try, ast.Match, ast.AsyncFor, ast.AsyncWith)):
            assigned = self._assigned_in([node])
            if assigned:
                self._change(assigned)
            self.reads_directly = True
            node = self.generic_visit(node)
            self.reads_directly = False
        else:
            node = self.visit(node)
        return self._with_point(node)

    def _with_point(self, node: ast.stmt) -> list[ast.stmt]:
        """Adds the positions of reads and checks around a statement, unless they already exist."""
        if not self.has_changed:
            return [node]
        self.is_refreshed = True
        self.has_changed = False
        is_new = not hasattr(node, "rebound_positions")
        node.rebound_positions = True
        if not is_new or isinstance(node, ast.Return):  # Nothing can check the values after a ``return``
            return [node]
        return [self._placeholder(node, is_before=True), node, self._placeholder(node)]

    def _placeholder(self, node: ast.stmt, is_before: bool = False) -> _Placeholder:
        result = ast.copy_location(_Placeholder(), node)
        result.point, result.is_before = self._point(node), is_before
        return result

    def _point(self, node: ast.stmt) -> _Point:
        if not hasattr(node, "rebound_point"):
            node.rebound_point = _Point(self.function.__qualname__)
        return node.rebound_point

    def _visit_header(self, node: ast.stmt, field: str) -> bool:
        """Visits an expression at the start of a compound statement, and returns whether it changes values."""
        self.statement, self.has_changed = node, False
        self.is_condition = field == "test"
        setattr(node, field, self.visit(getattr(node, field)))
        self.is_condition = False
        result, self.has_changed = self.has_changed, False
        return result

    def _visit_compound(self, node: ast.If | ast.While | ast.With | ast.For) -> list[ast.stmt]:
        if isinstance(node, ast.With):
            return self._visit_with(node)
        if isinstance(node, (ast.While, ast.For)):
            return self._visit_loop(node)

        has_changed = self._visit_header(node, "test")
        known = self._known_condition(node)
        if known is not None:  # Preprocessing removes the other branch
            name = "body" if known else "orelse"
            setattr(node, name, self._visit_body(getattr(node, name)) or ([ast.Pass()] if known else []))
            return [node]
        self.is_refreshed |= has_changed
        before = dict(self.rebound), dict(self.points), self.is_refreshed
        node.body = self._visit_body(node.body)
        after = self.rebound, self.points, self.is_refreshed
        self.rebound, self.points, self.is_refreshed = before
        node.orelse = self._visit_body(node.orelse)
        self.rebound = after[0] | self.rebound
        self.points |= after[1]
        self.is_refreshed &= after[2]
        if not has_changed or hasattr(node, "rebound_positions"):
            return [node]
        node.rebound_positions = True
        node.body.insert(0, self._placeholder(node))
        node.orelse.insert(0, self._placeholder(node))
        return [self._placeholder(node, is_before=True), node]

    def _known_condition(self, node: ast.If) -> bool | None:
        """The value of a condition if it is known, which only matters if a branch may assign something."""
        if not self._assigned_in([*node.body, *node.orelse]):
            return None
        values = {name: value for name, value in self.values.items() if name not in self.source.assigned}
        try:
            condition = astutils.evalnode(node.test, values)
            return None if isinstance(condition, sympy.Basic) else bool(condition)
        except (SyntaxError, TypeError, ValueError):
            return None

    def _visit_loop(self, node: ast.While | ast.For) -> list[ast.stmt]:
        header = "iter" if isinstance(node, ast.For) else "test"
        has_changed = self._visit_header(node, header) if isinstance(node, ast.For) else False
        # Statements at the end of the loop run before those at its start
        repeated = [*node.body, node.test] if isinstance(node, ast.While) else node.body
        self.rebound = self._assigned_in(repeated) | self.rebound
        for statement in self._changing_statements(node.body):
            self.points[self._point(statement)] = None
        was_refreshed = self.is_refreshed or has_changed
        self.is_refreshed = was_refreshed
        if isinstance(node, ast.While):
            if self._assigned_in([node.test]):
                self.points[self._point(node)] = None
            has_changed = self._visit_header(node, "test")
            was_refreshed |= has_changed
            self.is_refreshed = was_refreshed
        else:
            node.target = self.visit(node.target)
        node.body = self._visit_body(node.body)
        self.is_refreshed = was_refreshed
        node.orelse = self._visit_body(node.orelse)
        self.is_refreshed = was_refreshed
        if not has_changed or hasattr(node, "rebound_positions"):
            return [node]
        node.rebound_positions = True
        # Each check belongs to one start, also in the next iteration and after the loop
        node.body[:0] = [self._placeholder(node), self._placeholder(node, is_before=True)]
        return [self._placeholder(node, is_before=True), node, self._placeholder(node)]

    def _changing_statements(self, body: list[ast.stmt]) -> Iterator[ast.stmt]:
        """The statements to which the points in a part of a program belong (see :meth:`_visit_statement`)."""
        for node in body:
            if isinstance(node, (ast.If, ast.While, ast.With)) or isinstance(node, ast.For) and not self._is_map(node):
                headers = [item.context_expr for item in node.items] if isinstance(node, ast.With) else []
                headers += [node.iter] if isinstance(node, ast.For) else []
                headers += [node.test] if isinstance(node, (ast.If, ast.While)) else []
                if self._assigned_in(headers):
                    yield node
                yield from self._changing_statements([*node.body, *getattr(node, "orelse", [])])
            elif self._assigned_in([node]):
                yield node

    def _visit_with(self, node: ast.With) -> list[ast.stmt]:
        if any(
            value is dace.tasklet
            for item in node.items
            for value in self.analysis.objects_in_program(item.context_expr, self.scope)
        ):
            self._visit_fixed(node)
            return [node]
        assigned = self._assigned_in([ast.With(items=node.items, body=[])])
        if assigned:  # A context manager also runs at the end
            self._change(assigned)
            self.reads_directly = True
            node = self.generic_visit(node)
            self.reads_directly = False
            return self._with_point(node)
        node.items = [self.visit(item) for item in node.items]
        node.body = self._visit_body(node.body)
        return [node]

    def _is_map(self, node: ast.For) -> bool:
        parts = (each for each in ast.walk(node.iter) if isinstance(each, (ast.Name, ast.Attribute)))
        return any(value is dace.map for each in parts for value in self.analysis.objects_in_program(each, self.scope))

    def _visit_fixed(self, node: ast.AST) -> ast.AST:
        """Visits explicit dataflow, which cannot call Python functions."""
        before, self.is_fixed = self.is_fixed, True
        node = self.generic_visit(node)
        self.is_fixed = before
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        is_dataflow = any(
            _module_name(value) == "dace"
            for decorator in node.decorator_list
            for each in ast.walk(decorator)
            if isinstance(each, ast.expr)
            for value in self.analysis.objects_in_program(each, self.scope)
        )
        if is_dataflow:
            return self._visit_fixed(node)
        return self._visit_deferred(node, self.function_body)

    def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
        return self._visit_deferred(node, self.function_body)

    def _visit_deferred(self, node: ast.AST, body: Iterable[ast.AST]) -> ast.AST:
        """Visits code that can run at any later time, or several times."""
        assigned = self._assigned_in(body)
        before = self.rebound, self.reads_directly
        self.rebound, self.reads_directly = assigned | self.rebound, True
        node = self.generic_visit(node)
        self.rebound, self.reads_directly = before
        return node

    def _visit_comprehension(self, node: ast.expr) -> ast.expr:
        assigned = self._assigned_in([node])
        if not assigned:
            return self.generic_visit(node)
        self._change(assigned)
        return self._visit_deferred(node, [node])

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension

    def _visit_operator(self, node: ast.expr) -> ast.expr:
        node = self.generic_visit(node)
        if self.has_operators:
            assigned = self.analysis.add_operators(node, self.scope).assigned
            if assigned:
                self._change(assigned)
        return node

    visit_BinOp = visit_UnaryOp = visit_Compare = visit_BoolOp = visit_IfExp = _visit_operator
    visit_FormattedValue = visit_Starred = _visit_operator

    def _has_implicit_calls(self, node: ast.stmt) -> bool:
        """Whether the header of a loop or condition calls special methods that assign values."""
        return self.has_operators and bool(self.analysis.add_operators(node, self.scope).assigned)

    def visit_Assign(self, node: ast.Assign) -> ast.Assign:
        node.value = self.visit(node.value)
        if self._has_implicit_calls(node):
            self._change(self.analysis.add_operators(node, self.scope).assigned)
        node.targets = [self._visit_target(target) for target in node.targets]
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AugAssign:
        node.value = self.visit(node.value)
        if self._is_replaced_array(node.target):
            # ``self.array += 1`` changes the current array
            read = self.visit(astutils.as_load(node.target))
            target = ast.Subscript(value=read, slice=ast.Constant(value=Ellipsis), ctx=ast.Store())
            node.target = ast.copy_location(target, read)
            return node
        node.target = self._visit_target(node.target, node)
        return node

    def _is_replaced_array(self, target: ast.expr) -> bool:
        """Whether an expression refers to an array that a function may have replaced by another array."""
        if not isinstance(target, (ast.Attribute, ast.Name)) or self.is_fixed or self._constant_path(target)[1] is None:
            return False
        if not all(map(is_array, self.analysis.objects_in_program(target, self.scope))):
            return False
        reads = self._reads(target)
        return not self.rebound.keys().isdisjoint(reads) or bool(self._possibly_assigned(reads))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        if node.value is not None:
            node.value = self.visit(node.value)
        node.target = self._visit_target(node.target)  # Annotations are types
        return node

    def _visit_target(self, target: ast.expr, node: ast.AST | None = None) -> ast.expr:
        assigned = self._assigned_in([node or target])
        target = self.visit(target)
        if assigned:
            self._change(assigned)
        return target

    # Expressions

    def _change(self, assigned: dict[ReboundValue, str]) -> None:
        """Marks values as changed by the current statement."""
        self.rebound = assigned | self.rebound
        self.points[self._point(self.statement)] = None
        self.has_changed = True

    def visit_Call(self, node: ast.Call) -> ast.Call:
        from dace.frontend.python.parser import DaceProgram  # Avoid import loop

        if hasattr(node.func, "rebound_value") or is_evaluated_when_parsing(node, self.scope):
            return node
        functions = self.analysis.objects_in_program(node.func, self.scope)
        is_unroll = any(function is dace.unroll for function in functions)
        # Functions that run in the interpreter look up their name and their arguments when they run
        is_compiled = any(static_attribute(type(each), "__sdfg__") is not None for each in functions)
        later: set[ReboundValue] = set()
        node.func = self._visit_operand(node.func, is_compiled, later, is_function=True)
        was_fixed, self.is_fixed = self.is_fixed, self.is_fixed or is_unroll
        node.args = [self._visit_operand(argument, is_compiled, later) for argument in node.args]
        for keyword in node.keywords:
            keyword.value = self._visit_operand(keyword.value, is_compiled, later)
        self.is_fixed = was_fixed

        uses = Uses()
        self.analysis.add_call(node, self.scope, uses)
        total = self.analysis.total(uses)
        if uses.callees or uses.assigned or total.arrays or total.any_array:
            is_any = total.any_array or ANYTHING in total.assigned
            node.closure_arrays = None if is_any else tuple(total.arrays.values())
        relevant = self.rebound.keys() & total.read
        if ANYTHING in self.rebound and (total.read or later):
            relevant.add(ANYTHING)
            relevant.update(self._possibly_assigned(total.read | later).values())
        if relevant:
            node.rebound_values = getattr(node, "rebound_values", frozenset()) | relevant
            guards = {point.guard: later for point in self.points}
            node.rebound_guards = getattr(node, "rebound_guards", ()) + tuple(guards.items())
            if isinstance(node.func, ast.Constant) and isinstance(node.func.value, DaceProgram):
                self._specialize(node)
        if ANYTHING not in total.assigned:
            changed = [value for value in total.read & self.rebound.keys() if leads_to_objects(value)]
            if changed or total.read and ANYTHING in self.rebound and any(map(leads_to_objects, total.read)):
                # The analysis only knows the objects that existed when the program was parsed
                place = self.rebound.get(changed[0] if changed else ANYTHING)
                total.assigned[ANYTHING] = f"{place}, so that another function could change any of them"
            else:
                self._record_objects(total)
        if total.assigned:
            self._change(total.assigned)
        return node

    def _record_objects(self, uses: Uses) -> None:
        """
        Adds the objects that called functions use to the cache key of the program. If one of them is replaced by another
        object, the functions can change other attributes.
        """
        for value in uses.read:
            if leads_to_objects(value):
                is_container = value.name is None and not isinstance(value.owner, types.CellType)
                entry = AnalyzedValue(value, is_container or value in uses.used)
                self.closure.folded.setdefault(entry.key, entry)

    def _specialize(self, node: ast.Call) -> None:
        """Compiles an already resolved program such that it reads the values that may have changed before this call."""
        existing = node.func.value
        node.func.value = existing.with_rebound_values(existing.rebound_values | node.rebound_values)
        if node.func.value is not existing:
            name, _ = self.closure.closure_sdfgs.get(id(existing), (getattr(node.func, "qualname", None), None))
            self.closure.closure_sdfgs[id(node.func.value)] = (name, node.func.value)

    def _visit_operand(
        self, node: ast.expr, is_compiled: bool, later: set[ReboundValue], is_function: bool = False
    ) -> ast.expr:
        """
        Visits the function or an argument of a call.

        :param node: The expression.
        :param is_compiled: Whether the called object is always compiled.
        :param later: Values that the call only uses if the function is compiled are added to this set.
        :param is_function: Whether the expression is the function.
        """
        if not isinstance(node, (ast.Attribute, ast.Subscript, ast.Name)) or hasattr(node, "oldnode"):
            return (
                node if isinstance(node, ast.Constant) or is_function and hasattr(node, "oldnode") else self.visit(node)
            )
        values = self.analysis.objects_in_program(node, self.scope)
        if is_compiled or any(map(is_array, values)) or all(map(_is_number, values)):
            return self.visit(node)
        reads = self._reads(node, contents=not is_function)
        if self.rebound.keys().isdisjoint(reads):
            if ANYTHING in self.rebound:
                later |= reads
            return self._visit_parts(node)
        expression, root = self._constant_path(node.value if is_function and isinstance(node, ast.Attribute) else node)
        if root is None:
            return self._visit_parts(node)
        read = self._read(expression, expression, root, None)
        if is_function and isinstance(node, ast.Attribute):
            node.value = read
            return node
        return read

    def _reads(self, node: ast.expr, contents: bool = True) -> set[ReboundValue]:
        """The attributes, global variables, and items that an expression such as ``self.values[0].x`` reads."""
        uses = Uses()
        while isinstance(node, (ast.Attribute, ast.Subscript, ast.Name)):
            self.analysis.add_read(node, self.scope, uses, contents)
            node, contents = getattr(node, "value", None), False  # ``values[0]`` does not use all of ``values``
        return self.analysis.total(uses).read

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if hasattr(node, "oldnode") or not self.rebound or not isinstance(node.ctx, ast.Load):
            return node if isinstance(node, ast.Name) else self._visit_parts(node)
        reads = self._reads(node)
        changed = self.rebound.keys() & reads
        if not changed and (not reads or ANYTHING not in self.rebound):
            return self._visit_parts(node)

        values = self.analysis.objects_in_program(node, self.scope)
        if all(map(_is_static, values)):
            return node
        expression, root = self._constant_path(node)
        if any(value is UNKNOWN for value in values) and root is not None:
            values = self._evaluated(node)
        if changed:
            self._check_annotations(node, reads, changed)
        possibly_assigned = self._possibly_assigned(reads)
        if not any(constant_attributes.is_annotated_as_constant(value) for value in reads):
            changed = changed or set(possibly_assigned.values())
        is_constant = not changed and self._is_constant(node, reads)
        if len(values) == 1 and _is_number(values[0]) and root is not None and not self.is_fixed and not is_constant:
            if changed & self.assigned_here:
                hint = _number_type(node, self.scope, values[0], None)
                if hint is None:  # The program can assign a value of any type
                    return self._read(node, expression, root, None)
            return self._read_number(node, expression, root, values[0])
        if self._is_local(node):
            return self._visit_parts(node)  # For example, the variable of a loop that is not unrolled yet
        if changed and not self.is_fixed:  # The interpreter uses the current object
            if root is not None:
                return self._read(node, expression, root, None)
            if isinstance(node, (ast.Attribute, ast.Subscript)):  # An item whose index is only known at run time
                expression, root = self._constant_path(node.value)
                if root is not None:
                    if isinstance(node, ast.Subscript):
                        node.slice = self.visit(node.slice)
                    node.value = self._read(node.value, expression, root, None)
                    return node
        if changed:
            source, place = astutils.unparse(node), self.rebound[next(iter(changed))]
            advice = (
                "Assign it to a variable first."
                if self.is_fixed and all(map(_is_number, values))
                else "Explicit dataflow and unrolled loops cannot use other values."
            )
            # Explicit dataflow and ``dace.unroll`` cannot read values in the interpreter
            error_type = DaceUsageError if self.is_fixed else DaceSyntaxError
            raise error_type(
                None,
                node,
                f'The program uses "{source}" after a function call that changes it: {place}. {advice}',
            )
        for value in reads:
            description = describe_fixed_value(value, include_numbers=is_constant)
            if description is not None:
                self.closure.fixed_values[value] = description
                for point in self.points:
                    point.guard.values[value] = description
        return self._visit_parts(node, is_checked=True)

    visit_Attribute = visit_Subscript = visit_Name

    def _possibly_assigned(self, reads: Iterable[ReboundValue]) -> dict[ReboundValue, ReboundValue]:
        """
        The attributes whose names are assigned in an object that the analysis does not know, with the assignments (see
        :data:`dace.frontend.python.call_analysis.ANY_OBJECT`).
        """
        candidates = {value: ReboundValue(ANY_OBJECT, value.name) for value in reads if _is_attribute(value)}
        return {value: assigned for value, assigned in candidates.items() if assigned in self.rebound}

    def _is_constant(self, node: ast.expr, reads: set[ReboundValue]) -> bool:
        """
        Whether a number is not expected to change, although a function that ran before could change anything.

        :param node: The expression with the number.
        :param reads: The attributes, global variables and items that the expression reads.
        """
        root = node
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if isinstance(root, ast.Name) and root.id in self.constant_parameters:
            return True
        if any(constant_attributes.is_annotated_as_constant(value) for value in reads):
            return True
        return all(constant_attributes.is_constant(value) for value in reads)

    def _check_annotations(self, node: ast.expr, reads: set[ReboundValue], changed: set[ReboundValue]) -> None:
        """
        Checks whether a function assigns a value that the user declared as constant.

        :param node: The expression that uses the value.
        :param reads: What the expression reads, which includes the objects that lead to the value.
        :param changed: Those of them that the function assigns.
        :raises DaceUsageError: If this is the case.
        """
        if any(constant_attributes.is_annotated_as_constant(value) for value in reads):
            raise DaceUsageError(
                None,
                node,
                f'"{astutils.unparse(node)}" is declared as constant with ``dace.compiletime``, but a function changes it: '
                f"{self.rebound[next(iter(changed))]}.",
            )

    def _evaluated(self, node: ast.expr) -> tuple[Any, ...]:
        """The value of an expression, which can run a property. The program would otherwise contain this value."""
        try:
            return (astutils.evalnode(node, self.values),)
        except SyntaxError:
            return (UNKNOWN,)

    def _visit_parts(self, node: ast.expr, is_checked: bool = False) -> ast.expr:
        """Visits the indices in an expression, and what it does not refer to by name."""
        if isinstance(node, ast.Subscript):
            node.slice = self.visit(node.slice)
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            is_path = isinstance(node.value, (ast.Attribute, ast.Subscript, ast.Name))
            node.value = self._visit_parts(node.value) if is_path and is_checked else self._visit_owner(node.value)
        return node

    def _visit_owner(self, node: ast.expr) -> ast.expr:
        """Visits an expression of which only an attribute, item, or method is used."""
        if not isinstance(node, (ast.Attribute, ast.Subscript, ast.Name)):
            return self.visit(node)
        if self.rebound.keys().isdisjoint(self._reads(node, contents=False)):
            return self._visit_parts(node)
        return self.visit(node)

    def _is_local(self, node: ast.expr) -> bool:
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        return isinstance(node, ast.Name) and len(self.source.assigned.get(node.id, ())) > 0

    def _constant_path(self, node: ast.expr) -> tuple[ast.expr, str | None]:
        """
        Replaces the indices in an expression such as ``self.values[N].x`` by their values.

        :return: The new expression and its only name, which is None if a part of the expression is not known.
        """
        if isinstance(node, ast.Name):
            values = self.analysis.objects_in_program(node, self.scope)
            single = self.source.assignments[node.id] <= 1 or node.id in self.source.outer_names
            is_known = single and len(values) == 1 and values[0] is not UNKNOWN and values[0] is not PLAIN
            return ast.Name(id=node.id, ctx=ast.Load()), node.id if is_known else None
        if not isinstance(node, (ast.Attribute, ast.Subscript)):
            return node, None
        value, root = self._constant_path(node.value)
        if isinstance(node, ast.Attribute):
            return ast.Attribute(value=value, attr=node.attr, ctx=ast.Load()), root
        reads = self._reads(node.slice)
        is_constant = self.rebound.keys().isdisjoint(reads) and not (reads and ANYTHING in self.rebound)
        index = self.scope.constant_index(node.slice) if is_constant else None
        return ast.Subscript(value=value, slice=ast.Constant(index), ctx=ast.Load()), None if index is None else root

    def _read_number(self, node: ast.expr, expression: ast.expr, root: str, value: Any) -> ast.expr:
        """Creates an expression with the current value of a number."""
        if self.is_condition:
            reads = self._reads(node)
            reason = next((place for value, place in self.rebound.items() if value in reads or value == ANYTHING), "")
            self.conditions[node.lineno, astutils.unparse(node)] = reason
        number_type = _number_type(node, self.scope, value, type(value))
        assigned = (self.analysis.assigned_numbers.get(each, {}).values() for each in self._reads(node))
        if not all(_fits(number, number_type) for numbers_of_value in assigned for number in numbers_of_value):
            return self._read(node, expression, root, None)  # Python uses numbers of different types
        read = self._read(node, expression, root, number_type)
        if self.reads_directly or self.has_changed:
            return read
        name = f"__value_{read.func.id.removeprefix('__read_')}"
        read.func.is_refresh = True
        statement = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=read)
        ast.fix_missing_locations(ast.copy_location(statement, node))
        for point in self.points:
            point.variables[name] = statement
        if not self.is_refreshed:
            self.initialized[name] = statement
        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)

    def _read(self, node: ast.expr, expression: ast.expr, root: str, number_type: Any) -> ast.Call:
        """Creates a call to a function that evaluates an expression."""
        function = _reader(expression, root, self.scope, number_type)
        return self.call_function(node, "read", function, expression)

    def call_function(self, node: ast.AST, kind: str, function: Callable, expression: ast.expr | None) -> ast.Call:
        """
        Creates a call to a function without arguments, and adds it to the closure.

        :param node: The expression or statement that defines the location in the source code.
        :param kind: What the function does, which becomes a part of its name.
        :param function: The function.
        :param expression: The expression that the function evaluates, if any.
        """
        text = ast.unparse(expression) if expression is not None else "values"
        name = f"__{kind}_{re.sub(r'[^0-9a-zA-Z]+', '_', text).strip('_')}"
        existing = self.closure.callbacks  # The values of guards are not complete yet, so do not compare them
        if name in existing and existing[name][1] is not function:
            known = (other for other, (_, each, _) in existing.items() if each is function)
            name = next(known, None) or utils.find_new_name(name, existing)
        existing[name] = (text, function, False)
        result = ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=[], keywords=[])
        result.func.oldnode = expression if expression is not None else ast.Name(id=name, ctx=ast.Load())
        result.func.rebound_value = expression
        for each in (result, result.func):
            ast.copy_location(each, node)
        return ast.fix_missing_locations(result)


class _PlaceholderExpander(ast.NodeTransformer):
    """Adds the reads and checks of all points to a program."""

    def __init__(self, reader: ReboundValueReader) -> None:
        self.reader = reader

    def visit_Pass(self, node: ast.Pass) -> Any:
        if not isinstance(node, _Placeholder):
            return node
        guard = node.point.guard
        function = guard.remember if node.is_before else guard.check
        call = self.reader.call_function(node, "remember" if node.is_before else "check", function, None)
        call.func.guard = guard
        result: list[ast.stmt] = [ast.copy_location(ast.Expr(value=call), node)]
        if not node.is_before:
            result += [astutils.copy_tree(statement) for statement in node.point.variables.values()]
        return result

    visit__Placeholder = visit_Pass


def _guard_of(node: ast.stmt) -> ValueGuard | None:
    """The guard that a statement refers to, if :class:`_PlaceholderExpander` created it."""
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return getattr(node.value.func, "guard", None)
    return None


def _module_name(value: Any) -> str:
    name = getattr(value, "__name__", None) if isinstance(value, types.ModuleType) else None
    name = name or getattr(value if isinstance(value, (type, types.FunctionType)) else type(value), "__module__", "")
    return str(name).partition(".")[0]


def _is_attribute(value: ReboundValue) -> bool:
    return isinstance(value.name, str) and not isinstance(value.owner, (types.CellType, *CONTAINERS))


def _is_static(value: Any) -> bool:
    """Whether programs refer to a value by its name, and it is not expected to change."""
    if isinstance(value, (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType, types.MethodType)):
        return True
    if isinstance(value, (numpy.ufunc, dtypes.typeclass, symbolic.symbol, sympy.Basic, enum.Enum)):
        return True
    return static_attribute(type(value), "__sdfg__") is not None and _module_name(value) == "dace"


def describe_fixed_value(value: ReboundValue, include_numbers: bool = False) -> str | None:
    """
    Describes a value that must not change.

    :param value: The value.
    :param include_numbers: Whether numbers must not change either.
    :return: The description, or None if the value can change, or if this cannot be checked.
    """
    owner, name = value.owner, value.name
    is_variable = (lambda _: False) if include_numbers else _is_number
    if isinstance(owner, type) or name == "[...]":
        return None
    if isinstance(owner, types.CellType):
        return None if is_variable(owner.cell_contents) else "a nonlocal variable"
    if name is None:
        return "an item of a list or dictionary"
    if not isinstance(owner, (dict, *CONTAINERS)):
        static = static_attribute(type(owner), name)
        if hasattr(type(static), "__get__") and not isinstance(static, types.MemberDescriptorType):
            return None  # Methods, and properties, whose values can be new objects
        return None if is_variable(current_value(value)) else f'"{type(owner).__name__}.{name}"'
    current = current_value(value)
    return None if is_variable(current) or _is_static(current) else f'"{name}"'
