# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds the lists of a program that must be real Python lists.

A list that never changes is a compile-time sequence (see :mod:`.values`). A list that a program modifies through a
method, an item assignment, or a function that it calls is one object, which all of its names share, so that it has to
exist in the interpreter. This module finds the names of such *interpreter-owned* lists before lowering, from the
canonical statements and the Python code in the statements that will run in the interpreter.

The analysis does not depend on the order of statements. Each name has two properties: whether the identity of its
object matters, and whether the identity of the elements of the object matters. Assignments, elements and calls connect
the properties of different names, and modifications set them.
"""

import ast
import builtins
import functools
import inspect
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy
import sympy

from dace.frontend.python import astutils
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.name_flow import name_flow

#: Methods of lists, tuples and strings that neither modify the object nor return it or its elements
_READING_METHODS = frozenset({"count", "index", "join", "format", "split", "startswith", "endswith"})

#: Built-in functions whose result contains nothing of their arguments
_VALUE_FUNCTIONS = frozenset(
    {abs, all, any, bool, callable, chr, complex, divmod, float, format, hash, int, isinstance, issubclass, len, ord}
    | {pow, print, range, repr, round, slice, str, type}
)

#: Built-in functions whose result contains the elements of their arguments, and does not change if a list does
_COPYING_FUNCTIONS = frozenset({dict, frozenset, list, set, sorted, tuple})
#: Built-in functions whose result provides the elements of their arguments while it is used
_ITERATING_FUNCTIONS = frozenset({enumerate, filter, iter, map, reversed, zip})
#: Built-in functions that return an element of their arguments
_SELECTING_FUNCTIONS = frozenset({max, min, next, sum})

#: Functions of NumPy that modify a list that they receive
_MODIFYING_LIBRARY_FUNCTIONS = frozenset({"shuffle"})

#: Types of objects that do not contain lists
_NUMBERS = (numpy.ndarray, numpy.generic, sympy.Basic, int, float, complex)

#: The name of the value that a function returns
_RESULT = "<result>"

#: A property of a name: ``("identity", name)`` or ``("elements", name)``
_Property = tuple[str, str]


class _Value(NamedTuple):
    """What an expression can refer to."""

    identity: frozenset[_Property] = frozenset()  #: The value is the object of these names, or one of their elements
    elements: frozenset[_Property] = frozenset()  #: The value contains these objects or elements

    @staticmethod
    def of_name(name: str) -> "_Value":
        return _Value(frozenset({("identity", name)}), frozenset({("elements", name)}))

    @staticmethod
    def union(values: Iterable["_Value"]) -> "_Value":
        values = list(values)
        return _Value(
            frozenset().union(*(value.identity for value in values)),
            frozenset().union(*(value.elements for value in values)),
        )

    def everything(self) -> frozenset[_Property]:
        return self.identity | self.elements

    def element(self) -> "_Value":
        """An element of the value."""
        return _Value(self.elements, self.elements)

    def container(self) -> "_Value":
        """A new object that contains the value."""
        return _Value(frozenset(), self.everything())

    def copy(self) -> "_Value":
        """A new object with the same elements."""
        return _Value(frozenset(), self.elements)


@dataclass
class FunctionEffect:
    """
    What calling a function does to the lists that it receives.

    :param modified: Parameters whose object the function may modify or keep.
    :param modified_elements: Parameters that contain objects which the function may modify or keep.
    :param returned: Parameters whose object or elements may be part of the result.
    :param returns_list: Whether the result can be a list that the function created.
    """

    modified: set[str] = field(default_factory=set)
    modified_elements: set[str] = field(default_factory=set)
    returned: set[str] = field(default_factory=set)
    returns_list: bool = False


@dataclass
class ListOwnership:
    """
    The result of the analysis.

    :param owned: Names whose object must be a Python list if it is a list.
    :param list_results: Names that refer to the result of a function that can return a list.
    """

    owned: set[str] = field(default_factory=set)
    list_results: set[str] = field(default_factory=set)


class OwnershipAnalysis:
    """Analyzes the functions of one program. Results for called functions are only computed once."""

    def __init__(self) -> None:
        self._effects: dict[Any, FunctionEffect | None] = {}

    def analyze(
        self,
        body: list[ast.stmt],
        names: Callable[[str], Any],
        arrays: Iterable[str] = (),
        objects: Iterable[str] = (),
        tensors: Iterable[str] = (),
    ) -> ListOwnership:
        """
        Finds the lists that a program modifies.

        :param body: The statements, which can contain canonical statements.
        :param names: Returns the object that a name refers to outside of the statements, or None if it is not known.
        :param arrays: Names that refer to arrays or numbers when the statements start.
        :param objects: Names that refer to other local objects when the statements start.
        :param tensors: The names in ``arrays`` that are not numbers.
        """
        flow = _ListFlow(self, body, names, arrays, objects, tensors)
        demanded = flow.solve(flow.demands)
        owned = {name for kind, name in demanded if kind == "identity"}
        return ListOwnership(owned, {name for name in flow.call_results if name in flow.list_results})

    def modified_parameters(self, function: types.FunctionType) -> set[str]:
        """The parameters of a DaCe program that refer to an object which the program may modify."""
        effect = self._analyze_function(function)
        return set() if effect is None else effect.modified

    def effect_of(self, function: Any) -> FunctionEffect | None:
        """The effect of calling a Python function, or None if its source code is not available."""
        if not isinstance(function, types.FunctionType) or hasattr(function, "__wrapped__"):
            return None  # The source code of a decorated function is that of another function
        if function in self._effects:
            return self._effects[function]
        self._effects[function] = None  # Recursive calls can have any effect
        self._effects[function] = effect = self._analyze_function(function)
        return effect

    def _analyze_function(self, function: types.FunctionType) -> FunctionEffect | None:
        try:
            definition = astutils.function_to_ast(function)[0].body[0]
        except (TypeError, OSError, SyntaxError, IndexError, AttributeError):
            return None
        if not isinstance(definition, ast.FunctionDef):
            return None
        cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))

        def value_of(name: str) -> Any:
            if name in cells:
                try:
                    return cells[name].cell_contents
                except ValueError:  # Not assigned yet
                    return None
            return function.__globals__.get(name, vars(builtins).get(name))

        arguments = definition.args
        parameters = [*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs, arguments.kwarg]
        parameters = {parameter.arg for parameter in parameters if parameter is not None}
        flow = _ListFlow(self, definition.body, value_of, (), parameters)
        demanded = flow.solve(flow.demands)
        returned = flow.solve({("identity", _RESULT), ("elements", _RESULT)})
        return FunctionEffect(
            modified={name for name in parameters if ("identity", name) in demanded},
            modified_elements={name for name in parameters if ("elements", name) in demanded},
            returned={
                name for name in parameters if ("identity", name) in returned or ("elements", name) in returned
            },
            returns_list=_RESULT in flow.list_results,
        )


class _ListFlow:
    """Collects the connections between the names in the body of one function."""

    def __init__(
        self,
        analysis: OwnershipAnalysis,
        body: list[ast.stmt],
        names: Callable[[str], Any],
        arrays: Iterable[str],
        objects: Iterable[str],
        tensors: Iterable[str] = (),
    ) -> None:
        self.analysis = analysis
        self.names = names
        flow = name_flow(body)
        objects = set(objects)
        #: Names that never refer to an object outside of the statements
        self.local_names = {*arrays, *objects, *flow.bound, *_marker_outputs(body)}
        self.links: dict[_Property, set[_Property]] = {}
        self.demands: set[_Property] = set()
        self.updated: set[str] = set()  #: Names with an augmented assignment, which modifies lists
        self.call_results: set[str] = set()  #: Names that refer to the result of a Python function
        self.comprehensions: set[str] = set()  #: Names of lists that a comprehension creates

        # Which names can refer to an object other than an array or a number, and which ones to a list
        self.bindings: list[tuple[str, ast.expr | None]] = []
        self._collect_bindings(body)
        self.objects = self._fixpoint(objects, self._can_be_object)
        self.tensors = self._fixpoint(set(tensors), self._can_be_array)
        self.list_results = self._fixpoint(set(), self._can_be_list)

        self.visit_body(body)
        self._demand_aliased_updates()

    # Kinds of values

    def _collect_bindings(self, body: Iterable[ast.AST]) -> None:
        """Records all values that names can have. Elements are represented by the whole object."""
        for statement in body:
            for node in ast.walk(statement):
                if isinstance(node, cpa.OpaqueStmt):
                    self._collect_bindings(node.originals)
                elif isinstance(node, cpa.ExplicitConsume) and node.scope_body:
                    self._collect_bindings(node.statements)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        self._collect_target(target, node.value)
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                    self._collect_target(node.target, node.value)
                elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                    self._collect_target(node.target, node.iter)
                elif isinstance(node, (ast.withitem, ast.ExceptHandler, ast.FunctionDef, ast.ClassDef)):
                    for name in name_flow(node).bound:
                        self.bindings.append((name, None))
                elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name is not None:
                    self.bindings.append((node.name, None))
                elif isinstance(node, ast.Return):
                    self.bindings.append((_RESULT, node.value))

    def _collect_target(self, target: ast.expr, value: ast.expr | None) -> None:
        for node in ast.walk(target):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self.bindings.append((node.id, value))

    def _fixpoint(self, names: set[str], test: Callable[[ast.expr | None, set[str]], bool]) -> set[str]:
        result = set(names)
        while added := {name for name, value in self.bindings if name not in result and test(value, result)}:
            result |= added
        return result

    def _can_be_object(self, node: ast.expr | None, objects: set[str]) -> bool:
        """Whether a value can be anything other than an array or a number."""
        if isinstance(node, ast.Name):
            if node.id in self.local_names:
                return node.id in objects
            value = self.names(node.id)
            return not isinstance(value, _NUMBERS)
        if isinstance(node, ast.Constant):
            return not isinstance(node.value, _NUMBERS)
        if isinstance(node, (ast.Subscript, ast.Attribute, ast.Starred, ast.NamedExpr)):
            return self._can_be_object(node.value, objects)
        if isinstance(node, ast.BinOp):
            return self._can_be_object(node.left, objects) or self._can_be_object(node.right, objects)
        if isinstance(node, (ast.Compare, ast.UnaryOp)):
            return False
        if isinstance(node, ast.IfExp):
            return self._can_be_object(node.body, objects) or self._can_be_object(node.orelse, objects)
        if isinstance(node, ast.BoolOp):
            return any(self._can_be_object(value, objects) for value in node.values)
        if isinstance(node, ast.Call):
            callee = self.resolve(node.func)
            if callee is None and isinstance(node.func, ast.Attribute):
                return self._can_be_object(node.func.value, objects)
            if _is_builtin(callee, _VALUE_FUNCTIONS) or _is_library_function(callee):
                return False
            if _is_builtin(callee, _ITERATING_FUNCTIONS | _SELECTING_FUNCTIONS):
                return any(self._can_be_object(argument, objects) for argument in node.args)
        return True

    def _can_be_array(self, node: ast.expr | None, tensors: set[str]) -> bool:
        """Whether a value can be an array, as far as this is visible in the statements."""
        if isinstance(node, ast.Name):
            if node.id in self.local_names:
                return node.id in tensors
            return isinstance(self.names(node.id), numpy.ndarray)
        if isinstance(node, (ast.Subscript, ast.Attribute)):
            return self._can_be_array(node.value, tensors)
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare)):
            operands = [each for each in ast.iter_child_nodes(node) if isinstance(each, ast.expr)]
            return any(self._can_be_array(operand, tensors) for operand in operands)
        if isinstance(node, ast.Call):
            callee = self.resolve(node.func)
            if callee is None and isinstance(node.func, ast.Attribute):
                return self._can_be_array(node.func.value, tensors)
            return _is_library_function(callee) or hasattr(callee, "__sdfg__")
        return False

    def _can_be_list(self, node: ast.expr | None, lists: set[str]) -> bool:
        """Whether a value is an expression that creates a list, or a name of one."""
        if isinstance(node, (ast.List, ast.ListComp)):
            return True
        if isinstance(node, ast.Name):
            return node.id in lists
        if isinstance(node, ast.BinOp):
            return self._can_be_list(node.left, lists) or self._can_be_list(node.right, lists)
        if isinstance(node, ast.IfExp):
            return self._can_be_list(node.body, lists) or self._can_be_list(node.orelse, lists)
        if isinstance(node, ast.Subscript):
            return isinstance(node.slice, ast.Slice) and self._can_be_list(node.value, lists)
        if isinstance(node, ast.Call):
            callee = self.resolve(node.func)
            if _is_builtin(callee, frozenset({list, sorted})):
                return True
            effect = self.analysis.effect_of(_python_function(callee)[0])
            return effect is not None and effect.returns_list
        return False

    def resolve(self, node: ast.expr) -> Any:
        """The function that an expression refers to, or None if it is not known."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return None if node.id in self.local_names else self.names(node.id)
        if not isinstance(node, ast.Attribute):
            return None
        owner = self.resolve(node.value)
        if owner is None:
            return None
        if isinstance(owner, types.ModuleType):
            return getattr(owner, node.attr, None)
        # Does not run properties
        attribute = inspect.getattr_static(owner, node.attr, None)
        if isinstance(attribute, types.FunctionType) and not isinstance(owner, type):
            return types.MethodType(attribute, owner)
        if isinstance(attribute, staticmethod):
            return attribute.__func__
        return attribute if callable(attribute) else None

    # Connections

    def link(self, first: Iterable[_Property], second: Iterable[_Property]) -> None:
        second = list(second)
        for one in first:
            for other in second:
                if one != other:
                    self.links.setdefault(one, set()).add(other)
                    self.links.setdefault(other, set()).add(one)

    def demand(self, properties: Iterable[_Property]) -> None:
        self.demands.update(properties)

    def solve(self, start: Iterable[_Property]) -> set[_Property]:
        """All properties that hold if the given ones do."""
        result: set[_Property] = set()
        remaining = list(start)
        while remaining:
            current = remaining.pop()
            if current in result:
                continue
            result.add(current)
            remaining.extend(self.links.get(current, ()))
            if current[0] == "identity":  # The interpreter can access everything in its lists
                remaining.append(("elements", current[1]))
        return result

    def _demand_aliased_updates(self) -> None:
        """An augmented assignment modifies the list of all other names, or only assigns a name if there are none."""
        for name in self.updated:
            if any(other != name for _, other in self.links.get(("identity", name), ())):
                self.demand([("identity", name)])

    # Statements

    def visit_body(self, body: Iterable[ast.AST]) -> None:
        for statement in body:
            self.visit(statement)

    def visit(self, node: ast.AST) -> None:
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is not None:
            method(node)
        elif isinstance(node, ast.expr):
            self.value(node)
        else:
            self.visit_body(ast.iter_child_nodes(node))

    def visit_OpaqueStmt(self, node: cpa.OpaqueStmt) -> None:
        self.visit_body(node.originals)
        if node.native is not None:
            # The comprehension becomes an array, unless something requires a list
            self.comprehensions.add(node.native.name)

    def visit_NamedRegionStmt(self, node: cpa.NamedRegionStmt) -> None:
        self.visit_body(node.body)

    def visit_ExplicitTasklet(self, node: cpa.ExplicitTasklet) -> None:
        pass  # Tasklets cannot access lists

    def visit_ExplicitConsume(self, node: cpa.ExplicitConsume) -> None:
        if node.scope_body:
            self.visit_body(node.statements)

    def visit_Assign(self, node: ast.Assign) -> None:
        value = self.value(node.value)
        is_update = getattr(node, "augmented_op", None) is not None and not hasattr(node, "accumulator_side")
        for target in node.targets:
            self.bind(target, value)
            if is_update and isinstance(target, ast.Name):
                self.updated.add(target.id)
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Call):
                self.call_results.add(target.id)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.bind(node.target, self.value(node.value))

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        value = self.value(node.value)
        self.bind(node.target, value.copy())
        if isinstance(node.target, ast.Name):
            self.updated.add(node.target.id)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            if isinstance(target, (ast.Subscript, ast.Attribute)):
                self.demand(self.value(target.value).identity)

    def visit_For(self, node: ast.For) -> None:
        self.bind(node.target, self.value(node.iter).element())
        self.visit_body([*node.body, *node.orelse])

    visit_AsyncFor = visit_For

    def visit_withitem(self, node: ast.withitem) -> None:
        value = self.value(node.context_expr)
        if node.optional_vars is not None:
            self.bind(node.optional_vars, _Value(value.everything(), value.everything()))

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            self._bind_name(_RESULT, self.value(node.value))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.visit_body([*node.args.defaults, *(each for each in node.args.kw_defaults if each), *node.decorator_list])
        inner = [each for each in ast.walk(ast.Module(node.body, [])) if isinstance(each, ast.Return) and each.value]
        self.visit_body(node.body)
        for statement in inner:  # Anyone can modify the result
            self.demand(self.value(statement.value).identity)

    visit_AsyncFunctionDef = visit_FunctionDef

    def _visit_declaration(self, node: ast.Global | ast.Nonlocal) -> None:
        self.demand(("identity", name) for name in node.names)

    visit_Global = _visit_declaration
    visit_Nonlocal = _visit_declaration

    def visit_Match(self, node: ast.Match) -> None:
        subject = self.value(node.subject)
        for name in name_flow([case.pattern for case in node.cases]).bound:
            self._bind_name(name, _Value(subject.everything(), subject.everything()))
        for case in node.cases:
            self.visit_body([*([case.guard] if case.guard else []), *case.body])

    # Targets

    def _bind_name(self, name: str, value: _Value) -> None:
        self.link([("identity", name)], value.identity)
        self.link([("elements", name)], value.elements)

    def bind(self, target: ast.expr, value: _Value) -> None:
        """Assigns a value to a target."""
        if isinstance(target, ast.Name):
            self._bind_name(target.id, value)
        elif isinstance(target, ast.Starred):
            self.bind(target.value, value.container())
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self.bind(element, value.element())
        elif isinstance(target, ast.Subscript):
            base = self.value(target.value)
            self.value(target.slice)
            self.demand(base.identity)
            if self._can_be_object(target.value, self.objects):  # Arrays copy the values
                stored = value.elements if isinstance(target.slice, ast.Slice) else value.everything()
                self.link(base.elements or base.identity, stored)
        elif isinstance(target, ast.Attribute):
            self.demand(self.value(target.value).identity)
            self.demand(value.identity)

    # Expressions

    def value(self, node: ast.expr) -> _Value:
        """Records what an expression does, and returns what it can refer to."""
        method = getattr(self, f"_value_of_{type(node).__name__}", None)
        if method is not None:
            return method(node)
        for child in ast.iter_child_nodes(node):
            self.visit(child)
        return _Value()

    def _value_of_Name(self, node: ast.Name) -> _Value:
        if not self._can_be_object(node, self.objects):
            return _Value()  # Arrays and numbers do not contain lists
        return _Value.of_name(node.id)

    def _value_of_display(self, node: ast.List | ast.Tuple | ast.Set) -> _Value:
        return _Value.union(self.value(element).container() for element in node.elts)

    _value_of_List = _value_of_display
    _value_of_Tuple = _value_of_display
    _value_of_Set = _value_of_display

    def _value_of_Starred(self, node: ast.Starred) -> _Value:
        return self.value(node.value).element()

    def _value_of_Dict(self, node: ast.Dict) -> _Value:
        return _Value.union(self.value(each).container() for each in (*node.keys, *node.values) if each is not None)

    def _value_of_BinOp(self, node: ast.BinOp) -> _Value:
        left, right = self.value(node.left), self.value(node.right)
        # A comprehension can become an array, for which these operators have another meaning
        if isinstance(node.op, (ast.Add, ast.Mult)):
            for operand, other in ((node.left, node.right), (node.right, node.left)):
                if not self._can_be_array(other, self.tensors):
                    self.demand(self._comprehension(operand))
        return _Value(frozenset(), left.elements | right.elements)

    def _comprehension(self, node: ast.expr) -> list[_Property]:
        """The name of a list comprehension that an operand refers to, if any."""
        if isinstance(node, ast.Name) and node.id in self.comprehensions:
            return [("identity", node.id)]
        return []

    def _value_of_Subscript(self, node: ast.Subscript) -> _Value:
        base = self.value(node.value)
        self.value(node.slice)
        if isinstance(node.slice, ast.Slice):
            return base.copy()
        return base.element()

    def _value_of_Attribute(self, node: ast.Attribute) -> _Value:
        base = self.value(node.value)
        if self._can_be_object(node.value, self.objects):
            self.demand(base.identity)  # For example, ``append = values.append``
        return base.element()

    def _value_of_Compare(self, node: ast.Compare) -> _Value:
        operands = [node.left, *node.comparators]
        values = [self.value(operand) for operand in operands]
        for i, operator in enumerate(node.ops):
            pair = operands[i : i + 2]
            if isinstance(operator, (ast.Is, ast.IsNot)) and not any(isinstance(each, ast.Constant) for each in pair):
                self.demand(values[i].identity | values[i + 1].identity)
        return _Value()

    def _value_of_BoolOp(self, node: ast.BoolOp) -> _Value:
        return _Value.union([self.value(each) for each in node.values])

    def _value_of_IfExp(self, node: ast.IfExp) -> _Value:
        self.value(node.test)
        return _Value.union([self.value(node.body), self.value(node.orelse)])

    def _value_of_NamedExpr(self, node: ast.NamedExpr) -> _Value:
        value = self.value(node.value)
        self.bind(node.target, value)
        return value

    def _value_of_Lambda(self, node: ast.Lambda) -> _Value:
        self.visit_body([*node.args.defaults, *(each for each in node.args.kw_defaults if each)])
        self.demand(self.value(node.body).identity)  # Anyone can modify the result
        return _Value()

    def _value_of_escape(self, node: ast.Yield | ast.YieldFrom | ast.Await) -> _Value:
        if node.value is not None:
            self.demand(self.value(node.value).identity)
        return _Value()

    _value_of_Yield = _value_of_escape
    _value_of_YieldFrom = _value_of_escape
    _value_of_Await = _value_of_escape

    def _value_of_comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> _Value:
        for generator in node.generators:
            self.bind(generator.target, self.value(generator.iter).element())
            for condition in generator.ifs:
                self.value(condition)
        elements = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        return _Value.union([self.value(element).container() for element in elements])

    _value_of_ListComp = _value_of_comprehension
    _value_of_SetComp = _value_of_comprehension
    _value_of_DictComp = _value_of_comprehension
    _value_of_GeneratorExp = _value_of_comprehension

    # Calls

    def _value_of_Call(self, node: ast.Call) -> _Value:
        arguments = [self.value(argument) for argument in node.args]
        keywords = [self.value(keyword.value) for keyword in node.keywords]
        everything = _Value.union([*arguments, *keywords])
        callee = self.resolve(node.func)
        if callee is None and isinstance(node.func, ast.Attribute):
            return self._method_call(node.func, everything)
        if callee is None and not isinstance(node.func, ast.Name):
            self.visit(node.func)

        if _is_builtin(callee, _VALUE_FUNCTIONS):
            return _Value()
        if _is_builtin(callee, _COPYING_FUNCTIONS):
            return everything.copy()
        if _is_builtin(callee, _ITERATING_FUNCTIONS):
            if callee in (map, filter):  # Any function
                self.demand(everything.elements)
            return everything
        if _is_builtin(callee, _SELECTING_FUNCTIONS):
            return everything.element()
        if _is_library_function(callee):
            if getattr(callee, "__name__", None) in _MODIFYING_LIBRARY_FUNCTIONS:
                self.demand(everything.identity)
            return _Value()
        from dace.frontend.python.interface import is_readonly  # Avoid import loop

        everything = _Value(everything.everything(), everything.everything())
        if is_readonly(callee):
            return everything
        function, is_bound = _python_function(callee)
        effect = self.analysis.effect_of(function)
        if effect is None:
            self.demand(everything.identity)
            return everything
        return self._apply_effect(effect, function, is_bound, node, arguments, keywords)

    def _method_call(self, function: ast.Attribute, arguments: _Value) -> _Value:
        """A call of a method of an object in the program."""
        base = self.value(function.value)
        if not self._can_be_object(function.value, self.objects) or function.attr in _READING_METHODS:
            return _Value()
        if function.attr == "copy":
            return base.copy()
        self.demand(base.identity)
        if function.attr == "extend":
            self.link(base.elements, arguments.elements)
        else:  # The object can keep the arguments
            self.demand(arguments.identity)
        return base.element()

    def _apply_effect(
        self,
        effect: FunctionEffect,
        function: types.FunctionType,
        is_bound: bool,
        node: ast.Call,
        arguments: list[_Value],
        keywords: list[_Value],
    ) -> _Value:
        """Applies the effect of a function to the arguments of a call."""
        parameters = list(inspect.signature(function).parameters.values())[1 if is_bound else 0 :]
        positional = [each for each in parameters if each.kind in (each.POSITIONAL_ONLY, each.POSITIONAL_OR_KEYWORD)]
        variadic = {each.kind: each.name for each in parameters if each.kind in (each.VAR_POSITIONAL, each.VAR_KEYWORD)}
        named = {each.name for each in parameters if each.name not in variadic.values()}
        is_starred = any(isinstance(argument, ast.Starred) for argument in node.args)

        # The parameter of each argument, or None if it is not known, and whether it is an element of the parameter
        pairs: list[tuple[_Value, str | None, bool]] = []
        for i, value in enumerate(arguments):
            if is_starred:
                pairs.append((value, None, False))
            elif i < len(positional):
                pairs.append((value, positional[i].name, False))
            else:
                pairs.append((value, variadic.get(inspect.Parameter.VAR_POSITIONAL), True))
        for keyword, value in zip(node.keywords, keywords):
            if keyword.arg in named:
                pairs.append((value, keyword.arg, False))
            else:
                variadic_name = variadic.get(inspect.Parameter.VAR_KEYWORD) if keyword.arg is not None else None
                pairs.append((value, variadic_name, True))

        returned = _Value()
        for value, name, is_element in pairs:
            if name is None or name in (effect.modified_elements if is_element else effect.modified):
                self.demand(value.identity)
            elif name in effect.modified_elements:
                self.demand(value.elements)
            if name is None or name in effect.returned:
                returned = _Value.union([returned, value])
        return _Value(returned.everything(), returned.everything())


def _is_builtin(callee: Any, functions: frozenset[Any]) -> bool:
    try:
        return callee in functions
    except TypeError:  # Unhashable
        return False


def _is_library_function(callee: Any) -> bool:
    """Whether an object is a function of a library that only computes numbers and arrays."""
    if callee is None or isinstance(callee, types.MethodType):
        return False
    if isinstance(callee, numpy.ufunc):
        return True
    owner = getattr(callee, "__self__", None)  # Built-in functions belong to their module
    if owner is not None and not isinstance(owner, types.ModuleType):
        return isinstance(owner, numpy.random.RandomState)
    module = getattr(callee, "__module__", None)
    if not isinstance(module, str) or not (callable(callee) or isinstance(callee, types.ModuleType)):
        return False
    root = module.split(".")[0]
    if root == "dace":
        # Programs and other objects of the user are instances of classes in this module
        return isinstance(callee, (type, types.FunctionType, types.BuiltinFunctionType)) or not hasattr(callee, "f")
    return root in ("numpy", "math", "cmath", "scipy", "cupy")


def _python_function(callee: Any) -> tuple[Any, bool]:
    """The function that calling an object runs, and whether its first parameter is already given."""
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    if isinstance(callee, DaceProgram):
        return callee.f, callee.methodobj is not None
    if isinstance(callee, types.MethodType):
        return callee.__func__, True
    return callee, False


def _marker_outputs(body: Iterable[ast.AST]) -> set[str]:
    """Names that the interpreter assigns in canonical statements."""
    nodes = [node for statement in body for node in ast.walk(statement)]
    return set().union(*(name_flow(node.originals).bound for node in nodes if isinstance(node, cpa.OpaqueStmt)))


class RebindingAnalysis:
    """
    Finds out which names can receive a new value while a sequence that contains them is in use, so that the sequence
    has to store their value instead.
    """

    def __init__(self, body: list[ast.stmt], parameters: Iterable[str] = ()) -> None:
        """
        :param body: The canonical statements of a function.
        :param parameters: Names that have a value before the statements.
        """
        self._body = body
        self._parameters = list(parameters)
        self._collected = False
        self._cache: dict[str, frozenset[str]] = {}
        #: The assignments of each name, as a path of (block, position) pairs from the outermost block
        self._sites: dict[str, list[tuple[tuple[list[ast.stmt], int], ...]]] = {}
        self._rebound: set[str] = set()  #: Names with several values

    def names_rebound_during(self, target: str) -> frozenset[str]:
        """
        Names that may be assigned between an assignment to a name and the last use of the assigned value.

        :param target: The name that refers to a sequence.
        """
        if not self._collected:
            self._collected = True
            for name in self._parameters:
                self._sites[name] = [()]
            self._collect(self._body, (), False)
            self._rebound |= {name for name, sites in self._sites.items() if len(sites) > 1}
        if target not in self._cache:
            self._cache[target] = self._find(target)
        return self._cache[target]

    def _collect(self, block: list[ast.stmt], path: tuple, in_loop: bool) -> None:
        for position, statement in enumerate(block):
            site = (*path, (block, position))
            bodies = _bodies(statement)
            is_loop = isinstance(statement, (ast.For, ast.While))
            if not bodies:
                bound = _written_names(statement)
            else:
                bound = name_flow(statement.target).bound if isinstance(statement, ast.For) else set()
            for name in bound:
                self._sites.setdefault(name, []).append(site)
                if in_loop or is_loop:
                    self._rebound.add(name)
            for body in bodies:
                self._collect(body, site, in_loop or is_loop)

    def _find(self, target: str) -> frozenset[str]:
        sites = self._sites.get(target, [])
        if len(sites) != 1 or not sites[0]:
            return frozenset(self._rebound)
        *outer, (block, position) = sites[0]
        for outer_block, outer_position in outer:
            for i, statement in enumerate(outer_block):
                expressions = _header(statement) if i == outer_position else [statement]
                if target in name_flow(expressions).reads:
                    return frozenset(self._rebound)
        reads = [i for i, statement in enumerate(block) if target in name_flow(statement).reads]
        if any(i <= position for i in reads):
            return frozenset(self._rebound)
        written: set[str] = set()
        for statement in block[position + 1 : max(reads, default=position) + 1]:
            written |= _written_names(statement)
        return frozenset(written)


def _bodies(statement: ast.stmt) -> list[list[ast.stmt]]:
    """The blocks in a canonical statement."""
    blocks = [getattr(statement, name, None) for name in ("body", "orelse")]
    return [block for block in blocks if block and not isinstance(statement, cpa.CANONICAL_LEAVES)]


def _header(statement: ast.stmt) -> list[ast.expr]:
    """The expressions of a canonical statement that are not in one of its blocks."""
    return [each for each in ast.iter_child_nodes(statement) if isinstance(each, ast.expr)]


def _written_names(statement: ast.stmt) -> set[str]:
    """Names that a canonical statement may assign, including those in nested blocks."""
    result = set(name_flow(statement).bound)
    pending = [statement]
    while pending:
        node = pending.pop()
        if isinstance(node, cpa.OpaqueStmt):
            result |= name_flow(node.originals).bound
        for body in _bodies(node):
            pending.extend(body)
    return result


class SequenceAnalysis:
    """What the frontend has to know about the lists and tuples of one function. Results are computed when needed."""

    def __init__(
        self,
        body: list[ast.stmt],
        names: Callable[[str], Any],
        arrays: Iterable[str],
        objects: Iterable[str],
        tensors: Iterable[str],
        ownership: OwnershipAnalysis,
    ) -> None:
        """
        :param body: The canonical body of the function.
        :param names: Returns the object that a name refers to outside of the function, or None if it is not known.
        :param arrays: Parameters that are arrays or numbers.
        :param objects: Parameters that are other objects.
        :param tensors: Parameters that are arrays.
        :param ownership: The analysis of called functions.
        """
        self._body, self._names, self._ownership_analysis = body, names, ownership
        self._arrays, self._objects, self._tensors = set(arrays), set(objects), set(tensors)
        self._rebinding = RebindingAnalysis(body, self._arrays | self._objects)

    @functools.cached_property
    def _ownership(self) -> ListOwnership:
        return self._ownership_analysis.analyze(
            self._body, self._names, self._arrays, self._objects, self._tensors
        )

    def is_owned(self, name: str) -> bool:
        """Whether a list that is assigned to a name must exist in the interpreter."""
        return name in self._ownership.owned

    def receives_list(self, name: str) -> bool:
        """Whether a name refers to the result of a function that can return a list, which the program modifies."""
        return name in self._ownership.list_results and self.is_owned(name)

    def names_rebound_during(self, target: str) -> frozenset[str]:
        """See :meth:`RebindingAnalysis.names_rebound_during`."""
        return self._rebinding.names_rebound_during(target)

    def modified_lists(self, statements: list[ast.stmt]) -> set[str]:
        """The lists that single Python statements modify."""
        reads = name_flow(statements).reads
        return self._ownership_analysis.analyze(statements, self._names, (), reads - self._outside(reads)).owned

    def _outside(self, names: set[str]) -> set[str]:
        """The names among the given ones that only refer to an object outside of the function."""
        local = self._arrays | self._objects | self._bound
        return {name for name in names if name not in local}

    @functools.cached_property
    def _bound(self) -> set[str]:
        return name_flow(self._body).bound | _marker_outputs(self._body)
