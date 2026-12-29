# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Assignments to variables of another scope (``global`` and ``nonlocal``).

Code that runs in the interpreter is part of generated functions, whose global and local variables are not those of the
program. A ``global`` or ``nonlocal`` statement in such a function would refer to the wrong variable. This module replaces
the variables by items and attributes of objects that all generated functions share:

- Global variables that the program assigns become items of the real dictionary of the module.
- Variables of the function that contains the program become the contents of their real closure cell.
- Variables of the program that a nested function assigns are stored in a :class:`Variable`. This also applies to
  variables that the program assigns after the definition of a nested function or class that reads them, which sees the
  new value.

This happens before the global names of the program are resolved. Reads of existing global variables (except
for arrays) and closure cells keep their name, as :mod:`dace.frontend.python.rebound_values` finds out which of them see a new value.
"""

import ast
from collections.abc import Iterable
from typing import Any

from dace import dtypes
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.canonical.name_flow import name_flow

# The names below end with underscores, because Python would change them to private names of classes otherwise

#: The name of the dictionary with the global variables of the module, in programs that assign them
MODULE_GLOBALS = "__dace_module_globals__"
_CELL_NAME = "__dace_cell_{}__"
_VARIABLE_NAME = "__shared_{}__"
_VARIABLE_CLASS = "__dace_shared_variable"

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


class Variable:
    """A variable that a program shares with its nested functions."""

    __slots__ = ("value", "_name")

    def __init__(self, name: str) -> None:
        self._name = name

    def get(self) -> Any:
        """Returns the value. Programs evaluate calls in the order of Python, relative to calls that change it."""
        return self.value

    def __getattr__(self, attribute: str) -> Any:  # Only runs if the variable has no value
        if attribute != "value":
            raise AttributeError(attribute)
        raise UnboundLocalError(f"cannot access local variable '{self._name}' where it is not associated with a value")


class _Scope:
    """The names of a function, class or comprehension."""

    def __init__(self, node: ast.AST, parent: "_Scope | None") -> None:
        self.node = node
        self.parent = parent
        self.bound: set[str] = set()
        self.global_names: set[str] = set()
        self.nonlocal_names: set[str] = set()
        self.last_assigned: dict[str, int] = {}  #: The last line that assigns each variable

    def owner(self, name: str) -> "_Scope | str | None":
        """The scope that a name in this scope belongs to, ``"global"``, or None if no scope defines it."""
        scope: _Scope | None = self
        while scope is not None:
            # The variables of a class are not visible in its methods
            if scope is self or not isinstance(scope.node, ast.ClassDef):
                if name in scope.global_names:
                    return "global"
                if name in scope.bound and name not in scope.nonlocal_names:
                    return scope
            scope = scope.parent
        return None


class _ScopeVisitor(ast.NodeTransformer):
    """Visits a program, and keeps track of the scope of each node."""

    def __init__(self) -> None:
        self.scopes: dict[ast.AST, _Scope] = {}
        self.scope: _Scope | None = None

    def enter(self, node: ast.AST) -> None:
        self.scope = self.scopes.setdefault(node, _Scope(node, self.scope))

    def visit_all(self, node: ast.AST, fields: Iterable[str]) -> None:
        for name in fields:
            value = getattr(node, name, None)
            if isinstance(value, list):
                result = []
                for each in value:
                    new = self.visit(each) if isinstance(each, ast.AST) else each
                    result.extend(new if isinstance(new, list) else [] if new is None else [new])
                value[:] = result
            elif isinstance(value, ast.AST):
                setattr(node, name, self.visit(value))

    def _visit_function(self, node: ast.AST) -> ast.AST:
        # Defaults, decorators and annotations belong to the outer scope
        self.visit_all(node, ("decorator_list", "args", "returns"))
        self.enter(node)
        body = node.body
        if isinstance(body, list):
            self.visit_all(node, ("body",))
            node.body = node.body or [ast.copy_location(ast.Pass(), node)]
        else:
            node.body = self.visit(body)
        self.scope = self.scope.parent
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _visit_function

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.visit_all(node, ("decorator_list", "bases", "keywords"))
        self.enter(node)
        self.visit_all(node, ("body",))
        node.body = node.body or [ast.copy_location(ast.Pass(), node)]
        self.scope = self.scope.parent
        return node

    def _visit_comprehension(self, node: ast.AST) -> ast.AST:
        first = node.generators[0]
        first.iter = self.visit(first.iter)  # Belongs to the outer scope
        iterable, first.iter = first.iter, ast.Constant(None)
        self.enter(node)
        self.visit_all(node, ("generators", "elt", "key", "value"))
        self.scope = self.scope.parent
        first.iter = iterable
        return node

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension


class _Collector(_ScopeVisitor):
    """Finds the names that each scope defines."""

    def _visit_function(self, node: ast.AST) -> ast.AST:
        if self.scope is not None and not isinstance(node, ast.Lambda):
            self.scope.bound.add(node.name)
        result = super()._visit_function(node)
        self.scopes[node].bound |= {each.arg for each in _parameters(node.args)}
        return result

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _visit_function

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.scope.bound.add(node.name)
        return super().visit_ClassDef(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if not isinstance(node.ctx, ast.Load):
            self.scope.bound.add(node.id)
            self.scope.last_assigned[node.id] = max(node.lineno, self.scope.last_assigned.get(node.id, 0))
        return node

    def visit_NamedExpr(self, node: ast.NamedExpr) -> ast.AST:
        scope = self.scope
        while isinstance(scope.node, _COMPREHENSIONS):  # Assigns a variable of the function
            scope = scope.parent
        scope.bound.add(node.target.id)
        node.value = self.visit(node.value)
        return node

    def visit_Global(self, node: ast.Global) -> ast.AST:
        self.scope.global_names.update(node.names)
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.AST:
        self.scope.nonlocal_names.update(node.names)
        return node

    def generic_visit(self, node: ast.AST) -> ast.AST:
        if self.scope is not None:
            self.scope.bound |= _names_without_node(node)
        return super().generic_visit(node)


class _Replacer(_ScopeVisitor):
    """Replaces the variables of other scopes."""

    def __init__(
        self, scopes: dict[ast.AST, _Scope], program: _Scope, shared: set[str], cells: dict[str, Any], known: set[str]
    ) -> None:
        super().__init__()
        self.scopes = scopes
        self.program = program
        self.shared = shared
        self.cells = cells
        self.known = known  #: Global names with a value that preprocessing can replace and read again
        self.used: set[str] = set()  #: Names of objects that the program needs
        self.count = 0  #: The number of new names

    def _storage(self, name: str, is_load: bool) -> ast.expr | None:
        """The expression that replaces a variable in the current scope, or None if it keeps its name."""
        owner = self.scope.owner(name)
        if owner is self.program and name in self.shared:
            variable = ast.Name(_VARIABLE_NAME.format(name), ast.Load())
            if is_load:
                return ast.Call(func=ast.Attribute(value=variable, attr="get", ctx=ast.Load()), args=[], keywords=[])
            return ast.Attribute(value=variable, attr="value")
        is_visible = name not in self.program.bound or name in self.program.global_names | self.program.nonlocal_names
        if owner == "global":
            if is_load and is_visible and name in self.known and name not in self.cells:
                return None
            self.used.add(MODULE_GLOBALS)
            variables = ast.Name(MODULE_GLOBALS, ast.Load())
            if is_load:  # A call is evaluated in the order of Python, and not replaced by its result
                function = ast.Attribute(value=variables, attr="__getitem__", ctx=ast.Load())
                return ast.Call(func=function, args=[ast.Constant(name)], keywords=[])
            return ast.Subscript(value=variables, slice=ast.Constant(name))
        if owner is None and name in self.cells and not is_load:
            self.used.add(_CELL_NAME.format(name))
            return ast.Attribute(value=ast.Name(_CELL_NAME.format(name), ast.Load()), attr="cell_contents")
        return None

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if self.scope is None:  # In a decorator or type hint of the program
            return node
        result = self._storage(node.id, isinstance(node.ctx, ast.Load))
        if result is None:
            return node
        if not isinstance(result, ast.Call):
            result.ctx = node.ctx
        return ast.fix_missing_locations(ast.copy_location(result, node))

    def _check_names(self, node: ast.AST, names: Iterable[str]) -> None:
        for name in names:
            if self._storage(name, is_load=False) is not None:
                raise DaceSyntaxError(
                    None,
                    node,
                    f'The variable "{name}" of another scope is assigned by a statement of type '
                    f"{type(node).__name__}, which cannot be compiled. Use a simple assignment.",
                )

    def _visit_function(self, node: ast.AST) -> ast.AST:
        if self.scope is not None and not isinstance(node, ast.Lambda):
            self._check_names(node, [node.name])
        return super()._visit_function(node)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _visit_function

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self._check_names(node, [node.name])
        return super().visit_ClassDef(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> ast.AST:
        self._check_names(node, [node.target.id])
        node.value = self.visit(node.value)
        return node

    def _visit_loop(self, node: ast.For | ast.AsyncFor) -> ast.AST:
        # The variable of a loop is assigned at the start of each iteration
        node.target = self._assign_in_body(node.target, node.body)
        return self.generic_visit(node)

    visit_For = visit_AsyncFor = _visit_loop

    def _visit_with(self, node: ast.With | ast.AsyncWith) -> ast.AST:
        for item in reversed(node.items):
            if item.optional_vars is not None:
                item.optional_vars = self._assign_in_body(item.optional_vars, node.body)
        return self.generic_visit(node)

    visit_With = visit_AsyncWith = _visit_with

    def _assign_in_body(self, target: ast.expr, body: list[ast.stmt]) -> ast.expr:
        """Replaces a target that contains variables of other scopes by a new name, which the body assigns to it."""
        names = [each for each in ast.walk(target) if isinstance(each, ast.Name) and isinstance(each.ctx, ast.Store)]
        if all(self._storage(each.id, is_load=False) is None for each in names):
            return target
        name = f"__outer_target{self.count}"
        self.count += 1
        assign = ast.Assign(targets=[target], value=ast.Name(name, ast.Load()))
        body.insert(0, ast.fix_missing_locations(ast.copy_location(assign, target)))
        return ast.copy_location(ast.Name(name, ast.Store()), target)

    def visit_Global(self, node: ast.Global) -> None:
        return None

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.AST | None:
        # Variables that belong to another nested function are not visible to the program
        parent = self.scope.parent
        remaining = [name for name in node.names if parent and parent.owner(name) not in (self.program, None)]
        return ast.copy_location(ast.Nonlocal(remaining), node) if remaining else None

    def generic_visit(self, node: ast.AST) -> ast.AST:
        if self.scope is not None:
            self._check_names(node, _names_without_node(node))
        return super().generic_visit(node)


def _parameters(arguments: ast.arguments) -> list[ast.arg]:
    named = [*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs, arguments.kwarg]
    return [each for each in named if each is not None]


def _names_without_node(node: ast.AST) -> set[str]:
    """Names that a node defines as a string instead of an :class:`ast.Name`."""
    if isinstance(node, ast.alias):
        return {node.asname or node.name.split(".")[0]}
    if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        return {node.name} if node.name is not None else set()
    if isinstance(node, ast.MatchMapping):
        return {node.rest} if node.rest is not None else set()
    return set()


def assigns_outer_variables(tree: ast.AST) -> bool:
    """Whether a function, or a function within it, contains a ``global`` or ``nonlocal`` statement."""
    return any(isinstance(node, (ast.Global, ast.Nonlocal)) for node in ast.walk(tree))


def _assigned_after_capture(scopes: dict[ast.AST, _Scope], program: _Scope) -> set[str]:
    """
    The variables that the program assigns after the definition of a function that reads them. This only includes
    functions that always run in the interpreter: methods, and functions with several statements, except generators.
    """
    result: set[str] = set()
    for node, scope in scopes.items():
        if scope.parent is None or not isinstance(node, _FUNCTIONS):
            continue
        body = node.body if isinstance(node.body, list) else [node.body]
        if not isinstance(scope.parent.node, ast.ClassDef):
            is_generator = any(isinstance(each, (ast.Yield, ast.YieldFrom)) for part in body for each in ast.walk(part))
            if isinstance(node, ast.Lambda) or node.decorator_list or len(body) == 1 or is_generator:
                continue
        flow = name_flow(body)
        result |= {
            name
            for name in flow.reads - scope.bound
            if program.last_assigned.get(name, 0) > node.end_lineno and scope.owner(name) is program
        }
    return result


def replace_outer_variables(tree: ast.Module, function: Any) -> tuple[ast.Module, dict[str, Any]]:
    """
    Replaces variables that several scopes use, and one of them assigns, by items and attributes of shared objects.

    :param tree: The program, which is modified.
    :param function: The function of the program.
    :return: The program, and the objects by the global names with which the program refers to them.
    :raises DaceSyntaxError: If a statement such as an import defines a variable of another scope.
    """
    program_node = tree.body[0]
    nested = (node for statement in program_node.body for node in ast.walk(statement))
    if not any(isinstance(node, (*_DEFINITIONS, ast.Global, ast.Nonlocal)) for node in nested):
        return tree, {}
    collector = _Collector()
    collector.visit(program_node)
    program = collector.scopes[program_node]
    shared = {
        name
        for scope in collector.scopes.values()
        if scope is not program and scope.parent is not None
        for name in scope.nonlocal_names
        if scope.parent.owner(name) is program
    }
    shared |= _assigned_after_capture(collector.scopes, program)
    if not shared and not assigns_outer_variables(tree):
        return tree, {}
    cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
    # The program refers to the memory of global arrays, even if another array replaces them before the next call
    known = {name for name, value in function.__globals__.items() if not dtypes.is_array(value)}
    replacer = _Replacer(collector.scopes, program, shared, cells, known)
    replacer.visit(program_node)

    objects: dict[str, Any] = {}
    if MODULE_GLOBALS in replacer.used:
        objects[MODULE_GLOBALS] = function.__globals__
    for name, cell in cells.items():
        if _CELL_NAME.format(name) in replacer.used:
            objects[_CELL_NAME.format(name)] = cell
    if shared:
        objects[_VARIABLE_CLASS] = Variable
        program_node.body[:0] = _initial_values(shared, program_node)
    return ast.fix_missing_locations(tree), objects


def _initial_values(shared: set[str], program: ast.FunctionDef) -> list[ast.stmt]:
    """Creates the shared variables, and stores the arguments of the program in them."""
    parameters = {each.arg for each in _parameters(program.args)}
    code = [f"{_VARIABLE_NAME.format(name)} = {_VARIABLE_CLASS}({name!r})" for name in sorted(shared)]
    code += [f"{_VARIABLE_NAME.format(name)}.value = {name}" for name in sorted(shared & parameters)]
    result = ast.parse("\n".join(code)).body
    for statement in result:
        for node in ast.walk(statement):
            ast.copy_location(node, program.body[0])
    return result
