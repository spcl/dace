# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Inlining of generator functions.

A loop over a generator runs the code of the generator, and the body of the loop wherever the generator yields a value.
This is what the inlined code does, so that it can be lowered like any other code. This happens before the global names
of the program are resolved: names that the generator defines, and global names that it uses, get unique names.
"""

import ast
import inspect
import types
from collections.abc import Collection
from typing import Any

from dace.frontend.python import astutils, iterators
from dace.frontend.python.nextgen.canonical.cpa import exits_loop

#: Statements that an inlined generator can contain
_STATEMENTS = (
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Expr,
    ast.For,
    ast.While,
    ast.If,
    ast.Break,
    ast.Continue,
    ast.Pass,
)

#: Functions that an inlined generator can call, in addition to functions of these modules
_FUNCTIONS = (range, enumerate, zip, reversed, len, abs, min, max, int, float, bool)
_MODULES = ("numpy", "math", "dace")

#: The number of times that the body of a loop may be duplicated
_MAX_YIELDS = 4


class GeneratorInliner(ast.NodeTransformer):
    """Replaces loops over generators by the code of the generator."""

    def __init__(self, global_vars: dict[str, Any], modules: dict[str, str], argument_names: Collection[str] = ()):
        """
        :param global_vars: The global names of the program. Names that generators use are added to it.
        :param modules: A mapping from the names of modules in the program to their real names, which is extended too.
        :param argument_names: The parameters of the program whose value is only known when it runs. Others, such as
                               ``self``, are among the global names.
        """
        self.argument_names = argument_names
        self.global_vars = global_vars
        self.modules = modules
        self.count = 0
        self.active: list[Any] = []  #: The functions that are currently inlined, which may call themselves
        self.local_names: set[str] = set()
        self.assigned_names: set[str] = set()

    def visit_Module(self, node: ast.Module) -> ast.Module:
        names = [child for child in ast.walk(node) if isinstance(child, ast.Name)]
        self.assigned_names = {name.id for name in names if not isinstance(name.ctx, ast.Load)}
        self.local_names = self.assigned_names | {child.arg for child in ast.walk(node) if isinstance(child, ast.arg)}
        return self.generic_visit(node)

    def visit_For(self, node: ast.For) -> ast.For | list[ast.stmt]:
        self.generic_visit(node)
        function, instance, arguments = self._resolve(node.iter)
        if not inspect.isgeneratorfunction(function) or function in self.active or node.orelse:
            return node
        try:
            tree = astutils.function_to_ast(function)[0].body[0]
            bound = inspect.signature(function).bind(*arguments[0], **arguments[1])
        except (OSError, TypeError):  # No source code, or invalid arguments
            return node
        bound.apply_defaults()
        values = [value for value in bound.arguments.values() if value is not instance]
        if not all(value is None or isinstance(value, (ast.AST, bool, int, float, complex)) for value in values):
            return node  # A default value that is not a constant
        if not self._can_inline(function, tree, node):
            return node

        prefix = f"__generator{self.count}_"
        global_names = self._define_globals(function, prefix)
        if global_names is None:
            return node
        self.count += 1
        names = {name: ast.Name(prefix + name) for name in function.__code__.co_varnames}
        names.update({name: ast.Name(new_name) for name, new_name in global_names.items()})
        body: list[ast.stmt] = []
        # Python evaluates the arguments in the order of the call
        order = {id(value): index for index, value in enumerate((*arguments[0], *arguments[1].values()))}
        for name, value in sorted(bound.arguments.items(), key=lambda item: order.get(id(item[1]), -1)):
            if value is not None and value is instance:
                names[name] = node.iter.func.value if isinstance(node.iter, ast.Call) else node.iter
            else:
                value = value if isinstance(value, ast.AST) else ast.Constant(value)
                body.append(ast.Assign(targets=[ast.Name(prefix + name, ast.Store())], value=value))
        replace_names = astutils.ASTFindReplace(names)
        tree.body = [replace_names.visit(statement) for statement in tree.body]
        body += _YieldReplacer(node).replace(tree.body)
        for statement in body:
            for child in ast.walk(statement):
                ast.copy_location(child, node)
        self.active.append(function)
        result = [each for statement in body for each in _as_list(self.visit(statement))]
        self.active.pop()
        return result

    def _resolve(self, node: ast.expr) -> tuple[Any, Any, tuple[list[Any], dict[str, Any]]]:
        """Finds the function that creates an iterator, the object that it is a method of, and its arguments."""
        positional: list[Any] = []
        keywords: dict[str, Any] = {}
        try:
            if isinstance(node, ast.Call):
                function = self._closure_value(node.func)
                positional, keywords = list(node.args), {keyword.arg: keyword.value for keyword in node.keywords}
            else:
                value = self._closure_value(node)
                function = types.MethodType(type(value).__iter__, value)
        except Exception:  # Not known before the program runs, or not an iterable object
            return None, None, ([], {})
        if any(isinstance(argument, ast.Starred) for argument in positional) or None in keywords:
            return None, None, ([], {})
        if isinstance(function, types.MethodType):
            return function.__func__, function.__self__, ([function.__self__, *positional], keywords)
        return function, None, (positional, keywords)

    def _closure_value(self, node: ast.expr) -> Any:
        """
        The object that a name or an attribute refers to. Other expressions, such as the call in ``f().items()``, must
        not be evaluated here, as the program evaluates them when it runs.

        :raises NameError: If the object is only known when the program runs.
        """
        root = node
        while isinstance(root, ast.Attribute):
            root = root.value
        value = iterators.closure_value(node, self.global_vars)
        is_variable = isinstance(root, ast.Name) and root.id in self.assigned_names.union(self.argument_names)
        if value is iterators.UNRESOLVED or is_variable:
            raise NameError(ast.unparse(node))
        return value

    def _can_inline(self, function: Any, tree: ast.FunctionDef, loop: ast.For) -> bool:
        """Whether the code of a generator can be lowered, and has the same meaning if it is inlined."""
        nodes = [node for statement in tree.body for node in ast.walk(statement)]
        yields = [node for node in nodes if isinstance(node, (ast.Yield, ast.YieldFrom))]
        yield_statements = [node for node in nodes if isinstance(node, ast.Expr) and node.value in yields]
        if tree.decorator_list or not 0 < len(yields) <= _MAX_YIELDS or len(yield_statements) != len(yields):
            return False
        if not all(isinstance(node, _STATEMENTS) for node in nodes if isinstance(node, ast.stmt)):
            return False
        if any(isinstance(node, ast.YieldFrom) for node in yields):
            return False
        if tree.args.vararg is not None or tree.args.kwarg is not None:
            return False
        for call in (node for node in nodes if isinstance(node, ast.Call)):
            try:
                callee = astutils.evalnode(call.func, function.__globals__)
            except Exception:
                return False
            module = inspect.getmodule(callee)
            if callee not in _FUNCTIONS and (module is None or module.__name__.split(".")[0] not in _MODULES):
                return False
        return not exits_loop(loop.body) or _yields_at_end_of_loop(tree.body, len(yields))

    def _define_globals(self, function: Any, prefix: str) -> dict[str, str] | None:
        """
        Makes the global names that a function uses available to the program.

        :return: The names that they have in the program, or None if the program cannot refer to a global value.
        """
        cells = zip(function.__code__.co_freevars, function.__closure__ or ())
        values = {**function.__globals__, **{name: cell.cell_contents for name, cell in cells}}
        result: dict[str, str] = {}
        for name in (*function.__code__.co_names, *function.__code__.co_freevars):
            if name not in values:
                continue  # A built-in function, or the name of an attribute
            value = values[name]
            if name not in self.local_names and self.global_vars.get(name) is value:
                result[name] = name
            elif isinstance(value, types.ModuleType):
                result[name] = prefix + name
                self.global_vars[prefix + name] = value
                self.modules[prefix + name] = value.__name__
            else:
                return None
        return result


class _YieldReplacer(ast.NodeTransformer):
    """Replaces the statements that yield a value by the body of a loop."""

    def __init__(self, loop: ast.For):
        self.loop = loop

    def replace(self, body: list[ast.stmt]) -> list[ast.stmt]:
        return [each for statement in body for each in _as_list(self.visit(statement))]

    def visit_Expr(self, node: ast.Expr) -> ast.Expr | list[ast.stmt]:
        if not isinstance(node.value, ast.Yield):
            return node
        value = node.value.value or ast.Constant(None)
        assignment = ast.Assign(targets=[astutils.copy_tree(self.loop.target)], value=value)
        return [assignment, *(astutils.copy_tree(statement) for statement in self.loop.body)]


def _as_list(statements: ast.stmt | list[ast.stmt]) -> list[ast.stmt]:
    return statements if isinstance(statements, list) else [statements]


def _yields_at_end_of_loop(body: list[ast.stmt], yields: int) -> bool:
    """
    Whether ``break`` and ``continue`` have the same meaning in the loop of the generator, i.e., nothing runs between
    yielding a value and the next iteration, or after the loop.
    """
    if yields != 1 or not isinstance(body[-1], (ast.For, ast.While)) or body[-1].orelse:
        return False
    last = body[-1].body[-1]
    while isinstance(last, ast.If) and not last.orelse:
        last = last.body[-1]
    return isinstance(last, ast.Expr) and isinstance(last.value, ast.Yield)
