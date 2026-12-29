# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Control flow that leaves a statement that runs in the Python interpreter.

A callback cannot return from the program, or leave a loop around it. Instead, the callback stores what to do in a
variable, and the program does it after the callback.
"""

import ast

from dace import dtypes
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.canonical import cpa

_RETURN, _BREAK, _CONTINUE = 1, 2, 3


def extract_exits(
    statement: ast.stmt, context, return_type: ast.expr | None = None
) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """
    Replaces ``return``, ``break`` and ``continue`` in a statement that cannot be compiled, such as ``try``.

    :param statement: The statement, which is not modified.
    :param context: The pipeline context, which creates unique names.
    :param return_type: The type annotation of the result of the function, if there is any.
    :return: A tuple of the statements that run in the interpreter, and the statements that the program runs after them.
    """
    code = astutils.copy_tree(statement)
    returns = [node for node in _statements_of(code) if isinstance(node, ast.Return)]
    is_tuple = bool(returns) and all(isinstance(node.value, ast.Tuple) for node in returns)
    is_tuple = is_tuple and len({len(node.value.elts) for node in returns}) == 1
    values = returns[0].value.elts if is_tuple else [node.value for node in returns if node.value is not None][:1]
    replacer = _ExitReplacer(context.fresh_name("__exit"), [context.fresh_name("__value") for _ in values], is_tuple)
    replaced = replacer.replace([code])
    if not replacer.used:
        return [statement], []

    exit_variable = _assign(replacer.exit_name, 0)
    exit_variable.annotation = ast.Constant(dtypes.int64)
    before = [exit_variable, *(_assign(name, 0) for name in replacer.values)]
    # Without a type hint, the values are Python objects, as only the interpreter knows their type
    for assignment, annotation in zip(before[1:], _value_types(return_type, returns, is_tuple)):
        assignment.annotation = annotation
    before.append(ast.While(ast.Constant(True), [*replaced, ast.Break()], []))

    result = [ast.Name(name, ast.Load()) for name in replacer.values]
    result = ast.Tuple(result, ast.Load()) if is_tuple else result[0] if result else None
    actions = {_RETURN: ast.Return(result), _BREAK: ast.Break(), _CONTINUE: ast.Continue()}
    if isinstance(statement, ast.Return):  # Always returns
        before = [each for each in replaced if isinstance(each, ast.Assign) and each.targets[0].id in replacer.values]
        after = [actions[_RETURN]]
    elif replacer.used == {_RETURN} and _always_returns([statement]):
        after = [actions[_RETURN]]
    else:
        after = [ast.If(_compare(replacer.exit_name, ast.Eq(), kind), [actions[kind]], []) for kind in replacer.used]
    for tree in (*before, *after):
        for node in ast.walk(tree):
            if not hasattr(node, "lineno"):
                ast.copy_location(node, statement)
    return before, after


def leaves_statement(statement: ast.stmt) -> bool:
    """Whether a compound statement can return from the function, or leave or continue a loop around it."""
    replacer = _ExitReplacer("", [], False)
    replacer.replace([astutils.copy_tree(statement)])
    return bool(replacer.used)


def _always_returns(body: list[ast.stmt]) -> bool:
    """
    Whether statements always return or raise an exception, so that the function does not return None after them. A
    ``with`` statement may not, as its context manager can suppress an exception.
    """
    for node in body:
        if isinstance(node, (ast.Return, ast.Raise)) or (isinstance(node, cpa.OpaqueStmt) and node.always_raises):
            return True
        if isinstance(node, cpa.NamedRegionStmt) and _always_returns(node.body):
            return True
        if isinstance(node, ast.If) and _always_returns(node.body) and _always_returns(node.orelse):
            return True
        if type(node).__name__ in ("Try", "TryStar"):
            completes = _always_returns(node.body) or _always_returns(node.orelse)
            if completes and all(_always_returns(handler.body) for handler in node.handlers):
                return True
            if _always_returns(node.finalbody):
                return True
        if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value:
            if not any(isinstance(child, ast.Break) for child in ast.walk(node)):
                return True
        if isinstance(node, (ast.For, ast.While, ast.Break, ast.Continue)):
            return False  # Later statements may not run, or run more than once
    return False


def _value_types(return_type: ast.expr | None, returns: list[ast.Return], is_tuple: bool) -> list[ast.expr]:
    """
    The type of each result of a statement that returns, from the type annotation of the function.

    :param return_type: The annotation, or None.
    :param returns: The ``return`` statements.
    :param is_tuple: Whether all of them return tuples of the same length.
    :return: The type annotation of each value, or an empty list if the type is not known. A type hint does not describe
             a result that is None on some paths.
    """
    if return_type is None or isinstance(return_type, ast.Constant) and return_type.value is None:
        return []
    values = [value for node in returns for value in (node.value.elts if is_tuple else [node.value])]
    if any(value is None or isinstance(value, ast.Constant) and value.value is None for value in values):
        return []
    if not is_tuple:
        return [] if any(isinstance(value, (ast.Tuple, ast.List)) for value in values) else [return_type]
    is_hinted_tuple = isinstance(return_type, ast.Tuple) and len(return_type.elts) == len(returns[0].value.elts)
    return list(return_type.elts) if is_hinted_tuple else []


def _statements_of(node: ast.stmt) -> list[ast.stmt]:
    """All statements in a statement, except for the contents of nested functions and classes."""
    result = [node]
    if isinstance(node, cpa.NamedRegionStmt):
        return result + [each for child in node.body for each in _statements_of(child)]
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
                result += _statements_of(child)
    return result


def _assign(name: str, value: ast.expr | int) -> ast.Assign:
    return ast.Assign([ast.Name(name, ast.Store())], ast.Constant(value) if isinstance(value, int) else value)


def _compare(name: str, operation: ast.cmpop, value: int) -> ast.Compare:
    return ast.Compare(ast.Name(name, ast.Load()), [operation], [ast.Constant(value)])


class _ExitReplacer(ast.NodeTransformer):
    """Stores where the control flow continues in a variable, and leaves the loop that surrounds the statement."""

    def __init__(self, exit_name: str, values: list[str], is_tuple: bool):
        """
        :param exit_name: The name of the variable.
        :param values: The names of the variables that store the result of the function.
        :param is_tuple: Whether the function returns a tuple with one element for each name.
        """
        self.exit_name = exit_name
        self.values = values
        self.is_tuple = is_tuple
        self.used: set[int] = set()
        self.loops = 0
        self.returns = 0

    def replace(self, body: list[ast.stmt]) -> list[ast.stmt]:
        result = []
        for statement in body:
            replacement = self.visit(statement)
            result.extend(replacement if isinstance(replacement, list) else [replacement])
        return result

    def _skip(self, node: ast.stmt) -> ast.stmt:
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = _skip

    def _exit(self, kind: int) -> list[ast.stmt]:
        self.used.add(kind)
        return [_assign(self.exit_name, kind), ast.Break()]

    def visit_Return(self, node: ast.Return) -> list[ast.stmt]:
        self.returns += 1
        values = node.value.elts if self.is_tuple else [node.value or ast.Constant(None)]
        return [*(_assign(name, value) for name, value in zip(self.values, values)), *self._exit(_RETURN)]

    def visit_Break(self, node: ast.Break) -> ast.stmt | list[ast.stmt]:
        return node if self.loops else self._exit(_BREAK)

    def visit_Continue(self, node: ast.Continue) -> ast.stmt | list[ast.stmt]:
        return node if self.loops else self._exit(_CONTINUE)

    def _visit_loop(self, node: ast.For | ast.While) -> list[ast.stmt]:
        returns = self.returns
        self.loops += 1
        node.body = self.replace(node.body)
        self.loops -= 1
        has_return = self.returns > returns
        node.orelse = self.replace(node.orelse)
        return [node, ast.If(_compare(self.exit_name, ast.NotEq(), 0), [ast.Break()], [])] if has_return else [node]

    visit_For = visit_While = visit_AsyncFor = _visit_loop

    def visit_NamedRegionStmt(self, node: cpa.NamedRegionStmt) -> ast.stmt:
        node.body = self.replace(node.body)  # Not visible to traversals
        return node
