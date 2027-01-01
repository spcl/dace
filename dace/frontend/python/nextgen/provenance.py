# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds the source code that generated names stand for, to use it in messages.

Canonicalization assigns subexpressions to temporaries: ``return A[A > 15]`` becomes
``__anf0 = A > 15; __anf1 = A[__anf0]; return __anf1``. This module records the expression of each temporary, and
replaces temporaries recursively to obtain the original expression.

The expressions are stored on the AST nodes, because the names of temporaries are only unique within a function. For
messages about containers, :attr:`ProgramContext.expression_sources` contains the expressions by name.
"""

import ast
from collections.abc import Mapping, MutableMapping

from dace.frontend.python import astutils

#: Attribute that stores the expression of a temporary, on its ``Name`` nodes including the assignment target
EXPRESSION_SOURCE_ATTRIBUTE = "dace_expression_source"

#: Maximum depth of nested temporaries in a description, which limits its length
_MAX_RESOLUTION_DEPTH = 16

#: Maximum number of characters of a described statement.
_MAX_DESCRIPTION = 120


def record_expression_source(expression: ast.expr, *nodes: ast.AST) -> ast.expr:
    """
    Records the expression that a generated temporary replaces.

    :param expression: The expression.
    :param nodes: The nodes that refer to the temporary.
    :return: The copy of the expression that is stored on the nodes. Later changes to the expression do not affect it.
    """
    snapshot = astutils.copy_tree(expression)
    for node in nodes:
        setattr(node, EXPRESSION_SOURCE_ATTRIBUTE, snapshot)
    return snapshot


def adopt_statement_source(statement: ast.stmt, sources: MutableMapping[str, ast.AST]) -> None:
    """
    Copies the recorded expression of a statement to a dictionary, for messages about containers.

    This runs when the statement is lowered, so that the entries refer to the function that is currently lowered.

    :param statement: The canonical statement.
    :param sources: The dictionary to update, usually :attr:`ProgramContext.expression_sources`.
    """
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return
    target = statement.targets[0]
    recorded = getattr(target, EXPRESSION_SOURCE_ATTRIBUTE, None)
    if recorded is not None and isinstance(target, ast.Name):
        sources[target.id] = recorded


def describe_expression(value: ast.AST | str, sources: Mapping[str, ast.AST] | None = None) -> str:
    """
    Returns the source code of an expression or container, in which generated temporaries are replaced.

    :param value: An expression, or the name of a container.
    :param sources: Recorded expressions by generated name, usually :attr:`ProgramContext.expression_sources`.
    :return: The source code, or the unchanged expression or name if nothing was recorded.
    """
    recorded = sources or {}
    if isinstance(value, str):
        node = recorded.get(value)
        if node is None:
            return value
    else:
        node = value
    resolved = _Substituter(recorded, _MAX_RESOLUTION_DEPTH).visit(astutils.copy_tree(node))
    try:
        # ``astutils.unparse`` adds parentheses around every operator, which is harder to read
        return ast.unparse(resolved).strip()
    except Exception:
        return astutils.unparse(resolved).strip()


def describe_statement(statement: ast.stmt, sources: Mapping[str, ast.AST] | None = None) -> str:
    """
    Renders the part of a statement that identifies it as source text (see :func:`describe_expression`): the value of
    an assignment or a call, or the first line of a compound statement.

    :param statement: The statement.
    :param sources: Recorded expression sources by generated name.
    :return: Single-line source text, which is shortened if it is long.
    """
    if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)) and statement.value is not None:
        text = describe_expression(statement.value, sources)
    else:
        text = describe_expression(statement, sources)
    lines = text.splitlines()
    text = " ".join(line.strip() for line in lines) if isinstance(statement, ast.Expr) else lines[0]
    return text if len(text) <= _MAX_DESCRIPTION else f"{text[: _MAX_DESCRIPTION - 3]}..."


class _Substituter(ast.NodeTransformer):
    """Replaces generated temporaries by their expressions, and objects that preprocessing embedded by their names."""

    def __init__(self, sources: Mapping[str, ast.AST], depth: int):
        self.sources = sources
        self.depth = depth

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if self.depth <= 0:
            return node
        recorded = getattr(node, EXPRESSION_SOURCE_ATTRIBUTE, None)
        if recorded is None:
            recorded = self.sources.get(node.id)
        if recorded is None:
            # Preprocessing replaces the name of a function that runs in Python (``np.median`` by ``numpy_median``)
            recorded = getattr(node, "oldnode", None)
        if recorded is None:
            return node
        return _Substituter(self.sources, self.depth - 1).visit(astutils.copy_tree(recorded))

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if hasattr(node, "described_as"):  # Added by the frontend, such as the check of a returned value
            return self.visit(astutils.copy_tree(node.described_as))
        # Preprocessing replaces values that can change by calls that read them
        if getattr(node.func, "rebound_value", None) is not None:
            return astutils.copy_tree(node.func.rebound_value)
        return self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, (bool, int, float, complex, str, bytes, type(None))):
            return node  # Literal
        # For embedded objects, ``qualname`` is the source code, which is the whole call for functions (``f(A)``). The
        # name of the object itself is less useful, as it may not appear in the program.
        qualname = getattr(node, "qualname", None)
        candidates = [qualname.split("(", 1)[0]] if isinstance(qualname, str) else []
        candidates += [getattr(node.value, "__name__", None), getattr(node.value, "name", None)]
        for candidate in candidates:
            if isinstance(candidate, str) and all(part.isidentifier() for part in candidate.split(".")):
                return ast.copy_location(ast.Name(id=candidate, ctx=ast.Load()), node)
        return node
