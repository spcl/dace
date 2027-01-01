# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Conditions that a program checks before an operation, for exceptions of Python and NumPy that depend on run-time values.
"""

import ast

from dace import symbolic
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement


def raise_error(exception: str, message: str, statement: ast.stmt, state: LoweringState) -> None:
    """
    Raises a built-in exception.

    :param exception: The name of the class.
    :param message: The message, which can be a formatted string that uses sizes and scalars (``f"..."``).
    :param statement: The statement of the program that raises the exception.
    :param state: The lowering state.
    """
    _raise_if(None, exception, message, statement, state)


def raise_if(condition: str, exception: str, message: str, statement: ast.stmt, state: LoweringState) -> None:
    """
    Raises a built-in exception if a condition is true when the program runs.

    :param condition: An expression that uses names of the program and symbols. See :func:`raise_error` for the others.
    """
    _raise_if(condition, exception, message, statement, state)


def check(condition: str, exception: str, message: str, statement: ast.stmt, state: LoweringState) -> None:
    """
    Raises a built-in exception if a condition is true when the program runs, in the strict Python mode
    (``frontend.strict_python``). Without it, the program does not check the condition: such a check is a branch that
    leaves the program, which prevents loops from being parallelized.

    See :func:`raise_if` for the parameters.
    """
    if Config.get_bool("frontend", "strict_python"):
        _raise_if(condition, exception, message, statement, state)


def _raise_if(condition: str | None, exception: str, message: str, statement: ast.stmt, state: LoweringState) -> None:
    code = ast.parse(f"raise {exception}({message!r})").body[0]
    result = cpa.OpaqueStmt(code, f"[runtime-check] {message}", {exception}, set())
    if condition is not None:
        result = ast.If(test=ast.parse(condition, mode="eval").body, body=[result], orelse=[])
    for node in (*ast.walk(code), *ast.walk(result)):
        ast.copy_location(node, statement)
    lower_statement(ast.fix_missing_locations(result), state)


def check_broadcast(
    size: symbolic.SymbolicType, target: symbolic.SymbolicType, statement: ast.stmt, state: LoweringState
) -> None:
    """
    Raises the exception of NumPy when the program runs, if a dimension of an operand has neither the size of the result
    nor size 1. The program only checks this in the strict Python mode.
    """
    code, expected = (f"({astutils.unparse(astutils.symbolic_ast(each)).strip()})" for each in (size, target))
    message = f"operands could not be broadcast together: a dimension has size {size} instead of {target}"
    check(f"{code} != {expected} and {code} != 1", "ValueError", message, statement, state)
