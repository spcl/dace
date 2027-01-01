# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared errors and helpers for the next-generation Python frontend."""

import ast
from typing import Any

import sympy

from dace import symbolic
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.preprocessing import ModuloConverter


class FrontendError(Exception):
    """Base class for next-generation frontend errors."""

    def __init__(self, message: str, filename: str | None = None, node: ast.AST | None = None):
        self.filename = filename
        self.node = node
        location = ""
        if node is not None and hasattr(node, "lineno"):
            location = f' (in File "{filename or "<unknown>"}", line {node.lineno})'
        super().__init__(message + location)


class UnsupportedFeatureError(FrontendError):
    """
    Raised when a program uses a Python feature that the frontend does not support.

    :param category: Short name of the reason (e.g. ``memlet-parse``, ``join-merge``), which becomes a prefix of the
        reason of the resulting callback. If None, the code that catches the error chooses one.
    """

    def __init__(
        self, message: str, filename: str | None = None, node: ast.AST | None = None, category: str | None = None
    ):
        super().__init__(message, filename, node)
        self.category = category


class CallerVisibleError(DaceSyntaxError):
    """
    Raised for a statement that changes an argument in a way that the calling program would not see if a callback called
    the function, such as a new shape. Only the interpreter can run the entire program.
    """


class RuntimeSizeError(DaceSyntaxError):
    """
    Raised for a return value whose size is only known while the program runs.

    :param symbolic_arguments: Integer arguments that the size may depend on. If they are symbols instead of containers,
        the caller can compute the size (see :func:`~dace.frontend.python.nextgen.build_schedule_tree`).
    """

    def __init__(self, message: str, node: ast.AST, symbolic_arguments: frozenset[str]):
        super().__init__(None, node, message)
        self.symbolic_arguments = symbolic_arguments


class CanonicalViolationError(FrontendError):
    """Raised when canonicalization creates statements that are not canonical, which is a bug in the frontend."""

    pass


class TreeVerificationError(FrontendError):
    """Raised when lowering creates an invalid schedule tree, which is a bug in the frontend."""

    pass


def sdfg_expression(node: ast.expr) -> str:
    """Converts a Python expression to code for an SDFG, where ``%`` is the C operator and Python's is ``PyMod``."""
    text = astutils.unparse(node).strip()
    return astutils.unparse(ModuloConverter().visit(astutils.copy_tree(node))).strip() if "%" in text else text


def symbolic_expression(node: ast.expr) -> sympy.Basic:
    """Parse a Python expression to a symbolic one (see :func:`sdfg_expression`)."""
    return symbolic.pystr_to_symbolic(sdfg_expression(node))


#: Modules that define functions of the replacement registry, and the prefixes of the names in the registry
_QUALNAME_MODULE_REWRITES = {
    "dace.frontend.python.wrappers.": "dace.",
    "dace.frontend.operations.": "dace.",
}


def normalize_qualname(name: str | None) -> str | None:
    """
    Converts a qualified name to the form that :class:`~dace.frontend.common.op_repository.Replacements` uses.

    :param name: A qualified name, or None.
    :return: The name in the registry, or the unchanged name if it is not in a known module.
    """
    if name is None:
        return None
    for prefix, replacement in _QUALNAME_MODULE_REWRITES.items():
        if name.startswith(prefix):
            return replacement + name[len(prefix) :]
    return name


def registry_argument_value(value: Any) -> Any:
    """
    Converts symbolic expressions without symbols to Python numbers, which the replacement registry expects.

    Compile-time arithmetic such as ``order + 1`` creates such expressions.

    :param value: A compile-time value.
    :return: The number, or the unchanged value if it is something else.
    """
    if not isinstance(value, sympy.Basic) or value.free_symbols:
        return value
    try:
        if isinstance(value, sympy.logic.boolalg.BooleanAtom):
            return bool(value)
        if value.is_integer:
            return int(value)
        if value.is_real:
            return float(value)
        if value.is_complex:
            return complex(value)
    except (TypeError, ValueError, AttributeError):
        return value
    return value
