# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Shared errors and helpers for the next-generation Python frontend.
"""

import ast
from typing import Any

import sympy

from dace import symbolic
from dace.frontend.python import astutils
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
    Raised when a program uses a Python feature the frontend does not support
    yet.

    :param category: Stable kebab-case gap category (e.g. ``memlet-parse``,
        ``join-merge``) used for callback provenance: when the error falls back
        to a Python callback, the category is rendered as a ``[category]``
        prefix on the callback reason. ``None`` lets the catch site supply its
        own default.
    """

    def __init__(
        self, message: str, filename: str | None = None, node: ast.AST | None = None, category: str | None = None
    ):
        super().__init__(message, filename, node)
        self.category = category


class CanonicalViolationError(FrontendError):
    """
    Raised when the output of the canonicalization stage violates the Canonical
    Python AST (CPA) contract. This always indicates a frontend bug, not a user
    error: canonicalization is total and must either produce canonical nodes or
    explicit ``OpaqueStmt`` markers.
    """

    pass


class TreeVerificationError(FrontendError):
    """
    Raised when a produced schedule tree violates the frontend-legal node
    contract (e.g., leftover ``StatementNode``, dangling container references).
    This always indicates a frontend bug, not a user error.
    """

    pass


def sdfg_expression(node: ast.expr) -> str:
    """
    Render a Python expression as source text with the semantics an SDFG gives it: a ``%`` in an SDFG is C's truncating
    modulo, Python's is spelled ``PyMod``.
    """
    text = astutils.unparse(node).strip()
    return astutils.unparse(ModuloConverter().visit(astutils.copy_tree(node))).strip() if "%" in text else text


def symbolic_expression(node: ast.expr) -> sympy.Basic:
    """Parse a Python expression to a symbolic one (see :func:`sdfg_expression`)."""
    return symbolic.pystr_to_symbolic(sdfg_expression(node))


#: Real module paths under which a registry-facing name is actually defined,
#: rewritten to the shorter form used as replacement-registry keys (e.g. a
#: callee resolved to its real module ``dace.frontend.python.wrappers.ndarray``
#: normalizes to the registry key ``dace.ndarray``). Keyed by the real-module
#: prefix (with a trailing dot) so a longest-match-first scan isn't needed --
#: entries currently don't nest.
_QUALNAME_MODULE_REWRITES = {
    "dace.frontend.python.wrappers.": "dace.",
    "dace.frontend.operations.": "dace.",
}


def normalize_qualname(name: str | None) -> str | None:
    """
    Collapse a resolved qualified name to the registry-facing form used as
    keys in :class:`~dace.frontend.common.op_repository.Replacements`.

    :param name: A qualified name, or None.
    :return: ``name`` rewritten to its registry-facing form (unchanged if it
             does not start with a known real-module prefix), or None if
             ``name`` is None.
    """
    if name is None:
        return None
    for prefix, replacement in _QUALNAME_MODULE_REWRITES.items():
        if name.startswith(prefix):
            return replacement + name[len(prefix) :]
    return name


def registry_argument_value(value: Any) -> Any:
    """
    A compile-time argument value in the form the replacement registry
    expects, converting a symbol-free symbolic expression to the equivalent
    Python number.

    Compile-time arithmetic is evaluated symbolically, so a constant expression over closure values, such as
    ``order + 1``, is a sympy number. The replacements only distinguish Python numbers and symbolic expressions.

    Symbolic expressions with free symbols (real shape/bound quantities) pass
    through untouched: those the registry does handle.

    :param value: A compile-time value from the ``'constant'``/``'symbolic'``
                  value domains.
    :return: ``value``, or its Python-number equivalent.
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


def interpreter_callable(function: Any) -> Any:
    """
    The callable to bind for a preprocessing-detected callback.

    Preprocessing hands frontends a *flattened* wrapper: keyword arguments and
    Python literal structures are unpacked into a flat positional list, because
    the stable frontend marshals callback arguments one at a time across the C
    ABI. This frontend does not -- it outlines the original call SOURCE and runs
    it in the interpreter, keywords and all -- so the flattened wrapper, whose
    signature is ``(*all_args)``, rejects exactly the calls it is given
    (``cb_func() got an unexpected keyword argument 'd'``). Worse, that
    TypeError is raised inside the callback, where it cannot cross back.

    ``__dace_unflattened__`` is the same function without the argument
    repacking (async wrapping preserved, which is about awaiting the result
    rather than argument shape). Absent for callbacks that needed no
    flattening, where the wrapper already IS the original.
    """
    return getattr(function, "__dace_unflattened__", function)
