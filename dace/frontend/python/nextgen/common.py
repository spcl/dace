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


#: Data-descriptor attributes (``A.T``, ``A.real``, ...) whose replacement-
#: registry ATTRIBUTE-family entries (``Replacements.get_attribute`` /
#: ``get_attribute_descriptor_inference``, see
#: ``dace.frontend.common.op_repository``) the next-generation frontend has
#: dedicated lowering for (``lowering.dispatch.resolve_attribute_data``).
#:
#: Shared between ``semantics.inference`` and ``lowering.dispatch`` so the two
#: stay in lockstep: inference must only report a ``'data'`` result for an
#: attribute name in this set, because dispatch is only guaranteed to handle
#: those names before an expression reaches the generic elementwise
#: computation mechanism. A registry attribute with inference support but no
#: matching lowering path would otherwise be typed successfully and then have
#: its (unresolved) attribute access substituted verbatim into generated
#: tasklet code instead of degrading cleanly to a callback.
SUPPORTED_DATA_ATTRIBUTES = frozenset({"T", "real", "imag", "flat"})


def supported_data_attribute(attr_name: str) -> bool:
    """
    Whether an attribute read on a data container has a lowering path, i.e.
    whether inference may report a ``'data'`` result for it (see
    :data:`SUPPORTED_DATA_ATTRIBUTES` for what rides on that agreement).

    Beyond the fixed set, a registered attribute qualifies when its
    implementation is marked PROGRAM-DEPENDENT
    (``op_repository.is_program_dependent``): those take the deferred
    :class:`~...treenodes.ReplacementCallNode` path in
    ``lowering.dispatch._materialize_attribute_replacement`` unconditionally,
    so the lowering path they need exists by construction and the library
    registering them needs no change here (``ParameterArray.grad`` is the
    motivating case).

    The question is asked by NAME, ahead of resolving what the base is: a name
    that gets this far but whose descriptor class has no registry entry
    (``.grad`` on a plain ``Array``) is turned down by the class-keyed lookup
    downstream and degrades to a callback, exactly as an unregistered
    attribute does.
    """
    if attr_name in SUPPORTED_DATA_ATTRIBUTES:
        return True
    from dace.frontend.common import op_repository as oprepo  # Deferred: registry population needs replacements

    return attr_name in oprepo.Replacements.program_dependent_attributes()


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

    Single shared normalization point for the next-generation frontend: every
    site that turns a callee expression into a qualified name
    (:meth:`~dace.frontend.python.nextgen.semantics.inference.InferenceService.resolve_callee`
    is the only one) should route through this function, rather than each
    downstream consumer (descriptor inference, call-lowering dispatch)
    hand-rolling its own retry against a
    ``getattr(call.func, 'qualname', None) or astutils.rname(call.func)``
    fallback for the same ``_QUALNAME_MODULE_REWRITES``-shaped mismatch.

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

    Inference evaluates compile-time arithmetic symbolically, so an argument
    the user wrote as a constant expression over closure values
    (``numpy.power(x, nord + 1)``) reaches the registry as a *sympy* number
    rather than a Python one. The registry's helpers type an argument either
    as a Python/NumPy number or as a symbolic expression -- and a sympy
    number is neither, since ``dace.symbolic.issymbolic`` is False for it
    (nothing in it is free) while it still registers as a ``numbers.Number``.
    It therefore takes the plain-number path in
    ``replacements.operators.result_type`` and
    ``replacements.ufunc._sample_operand_value``, where NumPy evaluates it
    into an object-dtype result that has no typeclass, failing descriptor
    inference and the trial expansion -- and the call degrades to a callback.
    The Python number handed over instead is exactly what the classic
    frontend passes for the same source expression.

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
