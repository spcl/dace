# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import builtins
import collections.abc
import contextlib
import math
import pickle
import re
import threading
import types
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import cache, lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    Union,
)

import numpy
import packaging.version as packaging_version
import sympy
import sympy.abc
import sympy.printing.str

from dace import dtypes

DEFAULT_SYMBOL_TYPE = dtypes.int32


class _ScalarSymbolDTypes(collections.abc.Mapping):
    """
    A read-only view of a mapping from symbol names to dtypes that only contains the concrete scalar dtypes (see
    ``_SymbolDTypeContext._is_scalar_symbol_dtype``). The filter is applied on lookup, so creating the view does not
    copy the mapping, which must not change while the view is in use.
    """

    __slots__ = ("_authority",)

    def __init__(self, authority: Mapping[str, "dtypes.typeclass"]) -> None:
        self._authority = authority

    def __getitem__(self, name: str) -> "dtypes.typeclass":
        dtype = self._authority[name]
        if not _SymbolDTypeContext._is_scalar_symbol_dtype(dtype):
            raise KeyError(name)
        return dtype

    def __iter__(self) -> Iterator[str]:
        return (n for n, dt in self._authority.items() if _SymbolDTypeContext._is_scalar_symbol_dtype(dt))

    def __len__(self) -> int:
        return sum(1 for _ in self)


class _SymbolDTypeContext(threading.local):
    def __init__(self):

        # The lowest level in the stack is reserved for "no stack active".
        self.ctx_stack: list[Mapping[str, dtypes.typeclass]] = [types.MappingProxyType({})]

    def push(self, authority: Mapping[str, "dtypes.typeclass"]) -> Mapping[str, "dtypes.typeclass"]:
        """
        Adds a new level of authoritative dtype to the context. Only concrete scalar dtypes are considered.

        :param authority: Mapping from symbol name to its authoritative dtype, which must not change while this
                          level is active.
        """
        self.ctx_stack.append(_ScalarSymbolDTypes(authority))
        return self.ctx_stack[-1]

    def pop(self) -> "_SymbolDTypeContext":
        """Remove the current active level of authoritative dtype."""
        if len(self.ctx_stack) == 1:
            raise IndexError("Tried to `pop()` from an empty symbol type stack.")
        self.ctx_stack.pop()
        return self

    def get(self) -> Mapping[str, "dtypes.typeclass"]:
        """Get the current active set of authoritative dtype."""
        if len(self.ctx_stack) == 0:
            raise IndexError("Symbol type stack is empty.")
        return self.ctx_stack[-1]

    @staticmethod
    def _is_scalar_symbol_dtype(dtype: "dtypes.typeclass") -> bool:
        """
        Whether a dtype is a concrete scalar that can override a symbol's serialized
        dtype: a plain :class:`~dace.dtypes.typeclass` with a real numpy scalar type.
        Subclasses such as ``pointer``/``callback``/``vector`` are excluded even
        though their ``.type`` may be a numpy scalar (a pointer's is its target's),
        as is the typeless ``void`` of an untyped dynamic map-range connector.
        """
        return type(dtype) is dtypes.typeclass and dtype.type is not None


# Authoritative dtype of the symbols an enclosing scope declares while an SDFG
# element is being serialized (name -> typeclass). ``DaceSympySerializer._print_Symbol``
# consults this so a scoped symbol's emitted dtype is a deterministic function of the
# SDFG scope rather than of the symbol instance's own dtype, which SymPy's expression
# cache can leave stale (it conflates same-named symbols of different dtypes). The map
# only ever *overrides*: a name it does not declare keeps the symbol's own dtype, so a
# bare ``serialize_symbolic`` call (empty map) behaves exactly as before.
_SERIALIZATION_SYMBOL_DTYPES = _SymbolDTypeContext()


@contextlib.contextmanager
def serialization_symbol_dtypes(authority: dict[str, "dtypes.typeclass"]):
    """
    Temporarily override, while serializing symbolic expressions, the dtype used for
    each scope-declared symbol, restoring the previous mapping on exit. Only concrete
    scalar dtypes are kept; any other (e.g. a ``void`` dynamic-connector type) is left
    out so that symbol keeps its own dtype.

    :param authority: Mapping from symbol name to its authoritative dtype.
    """
    _SERIALIZATION_SYMBOL_DTYPES.push(authority)
    try:
        yield
    finally:
        _SERIALIZATION_SYMBOL_DTYPES.pop()


_NAME_TOKENS = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
_SERIALIZED_SYMBOL_PREFIX = "__DACE_SERIALIZED_SYMBOL_"
_SERIALIZED_UNDEFINED_SYMBOL = "__DACE_SERIALIZED_UNDEFINED_SYMBOL"
_SERIALIZED_SYMBOL = re.compile(r"\$(?P<name>[a-zA-Z_][a-zA-Z_0-9]*)")
_SERIALIZED_TYPED_CONSTANT_VALUE = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|\d+"
_SERIALIZED_TYPED_CONSTANT_SUFFIX = r"|".join(
    sorted((re.escape(suffix) for suffix in dtypes.LITERAL_SUFFIX_TO_TYPECLASS), key=len, reverse=True)
)
_SERIALIZED_TYPED_CONSTANT = re.compile(
    rf"(?<![A-Za-z0-9_\.])(?P<value>{_SERIALIZED_TYPED_CONSTANT_VALUE})(?P<suffix>{_SERIALIZED_TYPED_CONSTANT_SUFFIX})\b"
)
_SERIALIZED_COMPLEX_FLOAT = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_SERIALIZED_TYPED_COMPLEX_CONSTANT = re.compile(
    rf"\(\s*(?:(?P<re>{_SERIALIZED_COMPLEX_FLOAT})\s*(?P<op>[+-])\s*)?"
    rf"(?P<im>{_SERIALIZED_COMPLEX_FLOAT})j\s*\)(?P<csuffix>c64|c128)\b"
)
# Tokens in a Python expression string that require AST-based rewriting before
# being handed to SymPy (boolean ops, comparisons, bitwise ops, attribute/subscript, etc.).
# The ``.`` matches attribute access only (not a numeric decimal point): routing a float
# literal through ``ast.parse`` would round a near-max value like HUGE up to ``inf``.
_NEEDS_AST_REWRITE = re.compile(
    r"\bnot\b|\band\b|\bor\b|\bNone\b|==|!=|\bis\b|\bif\b|[&]|[|]|[\^]|[~]|[<<]|[>>]|[//]|%|\.(?![0-9])|[\[]|[\]]"
)


def _is_sympy_number(expr) -> bool:
    return bool(getattr(expr, "is_Number", False) or getattr(expr, "is_number", False))


# NOTE: Up to (including) version 1.8, sympy.abc._clash is a dictionary of the
# form {'N': sympy.abc.N, 'I': sympy.abc.I, 'pi': sympy.abc.pi}
# Since version 1.9, the values of this dictionary are None. In the dictionary
# below, we recreate it to be as in versions < 1.9.
_sympy_clash = {k: v or getattr(sympy.abc, k) for k, v in sympy.abc._clash.items()}

# SymPy 1.13 changes the behavior of `==` such that floats with different precisions
# are always different.
# For DaCe, mostly the comparison of value (ignoring precision) is relevant which
# can be done with `equal_valued`. However, `equal_valued` was only introduced in
# SymPy 1.12, so we fall back to `==` in that case (which ignores precision in those versions).
# For convenience, we provide this functionality in our own SymPy layer.
if packaging_version.Version(sympy.__version__) < packaging_version.Version("1.12"):

    def equal_valued(x, y):
        return x == y
else:
    equal_valued = sympy.core.numbers.equal_valued


class symbol(sympy.Symbol):
    """Defines a symbolic variable. Extends SymPy symbols with DaCe-related
    information."""

    s_currentsymbol = 0

    def __new__(cls, name=None, dtype=None, **assumptions):
        if dtype is None:
            dtype = DEFAULT_SYMBOL_TYPE
        if name is None:
            # Set name dynamically
            name = "sym_" + str(symbol.s_currentsymbol)
            symbol.s_currentsymbol += 1
        elif name.startswith("__DACE"):
            raise NameError("Symbols cannot start with __DACE")
        elif not dtypes.validate_name(name):
            raise NameError(f'Invalid symbol name "{name}"')

        if not isinstance(dtype, dtypes.typeclass):
            raise TypeError(f"dtype must be a DaCe type, got {str(dtype)}")

        dkeys = [k for k, v in dtypes.dtype_to_typeclass().items() if v == dtype]
        is_integer = [issubclass(k, int) or issubclass(k, numpy.integer) for k in dkeys]

        # Don't pass `commutative` explicitly (SymPy defaults it to True anyway): keeping it out
        # of `_assumptions_orig` avoids srepr/serialization order mismatches across build paths.
        assumptions = {k: v for k, v in assumptions.items() if k != "commutative"}
        if "integer" not in assumptions and numpy.any(is_integer):
            assumptions["integer"] = True
        # Using __xnew__ as the regular __new__ is cached, which leads
        # to modifying different references of symbols with the same name.
        self = sympy.Symbol.__xnew__(cls, name, **assumptions)

        self.dtype = dtype
        self._constraints = []
        return self

    def __getstate__(self):
        return dict(self.assumptions0, **{"dtype": self.dtype, "_constraints": self._constraints})

    def _hashable_content(self):
        # SymPy's equality, hashing and global ``@cacheit`` constructor caches all key on this. Without the dtype,
        # same-name symbols of different dtypes alias, and a cached expression built around one is handed back for
        # the other (cf. ``TypedConstant``). ``ctype`` rather than the typeclass itself: SymPy orders expressions by
        # comparing these tuples element-wise, and typeclasses define equality but no ordering.
        return super()._hashable_content() + (self.dtype.ctype,)

    def _eval_subs(self, old, new):
        """
        From sympy: Override this stub if you want to do anything more than
        attempt a replacement of old with new in the arguments of self.

        See also
        ========

        _subs
        """
        try:
            # Compare DaCe symbols by name rather than type/assumptions
            if self.name == old.name:
                return new
            return None
        except AttributeError:
            return None

    def set_constraints(self, constraint_list):
        try:
            iter(constraint_list)
            self._constraints = constraint_list
        except TypeError:  # constraint_list is not iterable
            self._constraints = [constraint_list]

    def add_constraints(self, constraint_list):
        try:
            iter(constraint_list)
            self._constraints.extend(constraint_list)
        except TypeError:  # constraint_list is not iterable
            self._constraints.append(constraint_list)

    @property
    def constraints(self):
        return self._constraints

    def check_constraints(self, value):
        fail = None
        for constraint in self.constraints:
            try:
                eval_cons = constraint.subs({self: value})
                if not eval_cons:
                    fail = constraint
                    break
            except (AttributeError, TypeError, ValueError):
                raise RuntimeError(f"Cannot validate constraint {str(constraint)} for symbol {self.name}")
        if fail is not None:
            raise RuntimeError(f"Value {str(value)} invalidates constraint {str(fail)} for symbol {self.name}")

    # Type stubs for arithmetic operators (inherited from sympy.Symbol at runtime)
    if TYPE_CHECKING:
        # fmt: off
        def __add__(self, other: Any) -> sympy.Expr: ...
        def __radd__(self, other: Any) -> sympy.Expr: ...
        def __sub__(self, other: Any) -> sympy.Expr: ...
        def __rsub__(self, other: Any) -> sympy.Expr: ...
        def __mul__(self, other: Any) -> sympy.Expr: ...
        def __rmul__(self, other: Any) -> sympy.Expr: ...
        def __truediv__(self, other: Any) -> sympy.Expr: ...
        def __rtruediv__(self, other: Any) -> sympy.Expr: ...
        def __floordiv__(self, other: Any) -> sympy.Expr: ...
        def __rfloordiv__(self, other: Any) -> sympy.Expr: ...
        def __mod__(self, other: Any) -> sympy.Expr: ...
        def __rmod__(self, other: Any) -> sympy.Expr: ...
        def __pow__(self, other: Any) -> sympy.Expr: ...
        def __rpow__(self, other: Any) -> sympy.Expr: ...
        def __neg__(self) -> sympy.Expr: ...
        def __pos__(self) -> sympy.Expr: ...
        # fmt: on


class UndefinedSymbol(symbol):
    """Defines an undefined symbolic expression whose value is deferred to runtime.

    Similar to NaN values, any operation on an undefined symbol results in an
    undefined symbol. When used in code generation, an informative exception
    will be raised.

    This class is useful in situations where a symbol's value is not known
    at compile time but symbolic analysis should continue. For example, when
    a data container's size is undefined but other symbols with concrete
    values should still be analyzed.

    Examples
    --------
    >>> from dace.symbolic import UndefinedSymbol, symbol
    >>> N = symbol('N')
    >>> undefined = UndefinedSymbol()
    >>> N + undefined  # Returns an UndefinedSymbol
    >>>
    >>> # This will eventually raise an exception during code generation:
    >>> expr = N * undefined + 5
    """

    def __new__(cls, dtype=None, **assumptions):
        if dtype is None:
            dtype = DEFAULT_SYMBOL_TYPE
        # Bypass the name validation
        self = sympy.Symbol.__xnew__(cls, "?", **assumptions)
        self.dtype = dtype
        self._constraints = []
        return self

    # Make undefined symbol behavior propagate through operations
    def _eval_subs(self, old, new):
        # Consolidated logic for substitution
        if isinstance(old, UndefinedSymbol):
            return self
        # Additional logic from the second _eval_subs definition (if any)
        return super()._eval_subs(old, new)

    def __abs__(self):
        return UndefinedSymbol(self.dtype)

    def __add__(self, other):
        return UndefinedSymbol(self.dtype)

    def __radd__(self, other):
        return UndefinedSymbol(self.dtype)

    def __sub__(self, other):
        return UndefinedSymbol(self.dtype)

    def __rsub__(self, other):
        return UndefinedSymbol(self.dtype)

    def __mul__(self, other):
        return UndefinedSymbol(self.dtype)

    def __rmul__(self, other):
        return UndefinedSymbol(self.dtype)

    def __truediv__(self, other):
        return UndefinedSymbol(self.dtype)

    def __rtruediv__(self, other):
        return UndefinedSymbol(self.dtype)

    def __pow__(self, other):
        return UndefinedSymbol(self.dtype)

    def __rpow__(self, other):
        return UndefinedSymbol(self.dtype)

    # Comparisons always return False to indicate indeterminate equality
    def __eq__(self, other):
        return False

    def __lt__(self, other):
        return None

    def __gt__(self, other):
        return None

    def __le__(self, other):
        return None

    def __ge__(self, other):
        return None

    def __hash__(self):
        # Make UndefinedSymbol hashable as required by SymPy
        return hash(self.name)


class TypedConstant(sympy.AtomicExpr):
    """A typed constant value that participates in symbolic expressions.

    The value is a real ``Integer``/``Float``, or ``re + im*I`` when the
    ``dtype`` is complex. The ``dtype`` is a type tag; complex constants must
    be numeric (symbolic real/imag parts are unsupported).

    Examples
    --------
    >>> from dace import symbolic, int16
    >>> symbolic.serialize_symbolic(symbolic.TypedConstant(2, int16))
    '2i16'
    """

    is_number = True
    is_commutative = True

    def __new__(cls, value, dtype=None):
        if isinstance(value, TypedConstant):
            dtype = dtype or value.dtype
            value = value.value
        dtype = dtype or _infer_typed_constant_dtype(value)
        if not isinstance(dtype, dtypes.typeclass):
            raise TypeError(f"dtype must be a DaCe type, got {dtype!r}")

        self = sympy.AtomicExpr.__new__(cls)
        self.value = _sympy_constant_value(value)
        self.dtype = dtype
        return self

    def _hashable_content(self):
        # SymPy orders the terms of sums and products by this content, and types have no order
        return (self.value, self.dtype.ctype)

    def _sympystr(self, printer):
        if hasattr(printer, "_print_TypedConstant"):
            return printer._print_TypedConstant(self)
        return printer.doprint(self.value)

    def _eval_evalf(self, prec):
        return self.value.evalf(prec)

    def _eval_is_integer(self):
        return self.value.is_integer

    def _eval_is_real(self):
        return self.value.is_real

    def __int__(self):
        return int(self.value)

    def __float__(self):
        return float(self.value)

    @property
    def is_Integer(self):
        return self.value.is_Integer

    @property
    def is_Float(self):
        return self.value.is_Float

    @property
    def _prec(self):
        return self.value._prec

    @property
    def is_integer(self):
        return self.value.is_integer

    def cast_value(self):
        return self.dtype(self.value)


class SymExpr:
    """Symbolic expressions with support for an overapproximation expression."""

    def __init__(self, main_expr: Union[str, "SymExpr"], approx_expr: Union[str, "SymExpr"] | None = None):
        self._main_expr = pystr_to_symbolic(main_expr)
        if approx_expr is None:
            self._approx_expr = self._main_expr
        else:
            self._approx_expr = pystr_to_symbolic(approx_expr)

    def __new__(cls, *args, **kwargs):
        main_expr, approx_expr = None, None
        if len(args) == 0:
            if "main_expr" in kwargs:
                main_expr = kwargs["main_expr"]
            if "approx_expr" in kwargs:
                approx_expr = kwargs["approx_expr"]
        if len(args) == 1:
            main_expr = args[0]
            if "approx_expr" in kwargs:
                approx_expr = kwargs["approx_expr"]
        if len(args) == 2:
            main_expr, approx_expr = args
        # If values are equivalent, create a normal symbolic expression
        if main_expr and (approx_expr is None or main_expr == approx_expr):
            if isinstance(main_expr, str):
                return pystr_to_symbolic(main_expr)
            return main_expr
        return super().__new__(cls)

    @property
    def expr(self):
        return self._main_expr

    @property
    def approx(self):
        return self._approx_expr

    def subs(self, repldict):
        return SymExpr(self._main_expr.subs(repldict), self._approx_expr.subs(repldict))

    def match(self, *args, **kwargs):
        return self._main_expr.match(*args, **kwargs)

    def __hash__(self):
        return hash((self.expr, self.approx))

    def __str__(self):
        if self.expr != self.approx:
            return str(self.expr) + " (~" + str(self.approx) + ")"
        else:
            return str(self.expr)

    def __add__(self, other):
        if isinstance(other, SymExpr):
            return SymExpr(self.expr + other.expr, self.approx + other.approx)
        if isinstance(other, sympy.Expr):
            return SymExpr(self.expr + other, self.approx + other)
        return self + pystr_to_symbolic(other)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, SymExpr):
            return SymExpr(self.expr - other.expr, self.approx - other.approx)
        if isinstance(other, sympy.Expr):
            return SymExpr(self.expr - other, self.approx - other)
        return self - pystr_to_symbolic(other)

    def __rsub__(self, other):
        if isinstance(other, SymExpr):
            return SymExpr(other.expr - self.expr, other.approx - self.approx)
        if isinstance(other, sympy.Expr):
            return SymExpr(other - self.expr, other - self.approx)
        return pystr_to_symbolic(other) - self

    def __mul__(self, other):
        if isinstance(other, SymExpr):
            return SymExpr(self.expr * other.expr, self.approx * other.approx)
        if isinstance(other, sympy.Expr):
            return SymExpr(self.expr * other, self.approx * other)
        return self * pystr_to_symbolic(other)

    __rmul__ = __mul__

    def __div__(self, other):
        if isinstance(other, SymExpr):
            return SymExpr(self.expr / other.expr, self.approx / other.approx)
        if isinstance(other, sympy.Expr):
            return SymExpr(self.expr / other, self.approx / other)
        return self / pystr_to_symbolic(other)

    __truediv__ = __div__

    def __floordiv__(self, other):
        if isinstance(other, SymExpr):
            return SymExpr(py_floor(self.expr, other.expr), py_floor(self.approx, other.approx))
        if isinstance(other, sympy.Expr):
            return SymExpr(py_floor(self.expr, other), py_floor(self.approx, other))
        return self // pystr_to_symbolic(other)

    def __mod__(self, other):
        if isinstance(other, SymExpr):
            return SymExpr(self.expr % other.expr, self.approx % other.approx)
        if isinstance(other, sympy.Expr):
            return SymExpr(self.expr % other, self.approx % other)
        return self % pystr_to_symbolic(other)

    def __pow__(self, other):
        if isinstance(other, SymExpr):
            return SymExpr(self.expr**other.expr, self.approx**other.approx)
        if isinstance(other, sympy.Expr):
            return SymExpr(self.expr**other, self.approx**other)
        return self ** pystr_to_symbolic(other)

    def __eq__(self, other):
        if isinstance(other, sympy.Expr):
            return self.expr == other
        if isinstance(other, SymExpr):
            return self.expr == other.expr and self.approx == other.approx
        return self == pystr_to_symbolic(other)

    def __lt__(self, other):
        if isinstance(other, sympy.Expr):
            return self.expr < other
        if isinstance(other, SymExpr):
            return self.expr < other.expr
        return self < pystr_to_symbolic(other)

    def __gt__(self, other):
        if isinstance(other, sympy.Expr):
            return self.expr > other
        if isinstance(other, SymExpr):
            return self.expr > other.expr
        return self > pystr_to_symbolic(other)


def _sympy_constant_value(value):
    if isinstance(value, TypedConstant):
        return value.value
    if isinstance(value, sympy.Integer):
        return value
    if isinstance(value, sympy.Float):
        return value
    if isinstance(value, numpy.integer):
        return sympy.Integer(int(value))
    if isinstance(value, numpy.floating):
        return sympy.Float(float(value))
    if isinstance(value, int) and not isinstance(value, bool):
        return sympy.Integer(value)
    if isinstance(value, float):
        return sympy.Float(value)
    if isinstance(value, (complex, numpy.complexfloating)):
        return sympy.Float(value.real) + sympy.Float(value.imag) * sympy.I
    if isinstance(value, sympy.Expr) and value.is_number and value.is_real is False:
        return value
    raise TypeError(f"Unsupported typed constant value {value!r}")


def _infer_typed_constant_dtype(value) -> dtypes.typeclass:
    if isinstance(value, TypedConstant):
        return value.dtype
    if isinstance(value, numpy.generic):
        return dtypes.dtype_to_typeclass(type(value))
    if isinstance(value, sympy.Integer):
        return DEFAULT_SYMBOL_TYPE
    if isinstance(value, sympy.Float):
        return dtypes.float64
    if isinstance(value, int) and not isinstance(value, bool):
        return DEFAULT_SYMBOL_TYPE
    if isinstance(value, float):
        return dtypes.float64
    if isinstance(value, (complex, numpy.complexfloating)):
        return dtypes.complex128
    raise TypeError(f"Cannot infer a DaCe dtype for {value!r}")


def _typed_constant_suffix(dtype: dtypes.typeclass) -> str:
    try:
        return dtypes.typeclass_to_literal_suffix(dtype)
    except KeyError as ex:
        raise TypeError(f"Unsupported typed constant dtype {dtype.to_string()}") from ex


def _format_float(value: float) -> str:
    # Shortest round-trip form, keeping one fractional digit (5.0, not 5 or 5.000...).
    f = float(value)
    s = f"{f:.15g}"
    if float(s) != f:
        # 15 significant digits do not round-trip every double (``0.1 + 0.2``)
        s = repr(f)
    if "e" in s or "E" in s:
        return s
    if "." not in s:
        return s + ".0"
    int_part, frac_part = s.split(".")
    return f"{int_part}.{frac_part.rstrip('0') or '0'}"


def _typed_constant_to_string(expr: TypedConstant) -> str:
    if expr.dtype in (dtypes.complex64, dtypes.complex128):
        re = float(sympy.re(expr.value))
        im = float(sympy.im(expr.value))
        suffix = "c64" if expr.dtype == dtypes.complex64 else "c128"
        if re == 0.0 and im != 0.0:
            sign = "-" if im < 0 else ""
            return f"({sign}{_format_float(abs(im))}j){suffix}"
        op = "+" if im >= 0 else "-"
        return f"({_format_float(re)} {op} {_format_float(abs(im))}j){suffix}"
    if isinstance(expr.value, sympy.Float):
        value = _format_float(float(expr.value))
    else:
        value = sympy.printing.str.sstr(expr.value)
    if expr.dtype in dtypes.TYPECLASS_TO_LITERAL_SUFFIX:
        return f"{value}{_typed_constant_suffix(expr.dtype)}"
    return f"dace.{expr.dtype.to_string()}({value})"


@lru_cache(maxsize=None, typed=True)
def _default_assumptions_of_type(dtype: "dtypes.typeclass") -> dict[str, Any]:
    """
    Returns the assumptions of a symbol of the given type created without explicit assumptions. They only depend on
    the type (not on the name), so they are computed once per type. The result must not be modified.
    """
    return symbol("x", dtype=dtype).assumptions0


def _symbol_default_assumptions(expr: symbol) -> dict[str, Any]:
    return _default_assumptions_of_type(expr.dtype)


@lru_cache(maxsize=16384, typed=True)
def _symbol_serializer_kwargs(expr: symbol, dtype: "dtypes.typeclass") -> dict[str, Any]:
    # Cached: the result only depends on the assumptions of the symbol (part of its equality) and on ``dtype``.
    # The returned dictionary must not be modified.
    kwargs = {}
    if dtype != DEFAULT_SYMBOL_TYPE:
        kwargs["dtype"] = f"dace.{dtype.to_string()}"

    default_assumptions = _default_assumptions_of_type(dtype)
    for key, value in sorted(expr.assumptions0.items()):
        if key == "commutative" or key.startswith("extended_"):
            continue
        if value is True and default_assumptions.get(key) != value:
            kwargs[key] = value
    return kwargs


# Type hint for symbolic expressions
SymbolicType = sympy.Basic | SymExpr


# http://stackoverflow.com/q/3844948/
def _checkEqualIvo(lst):
    return not lst or lst.count(lst[0]) == len(lst)


def symtype(expr):
    """Returns the inferred symbol type from a symbolic expression."""
    stypes = [s.dtype for s in symlist(expr).values()]
    if len(stypes) == 0:
        return DEFAULT_SYMBOL_TYPE
    elif _checkEqualIvo(stypes):
        return stypes[0]
    else:
        raise TypeError(
            'Cannot infer symbolic type from expression "{}" with symbols [{}]'.format(
                str(expr), ", ".join([str(s) + ": " + str(s.dtype) for s in symlist(expr).values()])
            )
        )


def symlist(values):
    """Finds symbol dependencies of expressions."""
    result = {}
    try:
        values = iter(values)
    except TypeError:
        values = [values]

    skip = set()

    for expr in values:
        if isinstance(expr, SymExpr):
            true_expr = expr.expr
        elif isinstance(expr, sympy.Basic):
            true_expr = expr
        else:
            continue
        for atom in sympy.preorder_traversal(true_expr):
            if atom in skip:
                continue
            if isinstance(atom, Attr):
                # Skip attributes
                skip.add(atom.args[1])
                continue
            if isinstance(atom, Subscript):
                # Only the indices are free symbols (consistent with
                # ``Subscript.free_symbols``). Skip the whole head subtree so a compound
                # head like ``a.b`` in ``a.b[i]`` does not leak ``a``/``b``.
                skip.update(sympy.preorder_traversal(atom.args[0]))
                continue
            if isinstance(atom, symbol):
                result[atom.name] = atom
    return result


def evaluate(expr: sympy.Basic | int | float, symbols: dict[symbol | str, int | float]) -> int | float | numpy.number:
    """
    Evaluates an expression to a constant based on a mapping from symbols
    to values.

    :param expr: The expression to evaluate.
    :param symbols: A mapping of symbols to their values.
    :return: A constant value based on ``expr`` and ``symbols``.
    """
    if isinstance(expr, list):
        return [evaluate(e, symbols) for e in expr]
    if isinstance(expr, tuple):
        return tuple(evaluate(e, symbols) for e in expr)
    if isinstance(expr, SymExpr):
        return evaluate(expr.expr, symbols)
    if issymbolic(expr, set(map(str, symbols.keys()))):
        # Check for UndefinedSymbol
        for atom in expr.atoms():
            if isinstance(atom, UndefinedSymbol):
                raise TypeError(f'Cannot evaluate expression "{expr}" containing undefined symbol')
        raise TypeError(f'Symbolic expression "{expr}" cannot be evaluated to a constant')
    if isinstance(expr, (int, float, numpy.number)):
        return expr
    if isinstance(expr, TypedConstant):
        return expr.cast_value()

    # Evaluate all symbols
    syms = {(sname if isinstance(sname, sympy.Symbol) else symbol(sname)): sval for sname, sval in symbols.items()}

    # Filter out `None` values, callables, and iterables but not strings (for SymPy 1.12)
    syms = {
        k: v for k, v in syms.items() if not (v is None or isinstance(v, (Callable, Iterable))) or isinstance(v, str)
    }
    # Convert strings to SymPy symbols (for SymPy 1.12)
    syms = {k: sympy.Symbol(v) if isinstance(v, str) else v for k, v in syms.items()}

    return expr.subs(syms)


def issymbolic(value, constants=None):
    """Returns True if an expression is symbolic with respect to its contents
    and a given dictionary of constant values."""
    constants = constants or {}
    if isinstance(value, SymExpr):
        return issymbolic(value.expr)
    if isinstance(value, UndefinedSymbol):
        return True
    if isinstance(value, (sympy.Symbol, symbol)) and value.name not in constants:
        return True
    if isinstance(value, sympy.Basic):
        for atom in value.atoms():
            if isinstance(atom, UndefinedSymbol):
                return True
            if isinstance(atom, (sympy.Symbol, symbol)) and atom.name not in constants:
                return True
    return False


def align(value: SymbolicType | int, alignment: SymbolicType | int) -> SymbolicType | int:
    """
    Rounds a value up to the nearest multiple of an alignment.

    :param value: The (possibly symbolic) non-negative value to align.
    :param alignment: The (possibly symbolic) positive alignment.
    :return: The smallest multiple of ``alignment`` that is not less than ``value``, as an integer if neither is
             symbolic.
    :note: Symbolic values are rounded with ``int_ceil``, never ``//``: ``(N + a - 1) // a`` builds a sympy
           ``floor(...)``, whose argument ``symstr`` prints without the floor, truncating each term (N=1, a=8
           would give 0, not 8).
    """
    if issymbolic(value) or issymbolic(alignment):
        return int_ceil(value, alignment) * alignment
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


def is_multiple(value: SymbolicType | int, alignment: SymbolicType | int) -> bool:
    """
    Returns whether a value is provably a multiple of an alignment.

    :param value: The (possibly symbolic) value to check.
    :param alignment: The (possibly symbolic) positive alignment.
    :return: True if ``value`` is a multiple of ``alignment`` for every value of its symbols, False otherwise
             (including if it cannot be proven). For a ``SymExpr``, its exact expression is checked.
    """
    if isinstance(value, SymExpr):
        value = value.expr
    if isinstance(alignment, SymExpr):
        alignment = alignment.expr
    if issymbolic(value) or issymbolic(alignment):
        return sympy.Mod(value, alignment) == 0
    return int(value) % int(alignment) == 0


def overapproximate(expr):
    """
    Takes a sympy expression and returns its maximal possible value
    in specific cases.
    """
    if isinstance(expr, list):
        return [overapproximate(elem) for elem in expr]
    return _overapproximate(expr)


@lru_cache(maxsize=2048, typed=True)
def _overapproximate(expr):
    if isinstance(expr, SymExpr):
        if expr.expr != expr.approx:
            return expr.approx
        else:
            return overapproximate(expr.expr)
    if not isinstance(expr, sympy.Basic):
        return expr
    if isinstance(expr, (sympy.Number, TypedConstant)):
        return expr

    if expr.has(sympy.Min):
        a = sympy.Wild("a")
        b = sympy.Wild("b")
        c = sympy.Wild("c")

        # If Min(x, N-y), return the non-symbolic of the two components
        match = expr.match(sympy.Min(a, b) + c)
        if match is not None and len(match) == 3:
            # First, construct the min expression with "c" inline
            newexpr = sympy.Min(match[a] + match[c], match[b] + match[c])
            # Match again
            match = newexpr.match(sympy.Min(a, b))
            if match is not None and len(match) == 2:
                if issymbolic(match[a]) and not issymbolic(match[b]):
                    return match[b]
                if issymbolic(match[b]) and not issymbolic(match[a]):
                    return match[a]

    if expr.has(sympy.ceiling):
        # If ceiling((k * ((N - 1) / k))) + k), return N
        a = sympy.Wild("a", properties=[lambda k: k.is_Symbol or k.is_Integer])
        b = sympy.Wild("b", properties=[lambda k: k.is_Symbol or k.is_Integer])
        int_floor = sympy.Function("int_floor")
        match = expr.match(sympy.ceiling(b * int_floor(a - 1, b)) + b)
        if match is not None and len(match) == 2:
            return match[a]

    return expr


def resolve_symbol_to_constant(symb, start_sdfg):
    """
    Tries to resolve a symbol to constant, by looking up into SDFG's constants,
    following nested SDFGs hierarchy if necessary.

    :param symb: symbol to resolve to constant
    :param start_sdfg: starting SDFG
    :return: the constant value if the symbol is resolved, None otherwise
    """
    if not issymbolic(symb):
        return symb
    else:
        sdfg = start_sdfg
        while sdfg is not None:
            if not issymbolic(symb, sdfg.constants):
                return evaluate(symb, sdfg.constants)
            else:
                sdfg = sdfg.parent_sdfg
        # can not be resolved
        return None


def symbols_in_ast(tree: ast.AST):
    """Walks an AST and finds all names, excluding function names."""
    symbols = []
    skip = set()
    for node in ast.walk(tree):
        if node in skip:
            continue
        if isinstance(node, ast.Call):
            skip.add(node.func)
        if isinstance(node, ast.Name):
            symbols.append(node.id)
    return dtypes.deduplicate(symbols)


def symbol_name_or_value(val):
    """Returns the symbol name if symbol, otherwise the value as a string."""
    if isinstance(val, symbol):
        return val.name
    return str(val)


def sympy_to_dace(exprs, symbol_map=None):
    """Convert all `sympy.Symbol`s to DaCe symbols, according to
    `symbol_map`."""
    repl = {}
    symbol_map = symbol_map or {}

    oneelem = False
    try:
        iter(exprs)
    except TypeError:
        oneelem = True
        exprs = [exprs]

    exprs = list(exprs)

    for i, expr in enumerate(exprs):
        if isinstance(expr, sympy.Basic):
            for atom in expr.atoms():
                if isinstance(atom, sympy.Symbol):
                    try:
                        repl[atom] = symbol_map[atom.name]
                    except KeyError:
                        if isinstance(atom, symbol):
                            continue
                        # Symbol is not in map, create a DaCe symbol with same assumptions
                        repl[atom] = symbol(atom.name, **atom.assumptions0)
            exprs[i] = expr.subs(repl)
    if oneelem:
        return exprs[0]
    return exprs


def is_sympy_userfunction(expr):
    """Returns True if the expression is a SymPy function."""
    try:
        return issubclass(type(type(expr)), sympy.core.function.UndefinedFunction)
    except AttributeError:
        return issubclass(type(type(expr)), sympy.function.UndefinedFunction)


def swalk(expr, enter_functions=False):
    """Walk over a symbolic expression tree (similar to `ast.walk`).
    Returns an iterator that yields the values and recurses into functions,
    if specified.
    """
    yield expr
    for arg in expr.args:
        if not enter_functions and is_sympy_userfunction(arg):
            yield arg
            continue
        yield from swalk(arg)


_builtin_userfunctions = {
    "int_floor",
    "py_floor",
    "int_ceil",
    "ipow",
    "pyindex",
    "abs",
    "Abs",
    "min",
    "Min",
    "max",
    "Max",
    "not",
    "Not",
    "Eq",
    "NotEq",
    "Ne",
    "AND",
    "OR",
    "pow",
    "round",
    "int32",
    "int64",
    "float32",
    "float64",
}


def contains_sympy_functions(expr):
    """Returns True if expression contains Sympy functions."""
    if isinstance(expr, Subscript):
        # A subscript is a data-container access.
        return True
    if is_sympy_userfunction(expr):
        if str(expr.func) in _builtin_userfunctions:
            return False
        return True
    if not isinstance(expr, sympy.Basic):
        return False
    for arg in expr.args:
        if contains_sympy_functions(arg):
            return True
    return False


def free_symbols_and_functions(expr: SymbolicType | str) -> set[str]:
    """
    Return the names of the free symbols and (non-builtin) functions in an expression.

    Data containers accessed via ``Subscript`` (e.g. ``A`` in ``A[i]``) are NOT
    reported here, as the container is a data access rather than a free symbol; use
    :func:`arrays` to obtain those.

    :param expr: The expression (or its string form) to inspect.
    :return: The set of free-symbol and function names.
    """
    if isinstance(expr, str):
        if dtypes.validate_name(expr):
            return {expr}
        expr = pystr_to_symbolic(expr)
    if not isinstance(expr, sympy.Basic):
        return set()

    result = {str(k) for k in expr.free_symbols}
    for atom in swalk(expr):
        if is_sympy_userfunction(atom) and str(atom.func) not in _builtin_userfunctions:
            result.add(str(atom.func))
    return result


def arrays(expr: SymbolicType | str) -> set[str]:
    """
    Return the names of the containers accessed via ``Subscript`` (e.g. ``A`` in ``A[i]``).

    Only subscripted accesses are reported; a rank-0 scalar referenced by name is
    indistinguishable from a free symbol here, so it is reported by :func:`scalars`.

    :param expr: The expression (or its string form) to inspect.
    :return: The set of subscripted container names.
    """
    if isinstance(expr, str):
        expr = pystr_to_symbolic(expr)
    if not isinstance(expr, sympy.Basic):
        return set()
    return {str(node.args[0]) for node in expr.atoms(Subscript)}


def scalars(expr: SymbolicType | str, descriptors: dict[str, Any]) -> set[str]:
    """
    Return the names of the rank-0 scalar containers referenced by name.

    A bare name is indistinguishable from a free symbol without the data descriptors, so
    ``descriptors`` (e.g. ``sdfg.arrays``) is required. ``arrays(e) | scalars(e, descriptors)``
    yields all referenced data containers.

    :param expr: The expression (or its string form) to inspect.
    :param descriptors: Name-to-descriptor mapping used to identify scalar containers.
    :return: The set of referenced scalar names.
    """
    if isinstance(expr, str):
        expr = pystr_to_symbolic(expr)
    if not isinstance(expr, sympy.Basic):
        return set()
    from dace import data  # avoid import loop

    return {str(s) for s in expr.free_symbols if isinstance(descriptors.get(str(s)), data.Scalar)}


def substitutable_names(expr: SymbolicType | SymExpr | str) -> set[str]:
    """Names a ``subs`` key can match in ``expr``: free symbols, functions and subscripted containers."""
    if isinstance(expr, SymExpr):
        return substitutable_names(expr.expr) | substitutable_names(expr.approx)
    return free_symbols_and_functions(expr) | arrays(expr)


def keys_by_free_name(repl_dict: dict) -> dict[str, list]:
    """Groups the keys of ``repl_dict`` under every name they mention, for :func:`subs_reachable`."""
    keys_by_name: dict[str, list] = {}
    for key in repl_dict:
        for name in substitutable_names(key):
            keys_by_name.setdefault(name, []).append(key)
    return keys_by_name


def subs_reachable(expr, repl_dict: dict, keys_by_name: dict[str, list]):
    """``expr.subs(repl_dict)`` with only the entries that can reach ``expr``, directly or through the value of another
    entry: SymPy walks ``expr`` once per entry it is given. ``keys_by_name`` is ``keys_by_free_name(repl_dict)``."""
    if not issymbolic(expr):
        return expr
    reachable: dict = {}
    pending = list(substitutable_names(expr))
    while pending:
        for key in keys_by_name.get(pending.pop(), ()):
            if key not in reachable:
                reachable[key] = None
                pending.extend(substitutable_names(repl_dict[key]))
    if not reachable:
        return expr
    return expr.subs({key: value for key, value in repl_dict.items() if key in reachable})


def is_undefined(expr: SymbolicType | str) -> bool:
    """
    Checks if a symbolic expression contains any UndefinedSymbol atoms.

    :param expr: The expression to check.
    :return: True if the expression contains undefined symbols, False otherwise.
    """
    if isinstance(expr, str):
        expr = pystr_to_symbolic(expr)

    if isinstance(expr, UndefinedSymbol):
        return True

    if not isinstance(expr, sympy.Basic):
        return False

    # Check all atoms in the expression
    for atom in expr.atoms():
        if isinstance(atom, UndefinedSymbol):
            return True

    return False


def sympy_numeric_fix(expr):
    """Fix for printing out integers as floats with ".00000000".
    Converts the float constants in a given expression to integers."""
    if not isinstance(expr, sympy.Basic) or isinstance(expr, sympy.Number):
        # A finite float stays a float: ``1.0`` collapsed to ``1`` turns ``min(x, 1.0)`` into a mixed int/double Min
        if isinstance(expr, (sympy.Float, float, numpy.floating)) and math.isfinite(float(expr)):
            return expr if isinstance(expr, sympy.Float) else sympy.Float(expr)
        try:
            # NOTE: If expr is ~ 1.8e308, i.e. infinity, `numpy.int64(expr)`
            # will throw OverflowError (which we want).
            # `int(1.8e308) == expr` evaluates unfortunately to True
            # because Python has variable-bit integers.
            if numpy.int64(expr) == expr:
                return int(expr)
        except OverflowError:
            try:
                if numpy.float64(expr) == expr:
                    return expr
            except OverflowError:
                if expr > 0:
                    return sympy.oo
                else:
                    return -sympy.oo

    # Check if expression contains UndefinedSymbol and propagate it
    for atom in expr.atoms():
        if isinstance(atom, UndefinedSymbol):
            return UndefinedSymbol()

    return expr


class int_floor(sympy.Function):
    """C's integer division ``x / y``, which truncates toward zero. Python's ``//`` is :class:`py_floor`; the two
    agree on a nonnegative dividend and a positive divisor."""

    @classmethod
    def eval(cls, x, y):
        """
        Evaluates truncating integer division (``x / y`` in C).

        :param x: Numerator.
        :param y: Denominator.
        :return: Return value (literal or symbolic).
        """
        if x.is_Number and y.is_Number and y != 0:
            return sympy.Integer(x / y)
        if y.is_Number:
            # Exact division is not a rounding operation at all -- return the quotient itself, so the
            # expression stays comparable and simplifiable instead of hiding behind an int_floor node.
            # This also folds a divisor of 1 or -1, for an integer x only.
            quotient = x / y
            if quotient.is_integer:
                return quotient

    def _eval_is_integer(self):
        return True


class py_floor(sympy.Function):
    """Python's floor division ``x // y``: ``//`` in every SDFG string (memlets, inter-state edges, tasklets), in the
    Python frontend, on a ``SymExpr`` and on sympy symbols (``floor(a / b)``). It becomes :class:`int_floor` (C's
    ``/``) where the two agree, a nonnegative dividend and a positive divisor."""

    @classmethod
    def eval(cls, x, y):
        if x.is_Number and y.is_Number and y != 0:
            return x // y
        quotient = x / y
        if quotient.is_integer:
            return quotient
        if (x.is_nonnegative and y.is_positive) or (x.is_nonpositive and y.is_negative):
            return int_floor(x, y)
        # Whole multiples of an integer divisor leave the floor exactly: (2*N + 3) // 2 == N + 3 // 2
        if y.is_Integer and x.is_Add:
            whole = sympy.Add(*(term for term in x.args if (term / y).is_integer))
            if whole != 0:
                return whole / y + py_floor(x - whole, y)

    def _eval_is_integer(self):
        return True


def ceiling_division(x, y):
    """Python's ``-(-x // y)``: the fast :class:`int_ceil` where it is exact, a nonnegative ``x`` and a positive ``y``,
    else ``-py_floor(-x, y)`` (C++ ``int_ceil`` rounds a negative ``x`` wrongly)."""
    if x.is_nonnegative and y.is_positive:
        return int_ceil(x, y)
    return -py_floor(-x, y)


class __int_floor(int_floor):
    """``int_floor`` under the name older SDFG files store; it reads and prints as ``int_floor``."""

    pass


class CMod(sympy.Function):
    """C's truncating modulo, the meaning of ``%`` in an SDFG."""

    @classmethod
    def eval(cls, x, y):
        if x.is_Number and y.is_Number and y != 0:
            return x - y * sympy.Integer(int(x / y))
        # An exact multiple leaves no remainder under either rounding
        if (x / y).is_integer:
            return sympy.Integer(0)
        if x.is_nonnegative and y.is_positive:
            return sympy.Mod(x, y)

    def _eval_is_integer(self):
        return self.args[0].is_integer and self.args[1].is_integer


MODULO_FUNCTIONS = {"CMod": CMod, "FtnMod": CMod, "Mod": sympy.Mod, "PyMod": sympy.Mod, "FtnModulo": sympy.Mod}


class int_ceil(sympy.Function):
    @classmethod
    def eval(cls, x, y):
        """
        Evaluates integer ceiling division (``ceil(x / y)``).

        :param x: Numerator.
        :param y: Denominator.
        :return: Return value (literal or symbolic).
        """
        if x.is_Number and y.is_Number and y != 0:
            return sympy.ceiling(x / y)
        if y.is_Number:
            # Exact division has nothing to round up, so it is just the quotient. This folds int_ceil(N, 1),
            # which an unpadded (alignment == 1) descriptor carries, back to an integer N.
            quotient = x / y
            if quotient.is_integer:
                return quotient

    def _eval_is_integer(self):
        return True


class ipow(sympy.Function):
    """Integer power ``base ** exp`` with a non-negative integer exponent, lowered
    to ``dace::math::ipow`` (repeated multiply, exact integer) -- valid where
    ``dace::math::pow`` (libm ``double``) is not: an array size, subscript or loop
    bound.  ``RelaxIntegerPowers`` mints these from ``Pow``."""

    @classmethod
    def eval(cls, base, exp):
        # A negative constant is a reciprocal, which is a ``Pow``, not an ``ipow``; an exponent of unknown
        # sign is the caller's to prove
        if exp.is_Number and exp.is_negative:
            raise ValueError(f"ipow exponent must be non-negative, got {exp}")
        if base.is_Number and exp.is_Number:
            return base**exp

    def _eval_is_integer(self):
        base, exp = self.args
        if base.is_integer and exp.is_integer:
            return True

    def _eval_is_positive(self):
        base, _exp = self.args
        if base.is_positive:
            return True


class pyindex(sympy.Function):
    """
    The position that the index ``x`` of a dimension with size ``y`` refers to, as in Python: ``x + y if x < 0 else x``.
    Positions outside of the dimension are not detected, and the end of a slice (``x == y``) stays the same.
    """

    @classmethod
    def eval(cls, x, y):
        if x.is_Number:
            return x + y if x.is_negative else x

    def _eval_is_integer(self):
        return True

    def _eval_is_nonnegative(self):
        if self.args[1].is_nonnegative is True:
            return True


class OR(sympy.Function):
    @classmethod
    def eval(cls, x, y):
        """
        Evaluates logical or.

        :param x: First operand.
        :param y: Second operand.
        :return: Return value (literal or symbolic).
        """
        # Only a literal operand folds: Python's ``or`` on symbolic booleans returns ``x`` (``(not p) or (not q)`` was
        # ``not p``). A literal one short-circuits: ``True or p`` is True, ``False or p`` is ``p``.
        if x is sympy.true or y is sympy.true:
            return sympy.true
        if x is sympy.false:
            return y
        if y is sympy.false:
            return x

    def _eval_is_boolean(self):
        return True

    def _eval_derivative(self, s):
        # A truth value is piecewise constant. Without this, SymPy's default would differentiate
        # the (relational) arguments, which have no derivative.
        return sympy.S.Zero


class AND(sympy.Function):
    @classmethod
    def eval(cls, x, y):
        """
        Evaluates logical and.

        :param x: First operand.
        :param y: Second operand.
        :return: Return value (literal or symbolic).
        """
        # Only a literal operand folds: Python's ``and`` on symbolic booleans returns ``y`` (``(not p) and (not q)``
        # was ``not q``). A literal one short-circuits: ``False and p`` is False, ``True and p`` is ``p``.
        if x is sympy.false or y is sympy.false:
            return sympy.false
        if x is sympy.true:
            return y
        if y is sympy.true:
            return x

    def _eval_is_boolean(self):
        return True

    def _eval_derivative(self, s):
        # A truth value is piecewise constant. Without this, SymPy's default would differentiate
        # the (relational) arguments, which have no derivative.
        return sympy.S.Zero


class IfExpr(sympy.Function):
    @classmethod
    def eval(cls, x, y, z):
        """
        Evaluates a ternary operator.

        :param x: Predicate.
        :param y: If true return this.
        :param z: If false return this.
        :return: Return value (literal or symbolic).
        """
        # Only a literal predicate picks an arm: a symbolic one is truthy, so ``(a if not p else b)`` was ``a``
        if isinstance(x, sympy.logic.boolalg.BooleanAtom):
            return y if x else z

    def _eval_derivative(self, s):
        # Like ``sympy.Piecewise``: differentiate the values and keep the condition. The default
        # would also differentiate the (relational) condition, which has no derivative.
        cond, true_value, false_value = self.args
        return IfExpr(cond, true_value.diff(s), false_value.diff(s))

    def _eval_is_real(self):
        if self.args[1].is_real is True and self.args[2].is_real is True:
            return True
        if self.args[1].is_real is False and self.args[2].is_real is False:
            return False

    def _eval_is_nonnegative(self):
        if self.args[1].is_nonnegative is True and self.args[2].is_nonnegative is True:
            return True
        if self.args[1].is_nonnegative is False and self.args[2].is_nonnegative is False:
            return False

    def _eval_is_positive(self):
        if self.args[1].is_positive is True and self.args[2].is_positive is True:
            return True
        if self.args[1].is_positive is False and self.args[2].is_positive is False:
            return False

    def _eval_is_integer(self):
        if self.args[1].is_integer is True and self.args[2].is_integer is True:
            return True
        if self.args[1].is_integer is False and self.args[2].is_integer is False:
            return False


class int32(sympy.Function):
    """Cast to ``int32`` in a symbolic expression, where ``dace.int32(x)`` does not parse."""

    nargs = 1

    def _eval_is_integer(self):
        return True


class int64(sympy.Function):
    nargs = 1

    def _eval_is_integer(self):
        return True


class float32(sympy.Function):
    nargs = 1

    def _eval_is_real(self):
        return True


class float64(sympy.Function):
    nargs = 1

    def _eval_is_real(self):
        return True


#: Cast function -> C++ cast
TYPECAST_CPP = {"int32": "dace::int32", "int64": "dace::int64", "float32": "dace::float32", "float64": "dace::float64"}


class bitwise_and(sympy.Function):
    @classmethod
    def eval(cls, x, y):
        """Evaluates ``x & y`` if both operands are integer literals (else stays symbolic)."""
        if x.is_Integer and y.is_Integer:
            return sympy.Integer(int(x) & int(y))


class bitwise_or(sympy.Function):
    @classmethod
    def eval(cls, x, y):
        """Evaluates ``x | y`` if both operands are integer literals (else stays symbolic)."""
        if x.is_Integer and y.is_Integer:
            return sympy.Integer(int(x) | int(y))


class bitwise_xor(sympy.Function):
    @classmethod
    def eval(cls, x, y):
        """Evaluates ``x ^ y`` if both operands are integer literals (else stays symbolic)."""
        if x.is_Integer and y.is_Integer:
            return sympy.Integer(int(x) ^ int(y))


class bitwise_invert(sympy.Function):
    @classmethod
    def eval(cls, x):
        """Evaluates ``~x`` if the operand is an integer literal (else stays symbolic)."""
        if x.is_Integer:
            return sympy.Integer(~int(x))


class left_shift(sympy.Function):
    @classmethod
    def eval(cls, x, y):
        """
        Evaluates a left shift.

        :param x: Value to shift.
        :param y: Value to shift by.
        :return: The shifted literal if both operands are concrete, else ``None``.
        """
        # Keep symbolic shifts unevaluated so they round-trip to ``x << y`` rather
        # than collapsing to the equivalent ``x * 2**y``.
        if x.is_Number and y.is_Number:
            return x << y


class right_shift(sympy.Function):
    @classmethod
    def eval(cls, x, y):
        """
        Evaluates a right shift.

        :param x: Value to shift.
        :param y: Value to shift by.
        :return: The shifted literal if both operands are concrete, else ``None``.
        """
        # Keep symbolic shifts unevaluated so they round-trip to ``x >> y`` rather
        # than collapsing to ``int_floor(x, 2**y)``.
        if x.is_Number and y.is_Number:
            return x >> y


# Internal variants for the Python operators: ``a | b`` parses to ``__bitwise_or``, etc.
# ``symstr`` prints these as the operator, while the bare ``bitwise_or`` etc. print as
# ``func(a, b)`` (both lower to the operator in C++). They subclass the bare classes so
# ``isinstance`` checks still match.
class _PrintsAsOperator:
    """Prints a binary (or, without an operator, unary ``~``) function as the Python operator in SymPy's Python code
    printer, so that the expression can be evaluated (the string printer keeps the function call, which
    serialization relies on)."""

    OPERATOR = ""

    def _pythoncode(self, printer) -> str:
        operands = [printer._print(arg) for arg in self.args]
        if len(operands) == 1:
            return f"(~({operands[0]}))"
        return f"(({operands[0]}) {self.OPERATOR} ({operands[1]}))"


class __bitwise_and(_PrintsAsOperator, bitwise_and):
    OPERATOR = "&"


class __bitwise_or(_PrintsAsOperator, bitwise_or):
    OPERATOR = "|"


class __bitwise_xor(_PrintsAsOperator, bitwise_xor):
    OPERATOR = "^"


class __bitwise_invert(_PrintsAsOperator, bitwise_invert):
    pass


class __left_shift(_PrintsAsOperator, left_shift):
    OPERATOR = "<<"


class __right_shift(_PrintsAsOperator, right_shift):
    OPERATOR = ">>"


class ROUND(sympy.Function):
    @classmethod
    def eval(cls, x):
        """
        Evaluates rounding to integer.

        :param x: Value to round.
        :return: Return value (literal or symbolic).
        """
        if x.is_Number:
            return round(x)

    def _eval_is_integer(self):
        return True


class Is(sympy.Function):
    pass


class IsNot(sympy.Function):
    pass


class Attr(sympy.Function):
    """
    Represents a get-attribute call on a function, equivalent to ``a.b`` in Python.
    """

    @property
    def free_symbols(self):
        # Report the member as a single ``a.b`` symbol, not the free symbols of its
        # parts. An array-access member (``a.b[i]``) is a ``Subscript`` wrapping the
        # ``Attr``, so ``args[1]`` is always the plain attribute name.
        return {sympy.Symbol(f"{self.args[0]}.{self.args[1]}")}

    def __str__(self):
        return f"{self.args[0]}.{self.args[1]}"

    def _subs(self, *args, **kwargs):
        return Attr(self.args[0].subs(*args, **kwargs), self.args[1].subs(*args, **kwargs))


class Subscript(sympy.Function):
    """
    Represents a subscript expression, equivalent to ``a[i, j, ...]`` in Python.

    The first argument is the subscripted expression; the remaining arguments are
    the (single-point) indices.
    """

    @property
    def free_symbols(self):
        # The subscripted container is a data access, not a free symbol; only the
        # indices contribute. The container is reported by :func:`arrays` instead.
        return set().union(*(a.free_symbols for a in self.args[1:])) if len(self.args) > 1 else set()

    def __str__(self):
        indices = ", ".join(str(a) for a in self.args[1:])
        return f"{self.args[0]}[{indices}]"

    def _subs(self, *args, **kwargs):
        return Subscript(*(a.subs(*args, **kwargs) for a in self.args))


def sympy_intdiv_fix(expr):
    """Fix for SymPy printing out reciprocal values when they should be
    integral in "ceiling/floor" sympy functions.
    """
    nexpr = expr
    if not isinstance(expr, sympy.Basic):
        return expr

    # The properties avoid matching the silly case "ceiling(N/32)" as
    # ceiling of 1/N and 1/32
    a = sympy.Wild("a", properties=[lambda k: k.is_Symbol or k.is_Integer])
    b = sympy.Wild("b", properties=[lambda k: (k.is_Symbol or k.is_Integer) and k != 1])
    c = sympy.Wild("c")
    d = sympy.Wild("d")

    processed = 1
    while processed > 0:
        processed = 0
        for ceil in nexpr.find(sympy.ceiling):
            # Simple ceiling
            m = ceil.match(sympy.ceiling(a / b))
            if m is not None:
                nexpr = nexpr.subs(ceil, ceiling_division(m[a], m[b]))
                processed += 1
                continue
            # Match ceiling of multiplication with our custom integer functions
            m = ceil.match(sympy.ceiling(a * int_floor(c, d)))
            if m is not None:
                nexpr = nexpr.subs(ceil, m[a] * int_floor(m[c], m[d]))
                processed += 1
                continue
            m = ceil.match(sympy.ceiling(a * int_ceil(c, d)))
            if m is not None:
                nexpr = nexpr.subs(ceil, m[a] * int_ceil(m[c], m[d]))
                processed += 1
                continue
            # Composite numerator or divisor (nested ceilings included); sympy also distributes a sum, e.g. "ceiling((N - 9) / 2)": recombine it
            numerator, denominator = sympy.fraction(sympy.together(ceil.args[0]))
            if denominator != 1 and numerator.is_integer and denominator.is_integer:
                nexpr = nexpr.subs(ceil, ceiling_division(numerator, denominator))
                processed += 1
                continue
        for floor in nexpr.find(sympy.floor):
            # Simple floor
            m = floor.match(sympy.floor(a / b))
            if m is not None:
                nexpr = nexpr.subs(floor, py_floor(m[a], m[b]))
                processed += 1
                continue
            # Composite numerator or divisor (nested floors included); sympy also distributes a sum, e.g. "(N - 9) // 2" is "floor(N/2 - 9/2)": recombine it
            numerator, denominator = sympy.fraction(sympy.together(floor.args[0]))
            if denominator != 1 and numerator.is_integer and denominator.is_integer:
                nexpr = nexpr.subs(floor, py_floor(numerator, denominator))
                processed += 1
                continue
    return nexpr


def sympy_divide_fix(expr):
    """Fix SymPy printouts where integer division such as "tid/2" turns
    into ".5*tid".
    """
    nexpr = expr
    if not isinstance(expr, sympy.Basic):
        return expr

    int_floor = sympy.Function("int_floor")

    processed = 1
    while processed > 0:
        processed = 0
        for candidate in nexpr.find(sympy.Mul):
            for i, arg in enumerate(candidate.args):
                if isinstance(arg, sympy.Number) and abs(arg) >= 1:
                    continue
                if isinstance(arg, sympy.Number) and (1 / arg) == int(1 / arg):
                    ri = i
                    break
            else:
                continue
            nexpr = nexpr.subs(
                candidate,
                int_floor(sympy.Mul(*(candidate.args[:ri] + candidate.args[ri + 1 :])), int(1 / candidate.args[ri])),
            )
            processed += 1

    return nexpr


@cache
def _cached_sympy_pattern():
    """
    Cache sympy pattern for `min(a, b) + c`  and `max(a, b) + c`.

    Those patterns are (surprisingly) costly to create. Since they are pattern (similar to a regex),
    they can be constructed once and then re-used in subsequent calls. Greatly reduces the overhead
    of `simplify_ext()`  (see below).
    """
    a = sympy.Wild("a")
    b = sympy.Wild("b")
    c = sympy.Wild("c")
    min_pattern = sympy.Min(a, b) + c
    max_pattern = sympy.Max(a, b) + c
    return min_pattern, max_pattern, a, b, c


def simplify_ext(expr):
    """
    An extended version of simplification with expression fixes for sympy.

    :param expr: A sympy expression.
    :return: Simplified version of the expression.
    """
    if not isinstance(expr, sympy.Basic):
        return expr

    # Push expressions into both sides of min/max.
    # Example: Min(N, 4) + 1 => Min(N + 1, 5)
    # Guarded by a quick check if `expr` is an addition because matching is an expensive operation.
    if expr.is_Add:
        min_ab_plus_c, max_ab_plus_c, a, b, c = _cached_sympy_pattern()
        matches = expr.match(min_ab_plus_c)
        if matches is not None:
            return sympy.Min(matches[a] + matches[c], matches[b] + matches[c])
        matches = expr.match(max_ab_plus_c)
        if matches is not None:
            return sympy.Max(matches[a] + matches[c], matches[b] + matches[c])
    return expr


def evaluate_optional_arrays(expr, sdfg):
    """
    Evaluate Is(...) and IsNot(...) expressions for arrays.

    :param expr: The symbolic expression to evaluate.
    :param sdfg: SDFG that contains arrays.
    :return: A simplified version of the expression.
    """
    if not isinstance(expr, sympy.Basic):
        return expr

    none = symbol("NoneSymbol")

    def _process_is(elem: Is | IsNot):
        if elem.args[0] == none:
            if elem.args[1] == none:  # Both arguments are None
                return True
            cand = str(elem.args[1])
            if cand in sdfg.arrays and sdfg.arrays[cand].optional is False:
                # Equivalent to `None is x` for a non-optional x
                return False

        elif elem.args[1] == none:
            cand = str(elem.args[0])
            if cand in sdfg.arrays and sdfg.arrays[cand].optional is False:
                # Equivalent to `x is None` for a non-optional x
                return False

        # Neither argument is None
        return None

    # Check internal expressions
    reevaluate = False
    for elem in sympy.postorder_traversal(expr):
        if any(a.func is Is or a.func is IsNot for a in elem.args):
            args = list(elem.args)
            for i, a in enumerate(args):
                changed = False
                if a.func is Is:
                    res = _process_is(a)
                    if res is not None:
                        args[i] = sympy.sympify(res)
                        changed = True
                elif a.func is IsNot:
                    res = _process_is(a)
                    if res is not None:
                        args[i] = sympy.sympify(not res)
                        changed = True
                if changed:
                    elem._args = tuple(args)
                    reevaluate = True
    if reevaluate:  # If an internal expression changed, re-simplify expression as a whole
        expr = expr.simplify()

    # Check top-level expression
    if expr.func is Is or expr.func is IsNot:
        res = _process_is(expr)
        if res is not None:
            return sympy.sympify(res if expr.func is Is else not res)

    return expr


_SimpleASTNode = (ast.Constant, ast.Name)
_SimpleASTNodeT = ast.Constant | ast.Name


def __comp_convert_truthy_falsy(node: _SimpleASTNodeT):
    return ast.copy_location(ast.Constant(bool(node.value)), node)


# Convert simple AST node (constant) into a falsy / truthy. Anything other than 0, None, and an empty string '' is
# considered a truthy, while the listed exceptions are considered falsy values - following the semantics of Python's
# bool() builtin.
_convert_truthy_falsy = __comp_convert_truthy_falsy


class PythonOpToSympyConverter(ast.NodeTransformer):
    """
    Replaces various operations with the appropriate SymPy functions to avoid non-symbolic evaluation.
    """

    _ast_to_sympy_comparators = {
        ast.Eq: "Eq",
        ast.Gt: "Gt",
        ast.GtE: "Ge",
        ast.Lt: "Lt",
        ast.LtE: "Le",
        ast.NotEq: "Ne",
        # Python-specific
        ast.In: "In",
        ast.Is: "Is",
        ast.IsNot: "IsNot",
        ast.NotIn: "NotIn",
    }

    _ast_to_sympy_functions = {
        ast.BitAnd: "__bitwise_and",
        ast.BitOr: "__bitwise_or",
        ast.BitXor: "__bitwise_xor",
        ast.Invert: "__bitwise_invert",
        ast.LShift: "__left_shift",
        ast.RShift: "__right_shift",
        ast.FloorDiv: "py_floor",
        ast.Mod: "CMod",
    }

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.Not):
            func_node = ast.copy_location(ast.Name(id=type(node.op).__name__, ctx=ast.Load()), node)
            new_node = ast.Call(func=func_node, args=[self.visit(node.operand)], keywords=[])
            return ast.copy_location(new_node, node)
        elif isinstance(node.op, ast.Invert):
            func_node = ast.copy_location(
                ast.Name(id=self._ast_to_sympy_functions[type(node.op)], ctx=ast.Load()), node
            )
            new_node = ast.Call(func=func_node, args=[self.visit(node.operand)], keywords=[])
            return ast.copy_location(new_node, node)

        # Convert arithmetic expressions of the form "-(a == b)" to ternary operators
        node.operand = self._convert_boolop_to_ifexpr(node.operand)

        return self.generic_visit(node)

    def visit_BinOp(self, node):
        # Convert arithmetic expressions of the form "a + (b == c)" to ternary operators
        node.left = self._convert_boolop_to_ifexpr(node.left)
        node.right = self._convert_boolop_to_ifexpr(node.right)

        if type(node.op) in self._ast_to_sympy_functions:
            func_node = ast.copy_location(
                ast.Name(id=self._ast_to_sympy_functions[type(node.op)], ctx=ast.Load()), node
            )

            new_node = ast.Call(
                func=func_node, args=[self.visit(value) for value in (node.left, node.right)], keywords=[]
            )
            return ast.copy_location(new_node, node)
        return self.generic_visit(node)

    def _convert_boolop_to_ifexpr(self, node: ast.AST):
        if isinstance(node, ast.Compare):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="IfExpr", ctx=ast.Load),
                    args=[node, ast.Constant(value=1), ast.Constant(value=0)],
                    keywords=[],
                ),
                node,
            )
        return node

    def visit_BoolOp(self, node):
        func_node = ast.copy_location(ast.Name(id=type(node.op).__name__, ctx=ast.Load()), node)

        # First two arguments are given as one call
        new_node = ast.Call(func=func_node, args=[self.visit(value) for value in node.values[:2]], keywords=[])
        new_node = ast.copy_location(new_node, node)
        # If more than two arguments, chain bool op calls (``and(and(x,y), z)``)
        for i in range(2, len(node.values)):
            new_node = ast.Call(func=func_node, args=[new_node, self.visit(node.values[i])], keywords=[])
            new_node = ast.copy_location(new_node, node)

        return ast.copy_location(new_node, node)

    def visit_Compare(self, node: ast.Compare):
        if len(node.ops) > 1 or len(node.comparators) > 1:
            raise NotImplementedError
        op = node.ops[0]

        # `X == True/False` and `X != True/False` against a boolean literal. SymPy folds such a
        # comparison to a constant whenever the other operand is not a Symbol -- e.g. an array access
        # `A[i] != True` collapses to `True` (relational.py: "only Booleans can equal Booleans"),
        # silently dropping the guard on serialization/re-parse. Rewrite to pure boolean logic
        # instead: the operand is boolean here (a comparison to a truth literal implies it), so
        # `X == True`/`X != False` -> `X` and `X != True`/`X == False` -> `Not(X)`. This never folds
        # and survives round-tripping. Only fires for a literal True/False operand; ordinary
        # comparisons (`A[i] < rlmin`, `x == 1`) are untouched.
        if isinstance(op, (ast.Eq, ast.NotEq)):
            for literal, other in ((node.left, node.comparators[0]), (node.comparators[0], node.left)):
                if isinstance(literal, ast.Constant) and isinstance(literal.value, bool):
                    visited = self.visit(other)
                    if isinstance(op, ast.NotEq) == bool(literal.value):  # X != True or X == False
                        visited = ast.Call(func=ast.Name(id="Not", ctx=ast.Load()), args=[visited], keywords=[])
                    return ast.copy_location(visited, node)

        arguments = [node.left, node.comparators[0]]

        # Ensure constant values in boolean comparisons are interpreted als booleans.
        if isinstance(node.left, ast.Compare) and isinstance(node.comparators[0], _SimpleASTNode):
            arguments[1] = _convert_truthy_falsy(node.comparators[0])
        elif isinstance(node.left, _SimpleASTNode) and isinstance(node.comparators[0], ast.Compare):
            arguments[0] = _convert_truthy_falsy(node.left)

        func_node = ast.copy_location(ast.Name(id=self._ast_to_sympy_comparators[type(op)], ctx=ast.Load()), node)
        new_node = ast.Call(func=func_node, args=[self.visit(arg) for arg in arguments], keywords=[])
        return ast.copy_location(new_node, node)

    def visit_Constant(self, node):
        if node.value is None:
            return ast.copy_location(ast.Name(id="NoneSymbol", ctx=ast.Load()), node)
        return self.generic_visit(node)

    def visit_NameConstant(self, node):
        return self.visit_Constant(node)

    def visit_IfExp(self, node):
        new_node = ast.Call(
            func=ast.Name(id="IfExpr", ctx=ast.Load),
            args=[self.visit(node.test), self.visit(node.body), self.visit(node.orelse)],
            keywords=[],
        )
        return ast.copy_location(new_node, node)

    def visit_Subscript(self, node):
        # Collect the index expressions. A tuple slice (``a[i, j]``) becomes
        # multiple arguments to ``Subscript``; a single index becomes one argument.
        slice_node = node.slice
        if isinstance(slice_node, ast.Tuple):
            indices = list(slice_node.elts)
        else:
            indices = [slice_node]

        # Range/slice expressions cannot be represented as symbolic expressions.
        for idx in indices:
            if isinstance(idx, ast.Slice):
                raise SyntaxError(
                    f"Range/slice expressions are not supported in symbolic expressions "
                    f'(got slice in subscript of "{ast.unparse(node)}")'
                )

        # Recursively visit the subscripted value (handles attributes and nested
        # subscripts via visit_Attribute / visit_Subscript).
        value = self.visit(node.value)

        new_node = ast.Call(
            func=ast.Name(id="Subscript", ctx=ast.Load),
            args=[value] + [self.visit(idx) for idx in indices],
            keywords=[],
        )
        return ast.copy_location(new_node, node)

    def visit_Call(self, node):
        # ``dace.int32(x)`` -> ``int32(x)``; visit_Attribute would make it an uncallable ``Attr(dace, int32)``
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "dace"
            and func.attr in TYPECAST_CPP
        ):
            new_node = ast.Call(
                func=ast.Name(id=func.attr, ctx=ast.Load), args=[self.visit(a) for a in node.args], keywords=[]
            )
            return ast.copy_location(new_node, node)
        self.generic_visit(node)
        return node

    def visit_Attribute(self, node):
        new_node = ast.Call(
            func=ast.Name(id="Attr", ctx=ast.Load),
            args=[self.visit(node.value), ast.Name(id=node.attr, ctx=ast.Load)],
            keywords=[],
        )
        return ast.copy_location(new_node, node)


def _construct_function_uncached(func, *args, **kwargs):
    # Construct without SymPy's ``@cacheit`` constructor caches (both
    # ``Function.__new__`` and ``Application.__new__`` are cached, and ``eval``
    # implementations re-enter them) and without evaluation, so that the
    # deserialized tree is exactly the serialized one. Symbol-free arguments
    # keep the regular (evaluating) constructors.
    if (
        isinstance(func, type)
        and issubclass(func, sympy.core.function.Application)
        and not (set(kwargs) - {"evaluate"})
        and not kwargs.get("evaluate", False)
        and any(isinstance(arg, sympy.Basic) and arg.free_symbols for arg in args)
    ):
        return sympy.Basic.__new__(func, *args)
    return func(*args, **kwargs)


# Operator-derived ``__``-prefixed variants for ``_SerializedSymbolicParser._functions``.
# Defined at module level because Python name-mangles identifiers starting with ``__``
# when they appear textually inside a class body.
_SERIALIZED_OPERATOR_FUNCTIONS = {
    "__int_floor": __int_floor,
    "__bitwise_and": __bitwise_and,
    "__bitwise_or": __bitwise_or,
    "__bitwise_xor": __bitwise_xor,
    "__bitwise_invert": __bitwise_invert,
    "__left_shift": __left_shift,
    "__right_shift": __right_shift,
}


class _SerializedSymbolicParser(ast.NodeVisitor):
    """
    Parser for the deterministic expression strings produced by
    :func:`serialize_symbolic`.
    """

    @staticmethod
    def _python_bool(value):
        if value is sympy.true:
            return True
        if value is sympy.false:
            return False
        return value

    @staticmethod
    def _flatten_args(expr_type, *args):
        result = []
        for arg in args:
            if isinstance(arg, expr_type):
                result.extend(arg.args)
            else:
                result.append(arg)
        return result

    @staticmethod
    def _add(*args):
        return sympy.Add._from_args(tuple(args))

    @staticmethod
    def _mul(*args):
        return sympy.Mul._from_args(tuple(args))

    @staticmethod
    def _pow(a, b):
        a = sympy.sympify(a)
        b = sympy.sympify(b)
        # Evaluate pure-numeric powers (8**-1 -> 1/8) so coefficients stay reduced Rationals; an
        # unevaluated Pow reorders surrounding Mul terms on round-trip. TypedConstants keep dtype.
        if (
            _is_sympy_number(a)
            and _is_sympy_number(b)
            and not isinstance(a, TypedConstant)
            and not isinstance(b, TypedConstant)
        ):
            return a**b
        if hasattr(sympy.Pow, "_from_args"):
            return sympy.Pow._from_args((a, b))
        if hasattr(sympy.Pow, "__xnew__"):
            return sympy.Pow.__xnew__(sympy.Pow, a, b)
        return sympy.Pow.__new__.__wrapped__(sympy.Pow, a, b, evaluate=False)

    @staticmethod
    def _binop_add(a, b):
        flat = _SerializedSymbolicParser._flatten_args(sympy.Add, a, b)
        flat.sort(key=sympy.default_sort_key)
        return _SerializedSymbolicParser._add(*flat)

    @staticmethod
    def _binop_mul(a, b):
        args = _SerializedSymbolicParser._flatten_args(sympy.Mul, a, b)
        args.sort(key=sympy.default_sort_key)

        if len(args) > 1:
            args = [arg for arg in args if not _is_sympy_number(arg) or not equal_valued(arg, 1)]

        coeff = sympy.S.One
        nonnumeric_args = []
        for arg in args:
            if not isinstance(arg, TypedConstant) and _is_sympy_number(arg):
                coeff *= arg
            else:
                nonnumeric_args.append(arg)

        if coeff != 1 or not nonnumeric_args:
            args = [coeff] + nonnumeric_args
        else:
            args = nonnumeric_args

        if not args:
            return sympy.Integer(1)
        return _SerializedSymbolicParser._mul(*args)

    @staticmethod
    def _negate(a):
        if isinstance(a, TypedConstant):
            return TypedConstant(-a.value, dtype=a.dtype)
        if isinstance(a, sympy.Number):
            return -a
        return _SerializedSymbolicParser._binop_mul(sympy.S.NegativeOne, a)

    @staticmethod
    def _binop_sub(a, b):
        return _SerializedSymbolicParser._add(
            *_SerializedSymbolicParser._flatten_args(sympy.Add, a, _SerializedSymbolicParser._negate(b))
        )

    @staticmethod
    def _binop_div(a, b):
        # Fold the numeric quotient into one reduced factor (1/3 -> Rational(1, 3))
        # instead of leaving a stray identity 1*(1/3).
        return _SerializedSymbolicParser._binop_mul(a, _SerializedSymbolicParser._pow(b, -1))

    @staticmethod
    def _binop_pow(a, b):
        return _SerializedSymbolicParser._pow(a, b)

    @staticmethod
    def _binop_mod(a, b):
        return _construct_function_uncached(CMod, a, b)

    @staticmethod
    def _unary_minus(a):
        return _SerializedSymbolicParser._negate(a)

    @staticmethod
    def _piecewise(*branches):
        # Each branch is an ``(expression, condition)`` tuple, which SymPy converts to its own pair type
        return sympy.Piecewise(*branches, evaluate=False)

    _binops = {
        ast.Add: _binop_add,
        ast.Sub: _binop_sub,
        ast.Mult: _binop_mul,
        ast.Div: _binop_div,
        ast.Pow: _binop_pow,
        ast.Mod: _binop_mod,
        ast.FloorDiv: lambda a, b: _construct_function_uncached(py_floor, a, b),
        # SymPy prints logical And/Or as ``&`` and ``|``; bitwise operations are serialized as function calls
        ast.BitAnd: sympy.And,
        ast.BitOr: sympy.Or,
    }
    _unaryops = {
        ast.UAdd: lambda a: +a,
        ast.USub: _unary_minus,
        ast.Not: lambda a: _construct_function_uncached(sympy.Not, a),
        ast.Invert: lambda a: _construct_function_uncached(bitwise_invert, a),
    }
    _comparators = {
        ast.Eq: sympy.Eq,
        ast.NotEq: sympy.Ne,
        ast.Gt: sympy.Gt,
        ast.GtE: sympy.Ge,
        ast.Lt: sympy.Lt,
        ast.LtE: sympy.Le,
        ast.Is: Is,
        ast.IsNot: IsNot,
    }
    _functions = {
        "abs": sympy.Abs,
        "Abs": sympy.Abs,
        "min": sympy.Min,
        "Min": sympy.Min,
        "max": sympy.Max,
        "Max": sympy.Max,
        "floor": sympy.floor,
        "ceil": sympy.ceiling,
        "ceiling": sympy.ceiling,
        "sqrt": sympy.sqrt,
        "round": ROUND,
        "And": AND,
        "Or": OR,
        "Not": sympy.Not,
        "Eq": sympy.Eq,
        "Ne": sympy.Ne,
        "Gt": sympy.Gt,
        "Ge": sympy.Ge,
        "Lt": sympy.Lt,
        "Le": sympy.Le,
        "int_floor": int_floor,
        "py_floor": py_floor,
        "int_ceil": int_ceil,
        "ipow": ipow,
        "IfExpr": IfExpr,
        "Sum": sympy.Sum,
        "Product": sympy.Product,
        "Piecewise": _piecewise,
        **MODULO_FUNCTIONS,
        "Attr": Attr,
        "BitwiseAnd": bitwise_and,
        "BitwiseOr": bitwise_or,
        "BitwiseXor": bitwise_xor,
        "BitwiseNot": bitwise_invert,
        "bitwise_and": bitwise_and,
        "bitwise_or": bitwise_or,
        "bitwise_xor": bitwise_xor,
        "bitwise_invert": bitwise_invert,
        "LeftShift": left_shift,
        "RightShift": right_shift,
        "left_shift": left_shift,
        "right_shift": right_shift,
        "pyindex": pyindex,
        "id": sympy.Symbol("id"),
        "diag": sympy.Symbol("diag"),
        "jn": sympy.Symbol("jn"),
        **_SERIALIZED_OPERATOR_FUNCTIONS,
    }
    _constants = {
        "True": sympy.true,
        "False": sympy.false,
        "None": symbol("NoneSymbol"),
        "NoneSymbol": symbol("NoneSymbol"),
        "pi": sympy.pi,
        "E": sympy.E,
        "I": sympy.I,
        "oo": sympy.oo,
        "nan": sympy.nan,
    }

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Name(self, node):
        if node.id in self._constants:
            return self._constants[node.id]
        if node.id == _SERIALIZED_UNDEFINED_SYMBOL:
            return UndefinedSymbol()
        if node.id.startswith(_SERIALIZED_SYMBOL_PREFIX):
            return symbol(node.id[len(_SERIALIZED_SYMBOL_PREFIX) :])
        try:
            return getattr(dtypes, node.id)
        except AttributeError as ex:
            raise TypeError(f'Unknown symbolic identifier "{node.id}"') from ex

    def visit_Constant(self, node):
        if isinstance(node.value, bool):
            return sympy.true if node.value else sympy.false
        if node.value is None:
            return symbol("NoneSymbol")
        if isinstance(node.value, int):
            return sympy.Integer(node.value)
        if isinstance(node.value, float):
            return sympy.Float(node.value)
        if isinstance(node.value, complex):
            return TypedConstant(node.value, dtypes.complex128)
        raise TypeError(f"Unsupported literal {node.value!r}")

    def visit_Tuple(self, node):
        # Limits of a Sum/Product or a branch of a Piecewise
        return sympy.Tuple(*(self.visit(element) for element in node.elts))

    def visit_UnaryOp(self, node):
        return self._unaryops[type(node.op)](self.visit(node.operand))

    def visit_BinOp(self, node):
        return self._binops[type(node.op)](self.visit(node.left), self.visit(node.right))

    def visit_BoolOp(self, node):
        values = [self.visit(v) for v in node.values]
        if isinstance(node.op, ast.And):
            result = values[0]
            for value in values[1:]:
                result = _construct_function_uncached(AND, result, value)
            return result
        result = values[0]
        for value in values[1:]:
            result = _construct_function_uncached(OR, result, value)
        return result

    def visit_Compare(self, node):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise NotImplementedError("Chained comparisons are not supported in symbolic deserialization")
        return _construct_function_uncached(
            self._comparators[type(node.ops[0])], self.visit(node.left), self.visit(node.comparators[0])
        )

    def visit_IfExp(self, node):
        return _construct_function_uncached(
            IfExpr, self.visit(node.test), self.visit(node.body), self.visit(node.orelse)
        )

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "__dace_typed_const__":
            value = ast.literal_eval(node.args[0])
            suffix = ast.literal_eval(node.args[1])
            try:
                dtype = dtypes.literal_suffix_to_typeclass(suffix)
            except KeyError as ex:
                raise TypeError(f'Invalid type suffix "{suffix}" in typed constant') from ex
            # Keep ``7f64`` integer-valued and ``7.0f64`` float-valued so each
            # form round-trips back to itself.
            looks_like_float = any(c in value for c in ".eE")
            if dtype in (dtypes.float16, dtypes.float32, dtypes.float64) and looks_like_float:
                value = float(value)
            else:
                value = int(value)
            return TypedConstant(value, dtype)

        if isinstance(node.func, ast.Name) and node.func.id == "symbol":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
                raise TypeError("symbol(...) expects its first argument to be a serialized symbol name")
            symname = node.args[0].id
            if not symname.startswith(_SERIALIZED_SYMBOL_PREFIX):
                raise TypeError("symbol(...) expects its first argument to be a serialized symbol name")
            symname = symname[len(_SERIALIZED_SYMBOL_PREFIX) :]
            kwargs = {kw.arg: self._python_bool(self.visit(kw.value)) for kw in node.keywords}
            dtype = kwargs.pop("dtype", DEFAULT_SYMBOL_TYPE)
            return symbol(symname, dtype=dtype, **kwargs)

        if isinstance(node.func, ast.Name) and node.func.id == "SymExpr":
            args = [self.visit(arg) for arg in node.args]
            return SymExpr(*args)

        if isinstance(node.func, ast.Name) and node.func.id in dtypes.CTYPE_TO_TYPECLASS and len(node.args) == 1:
            value = self.visit(node.args[0])
            if isinstance(value, sympy.Basic) and value.free_symbols:
                # Only constants can be stored with another type. In other expressions, the cast is a function call.
                return _construct_function_uncached(sympy.Function(node.func.id), value)
            return _cast_symbolic_value(value, dtypes.CTYPE_TO_TYPECLASS[node.func.id])

        if isinstance(node.func, ast.Name) and node.func.id == "complex" and len(node.args) == 2:
            re = self.visit(node.args[0])
            im = self.visit(node.args[1])
            return TypedConstant(complex(float(re), float(im)), dtypes.complex128)

        func = self._resolve_function(node.func)
        args = [self.visit(arg) for arg in node.args]
        if isinstance(func, dtypes.typeclass):
            if len(args) != 1:
                raise TypeError(f"Type conversion {func} expects one argument")
            return _cast_symbolic_value(args[0], func)

        kwargs = {kw.arg: self.visit(kw.value) for kw in node.keywords}
        return _construct_function_uncached(func, *args, **kwargs)

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "dace":
            try:
                return getattr(dtypes, node.attr)
            except AttributeError as ex:
                raise TypeError(f'Unknown DaCe dtype "{node.attr}"') from ex
        return _construct_function_uncached(Attr, self.visit(node.value), symbol(node.attr))

    def generic_visit(self, node):
        raise TypeError(f"Unsupported node in symbolic deserialization: {type(node).__name__}")

    def _resolve_function(self, node):
        if isinstance(node, ast.Name):
            if node.id in self._functions:
                return self._functions[node.id]
            return sympy.Function(node.id)
        if isinstance(node, ast.Attribute):
            resolved = self.visit(node)
            if isinstance(resolved, dtypes.typeclass):
                return resolved
        raise TypeError(f"Unsupported symbolic function {ast.dump(node)}")


def _cast_symbolic_value(value, dtype: dtypes.typeclass):
    if isinstance(value, SymExpr):
        return SymExpr(_cast_symbolic_value(value.expr, dtype), _cast_symbolic_value(value.approx, dtype))
    if isinstance(value, symbol):
        return symbol(value.name, dtype=dtype, **value.assumptions0)
    if isinstance(value, TypedConstant):
        return TypedConstant(value.value, dtype=dtype)
    if isinstance(value, (sympy.Integer, sympy.Float, int, float, numpy.generic)):
        return TypedConstant(value, dtype=dtype)
    # Non-constant composite expressions are preserved as explicit casts so they
    # can round-trip even when no constant/symbol dtype rewrite is possible.
    return _construct_function_uncached(sympy.Function(f"dace.{dtype.to_string()}"), value)


class DaceSympySerializer(sympy.printing.str.StrPrinter):
    def _print_Symbol(self, expr):
        if expr.name == "?":
            return "$?"
        if expr.name == "NoneSymbol":
            return "None"
        if isinstance(expr, symbol):
            # Prefer the dtype the enclosing scope declares for this name over the
            # instance's own (possibly default-minted) dtype; a name the scope does not
            # declare keeps the instance dtype (the authority only overrides).
            dtype = _SERIALIZATION_SYMBOL_DTYPES.get().get(expr.name, expr.dtype)
            kwargs = _symbol_serializer_kwargs(expr, dtype)
            if not kwargs:
                return f"${expr.name}"
            kwlist = ", ".join(f"{key}={value}" for key, value in kwargs.items())
            return f"symbol(${expr.name}, {kwlist})"
        return f"${expr.name}"

    def _print_TypedConstant(self, expr):
        return _typed_constant_to_string(expr)

    def _print_Integer(self, expr):
        return super()._print_Integer(expr)

    def _print_Float(self, expr):
        nf = sympy_numeric_fix(expr)
        if not math.isfinite(float(nf)):
            # The value exceeds a C double (e.g. Fortran ``HUGE``, just over the max):
            # let sympy print its own shortest decimal instead of overflowing through
            # ``float()`` to a spurious ``inf`` (which would then render as ``inf.0``).
            return super()._print_Float(nf)
        return _format_float(float(nf))

    def _print_Add(self, expr):
        # Sort arguments deterministically using SymPy's default_sort_key
        sorted_args = sorted(expr.args, key=sympy.core.sorting.default_sort_key)

        # Flatten the sorted arguments
        flat_args = []

        def _flatten(args):
            for arg in args:
                if isinstance(arg, sympy.Add):
                    _flatten(sorted(arg.args, key=sympy.core.sorting.default_sort_key))
                else:
                    flat_args.append(arg)

        _flatten(sorted_args)

        parts = []
        for i, arg in enumerate(flat_args):
            # Extract sign for printing
            negative = False
            if isinstance(arg, (sympy.Number, TypedConstant)) and arg < 0:
                negative = True
                arg = -arg
            elif isinstance(arg, sympy.Basic) and arg.could_extract_minus_sign():
                negative = True
                arg = -arg

            rendered = self._print(arg)
            if i == 0:
                parts.append(f"-{rendered}" if negative else rendered)
            else:
                parts.append(f" {'-' if negative else '+'} {rendered}")
        return "".join(parts)

    def _print_Mul(self, expr):
        sorted_args = sorted(expr.args, key=sympy.default_sort_key)

        flat_args = []

        def _flatten(args):
            for arg in args:
                if isinstance(arg, sympy.Mul):
                    _flatten(sorted(arg.args, key=sympy.default_sort_key))
                else:
                    flat_args.append(arg)

        _flatten(sorted_args)

        if len(flat_args) > 1:
            flat_args = [arg for arg in flat_args if not _is_sympy_number(arg) or not equal_valued(arg, 1)]

        coeff = sympy.S.One
        nonnumeric_args = []
        for arg in flat_args:
            # Fold only genuine numbers (Integer/Rational/Float). `_is_sympy_number` also matches
            # `is_number` composites (pi, sqrt(2), I, (-1)**(1/3)); folding one into `coeff` rebuilds
            # this same Mul, and `self._print(coeff)` below would then recurse forever.
            if isinstance(arg, sympy.Number) and not isinstance(arg, TypedConstant):
                coeff *= arg
            else:
                nonnumeric_args.append(arg)

        if coeff != 1 or not nonnumeric_args:
            flat_args = [coeff] + nonnumeric_args
        else:
            flat_args = nonnumeric_args

        parts = []
        for arg in flat_args:
            rendered = self._print(arg)
            if isinstance(arg, sympy.Add):
                rendered = f"({rendered})"
            parts.append(rendered)
        return "*".join(parts) if parts else "1"


# SymPy integer types that ``DaceSympySerializer`` prints as their value
_PLAIN_INTEGER_TYPES = (sympy.Integer, type(sympy.S.One), type(sympy.S.Zero), type(sympy.S.NegativeOne))


def _serialize_symbolic_uncached(expr: SymbolicType | int | float | numpy.number) -> str:
    if isinstance(expr, SymExpr):
        return f"SymExpr({serialize_symbolic(expr.expr)}, {serialize_symbolic(expr.approx)})"
    if isinstance(expr, TypedConstant):
        return _typed_constant_to_string(expr)
    if isinstance(expr, numpy.generic):
        return _typed_constant_to_string(TypedConstant(expr, dtypes.dtype_to_typeclass(type(expr))))
    if isinstance(expr, int) and not isinstance(expr, bool):
        return str(expr)
    if isinstance(expr, float):
        return sympy.printing.str.sstr(expr)
    if isinstance(expr, sympy.Basic):
        # Fast paths for the most common expressions (integers and lone symbols), printed as the serializer would
        expr_type = type(expr)
        if expr_type in _PLAIN_INTEGER_TYPES:
            return str(expr.p)
        if expr_type is symbol or expr_type is sympy.Symbol:
            return DaceSympySerializer()._print_Symbol(expr)
        # SymPy equality ignores the dtypes of DaCe symbols, which are printed, so they are part of the key
        scope_dtypes = _SERIALIZATION_SYMBOL_DTYPES.get()
        symbol_dtypes = frozenset((s.name, scope_dtypes.get(s.name, s.dtype)) for s in expr.atoms(symbol))
        return _serialize_sympy_expression(expr, symbol_dtypes)
    return str(expr)


@lru_cache(maxsize=16384)
def _serialize_sympy_expression(expr: sympy.Basic, symbol_dtypes: frozenset[tuple[str, "dtypes.typeclass"]]) -> str:
    """
    Serializes a SymPy expression. The result only depends on the expression and on the dtypes its DaCe symbols are
    serialized with (``symbol_dtypes``, which the caller computes from the current scope), so it is cached.
    """
    return DaceSympySerializer().doprint(expr)


def serialize_symbolic(expr):
    return _serialize_symbolic_uncached(expr)


@lru_cache(maxsize=16384, typed=True)
def deserialize_symbolic(expr) -> SymbolicType:
    """Deserialize a string produced by :func:`serialize_symbolic`."""
    if isinstance(expr, (SymExpr, sympy.Basic)):
        return expr
    if isinstance(expr, numpy.generic):
        return TypedConstant(expr, dtypes.dtype_to_typeclass(type(expr)))
    if isinstance(expr, int) and not isinstance(expr, bool):
        return sympy.Integer(expr)
    if isinstance(expr, float):
        return sympy.Float(expr)
    if not isinstance(expr, str):
        return expr
    if expr in ("?", "$?"):
        return UndefinedSymbol()

    # Symbols are rewritten first because typed-literal replacement introduces
    # helper calls, and keeping the substitutions one-way avoids reparsing the
    # generated helper identifiers.
    expr = expr.replace("$?", _SERIALIZED_UNDEFINED_SYMBOL)
    expr = _SERIALIZED_SYMBOL.sub(lambda m: f"{_SERIALIZED_SYMBOL_PREFIX}{m.group('name')}", expr)
    expr = _SERIALIZED_TYPED_COMPLEX_CONSTANT.sub(_rewrite_typed_complex, expr)
    expr = _SERIALIZED_TYPED_CONSTANT.sub(
        lambda m: f"__dace_typed_const__({m.group('value')!r}, {m.group('suffix')!r})", expr
    )
    return _SerializedSymbolicParser().visit(ast.parse(expr, mode="eval"))


def _rewrite_typed_complex(m: re.Match) -> str:
    dtype = "complex64" if m.group("csuffix") == "c64" else "complex128"
    re_val = m.group("re") or "0"
    sign = "-" if m.group("op") == "-" else ""
    return f"dace.{dtype}(complex({re_val}, {sign}{m.group('im')}))"


def _parsed_equality(relation: type[sympy.Rel], left: Any, right: Any) -> sympy.Basic:
    """
    Creates ``left == right`` or ``left != right`` while parsing a string. Names without a known type become integer
    symbols, for which SymPy decides that ``x == 2.5`` is false, although ``x`` can be a floating-point container.
    """
    operands = sympy.Tuple(left, right)
    if any(not number.is_Integer for number in operands.atoms(sympy.Number)):
        untyped = [each for each in operands.free_symbols if not isinstance(each, symbol)]
        operands = operands.xreplace({each: symbol(each.name, dtypes.float64) for each in untyped})
    return relation(*operands)


_PYSTR2SYM_locals = {
    "abs": sympy.Abs,
    "min": sympy.Min,
    "max": sympy.Max,
    "True": sympy.true,
    "False": sympy.false,
    "GtE": sympy.Ge,
    "LtE": sympy.Le,
    "Eq": lambda left, right: _parsed_equality(sympy.Eq, left, right),
    "Ne": lambda left, right: _parsed_equality(sympy.Ne, left, right),
    "NotEq": lambda left, right: _parsed_equality(sympy.Ne, left, right),
    "floor": sympy.floor,
    "ceil": sympy.ceiling,
    "round": ROUND,
    # Resolve infinity/NaN names so they survive inside expressions (e.g. ``a + inf``).
    "inf": sympy.oo,
    "nan": sympy.nan,
    # Convert and/or to special sympy functions to avoid boolean evaluation
    "And": AND,
    "Or": OR,
    "var": sympy.Symbol("var"),
    "root": sympy.Symbol("root"),
    "arg": sympy.Symbol("arg"),
    "Is": Is,
    "IsNot": IsNot,
    "BitwiseAnd": bitwise_and,
    "BitwiseOr": bitwise_or,
    "BitwiseXor": bitwise_xor,
    "BitwiseNot": bitwise_invert,
    "bitwise_and": bitwise_and,
    "bitwise_or": bitwise_or,
    "bitwise_xor": bitwise_xor,
    "bitwise_invert": bitwise_invert,
    "__bitwise_and": __bitwise_and,
    "__bitwise_or": __bitwise_or,
    "__bitwise_xor": __bitwise_xor,
    "__bitwise_invert": __bitwise_invert,
    "LeftShift": left_shift,
    "left_shift": left_shift,
    "RightShift": right_shift,
    "right_shift": right_shift,
    "__left_shift": __left_shift,
    "__right_shift": __right_shift,
    "int_floor": int_floor,
    "py_floor": py_floor,
    "__int_floor": __int_floor,
    "int_ceil": int_ceil,
    "ipow": ipow,
    "IfExpr": IfExpr,
    **MODULO_FUNCTIONS,
    "int32": int32,
    "int64": int64,
    "float32": float32,
    "float64": float64,
    "Attr": Attr,
    "Subscript": Subscript,
    "id": sympy.Symbol("id"),
    "diag": sympy.Symbol("diag"),
    "jn": sympy.Symbol("jn"),
}
# _clash1 enables all one-letter variables like N as symbols
# _clash also allows pi, beta, zeta and other common greek letters
_PYSTR2SYM_locals.update(_sympy_clash)


#: Names in an expression that are neither called nor keyword arguments
_VARIABLE_NAME = re.compile(r"(?<![\w.])[A-Za-z_]\w*\b(?!\s*(?:\(|=[^=]))")


def _parsing_names(expr: str) -> dict[str, Any]:
    """
    The names that SymPy should use to parse an expression. Variables can have the same name as a function of SymPy, such
    as ``shape``, ``field`` or ``limit``, or of Python, such as ``bin`` or ``sum``.
    """
    variables = {
        name: symbol(name)
        for name in _VARIABLE_NAME.findall(expr)
        if name not in _PYSTR2SYM_locals and any(callable(getattr(module, name, None)) for module in (sympy, builtins))
    }
    return {**_PYSTR2SYM_locals, **variables} if variables else _PYSTR2SYM_locals


def symbol_replacements(
    symbol_mapping: dict[str | sympy.Basic, Any] | None,
) -> dict[str, sympy.Basic] | None:
    """
    Converts a symbol mapping (e.g., the ``symbol_mapping`` of a nested SDFG node) into a dictionary that
    ``replace_symbols`` replaces all at once. For example, ``{'N': 'M', 'M': 'N'}`` swaps the two symbols rather than
    replacing both with one of them. Identity entries (e.g., ``{'N': 'N'}``) are left out.

    The dictionary is keyed by symbol name: a mapping names its symbols, which have a type of their own that is part
    of their identity (e.g., ``symbol('N')`` is not ``symbol('N', dtype=dace.int64)``).

    :param symbol_mapping: A mapping from symbol names or symbols to expressions, or None.
    :return: The replacement dictionary, or None if the mapping replaces nothing.
    """
    if not symbol_mapping:
        return None
    result = {}
    for key, value in symbol_mapping.items():
        key = str(key)
        value = value if isinstance(value, sympy.Basic) else pystr_to_symbolic(value)
        # Most entries map a symbol to itself; comparing names avoids a structural SymPy comparison
        if isinstance(value, sympy.Symbol) and value.name == key:
            continue
        result[key] = value
    return result or None


def replace_symbols(expr: Any, replacements: dict[str, sympy.Basic] | None) -> Any:
    """
    Replaces the symbols of an expression named in ``replacements`` (see ``symbol_replacements``), all at once and
    whatever their types.

    :param expr: The expression, or a non-symbolic value, which is returned as is.
    :param replacements: Expressions to replace the symbols with, by symbol name, or None.
    :return: The expression with the symbols replaced.
    """
    if not replacements or not isinstance(expr, sympy.Basic):
        return expr
    found = {
        s: replacements[s.name] for s in expr.free_symbols if isinstance(s, sympy.Symbol) and s.name in replacements
    }
    return expr.xreplace(found) if found else expr


def pystr_to_symbolic(expr, symbol_map=None, simplify=None) -> sympy.Basic:
    """
    The visitor reconstructs symbolic expressions with non-evaluating SymPy
    constructors so that serialization round-trips preserve tree structure and
    typed-symbol metadata instead of depending on SymPy's automatic
    simplification and constructor caches.
    """
    # SymPy objects bypass the string-keyed parse cache below and are returned as-is (or simplified).
    # Keep SymExpr intact even when simplify=True, as it carries exact and approximate forms.
    if isinstance(expr, SymExpr):
        return expr
    if isinstance(expr, sympy.Basic):
        return sympy.simplify(expr) if simplify is True else expr
    # Symbol maps may contain unhashable or mutable caller-specific replacements, so only cache plain parsing.
    if symbol_map is None:
        return _pystr_to_symbolic_cached(expr, simplify)
    return _pystr_to_symbolic_uncached(expr, symbol_map, simplify)


@lru_cache(maxsize=16384, typed=True)
def _pystr_to_symbolic_cached(expr, simplify=None) -> sympy.Basic:
    return _pystr_to_symbolic_uncached(expr, None, simplify)


def _pystr_to_symbolic_uncached(expr, symbol_map=None, simplify=None) -> sympy.Basic:
    from dace.frontend.python.astutils import unparse  # Avoid import loops

    if isinstance(expr, str):
        try:
            return sympy.Integer(int(expr))
        except ValueError:
            pass
        try:
            # Parse the literal directly (SymPy is arbitrary-precision); going via
            # Python ``float()`` would round a near-max value (e.g. HUGE) up to inf.
            return sympy.Float(expr)
        except (ValueError, TypeError):
            pass
        if "?" in expr:  # Note that this will convert expressions like "a ? b : c" or "some_func(?)" to UndefinedSymbol
            return UndefinedSymbol()
        if dtypes.validate_name(expr):
            return symbol(expr)

    symbol_map = symbol_map or {}

    if isinstance(expr, str):
        # Sympy processes "not/and/or" as direct evaluation. Replace with And/Or(x, y), Not(x)
        # Also replaces bitwise operations with user-functions since SymPy does not support bitwise operations.
        if _NEEDS_AST_REWRITE.search(expr):
            expr = unparse(PythonOpToSympyConverter().visit(ast.parse(expr).body[0]))

    # TODO: support SymExpr over-approximated expressions
    names = _parsing_names(expr) if isinstance(expr, str) else _PYSTR2SYM_locals
    result = sympy.sympify(expr, names, evaluate=simplify)
    if isinstance(result, bool):
        # SymPy parses the literals ``True``/``False`` to Python bools; keep them as
        # SymPy booleans so they stay distinct from the integers ``1``/``0``.
        result = sympy.true if result else sympy.false
    return sympy_to_dace(result, symbol_map)


@lru_cache(maxsize=2048, typed=True)
def simplify(expr: SymbolicType) -> SymbolicType:
    return sympy.simplify(expr)


def as_number(expr: SymbolicType) -> sympy.Number | None:
    """
    The value of an expression that simplifies to a number (e.g., ``(N + 3) - N``).

    :param expr: The expression.
    :return: The number, or ``None`` if the expression depends on the value of a symbol.
    """
    simplified = simplify(pystr_to_symbolic(expr.expr if isinstance(expr, SymExpr) else expr))
    return simplified if simplified.is_number else None


def as_integer(expr: SymbolicType) -> int | None:
    """
    The value of an expression that is an integer literal. Does not simplify the expression; see ``as_number``.

    :param expr: The expression.
    :return: The value as a Python integer, or ``None`` if the expression is anything else.
    """
    expr = pystr_to_symbolic(expr.expr if isinstance(expr, SymExpr) else expr)
    return int(expr) if expr.is_Integer else None


def affine_coefficients(expr: SymbolicType, sym: sympy.Symbol) -> tuple[SymbolicType, SymbolicType] | None:
    """
    Splits an expression that is affine in a symbol into its coefficient and the remainder.

    :param expr: The expression.
    :param sym: The symbol, which is matched by name.
    :return: ``(a, b)`` with ``expr == a * sym + b``, or ``None`` if the expression is not affine in the symbol.
    """
    # Derivative and value at zero, since ``expand`` and ``coeff`` hung on tiled indices. A derivative that still
    # contains the symbol is the test for a higher degree.
    expr, sym = equalize_symbols(pystr_to_symbolic(expr), sym)
    if not expr.is_polynomial(sym):
        return None
    coefficient = sympy.diff(expr, sym)
    if sym in coefficient.free_symbols:
        return None
    return coefficient, expr.subs(sym, 0)


def integer_quotient(numerator: SymbolicType, denominator: SymbolicType) -> SymbolicType | None:
    """
    Divides two expressions if the result is an integer for all (integer) values of their symbols.

    :param numerator: The dividend.
    :param denominator: The divisor.
    :return: The quotient (e.g., ``M`` for ``M * N / N``), or ``None`` if it is not a polynomial with integer
             coefficients.
    """
    quotient = sympy.cancel(equalize_symbol(sympy.sympify(numerator) / sympy.sympify(denominator)))
    return sympy.expand(quotient) if sympy.fraction(quotient)[1] == 1 else None


def is_zero(expr: SymbolicType) -> bool:
    """
    Whether an expression is zero for all values of its symbols.

    :param expr: The expression.
    :return: ``True`` if the expression simplifies to zero. ``False`` if it does not, also when it may be zero for some
             values of its symbols.
    """
    number = as_number(expr)
    return number is not None and bool(number == 0)


class DaceSympyPrinter(sympy.printing.str.StrPrinter):
    """Several notational corrections for integer math and C++ translation
    that sympy.printing.cxxcode does not provide."""

    def __init__(self, arrays, cpp_mode=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arrays = arrays or set()
        self.cpp_mode = cpp_mode
        # Print floats at the shortest precision that round-trips (``3.14`` instead of
        # ``3.14000000000000``); higher-precision values (e.g. HUGE) still print in full.
        self._settings["full_prec"] = False

    def _print_Float(self, expr):
        nf = sympy_numeric_fix(expr)
        if not math.isfinite(float(nf)):
            # Beyond a double (Fortran ``HUGE``): sympy's own decimal, not ``inf``
            return super()._print_Float(expr)
        return _format_float(float(nf))

    def _print_TypedConstant(self, expr):
        value = self._print(expr.value)
        if self.cpp_mode:
            literal = dtypes.cpp_typed_literal(expr.value, expr.dtype)
            if literal is not None:
                return literal
            return f"{expr.dtype.ctype}({value})"
        return f"dace.{expr.dtype.to_string()}({value})"

    def _print_Function(self, expr):
        if str(expr.func) in self.arrays:
            indices = ", ".join(self._print(arg) for arg in expr.args)
            return f"{expr.func}[{indices}]"
        if self.cpp_mode and str(expr.func) in TYPECAST_CPP:
            return f"{TYPECAST_CPP[str(expr.func)]}({self._print(expr.args[0])})"
        if self.cpp_mode and str(expr.func) == "pyindex":
            # Compilers can vectorize accesses with a conditional expression, as opposed to a modulo operation
            index, size = (self._print(arg) for arg in expr.args)
            return f"((({index}) < 0) ? (({index}) + ({size})) : ({index}))"
        if str(expr.func) == "AND":
            return f"(({self._print(expr.args[0])}) and ({self._print(expr.args[1])}))"
        if str(expr.func) == "OR":
            return f"(({self._print(expr.args[0])}) or ({self._print(expr.args[1])}))"
        if str(expr.func) == "Attr":
            # TODO: We want to check that args[0] is a Structure.
            #       However, this is information is not currently passed from the code generator.
            if self.cpp_mode:
                sep = "->"
            else:
                sep = "."
            if isinstance(expr.args[1], sympy.Function):
                attribute = f"{self._print(expr.args[1].func)}[{','.join(map(self._print, expr.args[1].args))}]"
            else:
                attribute = self._print(expr.args[1])
            return f"{self._print(expr.args[0])}{sep}{attribute}"
            # return f'{self._print(expr.args[0])}.{self._print(expr.args[1])}'
        if str(expr.func) == "Subscript":
            indices = ", ".join(self._print(a) for a in expr.args[1:])
            return f"{self._print(expr.args[0])}[{indices}]"
        # Operator-backed functions: the ``__``-prefixed variants (from the operators)
        # always print as the operator; the bare names do so only in C++ (Python keeps
        # the ``func(a, b)`` spelling so it round-trips).
        name = str(expr.func)
        base = name.removeprefix("__")
        as_operator = name.startswith("__") or self.cpp_mode
        if base == "bitwise_invert" and as_operator:
            return f"(~({self._print(expr.args[0])}))"
        binop = {"bitwise_and": "&", "bitwise_or": "|", "bitwise_xor": "^", "left_shift": "<<", "right_shift": ">>"}
        if base in binop and as_operator:
            return f"(({self._print(expr.args[0])}) {binop[base]} ({self._print(expr.args[1])}))"
        # ``int_floor`` truncates: ``/`` in C++ on integers, the runtime ``int_floor`` on a floating-point quotient,
        # and its function spelling in Python, since ``//`` in an SDFG string floors (``py_floor``).
        if base == "int_floor":
            dividend, divisor = (self._print(arg) for arg in expr.args)
            if self.cpp_mode and expr.args[0].is_integer and expr.args[1].is_integer:
                return f"(({dividend}) / ({divisor}))"
            return f"int_floor({dividend}, {divisor})"
        if str(expr.func) == "ipow" and self.cpp_mode:
            return f"dace::math::ipow({self._print(expr.args[0])}, {self._print(expr.args[1])})"
        if str(expr.func) == "IfExpr":
            cond, tval, fval = (self._print(a) for a in expr.args)
            if self.cpp_mode:
                return f"(({cond}) ? ({tval}) : ({fval}))"
            return f"(({tval}) if ({cond}) else ({fval}))"
        return super()._print_Function(expr)

    def _print_ceiling(self, expr):
        if not self.cpp_mode:
            return super()._print_Function(expr)
        # A known-integer argument has nothing to round up, so it stands on its own and
        # keeps its integer type. Neither C++ spelling works here: libm ``ceil`` widens
        # to ``double``, and the runtime's ``ceiling`` (math.h) has only ``int``, ``float``
        # and ``double`` overloads, so any wider integer type makes the call ambiguous.
        if expr.args[0].is_integer:
            return self._print(expr.args[0])
        return f"ceil({self._print(expr.args[0])})"

    def _print_Mod(self, expr):
        # Floored; ``%`` is C's and agrees only on a nonnegative dividend and a positive divisor
        dividend, divisor = expr.args
        if dividend.is_nonnegative and divisor.is_positive:
            # C++ ``%`` takes integers only; ``c_mod`` agrees here and takes a floating-point remainder too
            if self.cpp_mode and not (dividend.is_integer and divisor.is_integer):
                return f"c_mod({self._print(dividend)}, {self._print(divisor)})"
            return f"(({self._print(dividend)}) % ({self._print(divisor)}))"
        return f"{'py_mod' if self.cpp_mode else 'Mod'}({self._print(dividend)}, {self._print(divisor)})"

    def _print_CMod(self, expr):
        dividend, divisor = expr.args
        # C++ ``%`` takes integers only; ``c_mod`` truncates a floating-point remainder with ``std::fmod``
        if self.cpp_mode and not (dividend.is_integer and divisor.is_integer):
            return f"c_mod({self._print(dividend)}, {self._print(divisor)})"
        return f"(({self._print(dividend)}) % ({self._print(divisor)}))"

    def _print_Equality(self, expr):
        return f"(({self._print(expr.args[0])}) == ({self._print(expr.args[1])}))"

    def _print_Unequality(self, expr):
        return f"(({self._print(expr.args[0])}) != ({self._print(expr.args[1])}))"

    def _print_Not(self, expr):
        return f"(not ({self._print(expr.args[0])}))"

    def _print_And(self, expr):
        # Logical, not bitwise: ``&`` would parse back as ``bitwise_and``
        return "(" + (" && " if self.cpp_mode else " and ").join(f"({self._print(arg)})" for arg in expr.args) + ")"

    def _print_Or(self, expr):
        return "(" + (" || " if self.cpp_mode else " or ").join(f"({self._print(arg)})" for arg in expr.args) + ")"

    def _print_Infinity(self, expr):
        # Print as ``inf`` so it round-trips back to ``oo`` via ``pystr_to_symbolic``.
        return "INFINITY" if self.cpp_mode else "inf"

    def _print_NegativeInfinity(self, expr):
        return "-INFINITY" if self.cpp_mode else "-inf"

    def _print_NaN(self, expr):
        return "NAN" if self.cpp_mode else "nan"

    def _print_BooleanTrue(self, expr):
        return "true" if self.cpp_mode else "True"

    def _print_BooleanFalse(self, expr):
        return "false" if self.cpp_mode else "False"

    def _print_Symbol(self, expr):
        if expr.name == "NoneSymbol":
            return "nullptr" if self.cpp_mode else "None"
        return super()._print_Symbol(expr)

    def _print_Pow(self, expr):
        base = self._print(expr.args[0])
        exponent = self._print(expr.args[1])

        # Special case for square root
        if self.cpp_mode:
            try:
                if float(exponent) == 0.5:
                    return f"dace::math::sqrt({base})"
            except ValueError:
                pass

        # Special case for integer powers
        try:
            int_exp = int(exponent)
            if int_exp == 0:
                return "1"
            negative = int_exp < 0
            if negative:
                int_exp = -int_exp
            res = f"({base})"
            for _ in range(1, int_exp):
                res += f" * ({base})"

            if negative:
                res = f"reciprocal({res})"
            return res
        except ValueError:
            if self.cpp_mode:
                return f"dace::math::pow({self._print(expr.args[0])}, {self._print(expr.args[1])})"
            else:
                return f"({self._print(expr.args[0])}) ** ({self._print(expr.args[1])})"


@lru_cache(maxsize=16384, typed=True)
def symstr(sym, arrayexprs: frozenset[str] | None = None, cpp_mode=False) -> str:
    """
    Convert a symbolic expression to a compilable expression.

    :param sym: Symbolic expression to convert.
    :param arrayexprs: Set of names of arrays, used to convert SymPy
                       user-functions back to array expressions.
    :param cpp_mode: If True, returns a C++-compilable expression. Otherwise,
                     returns a Python expression.
    :return: Expression in string format depending on the value of ``cpp_mode``.
    """

    if isinstance(sym, SymExpr):
        return symstr(sym.expr, arrayexprs, cpp_mode=cpp_mode)

    # Infinity, NaN and booleans are atomic constants: ``sympy_numeric_fix`` rejects
    # the first two and booleans are not ``Number``s, so the generic path below would
    # wrap them in parentheses that no longer round-trip. Print them bare instead.
    if isinstance(
        sym,
        (
            sympy.core.numbers.Infinity,
            sympy.core.numbers.NegativeInfinity,
            sympy.core.numbers.NaN,
            sympy.logic.boolalg.BooleanAtom,
        ),
    ):
        return DaceSympyPrinter(arrayexprs, cpp_mode).doprint(sym)

    try:
        sym = sympy_numeric_fix(sym)
        sym = sympy_intdiv_fix(sym)
        sym = sympy_divide_fix(sym)

        sstr = DaceSympyPrinter(arrayexprs, cpp_mode).doprint(sym)

        if (
            isinstance(sym, symbol)
            or isinstance(sym, sympy.Symbol)
            or isinstance(sym, (sympy.Number, TypedConstant))
            or dtypes.isconstant(sym)
        ):
            return sstr
        else:
            return "(" + sstr + ")"
    except (AttributeError, TypeError, ValueError):
        sstr = DaceSympyPrinter(arrayexprs, cpp_mode).doprint(sym)
        return "(" + sstr + ")"


def safe_replace(
    mapping: dict[SymbolicType | str, SymbolicType | str],
    replace_callback: Callable[[dict[str, str]], None],
    value_as_string: bool = False,
) -> None:
    """
    Safely replaces symbolic expressions that may clash with each other via a
    two-step replacement. For example, the mapping ``{M: N, N: M}`` would be
    translated to replacing ``{N, M} -> __dacesym_{N, M}`` followed by
    ``__dacesym{N, M} -> {M, N}``.

    :param mapping: The replacement dictionary.
    :param replace_callback: A callable function that receives a replacement
                             dictionary and performs the replacement (can be
                             unsafe).
    :param value_as_string: Replacement values are replaced as strings rather
                            than symbols.
    """
    # First, filter out direct (to constants) and degenerate (N -> N) replacements
    repl = {}
    invrepl = {}
    symbolic_repl = {}
    for k, v in mapping.items():
        # Degenerate
        if str(k) == str(v):
            continue

        # Not symbolic
        try:
            if not value_as_string:
                v = pystr_to_symbolic(v)
        except (TypeError, ValueError, AttributeError, sympy.SympifyError):
            repl[k] = v
            continue

        # Constant
        try:
            # NOTE: we could also write `float(v)` to test for constants, however, this is
            #   relatively slow. It is faster to transform the symbol `v` into a string and
            #   then check if that is a constant by converting it to a `float` (under the
            #   assumption that we have nothing higher than a `float`).
            float(str(v))
            repl[k] = v
            continue
        except (TypeError, ValueError, AttributeError):
            pass

        # Otherwise, symbolic replacement
        symbolic_repl[str(k)] = v

    # Two-step replacement is only needed when replaced keys (including ones mapped to constants) appear in the
    # symbolic values (e.g., {M: N, N: M} or {M: N, N: 5}), as the callback may replace sequentially
    if symbolic_repl:
        keys = set(symbolic_repl.keys()) | {str(k) for k in repl.keys()}
        overlap = False
        for v in symbolic_repl.values():
            try:
                vsyms = {str(s) for s in pystr_to_symbolic(v).free_symbols}
            except (TypeError, ValueError, AttributeError, sympy.SympifyError):
                overlap = True  # Cannot analyze, be safe
                break
            if keys & vsyms:
                overlap = True
                break
        if overlap:
            for k, v in symbolic_repl.items():
                repl[k] = f"__dacesym_{k}"
                invrepl[f"__dacesym_{k}"] = v
        else:
            repl.update(symbolic_repl)

    if len(repl) == 0:
        return

    # Make the two-step replacement
    replace_callback(repl)
    if len(invrepl) == 0:
        return
    replace_callback(invrepl)


@lru_cache(maxsize=16384, typed=True)
def _spickle(obj):
    return str(obj)


def _sunpickle(obj):
    return pystr_to_symbolic(obj)


class SympyAwarePickler(pickle.Pickler):
    """
    Custom Pickler class that safely saves SymPy expressions
    with function definitions in expressions (e.g., int_ceil).
    """

    def persistent_id(self, obj):
        if isinstance(obj, sympy.Basic):
            # Save sympy expression as srepr
            return ("DaCeSympyExpression", _spickle(obj))
        else:
            # Pickle everything else normally
            return None


class SympyAwareUnpickler(pickle.Unpickler):
    """
    Custom Unpickler class that safely restores SymPy expressions
    with function definitions in expressions (e.g., int_ceil).
    """

    def persistent_load(self, pid):
        type_tag, value = pid
        if type_tag == "DaCeSympyExpression":
            return _sunpickle(value)
        else:
            raise pickle.UnpicklingError("unsupported persistent object")


def equalize_symbol(sym: sympy.Expr) -> sympy.Expr:
    """
    If a symbol or symbolic expressions has multiple symbols with the same
    name, it substitutes them with the last symbol (as they appear in
    s.free_symbols).
    """
    symdict = {s.name: s for s in sym.free_symbols}
    repldict = {s: symdict[s.name] for s in sym.free_symbols}
    return sym.subs(repldict)


def equalize_symbols(a: sympy.Expr, b: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr]:
    """
    If the 2 input expressions use different symbols but with the same name,
    it substitutes the symbols of the second expressions with those of the
    first expression.
    """
    a = equalize_symbol(a)
    b = equalize_symbol(b)
    a_syms = {s.name: s for s in a.free_symbols}
    b_syms = {s.name: s for s in b.free_symbols}
    common_names = set(a_syms.keys()).intersection(set(b_syms.keys()))
    if common_names:
        repldict = dict()
        for name in common_names:
            repldict[b_syms[name]] = a_syms[name]
        b = b.subs(repldict)
    return a, b


def inequal_symbols(a: sympy.Expr | Any, b: sympy.Expr | Any) -> bool:
    """
    Compares 2 symbolic expressions and returns True if they are not equal.
    """
    # Check for UndefinedSymbol in either expression
    if isinstance(a, sympy.Basic):
        for atom in a.atoms():
            if isinstance(atom, UndefinedSymbol):
                return True
    if isinstance(b, sympy.Basic):
        for atom in b.atoms():
            if isinstance(atom, UndefinedSymbol):
                return True

    if not isinstance(a, sympy.Expr) or not isinstance(b, sympy.Expr):
        return a != b
    else:
        a, b = equalize_symbols(a, b)
        # NOTE: We simplify in an attempt to remove inconvenient methods, such
        # as `ceiling` and `floor`, if the symbol assumptions allow it.
        # We subtract and compare to zero according to the SymPy documentation
        # (https://docs.sympy.org/latest/tutorial/gotchas.html).
        return (a - b).simplify() != 0


def equal(a: SymbolicType, b: SymbolicType, is_length: bool = True) -> bool | None:
    """
    Compares 2 symbolic expressions and returns True if they are equal, False if they are inequal,
    and None if the comparison is inconclusive.

    :param a: First symbolic expression.
    :param b: Second symbolic expression.
    :param is_length: If True, the assumptions that a, b are integers and positive are made.
    """

    args = [arg.expr if isinstance(arg, SymExpr) else arg for arg in (a, b)]

    # Check for UndefinedSymbol in either expression
    if isinstance(a, sympy.Basic):
        for atom in a.atoms():
            if isinstance(atom, UndefinedSymbol):
                return None
    if isinstance(b, sympy.Basic):
        for atom in b.atoms():
            if isinstance(atom, UndefinedSymbol):
                return None

    if any(args is None for args in args):
        return False

    # Most comparisons are of the same expression or of two numbers, which do not need the solver
    a, b = (sympy.sympify(arg) for arg in args)
    if a == b:
        return True
    if a.is_Integer and b.is_Integer:
        return False

    facts = []
    if is_length:
        for arg in args:
            facts += [sympy.Q.integer(arg), sympy.Q.positive(arg)]

    with sympy.assuming(*facts):
        return sympy.ask(sympy.Q.is_true(sympy.Eq(*args)))


def symbols_in_code(code: str, potential_symbols: set[str] = None, symbols_to_ignore: set[str] = None) -> set[str]:
    """
    Tokenizes a code string for symbols and returns a set thereof.

    :param code: The code to tokenize.
    :param potential_symbols: If not None, filters symbols to this given set.
    :param symbols_to_ignore: If not None, filters out symbols from this set.
    """
    if not code:
        return set()
    if potential_symbols is not None and len(potential_symbols) == 0:
        # Don't bother tokenizing for an empty set of potential symbols
        return set()

    tokens_list = re.findall(_NAME_TOKENS, code)
    token_counts = Counter(tokens_list)
    tokens = set(tokens_list)
    if potential_symbols is not None:
        tokens &= potential_symbols

    # Remove 'e' from tokens if it appears as part of scientific notation
    for match in _NAME_TOKENS.finditer(code):
        s, e = match.span()
        token = match.group(0)

        # Check prev. literal is a digit and the next digit involves a number or +/-
        # Check if token starts with e e.g. `e`, `e5`
        if token.startswith("e") and s > 0:
            # If token directly has a digit to the left `1e5`, `1e-3`
            if code[s - 1].isdigit():
                if len(token) > 1:
                    rest = token[1:]  # everything after 'e'
                    # If the rest is `+/- then digits` or just digits then rm
                    if rest and (rest[0] in "+-" and rest[1:].isdigit() or rest.isdigit()):
                        # Discard only if the count of this token is now zero, as `e = 1e-5` will mean token e was found twice
                        token_counts[token] -= 1
                        if token_counts[token] == 0:
                            tokens.discard(token)
                elif e < len(code) and s > 0:
                    if code[s - 1].isdigit() and code[e] in "-+0123456789":
                        # Discard only if the count of this token is now zero, as `e = 1e-5` will mean token e was found twice
                        token_counts[token] -= 1
                        if token_counts[token] == 0:
                            tokens.discard(token)

    if symbols_to_ignore is None:
        return tokens
    return tokens - symbols_to_ignore
