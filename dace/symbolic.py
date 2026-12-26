# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ast
import contextlib
import contextvars
import math
import pickle
import re
import threading
import types
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cache, lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Optional,
    TypeVar,
    Union,
)

import numpy
import packaging.version as packaging_version
import sympy
import sympy.abc
import sympy.parsing.sympy_parser
import sympy.printing.str

from dace import cpf_lowering, dtypes
from dace.symbolic_engine import Basic as SymbolicBasic  # noqa: F401

# Re-exported so a consumer asks `symbolic` for a head instead of naming sympy.
# Re-exported head; noqa keeps ruff from deleting the unreferenced import.
from dace.symbolic_engine import Boolean as SymbolicBoolean  # noqa: F401
from dace.symbolic_engine import Expr as SymbolicExpr  # noqa: F401

#: OpenMP thread count supplied by frame code; usable in shapes without entering the ABI.
NUM_THREADS_SYMBOL = "__dace_num_threads"

# Re-exported so callers reach the facts API as ``symbolic.ask``, ``symbolic.Facts``, ...
from dace.symbolic_facts import (  # noqa: F401
    DistinctGroup,
    FactKind,
    Facts,
    InconsistentPremisesError,
    Predicate,
    Premise,
    PremiseSource,
    Relation,
    RelationKind,
    Scale,
    Truth,
    as_relation,
    ask,
    cached_proof,
    comparison_relation,
    disjoint_segments,
    holds,
    is_small,
    is_small_extent,
    permutation,
    predicate_relation,
    provably_integer,
    provably_le,
    provably_nonnegative,
    provably_positive,
    relation_names,
    scale_of,
    with_integers,
)

if TYPE_CHECKING:
    from dace.codegen.python.kernel import Dialect as TileDialect

DEFAULT_SYMBOL_TYPE = dtypes.int32


class _SymbolDTypeContext(threading.local):
    def __init__(self):

        # The lowest level in the stack is reserved for "no stack active".
        self.ctx_stack: list[types.MappingProxyType[str, dtypes.typeclass]] = [types.MappingProxyType({})]
        # Fingerprint stack parallel to ``ctx_stack``: parse caching keys on the active authority.
        self.key_stack: list[tuple[tuple[str, str], ...]] = [()]

    def prepare(
        self, authority: dict[str, "dtypes.typeclass"]
    ) -> tuple[types.MappingProxyType, tuple[tuple[str, str], ...]]:
        """The stack level and fingerprint ``push`` would add for ``authority``; a caller pushing the same authority
        many times prepares it once and pushes it with :meth:`push_prepared`."""
        level = types.MappingProxyType({n: dt for n, dt in authority.items() if self._is_scalar_symbol_dtype(dt)})
        return level, tuple(sorted((n, dt.ctype) for n, dt in level.items()))

    def prepare_inherited(
        self, authority: Mapping[str, "dtypes.typeclass"]
    ) -> tuple[types.MappingProxyType, tuple[tuple[str, str], ...]]:
        """:meth:`prepare` of the active level with ``authority`` on top, at the cost of what ``authority`` changes."""
        level, key = self.ctx_stack[-1], self.key_stack[-1]
        changed = {n: dt for n, dt in authority.items() if level.get(n) is not dt and not level.get(n) == dt}
        if not changed:
            return level, key
        scalars = {n: dt for n, dt in changed.items() if self._is_scalar_symbol_dtype(dt)}
        entries = {**dict(key), **{n: dt.ctype for n, dt in scalars.items()}}
        merged = {**level, **scalars}
        for name in changed.keys() - scalars.keys():
            entries.pop(name, None)
            merged.pop(name, None)
        return types.MappingProxyType(merged), tuple(sorted(entries.items()))

    def push_prepared(
        self, prepared: tuple[types.MappingProxyType, tuple[tuple[str, str], ...]]
    ) -> types.MappingProxyType:
        """Adds a level :meth:`prepare` built."""
        self.ctx_stack.append(prepared[0])
        self.key_stack.append(prepared[1])
        return self.ctx_stack[-1]

    def push(self, authority: dict[str, "dtypes.typeclass"]) -> types.MappingProxyType[str, "dtypes.typeclass"]:
        """
        Adds a new level of authoritative dtype to the context. Only concrete scalar dtypes are considered.

        :param authority: Mapping from symbol name to its authoritative dtype, which must not change while this
                          level is active.
        """
        return self.push_prepared(self.prepare(authority))

    def pop(self) -> "_SymbolDTypeContext":
        """Remove the current active level of authoritative dtype."""
        if len(self.ctx_stack) == 1:
            raise IndexError("Tried to `pop()` from an empty symbol type stack.")
        self.ctx_stack.pop()
        self.key_stack.pop()
        return self

    def declare(self, name: str, dtype: "dtypes.typeclass") -> None:
        """Adds ``name`` to the active level (no-op without one), for a symbol declared while it is active."""
        self.declare_all({name: dtype})

    def declare_all(self, declared: Mapping[str, "dtypes.typeclass"]) -> None:
        """Adds every name of ``declared`` to the active level at once; a name it already holds at that dtype is
        no change."""
        if len(self.ctx_stack) == 1:
            return
        current = self.ctx_stack[-1]
        scalars = {name: dtype for name, dtype in declared.items() if self._is_scalar_symbol_dtype(dtype)}
        self.ctx_stack[-1], self.key_stack[-1] = self.prepare_inherited(scalars)

    def get(self) -> Mapping[str, "dtypes.typeclass"]:
        """Get the current active set of authoritative dtype."""
        if len(self.ctx_stack) == 0:
            raise IndexError("Symbol type stack is empty.")
        return self.ctx_stack[-1]

    def cache_key(self) -> tuple[tuple[str, str], ...]:
        """Hashable stand-in for the active authority, for use in a parse cache key."""
        return self.key_stack[-1]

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


def declare_symbol_dtype(name: str, dtype: "dtypes.typeclass") -> None:
    """Makes the active symbol-dtype authority (if any) know ``name``, declared while it is active."""
    _SERIALIZATION_SYMBOL_DTYPES.declare(name, dtype)


def declare_symbol_dtypes(declared: Mapping[str, "dtypes.typeclass"]) -> None:
    """:func:`declare_symbol_dtype` for every name of ``declared``, at the cost of one."""
    _SERIALIZATION_SYMBOL_DTYPES.declare_all(declared)


def declared_symbol_dtype(name: str) -> Optional["dtypes.typeclass"]:
    """The dtype the active symbol-dtype authority declares for ``name``, or ``None``."""
    return _SERIALIZATION_SYMBOL_DTYPES.get().get(name)


def symbol_dtype(atom: "symbol") -> "dtypes.typeclass":
    """The dtype of the symbol ``atom`` names: the enclosing scope's (the SDFG being generated or serialized) when it
    declares the name, else the one ``atom`` was declared with. A symbol is its name, so SymPy's cache can hand back a
    same-named object declared at another dtype; only the scope knows the name's type."""
    return declared_symbol_dtype(atom.name) or atom.dtype


def prepare_serialization_symbol_dtypes(authority: Mapping[str, "dtypes.typeclass"]):
    """``authority`` on top of the active one, prepared once for repeated :func:`serialization_symbol_dtypes` scopes
    (``prepared=``)."""
    return _SERIALIZATION_SYMBOL_DTYPES.prepare_inherited(authority)


def symbol_dtype_authority_active() -> bool:
    """Whether an enclosing scope already declares the symbol dtypes that parsing uses."""
    return len(_SERIALIZATION_SYMBOL_DTYPES.ctx_stack) > 1


@contextlib.contextmanager
def serialization_symbol_dtypes(authority: dict[str, "dtypes.typeclass"], inherit: bool = False, prepared=None):
    """
    Temporarily override, while serializing symbolic expressions, the dtype used for
    each scope-declared symbol, restoring the previous mapping on exit. Only concrete
    scalar dtypes are kept; any other (e.g. a ``void`` dynamic-connector type) is left
    out so that symbol keeps its own dtype.

    :param authority: Mapping from symbol name to its authoritative dtype.
    :param inherit: Keep enclosing entries that ``authority`` does not override.
    :param prepared: ``authority`` prepared by :func:`prepare_serialization_symbol_dtypes`.
    """
    if prepared is None and inherit:
        prepared = prepare_serialization_symbol_dtypes(authority)
    if prepared is not None:
        _SERIALIZATION_SYMBOL_DTYPES.push_prepared(prepared)
    else:
        _SERIALIZATION_SYMBOL_DTYPES.push(authority)
    try:
        yield
    finally:
        _SERIALIZATION_SYMBOL_DTYPES.pop()


_NAME_TOKENS = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
# A string or character literal of C++ or Python. ``code`` is a literal that holds code: an f-string, or the clauses of a
# ``_Pragma``. The quote of a digit separator (``1'000``) or an apostrophe follows a letter or digit and opens none.
QUOTED_TEXT = r"""(?:\"\"\"[\s\S]*?\"\"\"|\'\'\'[\s\S]*?\'\'\'|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')"""
CODE_LITERAL = re.compile(
    rf"(?P<code>_Pragma\s*\(\s*{QUOTED_TEXT}|\b(?:[fF][rR]?|[rR][fF]){QUOTED_TEXT})"
    rf"|(?<![a-zA-Z_0-9])(?:L|u8|[uU]|[bB][rR]?|[rR][bB]?)?{QUOTED_TEXT}"
)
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


def has_serialized_symbol_escape(expr) -> bool:
    """True when ``expr`` carries the ``$name`` serialization escape."""
    return isinstance(expr, str) and bool(_SERIALIZED_SYMBOL.search(expr))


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


def _symbol_spec(name, dtype) -> tuple[str, "dtypes.typeclass"]:
    """The validated name and dtype of a symbol. Assumptions are not part of it: a symbol is its name, and what holds of it are the facts
    of the SDFG it is used in."""
    if dtype is None:
        dtype = DEFAULT_SYMBOL_TYPE
    if name is None:
        # Set name dynamically
        name = "sym_" + str(symbol.s_currentsymbol)
        symbol.s_currentsymbol += 1
    elif name.startswith("__DACE"):
        raise NameError("Symbols cannot start with __DACE")
    elif not dtypes.validate_name(name):
        raise NameError('Invalid symbol name "%s"' % name)

    if not isinstance(dtype, dtypes.typeclass):
        raise TypeError("dtype must be a DaCe type, got %s" % str(dtype))
    if dtype in (dtypes.complex64, dtypes.complex128):
        raise TypeError(f'Symbol "{name}" cannot be complex: symbols are real scalars')
    return name, dtype


class SymbolDeclaration(NamedTuple):
    """What ``dace.symbol(name, dtype, **assumptions)`` declares. Only the creator of the object reads it (the
    frontend, from the program's own symbols): an object found inside an expression may be any symbol of its name,
    so the type of a name comes from the SDFG's symbols."""

    dtype: dtypes.typeclass
    predicates: frozenset[Predicate]
    scale: Scale


class symbol(sympy.Symbol):
    """Defines a symbolic variable. Extends SymPy symbols with DaCe-related
    information."""

    s_currentsymbol = 0
    declaration: SymbolDeclaration

    def __new__(cls, name=None, dtype=None, **assumptions):
        name, dtype = _symbol_spec(name, dtype)
        # A symbol is its name: declarations travel only to ``SDFG.add_symbol``; facts supply assumptions.
        self = sympy.Symbol.__xnew__(cls, name, real=True)
        self.declaration = SymbolDeclaration(
            dtype,
            frozenset(predicate for predicate in Predicate if assumptions.get(predicate.name.lower())),
            Scale.SMALL if assumptions.get("small") else Scale.DEFAULT,
        )
        self._constraints = []
        return self

    def __getstate__(self):
        return {"declaration": self.declaration, "_constraints": self._constraints}

    @property
    def dtype(self) -> dtypes.typeclass:
        """The dtype this object was DECLARED with. Transitional: the type of a name is the SDFG's
        (``sdfg.symbols``); code reading it off an object found inside an expression is being moved there."""
        return self.declaration.dtype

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

    def __floordiv__(self, other: Any) -> sympy.Expr:
        """``//`` on a symbol yields ``py_floor`` (Python's floor division), as :class:`SymExpr` does;
        sympy's inherited ``floor(x/y)`` compares unequal to it."""
        return py_floor(self, other)

    def __rfloordiv__(self, other: Any) -> sympy.Expr:
        """``other // self``; see :meth:`__floordiv__`."""
        return py_floor(other, self)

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
        def __mod__(self, other: Any) -> sympy.Expr: ...
        def __rmod__(self, other: Any) -> sympy.Expr: ...
        def __pow__(self, other: Any) -> sympy.Expr: ...
        def __rpow__(self, other: Any) -> sympy.Expr: ...
        def __neg__(self) -> sympy.Expr: ...
        def __pos__(self) -> sympy.Expr: ...
        # fmt: on


def sympy_symbol(name=None, dtype=None, **assumptions) -> symbol:
    """DaCe symbol as a genuine sympy object."""
    return symbol.__new__(symbol, name, dtype, **assumptions)


def is_symbol_leaf(value) -> bool:
    """Plain DaCe symbol leaf carrying an authoritative ``dtype`` (exact kind, so ``UndefinedSymbol`` is excluded)."""
    return type(value) is symbol


#: Sentinel symbol for tile-shape broadcast dimensions; lowered to 1 by final codegen.
ONE = symbol("ONE", dtype=dtypes.int32, integer=True, positive=True)

#: The marker's name -- the only part of :data:`ONE` that survives storage in an SDFG.
ONE_NAME = "ONE"


def has_one_marker(s) -> bool:
    """Whether ``s`` carries the ``ONE`` broadcast marker, matched by symbol name rather than object identity."""
    if not isinstance(s, sympy.Basic):
        return False
    return any(isinstance(fs, sympy.Symbol) and fs.name == ONE_NAME for fs in s.free_symbols)


def collapse_one_dims(shape, treat_one_symbol_as_one: bool = False):
    """
    Drop literal-1 dims (and, opt-in, :data:`ONE`-marked dims) from a shape.

    :param shape: Shape sequence.
    :param treat_one_symbol_as_one: Also drop dims accepted by :func:`has_one_marker`.
    :returns: A new tuple with the requested entries removed.
    """

    def is_dropped(s):
        if s == 1:
            return True
        return treat_one_symbol_as_one and has_one_marker(s)

    return tuple(s for s in shape if not is_dropped(s))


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
        self.declaration = SymbolDeclaration(dtype, frozenset(), Scale.DEFAULT)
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
        return UndefinedSymbol(self.declaration.dtype)

    def __add__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __radd__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __sub__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __rsub__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __mul__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __rmul__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __truediv__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __rtruediv__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __pow__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

    def __rpow__(self, other):
        return UndefinedSymbol(self.declaration.dtype)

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


#: The name every :class:`UndefinedSymbol` carries. Not a valid symbol name, so nothing else claims it.
UNDEFINED_NAME = UndefinedSymbol().name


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
        # ``ctype``, not the typeclass: SymPy orders terms by comparing these tuples element-wise.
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


# Type hint for symbolic expressions
SymbolicType = sympy.Basic | SymExpr

#: A sympy object that keeps its own type through an operation that only renames symbols.
SympyT = TypeVar("SympyT", bound=sympy.Basic)


# http://stackoverflow.com/q/3844948/
def _checkEqualIvo(lst):
    return not lst or lst.count(lst[0]) == len(lst)


def symtype(expr, symbols: Mapping[str, dtypes.typeclass]) -> dtypes.typeclass:
    """
    The shared type of the symbols in a symbolic expression.

    :raise KeyError: If ``symbols`` does not type a symbol.
    :raise TypeError: If the symbols have different types.
    """
    stypes = {name: symbols[name] for name in symlist(expr)}
    if len(stypes) == 0:
        return DEFAULT_SYMBOL_TYPE
    elif _checkEqualIvo(list(stypes.values())):
        return next(iter(stypes.values()))
    else:
        raise TypeError(
            'Cannot infer symbolic type from expression "%s" with symbols [%s]'
            % (str(expr), ", ".join(f"{name}: {stype}" for name, stype in stypes.items()))
        )


#: Bound types that provably carry no free symbol, so the traversal can be skipped outright.
_NUMERIC_TYPES = (int, float, sympy.Number)


def symlist(values):
    """Finds symbol dependencies of expressions."""
    result = {}
    try:
        values = iter(values)
    except TypeError:
        values = [values]

    skip = set()

    for expr in values:
        if isinstance(expr, _NUMERIC_TYPES):
            # A numeric bound has no free symbols; skip the traversal.
            continue
        if isinstance(expr, SymExpr):
            true_expr = expr.expr
        else:
            true_expr = expr
            if not isinstance(true_expr, sympy.Basic):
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


def free_symbol_names(values, result: dict[str, None] | None = None) -> dict[str, None]:
    """Name-only counterpart of :func:`symlist`, preserving its skip rules and key order."""
    if result is None:
        result = {}
    try:
        values = iter(values)
    except TypeError:
        values = [values]

    skip = set()

    for expr in values:
        if isinstance(expr, _NUMERIC_TYPES):
            # A numeric bound has no free symbols; skip the traversal.
            continue
        if isinstance(expr, SymExpr):
            true_expr = expr.expr
        else:
            true_expr = expr
            if not isinstance(true_expr, sympy.Basic):
                continue
        for atom in sympy.preorder_traversal(true_expr):
            if atom in skip:
                continue
            if isinstance(atom, Attr):
                # Skip attributes
                skip.add(atom.args[1])
                continue
            if isinstance(atom, Subscript):
                # Only the indices are free symbols; skip the whole head subtree.
                skip.update(sympy.preorder_traversal(atom.args[0]))
                continue
            if isinstance(atom, symbol):
                result[atom.name] = None
    return result


def symbols_in(values: Iterable[Any]) -> dict[str, "symbol"]:
    """
    Map symbol names to the instances occurring in ``values``; earlier values win.

    Symbol identity includes dtype, so using this map keeps both sides on one instance.
    """
    pool: dict[str, symbol] = {}
    for value in values:
        try:
            found = value.symbols
        except AttributeError:
            found = symlist(value)
        for name, sym in found.items():
            pool.setdefault(name, sym)
    return pool


def resolve_symbol(name: str | sympy.Basic | None, pool: dict[str, "symbol"]) -> sympy.Basic:
    """Resolve ``name`` to ``pool``'s instance, parsing it when absent."""
    resolved = pool.get(str(name))
    return pystr_to_symbolic(name) if resolved is None else resolved


def same_value(a: Any, b: Any) -> bool:
    """
    Compare expressions or sequences by value, ignoring symbol dtype and assumptions.

    A name denotes ONE value in an SDFG even when SymPy instances differ in assumptions or dtype.
    """
    if a is b or a == b:
        return True
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        # Sequence type is part of the comparison, as it is for ``==``: a list never equals a tuple.
        if type(a) is not type(b) or len(a) != len(b):
            return False
        return all(same_value(x, y) for x, y in zip(a, b))
    if not isinstance(a, sympy.Basic) or not isinstance(b, sympy.Basic):
        return False
    # Structural comparison with every symbol stripped down to its bare name: dtype and
    # assumptions both drop out.
    plain = [
        expr.subs({s: sympy.Symbol(s.name) for s in expr.free_symbols if isinstance(s, sympy.Symbol)})
        for expr in (a, b)
    ]
    return bool(plain[0] == plain[1])


def provably_equal(a: Any, b: Any) -> bool:
    """Whether two expressions simplify to one value once same-named symbols are equalized; ``False`` means not proven."""
    # A range extent may be a SymExpr: its main expression is the value
    a, b = (x.expr if isinstance(x, SymExpr) else pystr_to_symbolic(x) for x in (a, b))
    a, b = equalize_symbols(a, b)
    # Identical spellings need no simplification, the common case at every caller
    return a == b or bool(simplify(a - b) == 0)


def evaluate(expr: SymbolicType | int | float, symbols: dict[symbol | str, int | float]) -> int | float | numpy.number:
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

    # A str key NAMES a symbol; anything else already IS one.
    syms = {(symbol(sname) if isinstance(sname, str) else sname): sval for sname, sval in symbols.items()}

    # Filter out `None` values, callables, and iterables but not strings (for SymPy 1.12)
    syms = {
        k: v for k, v in syms.items() if not (v is None or isinstance(v, (Callable, Iterable))) or isinstance(v, str)
    }
    # Convert strings to SymPy symbols (for SymPy 1.12)
    syms = {k: sympy.Symbol(v) if isinstance(v, str) else v for k, v in syms.items()}

    return expr.subs(syms)


def has_symbolic_power(value) -> bool:
    """Whether ``value`` raises to a power that is not an integer literal: ``2**k`` prints as a ``pow`` call whose
    C++ result is floating point even where every operand is an integer."""
    if isinstance(value, SymExpr):
        value = value.expr
    if not isinstance(value, sympy.Basic):
        return False
    return any(not power.exp.is_Integer for power in value.atoms(sympy.Pow))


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
        # Multiples are of integers, so the symbols are integers here
        return sympy.Mod(as_integers(sympy.sympify(value)), as_integers(sympy.sympify(alignment))) == 0
    return int(value) % int(alignment) == 0


def overapproximate(expr):
    """
    Takes a sympy expression and returns its maximal possible value
    in specific cases.
    """
    if isinstance(expr, list):
        return [overapproximate(elem) for elem in expr]
    return _overapproximate(expr)


def is_integer_valued(expr: sympy.Basic) -> bool:
    """Whether ``expr`` is an integer for every value of its symbols: sympy says so, or it is a polynomial with integer
    coefficients in DaCe symbols of an integer type (a map index plus a tile offset, ``g + 15``)."""
    if expr.is_integer:
        return True
    names = expr.free_symbols
    if not names or not all(isinstance(s, symbol) and symbol_dtype(s) in dtypes.INTEGER_TYPES for s in names):
        return False
    try:
        return all(c.is_Integer for c in sympy.Poly(expr, *names).coeffs())
    except sympy.PolynomialError:
        return False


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

    # A strided extent ``ceiling((Min(...) - i + 1) / k)``: ``ceiling`` is monotonic, so bounding the numerator bounds it
    if isinstance(expr, sympy.ceiling):
        numerator, denominator = sympy.fraction(sympy.together(expr.args[0]))
        if denominator.is_Integer and denominator > 0:
            bound = _overapproximate(numerator)
            if bound != numerator:
                return sympy.ceiling(bound / denominator)

    # Refuse on the head first; the trailing Wild ``+ c`` can bind 0.
    if expr.has(sympy.Min):
        # ``ceiling`` is monotonic: ``ceiling(Min(x, y)) == Min(ceiling(x), ceiling(y))``.
        expr = expr.replace(
            lambda e: isinstance(e, sympy.ceiling) and isinstance(e.args[0], sympy.Min),
            lambda e: sympy.Min(*(arg if is_integer_valued(arg) else sympy.ceiling(arg) for arg in e.args[0].args)),
        )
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


RESERVED_LITERAL_NAMES = frozenset({"inf", "nan", "True", "False", "None"})


def symbols_in_ast(tree: ast.AST):
    """Walks an AST and finds all names, excluding function names and reserved literals."""
    symbols = []
    skip = set()
    for node in ast.walk(tree):
        if node in skip:
            continue
        if isinstance(node, ast.Call):
            # Skip the whole callee: attribute calls also contain module names that are not free symbols.
            skip.update(ast.walk(node.func))
        if isinstance(node, ast.Name) and node.id not in RESERVED_LITERAL_NAMES:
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
                        # Use the enclosing scope's dtype: symbol identity includes dtype, so reparsing at the default would create a second symbol with the same name.
                        # Authority only overrides names the scope declares.
                        declared = _SERIALIZATION_SYMBOL_DTYPES.get().get(atom.name)
                        repl[atom] = sympy_symbol(atom.name, declared)
            exprs[i] = rename_symbols(expr, repl)
    if oneelem:
        return exprs[0]
    return exprs


#: ``_eval_subs`` hooks that decline a Symbol ``old`` and leave ``subs`` to rebuild the arguments, which is all
#: ``xreplace`` does. Any other hook (``Piecewise``, ``Derivative``, ``Infinity``, ...) keeps ``subs``.
ARGUMENT_REBUILDING_EVAL_SUBS = frozenset(
    {
        sympy.Basic._eval_subs,
        sympy.Add._eval_subs,
        sympy.Mul._eval_subs,
        sympy.Pow._eval_subs,
        sympy.Number._eval_subs,
        sympy.Symbol._eval_subs,
        sympy.core.function.Application._eval_subs,
        symbol._eval_subs,
        UndefinedSymbol._eval_subs,
    }
)


def renames_in_one_rebuild(expr: sympy.Basic, repl: dict[sympy.Symbol, Any]) -> bool:
    """Whether ``expr.subs(repl)`` equals ``expr.xreplace(repl)``.

    ``subs`` substitutes key by key. With distinct key names (``symbol._eval_subs`` matches by name), same-named
    Symbol values and only argument-rebuilding hooks in the tree, no substitution can see another's result."""
    names = dict.fromkeys(key.name for key in repl)
    if len(names) != len(repl):
        return False
    if any(not isinstance(value, sympy.Symbol) or value.name != key.name for key, value in repl.items()):
        return False
    return all(type(node)._eval_subs in ARGUMENT_REBUILDING_EVAL_SUBS for node in sympy.preorder_traversal(expr))


def rename_symbols(expr: sympy.Basic, repl: dict[sympy.Symbol, Any]) -> sympy.Basic:
    """``expr.subs(repl)``, as one ``xreplace`` rebuild instead of one walk per key where the two agree."""
    if not renames_in_one_rebuild(expr, repl):
        return expr.subs(repl)
    # ``subs`` skips a pair whose value is identical to its key; rebuilding around it could re-evaluate the tree.
    return expr.xreplace({key: value for key, value in repl.items() if not (type(key) is type(value) and key == value)})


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
    "int_sqrt",
    "ipow",
    "fma",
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
    "ITE",
    "merge",
    "int32",
    "int64",
    "float32",
    "float64",
    "conj",
    "abort",
    # Floored and truncated integer modulo (dace/math.h): arithmetic, never a data read.
    "py_mod",
    "c_mod",
}


def builtin_userfunctions() -> frozenset:
    """Immutable copy of the built-in user-function names that symbol extraction must not treat as symbols."""
    return frozenset(_builtin_userfunctions)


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
    return subs_folded(expr, {key: value for key, value in repl_dict.items() if key in reachable})


# Integer symbol names used by ``subs_folded`` during ``SDFG.replace_dict``
substituted_integers: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "substituted_integers", default=frozenset()
)


def subs_folded(expr: sympy.Basic, repl_dict: dict) -> sympy.Basic:
    """``expr.subs(repl_dict)`` that drops a ``floor`` or ``ceiling`` around an integer, using
    :data:`substituted_integers`."""
    result = expr.subs(repl_dict)
    integers = substituted_integers.get()
    if not integers or not isinstance(result, sympy.Basic) or not result.has(sympy.floor, sympy.ceiling):
        return result
    return result.replace(
        lambda node: (
            isinstance(node, (sympy.floor, sympy.ceiling)) and with_integers(node.args[0], integers).is_integer is True
        ),
        lambda node: node.args[0],
    )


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


#: Symbol-leaf assumptions that govern index reasoning.
_STRUCTURAL_ASSUMPTIONS = ("integer", "real", "nonnegative", "positive")


def head_name(expr) -> str | None:
    """DaCe head-class name of `expr`; `None` if not symbolic."""
    return type(expr).__name__ if isinstance(expr, sympy.Basic) else None


#: One head spelled several ways: sympy's numeric/boolean singletons and its DaCe symbol subclass.
_HEAD_ALIASES = {
    "Zero": "Integer",
    "One": "Integer",
    "NegativeOne": "Integer",
    "symbol": "Symbol",
    "BooleanTrue": "Boolean",
    "BooleanFalse": "Boolean",
}


def structural_repr(expr) -> str:
    """Head/args/assumption tree as text."""
    head = head_name(expr)
    head = _HEAD_ALIASES.get(head, head)
    if head is None:
        return repr(expr)
    args = expr.args
    if args:
        return f"{head}({', '.join(structural_repr(a) for a in args)})"
    if head != "Symbol":
        # A number's assumptions follow from its head and value. Rendering them would compare sympy's
        # LAZY `assumptions0` cache, which is empty on a `Number` nothing has queried yet.
        return f"{head}({expr})"
    flags = "".join(f", {k}=True" for k in _STRUCTURAL_ASSUMPTIONS if expr.assumptions0.get(k))
    return f"{head}({expr}{flags})"


def numeric_bounds(expr: sympy.Basic) -> tuple[Any, Any]:
    """
    ``(lower, upper)`` numeric bounds of ``expr``, or ``None`` where unknown.

    Uses interval arithmetic, splitting rounding heads into exact and bounded terms; symbol bounds come from assumptions.
    """
    if any(isinstance(atom, UndefinedSymbol) for atom in expr.atoms(sympy.Symbol)):
        # An undefined symbol is no number at all, and expanding around one never settles.
        return None, None
    remainders: dict[Any, tuple[Any, Any]] = {}

    def remainder(lower: Any, upper: Any) -> sympy.Dummy:
        t = sympy.Dummy("t")
        remainders[t] = (sympy.Integer(lower), sympy.Integer(upper))
        return t

    def split(node: sympy.Basic) -> sympy.Basic:
        args = [split(arg) for arg in node.args]
        if isinstance(node, (int_floor, py_floor, int_ceil)) and args[1].is_Number and args[1] > 0:
            exact = args[0] / args[1]
            if isinstance(node, int_floor):
                return exact - remainder(-1, 1)
            return exact + remainder(0, 1) if isinstance(node, int_ceil) else exact - remainder(0, 1)
        if isinstance(node, sympy.floor):
            return args[0] - remainder(0, 1)
        if isinstance(node, sympy.ceiling):
            return args[0] + remainder(0, 1)
        if isinstance(node, sympy.Mod) and args[1].is_Number and args[1] > 0:
            return remainder(0, args[1])
        return node.func(*args) if args and args != list(node.args) else node

    return _interval(sympy.expand(split(expr)), remainders)


def _interval(expr: Any, remainders: dict[Any, tuple[Any, Any]]) -> tuple[Any, Any]:
    """:func:`numeric_bounds` of an expression whose rounding terms are already ``remainders``."""
    if expr.is_Number:
        # ``oo`` is a sympy Number too: an infinite bound is no bound, and ``oo - oo`` would make it ``nan``.
        return (expr, expr) if expr.is_finite else (None, None)
    if expr.is_Symbol:
        if expr in remainders:
            return remainders[expr]
        if expr.is_positive and expr.is_integer:
            return sympy.Integer(1), None
        if expr.is_nonnegative:
            return sympy.Integer(0), None
        return None, None
    if expr.is_Add:
        parts = [_interval(arg, remainders) for arg in expr.args]
        lower = None if any(lo is None for lo, _ in parts) else sympy.Add(*(lo for lo, _ in parts))
        upper = None if any(hi is None for _, hi in parts) else sympy.Add(*(hi for _, hi in parts))
        return lower, upper
    if expr.is_Mul:
        coefficient, rest = expr.as_coeff_Mul()
        if coefficient == 1 or not coefficient.is_Number:
            return None, None
        lower, upper = _interval(rest, remainders)
        if coefficient < 0:
            lower, upper = upper, lower
        return (None if lower is None else coefficient * lower), (None if upper is None else coefficient * upper)
    if isinstance(expr, (sympy.Min, sympy.Max)):
        parts = [_interval(arg, remainders) for arg in expr.args]
        lowers = [lo for lo, _ in parts if lo is not None]
        uppers = [hi for _, hi in parts if hi is not None]
        if isinstance(expr, sympy.Min):
            # Below every argument: at most the least known upper bound, at least the least lower one.
            return (min(lowers) if len(lowers) == len(parts) else None), (min(uppers) if uppers else None)
        return (max(lowers) if lowers else None), (max(uppers) if len(uppers) == len(parts) else None)
    return None, None


def sympy_numeric_fix(expr):
    """Fix for printing out integers as floats with ".00000000".
    Converts the float constants in a given expression to integers."""
    if not isinstance(expr, sympy.Basic) or isinstance(expr, sympy.Number):
        # A finite float stays a float: ``1.0`` collapsed to ``1`` turns ``min(x, 1.0)`` into a mixed int/double Min
        if isinstance(expr, (sympy.Float, float, numpy.floating)):
            if math.isfinite(float(expr)):
                return expr if isinstance(expr, sympy.Float) else sympy.Float(expr)
            return expr  # an infinity or NaN has no integer value to collapse to
        try:
            if numpy.int64(expr) == expr and expr != 0:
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


class DaceFunction(sympy.Function):
    """Base for DaCe's own symbolic heads."""

    if TYPE_CHECKING:

        def __new__(cls, *args: Any, **options: Any) -> sympy.Expr:  # sympy's stub claims ``type[AppliedUndef]``
            ...


def as_integers(expr: sympy.Expr) -> sympy.Expr:
    """``expr`` over integer symbols of the same names, for operands that are integers by definition. A ``Dummy`` (a
    proof's slack) stays distinct from every other one: two slacks share a name, not a value."""
    replacements = {
        s: sympy.Dummy(s.name, integer=True) if isinstance(s, sympy.Dummy) else sympy.Symbol(s.name, integer=True)
        for s in expr.free_symbols
        if isinstance(s, sympy.Symbol) and s.is_integer is not True
    }
    return expr.xreplace(replacements) if replacements else expr


# Cached: SymPy re-evaluates a division on every rebuild of an expression around it, so nested extents ask the same
# quotients over and over. A pure function of immutable expressions, assumptions included: never invalidated.
@lru_cache(maxsize=16384, typed=True)
def integral_quotient(quotient: sympy.Expr) -> bool:
    """Whether a quotient of integer division operands is an integer: the operands are integers by definition."""
    if quotient.is_integer is True:
        return True
    expr = as_integers(quotient)
    if isinstance(expr, sympy.Mul):
        # SymPy's ``Mul._eval_is_integer`` only proves ``True`` with no denominator or a single even integer
        # denominator; a symbolic or odd integer denominator falls through to parity/sign queries across every
        # factor just to return ``False`` or ``None``.
        for arg in expr.args:
            if isinstance(arg, sympy.Pow) and arg.exp.is_negative and arg.base.is_Integer is not True:
                return False
            if isinstance(arg, sympy.Rational) and not arg.is_Integer and arg.q % 2 != 0:
                return False
    return expr.is_integer is True


def ceiling_div(numerator: sympy.Expr, step: sympy.Expr) -> sympy.Expr:
    """``ceil(numerator / step)`` for an integer numerator and step, such as the element count of a range."""
    numerator, step = sympy.sympify(numerator), sympy.sympify(step)
    if step == 1 and integral_quotient(numerator):
        return numerator
    quotient = numerator / step
    # Over integer operands the ceiling folds an exact quotient and an integer part (``ceil(N - 1/2) = N``)
    names = {s.name: s for s in quotient.free_symbols if isinstance(s, sympy.Symbol)}
    folded = sympy.ceiling(as_integers(quotient))
    return folded.xreplace({s: names[s.name] for s in folded.free_symbols if isinstance(s, sympy.Symbol)})


def top_level_symbols(expr: sympy.Basic) -> set[sympy.Symbol]:
    """Symbols appearing in the polynomial skeleton (Add/Mul/Pow) of ``expr``, not solely inside Function calls."""
    found: set[sympy.Symbol] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, sympy.Symbol):
            found.add(node)
        elif isinstance(node, (sympy.Add, sympy.Mul)):
            stack.extend(node.args)
        elif isinstance(node, sympy.Pow):
            stack.append(node.base)
            if not node.exp.is_Number:
                stack.append(node.exp)
    return found


# Cached for the same reason as ``integral_quotient``: ``sympy.cancel`` of the remainder is the costly part.
@lru_cache(maxsize=16384, typed=True)
def split_divisible_terms(x, y) -> tuple[sympy.Basic, sympy.Basic] | None:
    """
    Split ``x`` as ``quotient * y + remainder`` when every divisible term can be extracted, else ``None``.

    Per-term splitting reaches symbolic divisors that SymPy does not cancel over an Add.
    """
    if x == y:
        return sympy.S.One, sympy.S.Zero
    if x.is_zero:
        return sympy.S.Zero, sympy.S.Zero
    y_syms = y.free_symbols
    if y_syms and not (y_syms <= x.free_symbols):
        return None
    if isinstance(x, sympy.Add):
        quotient, remainder = sympy.S.Zero, sympy.S.Zero
        for term in x.args:
            if y_syms and not (y_syms <= term.free_symbols):
                remainder += term
                continue
            candidate = term / y
            if integral_quotient(candidate):
                quotient += candidate
            else:
                remainder += term
        if remainder.is_zero:
            return quotient, sympy.S.Zero
        if not y_syms or (
            y_syms <= remainder.free_symbols and (y.atoms(sympy.Function) or y_syms <= top_level_symbols(remainder))
        ):
            whole = sympy.cancel(remainder / y)
            if integral_quotient(whole):
                return quotient + whole, sympy.S.Zero
        return None if quotient.is_zero else (quotient, remainder)
    direct = x / y
    if integral_quotient(direct):
        return direct, sympy.S.Zero
    if not y_syms or y.atoms(sympy.Function) or y_syms <= top_level_symbols(x):
        whole = sympy.cancel(direct)
        if integral_quotient(whole):
            return whole, sympy.S.Zero
    return None


def term_sign(expr: sympy.Basic) -> int | None:
    """Fast sound sign classification: ``2`` (>0), ``1`` (>=0), ``0`` (0), ``-1`` (<=0), ``-2`` (<0), or ``None``.

    Avoids SymPy's ``Add._eval_is_extended_{positive,negative,nonnegative,nonpositive}`` / ``_monotonic_sign`` fallback
    on multi-variable mixed-sign sums of slacks inside :meth:`py_floor.eval`."""
    if expr.is_Number:
        if expr.is_zero:
            return 0
        return 2 if expr.is_positive else -2
    if isinstance(expr, sympy.Symbol):
        if expr.is_positive is True:
            return 2
        if expr.is_nonnegative is True:
            return 1
        if expr.is_negative is True:
            return -2
        if expr.is_nonpositive is True:
            return -1
        return None
    if isinstance(expr, sympy.Pow):
        base_s = term_sign(expr.base)
        if isinstance(expr.exp, sympy.Integer):
            if expr.exp.is_even:
                if base_s in (2, -2):
                    return 2
                if expr.exp > 0 and expr.base.is_real is True:
                    return 1
            elif base_s is not None:
                return base_s
        if base_s == 2 and expr.exp.is_real is True:
            return 2
        return None
    if isinstance(expr, sympy.Mul):
        sign = 2
        for arg in expr.args:
            arg_s = term_sign(arg)
            if arg_s is None:
                return None
            if arg_s == 0:
                return 0
            if arg_s < 0:
                sign = -sign
                arg_s = -arg_s
            if arg_s == 1:
                sign = 1 if sign > 0 else -1
        return sign
    if isinstance(expr, sympy.Add):
        saw_pos = saw_neg = saw_nonneg = saw_nonpos = False
        for term in expr.args:
            s = term_sign(term)
            if s is None:
                return None
            if s == 2:
                saw_pos = True
            elif s == 1:
                saw_nonneg = True
            elif s == -2:
                saw_neg = True
            elif s == -1:
                saw_nonpos = True
        if not saw_neg and not saw_nonpos:
            return 2 if saw_pos else 1 if saw_nonneg else 0
        if not saw_pos and not saw_nonneg:
            return -2 if saw_neg else -1 if saw_nonpos else 0
        return None
    if isinstance(expr, IntegerDivision):
        if term_sign(expr.args[0]) in (0, 1, 2) and term_sign(expr.args[1]) == 2:
            return 1
        return None
    if isinstance(expr, (ipow, sympy.Abs)):
        if expr.is_positive is True:
            return 2
        if expr.is_nonnegative is True:
            return 1
        return None
    return None


def fast_nonnegative(expr: sympy.Basic) -> bool:
    """Whether ``expr`` is provably nonnegative, without triggering SymPy's ``_monotonic_sign`` on multi-var sums."""
    sign = term_sign(expr)
    if sign is not None:
        return sign >= 0
    if isinstance(expr, sympy.Mul):
        coeff, rest = expr.as_coeff_Mul()
        if coeff != 1:
            if coeff.is_positive:
                return fast_nonnegative(rest)
            if coeff.is_negative:
                return fast_nonpositive(rest)
        if any(
            isinstance(arg, sympy.Add) and len(arg.free_symbols) >= 2 and term_sign(arg) is None for arg in expr.args
        ):
            return False
    if isinstance(expr, sympy.Add) and len(expr.free_symbols) >= 2:
        const, rest = expr.as_coeff_Add()
        if const.is_zero or term_sign(rest) not in (0, 1, 2):
            return False
    return expr.is_nonnegative is True


def fast_nonpositive(expr: sympy.Basic) -> bool:
    """Whether ``expr`` is provably nonpositive, without triggering SymPy's ``_monotonic_sign`` on multi-var sums."""
    sign = term_sign(expr)
    if sign is not None:
        return sign <= 0
    if isinstance(expr, sympy.Mul):
        coeff, rest = expr.as_coeff_Mul()
        if coeff != 1:
            if coeff.is_positive:
                return fast_nonpositive(rest)
            if coeff.is_negative:
                return fast_nonnegative(rest)
        if any(
            isinstance(arg, sympy.Add) and len(arg.free_symbols) >= 2 and term_sign(arg) is None for arg in expr.args
        ):
            return False
    if isinstance(expr, sympy.Add) and len(expr.free_symbols) >= 2:
        const, rest = expr.as_coeff_Add()
        if const.is_zero or term_sign(rest) not in (0, -1, -2):
            return False
    return expr.is_nonpositive is True


def fast_positive(expr: sympy.Basic) -> bool:
    """Whether ``expr`` is provably positive, without triggering SymPy's ``_monotonic_sign`` on multi-var sums."""
    sign = term_sign(expr)
    if sign is not None:
        return sign == 2
    if isinstance(expr, sympy.Mul):
        coeff, rest = expr.as_coeff_Mul()
        if coeff != 1:
            if coeff.is_positive:
                return fast_positive(rest)
            if coeff.is_negative:
                return fast_negative(rest)
        if any(
            isinstance(arg, sympy.Add) and len(arg.free_symbols) >= 2 and term_sign(arg) is None for arg in expr.args
        ):
            return False
    if isinstance(expr, sympy.Add) and len(expr.free_symbols) >= 2:
        const, rest = expr.as_coeff_Add()
        if const.is_zero or term_sign(rest) not in (0, 1, 2):
            return False
    return expr.is_positive is True


def fast_negative(expr: sympy.Basic) -> bool:
    """Whether ``expr`` is provably negative, without triggering SymPy's ``_monotonic_sign`` on multi-var sums."""
    sign = term_sign(expr)
    if sign is not None:
        return sign == -2
    if isinstance(expr, sympy.Mul):
        coeff, rest = expr.as_coeff_Mul()
        if coeff != 1:
            if coeff.is_positive:
                return fast_negative(rest)
            if coeff.is_negative:
                return fast_positive(rest)
        if any(
            isinstance(arg, sympy.Add) and len(arg.free_symbols) >= 2 and term_sign(arg) is None for arg in expr.args
        ):
            return False
    if isinstance(expr, sympy.Add) and len(expr.free_symbols) >= 2:
        const, rest = expr.as_coeff_Add()
        if const.is_zero or term_sign(rest) not in (0, -1, -2):
            return False
    return expr.is_negative is True


def rounds_like_flooring(x, y, remainder) -> bool:
    """Whether C's truncating ``/`` computes the floor for both divisions of the split (nonnegative over positive)."""
    return bool(fast_positive(y) and fast_nonnegative(x) and fast_nonnegative(remainder))


#: The integer division heads: an integer, nonnegative over a nonnegative dividend and a positive divisor. SymPy looks up
#: its assumption hooks by their underscored names, which the dict spells as keys.
IntegerDivision = type(
    "IntegerDivision",
    (DaceFunction,),
    {
        "_eval_is_integer": lambda self: True,
        "_eval_is_nonnegative": lambda self: (
            True if fast_positive(self.args[1]) and fast_nonnegative(self.args[0]) else None
        ),
    },
)


class py_floor(IntegerDivision):
    """Python's floor division ``x // y``: ``//`` in every SDFG string (memlets, inter-state edges, tasklets), in the
    Python frontend, on a ``SymExpr`` and on sympy symbols (``floor(a / b)``). It becomes :class:`int_floor` (C's
    ``/``) where the two agree, a nonnegative dividend and a positive divisor, and a C++ print divides with ``/``
    where the facts prove that. Otherwise it keeps its name and prints as the ``py_floor`` runtime call."""

    @classmethod
    def eval(cls, x, y):
        """Evaluate integer floor division ``floor(x / y)``."""
        if x.is_Number and y.is_Number and y != 0:
            return x // y
        # Exact division is not rounding; a unit divisor only folds for integer ``x``.
        if y.is_Number:
            quotient = x / y
            if integral_quotient(quotient):
                return quotient
        # C's ``/`` floors where the dividend is nonnegative over a positive divisor, or both are nonpositive
        if (fast_positive(y) and fast_nonnegative(x)) or (fast_negative(y) and fast_nonpositive(x)):
            return int_floor(x, y)
        # A divisor that may be zero divides nothing: folding ``py_floor(i, i)`` to 1 asserts
        # ``i != 0``, which no assumption established, and it costs the expression its only symbol.
        if y.is_nonzero is not True:
            return None
        # ``floor((q*y + r)/y) == q + floor(r/y)`` for an integer ``q`` and any sign: pull the whole multiples out
        split = split_divisible_terms(x, y)
        if split is None:
            return None
        quotient, remainder = split
        return quotient if remainder.is_zero else quotient + cls(remainder, y)


class int_floor(IntegerDivision):
    """C's integer division ``x / y``, which truncates toward zero. Python's ``//`` is :class:`py_floor`; the two agree
    on a nonnegative dividend and a positive divisor, which is the only place a rule below rewrites the quotient."""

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
            # Exact division is not a rounding operation at all: the quotient stays comparable and simplifiable.
            quotient = x / y
            if integral_quotient(quotient):
                return quotient
        # A divisor that may be zero divides nothing: folding ``int_floor(i, i)`` to 1 asserts ``i != 0``.
        if y.is_nonzero is not True:
            return None
        split = split_divisible_terms(x, y)
        if split is None:
            return None
        quotient, remainder = split
        if remainder.is_zero:
            return quotient
        # ``(q*y + r) / y == q + r / y`` holds for truncation only where it also floors
        return quotient + cls(remainder, y) if rounds_like_flooring(x, y, remainder) else None


def ceiling_division(x, y):
    """Python's ``-(-x // y)``: :class:`int_ceil`, whose runtime helper rounds up for every sign."""
    return int_ceil(x, y)


def integer_operand(expr: sympy.Basic) -> bool:
    """Whether ``expr`` is an integer: by SymPy's assumptions, or as an integer expression over DaCe symbols of an
    integer dtype, which carry their type in the dtype and not as a SymPy assumption."""
    if expr.is_integer:
        return True
    names = expr.free_symbols
    # The scope's type of a name, not the object's: SymPy's cache may hand back an equal symbol declared elsewhere
    if not all(isinstance(s, symbol) and symbol_dtype(s) in dtypes.INTEGER_TYPES for s in names):
        return False
    return as_integers(expr).is_integer is True


class __int_floor(int_floor):
    """``int_floor`` under the name older SDFG files store; it reads and prints as ``int_floor``."""

    pass


#: Python's modulo: the quotient is floored, so the result takes the sign of the divisor, which is SymPy's ``Mod``. A
#: bare ``%`` in an SDFG is C's (:class:`CMod`); the Python frontend spells a program's ``%`` as ``PyMod``.
PyMod = sympy.Mod


class CMod(DaceFunction):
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


class py_mod(DaceFunction):
    """Python's floored modulo kept as the runtime call it prints as, not folded into SymPy's ``Mod``: the spelling
    :class:`~dace.transformation.passes.vectorization.tasklet_preprocessing_passes.RewriteModuloToPyMod` gives the
    modulo of a subset, which a serialized SDFG reads back as itself."""

    @classmethod
    def eval(cls, x, y):
        if x.is_Number and y.is_Number and y != 0:
            return sympy.Mod(x, y)
        if x.is_zero or (y == 1 and x.is_integer):
            return sympy.Integer(0)

    def _eval_is_integer(self):
        return sympy.core.logic.fuzzy_and(arg.is_integer for arg in self.args)

    def _eval_is_nonnegative(self):
        # The result takes the sign of the divisor
        if self.args[1].is_positive:
            return True

    def _eval_rewrite_as_Mod(self, x, y, **kwargs):
        return sympy.Mod(x, y)


# Fortran's MOD truncates and MODULO floors, like C and Python
FtnMod = CMod
FtnModulo = PyMod

# Python's ``//`` floors
PyFloor = py_floor

# Spellings of the modulo and floor-division functions in symbolic strings
MODULO_FUNCTIONS = {
    "PyMod": PyMod,
    "CMod": CMod,
    "FtnMod": CMod,
    "FtnModulo": PyMod,
    "PyFloor": py_floor,
    "Mod": sympy.Mod,
    # The helper names the printers emit, so a printed expression reads back with its rounding
    "py_mod": py_mod,
    "c_mod": CMod,
}


class int_sqrt(DaceFunction):
    """The largest ``r`` with ``r*r <= n`` (the floor of ``sqrt(n)``), and ``-1`` for a negative ``n``: exact on every
    integer, unlike a floating ``sqrt``, so ``i*i < q`` is ``i < int_sqrt(q - 1) + 1`` for every ``q``."""

    @classmethod
    def eval(cls, n):
        if n.is_Integer:
            return sympy.Integer(math.isqrt(int(n)) if n >= 0 else -1)
        return None

    def _eval_is_integer(self):
        return True

    def _eval_is_nonnegative(self):
        return True if self.args[0].is_nonnegative else None


class int_ceil(DaceFunction):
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
            if integral_quotient(quotient):
                return quotient
        if y.is_nonzero is not True:
            return None
        split = split_divisible_terms(x, y)
        if split is not None:
            quotient, remainder = split
            if remainder.is_zero:
                return quotient
            # Mirrors int_floor: over a nonnegative numerator and positive divisor the biased C division
            # is the ceiling, and ``ceil((q*y + r)/y)`` is ``q + ceil(r/y)`` for integer ``q``.
            if remainder.is_Number and y.is_positive and x.is_nonnegative:
                return quotient - ((-remainder) // y)
            if rounds_like_flooring(x, y, remainder):
                return quotient + cls(remainder, y)
        # ``dace::math::int_ceil`` is ``(x + y - 1) / y``; a biased numerator divisible by ``y`` is already exact.
        if y.is_positive:
            biased = split_divisible_terms(x + y - 1, y)
            if biased is not None and biased[1].is_zero:
                return biased[0]

    def _eval_is_integer(self):
        return True

    def _eval_is_nonnegative(self):
        x, y = self.args
        if x.is_nonnegative and y.is_positive:
            return True

    def _eval_is_positive(self):
        x, y = self.args
        if x.is_positive and y.is_positive:
            return True


class ipow(DaceFunction):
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

    def _eval_is_nonnegative(self):
        # Nonnegative base and nonnegative exponent keep ``ipow`` nonnegative.
        base, _exp = self.args
        if base.is_nonnegative:
            return True

    def _eval_rewrite_as_Pow(self, base, exp, **kwargs):
        # ``ipow(b, e)`` is ``b ** e``; expose ``Pow`` for rewrite-based analysis without changing codegen lowering.
        return sympy.Pow(base, exp)


def relax_ipow(expr: SymbolicType) -> SymbolicType:
    """Rewrite ``ipow(b, e)`` to ``b ** e`` so it simplifies against an equal ``Pow``."""
    if not isinstance(expr, sympy.Basic):
        return expr
    return expr.rewrite(sympy.Pow)


def relax_int_floor(expr: SymbolicType) -> SymbolicType:
    """Rewrite floored/ceiled division heads to SymPy's so solvers can invert them, and nonnegative ``int_floor`` to ``floor``."""
    if not isinstance(expr, sympy.Basic):
        return expr
    expr = expr.replace(py_floor, lambda x, y: sympy.floor(x / y))
    expr = expr.replace(
        lambda node: isinstance(node, int_floor) and node.args[0].is_nonnegative and node.args[1].is_positive,
        lambda node: sympy.floor(node.args[0] / node.args[1]),
    )
    return expr.replace(int_ceil, lambda x, y: sympy.ceiling(x / y))


def comparable(expr: SymbolicType) -> SymbolicType:
    """``expr`` relaxed (:func:`relax_int_floor`) with every floor of a floor by a positive integer folded into one,
    since ``floor(floor(x) / n)`` is ``floor(x / n)``: ``h // 2 // 2`` and ``h // 4`` compare as one extent. Not for a
    solver: the fold drops the nesting a call's shape inference matches the callee's ``floor(s / 2)`` against."""
    expr = relax_int_floor(expr)
    if not isinstance(expr, sympy.Basic):
        return expr
    return expr.replace(lambda node: floor_of_floor(node) is not None, floor_of_floor)


def floor_of_floor(expr: sympy.Basic) -> sympy.Expr | None:
    """``floor(x / n)`` for ``expr`` of the form ``floor(floor(x) / n)`` with ``n`` a positive integer, else ``None``."""
    if not isinstance(expr, sympy.floor):
        return None
    coeff, inner = expr.args[0].as_coeff_Mul()
    if isinstance(inner, sympy.floor) and coeff.is_Rational and coeff.p == 1 and coeff.q > 0:
        return sympy.floor(inner.args[0] * coeff)
    return None


class fma(DaceFunction):
    """Fused multiply-add ``a * b + c``; lowers to a single hardware/runtime FMA where available."""

    @classmethod
    def eval(cls, a, b, c):
        """Fold a fully-constant multiply-add; stay symbolic otherwise."""
        if a.is_Number and b.is_Number and c.is_Number:
            return a * b + c

    def _eval_is_real(self):
        if all(arg.is_real for arg in self.args):
            return True

    def _eval_rewrite_as_Add(self, a, b, c, **kwargs):
        # ``fma(a, b, c)`` is ``a*b + c``; expose ``Add`` for rewrite-based analysis without changing codegen lowering.
        return a * b + c


class OR(DaceFunction):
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


class AND(DaceFunction):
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


class IfExpr(DaceFunction):
    # A value, never an operator. SymPy's default asks every argument, and a relational predicate answers None:
    # ``-(a + IfExpr(x >= t, ...))`` then read as non-real, and comparing it raised ``TypeError``
    is_commutative = True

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
        if y == z:
            return y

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


def conjunction(*conditions: sympy.Basic) -> sympy.Basic:
    """The conjunction of ``conditions``: ``sympy.And`` when every one is a SymPy Boolean, else a fold through
    :class:`AND`, since ``sympy.And`` refuses DaCe's own ``AND``/``OR`` nodes that :func:`pystr_to_symbolic` builds."""
    if all(isinstance(c, sympy.logic.boolalg.Boolean) for c in conditions):
        return sympy.And(*conditions)
    result = conditions[0]
    for condition in conditions[1:]:
        result = AND(result, condition)
    return result


def refold_booleans(expr):
    """``expr`` with its ``AND``/``OR`` nodes re-constructed EVALUATING, so literal arms fold
    (``AND(False, x)`` becomes False). :func:`pystr_to_symbolic` deliberately builds these nodes
    with ``evaluate=False`` to keep parse trees verbatim for serialization; a consumer asking
    "is this condition constant?" calls this first. Non-boolean subtrees are left untouched."""
    if not isinstance(expr, sympy.Basic):
        return expr
    if str(expr.func) in ("AND", "OR"):
        return expr.func(*[refold_booleans(arg) for arg in expr.args])
    return expr


class ITE(DaceFunction):
    """Ternary blend ``ITE(c, a, b)``, the canonical three-input conditional across canonicalize and vectorization."""

    is_commutative = True  # a value, as :class:`IfExpr`

    nargs = 3

    @classmethod
    def eval(cls, c, a, b):
        if c is sympy.true:
            return a
        if c is sympy.false:
            return b

    def _pythoncode(self, printer, **kwargs):
        """Print verbatim so SymPy's own ``ITE`` pretty-printer cannot rewrite it to a ``Piecewise``."""
        return "ITE(%s)" % ", ".join(printer._print(argument) for argument in self.args)


# ``merge`` is the legacy alias of :class:`ITE`.
merge = ITE


def _make_typecast_class(name: str) -> type:
    """
    Build the symbolic typecast function ``<name>(x)`` for ``dace.<name>(x)`` casts.

    The result keeps the cast's integer/real kind and prints back as a C++ cast.
    """
    if name.startswith(("int", "uint", "bool")):
        methods = {"nargs": 1, "_eval_is_integer": lambda self: True}
    elif name.startswith(("float", "bfloat")):
        methods = {"nargs": 1, "_eval_is_real": lambda self: True}
    else:  # complex widths -- neither integer nor real
        return type(name, (DaceFunction,), {"nargs": 1})
    methods["_eval_evalf"] = evaluate_cast
    # A new cast stays a cast: SymPy would replace ``float32(0.1)`` by its value at once, and the type would be lost
    methods["_should_evalf"] = classmethod(lambda cls, argument: -1)
    return type(name, (DaceFunction,), methods)


def evaluate_cast(cast: sympy.Function, prec: int) -> sympy.Float | None:
    """The number a real cast of a constant gives, as the C++ cast rounds it, or ``None`` for one the type cannot hold.
    SymPy's ``Max`` and ``Min`` raise on a constant argument that has no value, such as ``float32(0)``."""
    argument = cast.args[0]
    # SymPy compares at two digits first, where ``int32(2.9999)`` would round up before it truncates
    value = argument if argument.is_Integer else argument._evalf(max(prec, 64))
    if not value.is_Integer and not value.is_Float:
        return None
    dtype = TYPECAST_DTYPES[type(cast).__name__].as_numpy_dtype()
    if dtype.kind in "iu":
        number = math.trunc(value)
        if not numpy.iinfo(dtype).min <= number <= numpy.iinfo(dtype).max:
            return None
    else:
        number = float(numpy.array(float(value)).astype(dtype))
        if not math.isfinite(number):
            return None
    return sympy.Float(number, precision=prec)


# Symbolic typecast names to C++ cast spellings, built from the canonical typeclass map.
TYPECAST_CPP = {s.split("::")[-1]: s for s in dtypes.TYPECLASS_TO_STRING.values()}
#: The type each symbolic typecast converts to.
TYPECAST_DTYPES = {s.split("::")[-1]: dtype for dtype, s in dtypes.TYPECLASS_TO_STRING.items()}

# One symbolic typecast function per name, generated once. Exposed as module globals (``symbolic.int32`` ...
# stay importable) and folded into the parse locals + built-in user-function set below.
CAST_CLASSES = {name: _make_typecast_class(name) for name in TYPECAST_CPP}
globals().update(CAST_CLASSES)
_builtin_userfunctions.update(CAST_CLASSES)


class PythonOperatorHead(DaceFunction):
    """A DaCe head whose meaning is exactly one Python integer operator. SymPy's Python printer knows none of them
    and refuses (``PrintMethodNotImplementedError``). ``python_operator`` names the operator, so a pass that renders a
    predicate to tasklet code can spell it (nqueens' ``cols[d] == (1 << N) - 1``); Python's ``<<``, ``>>``, ``&``,
    ``|``, ``^`` and ``~`` are exact on integers, so the spelling is the operator itself."""

    python_operator = ""


class bitwise_and(PythonOperatorHead):
    python_operator = "&"

    def _eval_is_integer(self):
        # Python's bitwise operators take and return integers only, so printers may keep index type.
        return True

    @classmethod
    def eval(cls, x, y):
        """Evaluates ``x & y`` if both operands are integer literals (else stays symbolic)."""
        if x.is_Integer and y.is_Integer:
            return sympy.Integer(int(x) & int(y))


class bitwise_or(PythonOperatorHead):
    python_operator = "|"

    def _eval_is_integer(self):
        # Python's bitwise operators take and return integers only, so printers may keep index type.
        return True

    @classmethod
    def eval(cls, x, y):
        """Evaluates ``x | y`` if both operands are integer literals (else stays symbolic)."""
        if x.is_Integer and y.is_Integer:
            return sympy.Integer(int(x) | int(y))


class bitwise_xor(PythonOperatorHead):
    python_operator = "^"

    def _eval_is_integer(self):
        # Python's bitwise operators take and return integers only, so printers may keep index type.
        return True

    @classmethod
    def eval(cls, x, y):
        """Evaluates ``x ^ y`` if both operands are integer literals (else stays symbolic)."""
        if x.is_Integer and y.is_Integer:
            return sympy.Integer(int(x) ^ int(y))


class bitwise_invert(PythonOperatorHead):
    python_operator = "~"

    def _eval_is_integer(self):
        # Python's bitwise operators take and return integers only, so printers may keep index type.
        return True

    @classmethod
    def eval(cls, x):
        """Evaluates ``~x`` if the operand is an integer literal (else stays symbolic)."""
        if x.is_Integer:
            return sympy.Integer(~int(x))


class left_shift(PythonOperatorHead):
    python_operator = "<<"

    def _eval_is_integer(self):
        # Python's bitwise operators take and return integers only, so printers may keep index type.
        return True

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


class right_shift(PythonOperatorHead):
    python_operator = ">>"

    def _eval_is_integer(self):
        # Python's bitwise operators take and return integers only, so printers may keep index type.
        return True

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


class logical_left_shift(DaceFunction):
    """Logical (zero-fill) left shift for Fortran ``ISHFT`` lowering; symbolic operands stay unevaluated."""

    @classmethod
    def eval(cls, x, y):
        if x.is_Number and y.is_Number and x.is_nonnegative:
            # For a non-negative value the zero-fill and arithmetic results
            # agree; leave the sign-dependent case to the runtime helper.
            return x << y


class logical_right_shift(DaceFunction):
    """Logical (zero-fill) right shift for Fortran ``ISHFT`` lowerings; only concrete non-negative values fold."""

    @classmethod
    def eval(cls, x, y):
        if x.is_Number and y.is_Number and x.is_nonnegative:
            return x >> y


class conj(DaceFunction):
    pass


# Internal operator spellings for parsed ``|``/``&``/shifts; they print as operators so text round-trips.
class __bitwise_and(bitwise_and):
    pass


class __bitwise_or(bitwise_or):
    pass


class __bitwise_xor(bitwise_xor):
    pass


class __bitwise_invert(bitwise_invert):
    pass


class __left_shift(left_shift):
    pass


class __right_shift(right_shift):
    pass


# Comparisons sympy must not decide. A symbol stands for a finite integer, so ``x == -inf`` folds to False and ``x != x``,
# the NaN test, too, which is wrong for floating-point data and makes two such guards look equal. They print as
# the operator.
class float_eq(DaceFunction, sympy.logic.boolalg.Boolean):
    pass


class float_ne(DaceFunction, sympy.logic.boolalg.Boolean):
    pass


class float_lt(DaceFunction, sympy.logic.boolalg.Boolean):
    pass


class float_le(DaceFunction, sympy.logic.boolalg.Boolean):
    pass


class float_gt(DaceFunction, sympy.logic.boolalg.Boolean):
    pass


class float_ge(DaceFunction, sympy.logic.boolalg.Boolean):
    pass


def holds_only_for_floats(left: ast.AST, op: ast.cmpop, right: ast.AST) -> bool:
    """Whether ``left op right`` means something only floating-point data can decide: an operand is infinite or NaN, or
    it tests a value for equality with itself, the NaN test. ``k <= k`` is no such test: it comes from guards on integers
    and folds."""
    if any(isinstance(n, ast.Name) and n.id in ("inf", "nan", "oo") for side in (left, right) for n in ast.walk(side)):
        return True
    return (
        isinstance(op, (ast.Eq, ast.NotEq))
        and ast.dump(left) == ast.dump(right)
        and any(isinstance(n, ast.Name) for n in ast.walk(left))
    )


#: Operator each operator-backed function prints as, by its name without the ``__`` prefix.
OPERATOR_SPELLINGS = {
    "bitwise_and": "&",
    "bitwise_or": "|",
    "bitwise_xor": "^",
    "left_shift": "<<",
    "right_shift": ">>",
    "float_eq": "==",
    "float_ne": "!=",
    "float_lt": "<",
    "float_le": "<=",
    "float_gt": ">",
    "float_ge": ">=",
}


# Symbolic bitwise/shift operator variants keyed by AST class name.
BITWISE_OPERATOR_FUNCTIONS: dict[str, type[DaceFunction]] = {
    "BitAnd": __bitwise_and,
    "BitOr": __bitwise_or,
    "BitXor": __bitwise_xor,
    "Invert": __bitwise_invert,
    "LShift": __left_shift,
    "RShift": __right_shift,
}


class ROUND(DaceFunction):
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


class abort(DaceFunction):
    """Terminate the program: ``std::abort()`` in C and C++, a raised exception in Python.

    Opaque on purpose, so no simplification folds it away: a guard ``if cond: abort()`` keeps its
    call wherever the condition may hold."""

    nargs = 0


class Is(DaceFunction):
    pass


class IsNot(DaceFunction):
    pass


class Attr(DaceFunction):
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


class Subscript(DaceFunction):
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

    def _sympystr(self, printer) -> str:
        """``a[i]`` under sympy's string printer, which spelled a nested ``Subscript`` as a call. DaCe's own printers
        keep their handling (C indexing, serialization)."""
        if isinstance(printer, (CppPrinter, PythonPrinter, DaceSympySerializer)):
            return printer._print_Function(self)
        indices = ", ".join(printer._print(a) for a in self.args[1:])
        return f"{printer._print(self.args[0])}[{indices}]"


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
    b = sympy.Wild("b", properties=[lambda k: (k.is_Symbol or (k.is_Integer and k.is_positive)) and k != 1])
    c = sympy.Wild("c")
    d = sympy.Wild("d")

    processed = 1
    while processed > 0:
        processed = 0
        for ceil in nexpr.find(sympy.ceiling):
            # A rounding over an integer is the identity; a deserialized one arrives unevaluated
            if ceil.args[0].is_integer:
                nexpr = nexpr.subs(ceil, ceil.args[0])
                processed += 1
                continue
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
            if denominator != 1 and integer_operand(numerator) and integer_operand(denominator):
                nexpr = nexpr.subs(ceil, ceiling_division(numerator, denominator))
                processed += 1
                continue
        for floor in nexpr.find(sympy.floor):
            # A rounding over an integer is the identity; a deserialized one arrives unevaluated
            if floor.args[0].is_integer:
                nexpr = nexpr.subs(floor, floor.args[0])
                processed += 1
                continue
            # Simple floor
            m = floor.match(sympy.floor(a / b))
            if m is not None:
                nexpr = nexpr.subs(floor, py_floor(m[a], m[b]))
                processed += 1
                continue
            # Composite numerator or divisor (nested floors included); sympy also distributes a sum, e.g. "(N - 9) // 2" is "floor(N/2 - 9/2)": recombine it
            numerator, denominator = sympy.fraction(sympy.together(floor.args[0]))
            if denominator != 1 and integer_operand(numerator) and integer_operand(denominator):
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

    # Rewrites each occurrence in place: ``subs`` would also rewrite an equal quotient inside an exponent
    def rewrite(node):
        if isinstance(node, sympy.Pow) and not node.exp.is_integer:
            # The printer lowers a non-integer exponent's exact quotient itself
            base = rewrite(node.base)
            return node if base == node.base else node.func(base, node.exp)
        if isinstance(node, (sympy.floor, sympy.ceiling)) and infer_fp_ctype(node.args[0]) is not None:
            # ``floor(x/2 + y/2)`` over a double ``x`` rounds once: an integer ``y`` is halved exactly inside it
            return node
        args = tuple(rewrite(arg) for arg in node.args)
        node = node if args == node.args else node.func(*args)
        if not isinstance(node, sympy.Mul):
            return node
        # ``rest * (1/k)`` is the integer division ``rest / k``
        ri = next(
            (
                i
                for i, arg in enumerate(node.args)
                if isinstance(arg, sympy.Number) and abs(arg) < 1 and 1 / arg == int(1 / arg)
            ),
            None,
        )
        if ri is None:
            return node
        rest = sympy.Mul(*node.args[:ri], *node.args[ri + 1 :])
        # Only an integer quotient is a floor division: ``x / 2`` over a double ``x`` is a half
        if not integral_index_expression(rest):
            return node
        # Unevaluated, so an exact quotient cannot fold back to the Mul
        return py_floor(rest, int(1 / node.args[ri]), evaluate=False)

    return rewrite(nexpr)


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

    none = sympy_symbol("NoneSymbol")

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

    float_comparators = {
        ast.Eq: "float_eq",
        ast.NotEq: "float_ne",
        ast.Lt: "float_lt",
        ast.LtE: "float_le",
        ast.Gt: "float_gt",
        ast.GtE: "float_ge",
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
        # SymPy cannot add a ``Not`` either (``run + (not taken)``, a mask summed into a count)
        if isinstance(node, ast.Compare) or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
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
        # A literal only: a name compared with a comparison is a flag symbol and stays one (``over != b_top``).
        if isinstance(node.left, ast.Compare) and isinstance(node.comparators[0], ast.Constant):
            arguments[1] = _convert_truthy_falsy(node.comparators[0])
        elif isinstance(node.left, ast.Constant) and isinstance(node.comparators[0], ast.Compare):
            arguments[0] = _convert_truthy_falsy(node.left)

        comparators = self._ast_to_sympy_comparators
        if type(op) in self.float_comparators and holds_only_for_floats(node.left, op, node.comparators[0]):
            comparators = self.float_comparators
        func_node = ast.copy_location(ast.Name(id=comparators[type(op)], ctx=ast.Load()), node)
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

        # Visit the subscripted value recursively; bare containers stay symbols.
        if isinstance(node.value, ast.Name):
            value = ast.Call(
                func=ast.Name(id="Symbol", ctx=ast.Load()), args=[ast.Constant(node.value.id)], keywords=[]
            )
        else:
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
        # Strip library module qualifiers so ``math.sin``/``numpy.sqrt`` parse as SymPy functions.
        mod = self._call_module(func)
        if mod is not None:
            new_node = ast.Call(
                func=ast.Name(id=func.attr, ctx=ast.Load), args=[self.visit(a) for a in node.args], keywords=[]
            )
            return ast.copy_location(new_node, node)
        self.generic_visit(node)
        return node

    @staticmethod
    def _call_module(func) -> str | None:
        """The math/numpy library-module qualifier of an attribute call ``<mod>.<fn>(...)`` to strip, or
        ``None`` if ``func`` is not such a call. Handles the ``dace.math`` / ``dace.cmath`` nested spelling."""
        if not isinstance(func, ast.Attribute):
            return None
        base = func.value
        if isinstance(base, ast.Name) and base.id in ("math", "cmath", "numpy", "np"):
            return base.id
        if (
            isinstance(base, ast.Attribute)
            and isinstance(base.value, ast.Name)
            and base.value.id == "dace"
            and base.attr in ("math", "cmath")
        ):
            return "dace." + base.attr
        return None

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

    @classmethod
    def _canonical_args(cls, args, sort) -> tuple:
        """Order ``args`` as SymPy's evaluating constructors do, so loaded trees compare equal."""
        coeffs = [arg for arg in args if _is_sympy_number(arg) and not isinstance(arg, TypedConstant)]
        rest = [arg for arg in args if not (_is_sympy_number(arg) and not isinstance(arg, TypedConstant))]
        sort(rest)
        return tuple(coeffs + rest)

    @classmethod
    def _add(cls, *args):
        return sympy.Add._from_args(cls._canonical_args(args, sympy.core.add._addsort))

    @classmethod
    def _mul(cls, *args):
        return sympy.Mul._from_args(cls._canonical_args(args, sympy.core.mul._mulsort))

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
        return _SerializedSymbolicParser._add(*flat)

    @staticmethod
    def _binop_mul(a, b):
        args = _SerializedSymbolicParser._flatten_args(sympy.Mul, a, b)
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

    _binops = {
        ast.Add: _binop_add,
        ast.Sub: _binop_sub,
        ast.Mult: _binop_mul,
        ast.Div: _binop_div,
        ast.Pow: _binop_pow,
        ast.Mod: _binop_mod,
        ast.FloorDiv: lambda a, b: _construct_function_uncached(py_floor, a, b),
        # Accept bitwise/shift operator spellings in hand-written SDFG strings.
        ast.BitAnd: BITWISE_OPERATOR_FUNCTIONS["BitAnd"],
        ast.BitOr: BITWISE_OPERATOR_FUNCTIONS["BitOr"],
        ast.BitXor: BITWISE_OPERATOR_FUNCTIONS["BitXor"],
        ast.LShift: BITWISE_OPERATOR_FUNCTIONS["LShift"],
        ast.RShift: BITWISE_OPERATOR_FUNCTIONS["RShift"],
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
        "abort": abort,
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
        "Sum": sympy.Sum,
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
        "int_sqrt": int_sqrt,
        "ipow": ipow,
        "IfExpr": IfExpr,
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
        "ITE": ITE,
        "Mod": sympy.Mod,
        # Else an undefined function of that name: its container counts as a free symbol and prints as a call.
        "Subscript": Subscript,
        "id": sympy.Symbol("id"),
        "diag": sympy.Symbol("diag"),
        "jn": sympy.Symbol("jn"),
        **_SERIALIZED_OPERATOR_FUNCTIONS,
        # ``int64(x)`` must come back as the cast class: an opaque ``Function`` loses ``is_integer``.
        **CAST_CLASSES,
    }
    _constants = {
        "True": sympy.true,
        "False": sympy.false,
        "None": sympy_symbol("NoneSymbol"),
        "NoneSymbol": sympy_symbol("NoneSymbol"),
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
            return sympy_symbol(node.id[len(_SERIALIZED_SYMBOL_PREFIX) :])
        try:
            return getattr(dtypes, node.id)
        except AttributeError as ex:
            raise TypeError(f'Unknown symbolic identifier "{node.id}"') from ex

    def visit_Constant(self, node):
        if isinstance(node.value, bool):
            return sympy.true if node.value else sympy.false
        if node.value is None:
            return sympy_symbol("NoneSymbol")
        if isinstance(node.value, int):
            return sympy.Integer(node.value)
        if isinstance(node.value, float):
            return sympy.Float(node.value)
        if isinstance(node.value, complex):
            return TypedConstant(node.value, dtypes.complex128)
        raise TypeError(f"Unsupported literal {node.value!r}")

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
            return sympy_symbol(symname, dtype=dtype, **kwargs)

        if isinstance(node.func, ast.Name) and node.func.id == "SymExpr":
            args = [self.visit(arg) for arg in node.args]
            return SymExpr(*args)

        if isinstance(node.func, ast.Name) and node.func.id in dtypes.CTYPE_TO_TYPECLASS and len(node.args) == 1:
            return _cast_symbolic_value(self.visit(node.args[0]), dtypes.CTYPE_TO_TYPECLASS[node.func.id])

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

    def visit_Tuple(self, node: ast.Tuple) -> sympy.Tuple:
        # The ``(var, lo, hi)`` limits sympy prints for a ``Sum`` a propagated execution count can hold.
        return sympy.Tuple(*[self.visit(element) for element in node.elts])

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
        # Use the shared shortest-round-trip formatter for Python floats.
        return _format_float(expr)
    if isinstance(expr, sympy.Basic):
        # Fast paths for the most common expressions (integers and lone symbols), printed as the serializer would
        expr_type = type(expr)
        if expr_type in _PLAIN_INTEGER_TYPES:
            return str(expr.p)
        if expr_type is symbol or expr_type is sympy.Symbol:
            return DaceSympySerializer()._print_Symbol(expr)
        return _serialize_sympy_expression(expr)
    return str(expr)


@lru_cache(maxsize=16384, typed=True)
def _serialize_sympy_expression(expr: sympy.Basic) -> str:
    """Serializes a SymPy expression; a symbol prints as its bare name, so the text depends on the expression only."""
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


_PYSTR2SYM_locals = {
    "abort": abort,
    "abs": sympy.Abs,
    "min": sympy.Min,
    "max": sympy.Max,
    "True": sympy.true,
    "False": sympy.false,
    "GtE": sympy.Ge,
    "LtE": sympy.Le,
    "NotEq": sympy.Ne,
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
    # sympy's ``poly`` function would swallow a variable of that name (a CRC polynomial)
    "poly": sympy.Symbol("poly"),
    # sympy's ``denom(expr)`` would swallow a variable of that name (a guarded divisor ``denom > 0``)
    "denom": sympy.Symbol("denom"),
    # sympy's exponential integral ``E1`` would swallow a variable of that name (an extent ``E1``)
    "E1": sympy.Symbol("E1"),
    # sympy's polynomial ``trunc(f, p)`` would swallow C's one-argument ``trunc`` (a truncating cast)
    "trunc": sympy.Function("trunc"),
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
    "float_eq": float_eq,
    "float_ne": float_ne,
    "float_lt": float_lt,
    "float_le": float_le,
    "float_gt": float_gt,
    "float_ge": float_ge,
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
    "int_sqrt": int_sqrt,
    "ipow": ipow,
    "IfExpr": IfExpr,
    "ITE": ITE,
    **MODULO_FUNCTIONS,
    "Attr": Attr,
    "conj": conj,
    "Subscript": Subscript,
    "id": sympy.Symbol("id"),
    "diag": sympy.Symbol("diag"),
    "jn": sympy.Symbol("jn"),
    "yn": sympy.Symbol("yn"),  # spherical Bessel Y_n; shadows a common size-symbol name (mirror of 'jn')
    "rf": sympy.Symbol("rf"),  # RisingFactorial; shadows a container name (``rf[0, jl]``)
}
# _clash1 enables all one-letter variables like N as symbols
# _clash also allows pi, beta, zeta and other common greek letters
_PYSTR2SYM_locals.update(CAST_CLASSES)  # int32/uint16/float64/... typecast functions (all widths)
_PYSTR2SYM_locals.update(_sympy_clash)


def sympy_parser_globals() -> dict[str, Any]:
    """The namespace ``parse_expr`` builds when handed none, captured from sympy itself so it stays exact per version."""
    captured: list[dict[str, Any]] = []

    def capture(tokens: list[Any], local_dict: dict[str, Any], global_dict: dict[str, Any]) -> list[Any]:
        captured.append(global_dict)
        return tokens

    sympy.parsing.sympy_parser.parse_expr("0", transformations=(capture,))
    return captured[0]


# ``sympify`` gives ``parse_expr`` no namespace, so each string parse re-ran ``from sympy import *``.
SYMPY_PARSER_GLOBALS = sympy_parser_globals()
SYMPIFY_TRANSFORMATIONS = sympy.parsing.sympy_parser.standard_transformations + (
    sympy.parsing.sympy_parser.convert_xor,
)


def sympify_text(text: str, evaluate: bool | None) -> Any:
    """``sympy.sympify(text, _PYSTR2SYM_locals, evaluate=evaluate)`` on the parser namespace built once."""
    if evaluate is None:
        evaluate = sympy.core.parameters.global_parameters.evaluate
    text = text.replace("\n", "")
    try:
        return sympy.parsing.sympy_parser.parse_expr(
            text,
            local_dict=_PYSTR2SYM_locals,
            transformations=SYMPIFY_TRANSFORMATIONS,
            global_dict=SYMPY_PARSER_GLOBALS,
            evaluate=evaluate,
        )
    except (sympy.parsing.sympy_parser.TokenError, SyntaxError) as exc:
        raise sympy.SympifyError("could not parse %r" % text, exc)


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
        if simplify is not True:
            return expr
        return sympy.simplify(expr)
    # Symbol maps may contain unhashable or mutable caller-specific replacements, so only cache plain parsing.
    if symbol_map is None:
        # The authority is part of the key: the same text names a symbol of a different dtype under
        # a different scope, and a cache keyed on the text alone would hand back the other scope's.
        return _pystr_to_symbolic_cached(expr, simplify, _SERIALIZATION_SYMBOL_DTYPES.cache_key())
    return _pystr_to_symbolic_uncached(expr, symbol_map, simplify)


@lru_cache(maxsize=16384, typed=True)
def _pystr_to_symbolic_cached(expr, simplify, authority_key: tuple[tuple[str, str], ...]) -> sympy.Basic:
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
            # Bare names bypass the visitor; stamp the scope authority here too.
            return symbol(expr, _SERIALIZATION_SYMBOL_DTYPES.get().get(expr))

    symbol_map = symbol_map or {}

    if isinstance(expr, str):
        # Sympy processes "not/and/or" as direct evaluation. Replace with And/Or(x, y), Not(x)
        # Also replaces bitwise operations with user-functions since SymPy does not support bitwise operations.
        if _NEEDS_AST_REWRITE.search(expr):
            expr = unparse(PythonOpToSympyConverter().visit(ast.parse(expr.strip()).body[0]))

    # TODO: support SymExpr over-approximated expressions
    if isinstance(expr, str):
        result = sympify_text(expr, simplify)
    else:
        result = sympy.sympify(expr, _PYSTR2SYM_locals, evaluate=simplify)
    if isinstance(result, bool):
        # SymPy parses the literals ``True``/``False`` to Python bools; keep them as
        # SymPy booleans so they stay distinct from the integers ``1``/``0``.
        result = sympy.true if result else sympy.false
    return sympy_to_dace(result, symbol_map)


@cached_proof
def fold_extrema(expr: sympy.Expr, facts: Facts) -> sympy.Expr:
    """``expr`` with every argument of a ``Min``/``Max`` that the facts prove is not the extremum dropped."""

    def fold(extremum: sympy.Expr) -> sympy.Expr:
        # For a Max, an argument is dominated by one at least as large; for a Min, by one at most as large
        def dominated(arg: sympy.Expr, by: sympy.Expr) -> bool:
            return provably_le(arg, by, facts) if isinstance(extremum, sympy.Max) else provably_le(by, arg, facts)

        kept: list[sympy.Expr] = []
        for arg in extremum.args:
            if not any(dominated(arg, other) for other in kept):
                kept = [other for other in kept if not dominated(other, arg)] + [arg]
        return extremum.func(*kept)

    return expr.replace(lambda node: isinstance(node, (sympy.Min, sympy.Max)), fold)


def convex_bound_terms(expr: sympy.Expr, upper: bool) -> list[sympy.Expr] | None:
    """The terms whose conjunction ``x <= expr`` (``upper``) or ``x >= expr`` is: ``Min`` of an upper bound and
    ``Max`` of a lower bound split into their arguments. ``None`` for the other extremum, a disjunction."""
    keep, refuse = (sympy.Min, sympy.Max) if upper else (sympy.Max, sympy.Min)
    if isinstance(expr, keep):
        terms: list[sympy.Expr] = []
        for arg in expr.args:
            sub = convex_bound_terms(arg, upper)
            if sub is None:
                return None
            terms += sub
        return terms
    if expr.has(refuse):
        return None
    return [expr]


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


def is_zero(expr: SymbolicType) -> bool:
    """
    Whether an expression is zero for all values of its symbols.

    :param expr: The expression.
    :return: ``True`` if the expression simplifies to zero. ``False`` if it does not, also when it may be zero for some
             values of its symbols.
    """
    number = as_number(expr)
    return number is not None and bool(number == 0)


def extremum_union(func: type[sympy.Min] | type[sympy.Max], a: sympy.Expr, b: sympy.Expr, facts: Facts) -> sympy.Expr:
    """``func(a, b)`` without the arguments the facts prove are not the extremum. ``a``'s own arguments are taken as
    already folded (a bound this built), so only ``b``'s are proved against the kept ones: a union over many
    accesses stays linear in them, where an evaluated ``func`` and :func:`fold_extrema` compare every pair."""

    def dominated(arg: sympy.Expr, by: sympy.Expr) -> bool:
        return provably_le(arg, by, facts) if func is sympy.Max else provably_le(by, arg, facts)

    def operands(expr: sympy.Expr) -> list[sympy.Expr]:
        """The arguments of ``expr`` as one ``func``, a shifted one distributed: ``Min(a, b) + e`` is
        ``Min(a + e, b + e)``, whose ``x + 1`` a kept ``x`` dominates (``Min(2047, x, Min(2047, x) + 1)``)."""
        if isinstance(expr, func):
            return [op for arg in expr.args for op in operands(arg)]
        if isinstance(expr, sympy.Add):
            nested = [term for term in expr.args if isinstance(term, func)]
            if len(nested) == 1:
                rest = expr - nested[0]
                return [op + rest for op in operands(nested[0])]
        return [expr]

    kept = list(dict.fromkeys(operands(sympy.sympify(a))))
    for arg in operands(sympy.sympify(b)):
        if arg in kept or any(dominated(arg, other) for other in kept):
            continue
        kept = [other for other in kept if not dominated(other, arg)] + [arg]
    return kept[0] if len(kept) == 1 else func(*kept, evaluate=False)


@cached_proof
def simplify_under(expr: SymbolicType, facts: Facts) -> SymbolicType:
    """Simplifies ``expr`` under ``facts``. Each symbol a relation solves for is rewritten in nonnegative slacks
    (``N = s + 5`` for ``N > 4``), every other symbol carries the integrality and sign the facts prove, and the result
    is written back in the original symbols (``s = N - 5``)."""
    expr = fold_extrema(sympy.sympify(expr), facts)
    names = {s.name: s for s in expr.free_symbols if isinstance(s, sympy.Symbol) and not isinstance(s, sympy.Dummy)}
    # A symbol an assignment equates to a container read (``K = lengths[i]``) stays itself: no slack writes it back
    # Neither does one solved with a coefficient: ``3 * a <= d + 1`` gives ``a = (d + 1 - s) / 3``, whose terms are an
    # integer together only, and each division in the result rounds on its own
    solved = {
        str(target): value
        for target, value in facts.substitution.items()
        if not value.has(Subscript) and all(number.is_Integer for number in value.atoms(sympy.Rational))
    }
    rewritten = expr.xreplace({s: solved.get(name, s) for name, s in names.items()})
    plain = {s for s in rewritten.free_symbols if isinstance(s, sympy.Symbol) and not isinstance(s, sympy.Dummy)}
    assumed = {s: sympy.Symbol(s.name, **facts.assumptions(s.name)) for s in plain}
    # The slack rewrite turns most bounds into the shapes sympy returns unchanged; skip the call for those.
    under = rewritten.xreplace(assumed)
    if not (_is_simplify_fixed_point(under) or _is_product_simplify_fixed_point(under)):
        # sympy's relational simplify differentiates its sides, and a side holding a comparison inside a function
        # (CloudSC's ``IfExpr(OR(ztp1[...] >= rtt, ...), 1.0, f)``) fails there: such an expression stays as written
        try:
            under = simplify_under_expr(under)
        except (AttributeError, TypeError, ValueError):
            pass
    result = under.xreplace(facts.slacks)
    # A renamed outer symbol (its name holds ':') or a variable of the facts has no name inside the scope: keep the
    # expression as it was
    if any(":" in s.name or isinstance(s, sympy.Dummy) for s in result.free_symbols if isinstance(s, sympy.Symbol)):
        return expr
    return result.xreplace(
        {
            s: names[s.name] if s.name in names else symbol(s.name)
            for s in result.free_symbols
            if isinstance(s, sympy.Symbol)
        }
    )


def is_integer_product_factor(node: sympy.Basic) -> bool:
    """Whether ``node`` is an integer-arithmetic expression without denominators or combining functions (so a product
    of factors with distinct unique symbols cannot cancel across factors)."""
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (sympy.Integer, sympy.Symbol)):
            continue
        if isinstance(cur, (sympy.Add, sympy.Mul)):
            stack.extend(cur.args)
        elif isinstance(cur, sympy.Pow):
            if not (isinstance(cur.exp, sympy.Integer) and cur.exp > 0):
                return False
            stack.append(cur.base)
        elif isinstance(cur, (IntegerDivision, CMod, py_mod, sympy.Min, sympy.Max, sympy.floor, sympy.ceiling)):
            stack.extend(cur.args)
        else:
            return False
    return True


def simplify_under_expr(under: sympy.Expr) -> sympy.Expr:
    """Simplify ``under`` for :func:`simplify_under`, factoring independent integer product dimensions (such as 5-D
    array volumes containing integer divisions or extrema) per factor instead of letting ``sympy.simplify`` expand the
    full multivariate product."""
    if type(under) is sympy.Mul and len(under.args) >= 2 and all(is_integer_product_factor(a) for a in under.args):
        non_int = [a for a in under.args if not isinstance(a, sympy.Integer)]
        if len(non_int) >= 2 and any(a.atoms(sympy.Function) for a in non_int):
            counts: dict[sympy.Symbol, int] = {}
            factor_syms = [a.free_symbols for a in non_int]
            for syms in factor_syms:
                for sym in syms:
                    counts[sym] = counts.get(sym, 0) + 1
            if all(any(counts[sym] == 1 for sym in syms) for syms in factor_syms):
                simplified = []
                for factor in under.args:
                    if (
                        isinstance(factor, (sympy.Integer, sympy.Symbol))
                        or _is_primitive_linear_form(factor)
                        or _is_product_simplify_fixed_point(factor)
                    ):
                        simplified.append(factor)
                    else:
                        simplified.append(sympy.simplify(factor))
                return sympy.Mul(*simplified)
    return sympy.simplify(under)


# Not cached itself: ``simplify_under`` is, and records the orders a cached proof relied on in each caller's facts, which
#  a cache in front of it would skip.
def _is_plain_symbol(leaf: object) -> bool:
    return (
        isinstance(leaf, sympy.Symbol)
        and leaf.is_commutative is True
        and leaf.is_zero is not True
        and leaf.is_infinite is not True
    )


def _is_integer_multiple(number: sympy.Basic, leaf: sympy.Basic) -> bool:
    return isinstance(number, sympy.Integer) and (isinstance(leaf, sympy.Integer) or _is_plain_symbol(leaf))


def _is_simplify_fixed_point(node: object) -> bool:
    """Whether ``sympy.simplify`` returns ``node`` unchanged: an integer linear form or an integer monomial of plain
    symbols, in evaluated form."""
    kind = type(node)
    if kind is sympy.Add:
        pairs = [term.as_coeff_Mul() for term in node.args]
    elif kind is sympy.Mul:
        pairs = [(factor.exp, factor.base) if factor.is_Pow else (sympy.S.One, factor) for factor in node.args]
    elif kind is sympy.Pow:
        pairs = [(node.exp, node.base)]
    else:
        return False
    return (
        all(_is_integer_multiple(*pair) for pair in pairs)
        and sympy.core.parameters.global_parameters.evaluate
        and kind(*node.args) == node
    )


def _is_primitive_linear_form(node: object) -> bool:
    """An integer linear form of plain symbols whose coefficients have no common factor and no sign to extract."""
    if type(node) is not sympy.Add or not _is_simplify_fixed_point(node):
        return False
    coefficients = [int(term.as_coeff_Mul()[0]) for term in node.args]
    return math.gcd(*coefficients) == 1 and node.could_extract_minus_sign() is False


def _is_product_simplify_fixed_point(node: object) -> bool:
    """Whether ``sympy.simplify`` leaves product ``node`` unchanged: coefficient one, no shared symbols, positive integer powers."""
    if type(node) is not sympy.Mul or not sympy.core.parameters.global_parameters.evaluate:
        return False
    seen: set = set()
    for factor in node.args:
        base, exponent = (factor.base, factor.exp) if factor.is_Pow else (factor, sympy.S.One)
        if not (isinstance(exponent, sympy.Integer) and exponent > 0):
            return False
        if _is_plain_symbol(base):
            names = {base}
        elif _is_primitive_linear_form(base):
            names = base.free_symbols
        else:
            return False
        if not seen.isdisjoint(names):
            return False
        seen |= names
    return True


#: Anything a subset bound, loop bound or parsed expression can be (``sympy.Basic`` also covers sympy's own stubs,
#: which declare ``Basic`` where an ``Expr`` is returned).
SymbolicLike = sympy.Basic | SymExpr | int | float | str


def as_expr(value: SymbolicLike) -> sympy.Expr:
    """``value`` as a SymPy ``Expr``; a :class:`SymExpr` contributes its main expression."""
    expr = value.expr if isinstance(value, SymExpr) else value
    if isinstance(expr, (int, float, str)):
        expr = pystr_to_symbolic(expr)
    if not isinstance(expr, sympy.Expr):
        raise TypeError(f"{expr!r} is not a sympy expression")
    return expr


def as_basic(value: SymbolicLike) -> sympy.Basic:
    """``value`` as a SymPy ``Basic``; unlike :func:`as_expr`, relationals and booleans are kept."""
    expr = value.expr if isinstance(value, SymExpr) else value
    if isinstance(expr, (int, float, str)):
        expr = pystr_to_symbolic(expr)
    if not isinstance(expr, sympy.Basic):
        raise TypeError(f"{expr!r} is not a sympy object")
    return expr


def simplified(value: SymbolicLike) -> sympy.Expr:
    """``simplify`` of ``value``, narrowed to ``sympy.Expr``."""
    return as_expr(simplify(as_expr(value)))


def free_symbols(expr: sympy.Basic) -> set[sympy.Symbol]:
    """Free symbols of ``expr`` as a ``set[Symbol]``."""
    result: set[sympy.Symbol] = set()
    for s in expr.free_symbols:
        if not isinstance(s, sympy.Symbol):
            raise TypeError(f"free symbol {s!r} of {expr} is not a sympy.Symbol")
        result.add(s)
    return result


def simplify(expr: SymbolicType, facts: Facts | None = None) -> SymbolicType:
    """Simplifies ``expr`` under ``facts`` (:func:`simplify_under`). ``None`` is :meth:`Facts.none`, for a caller not
    yet handed the facts of its scope: symbols are names only, so it proves nothing about their signs or integrality.
    """
    # Exact fast paths; zero/infinite symbols and unevaluated input still go to SymPy.
    if type(expr) is int:
        return sympy.Integer(expr)
    if isinstance(expr, sympy.Number):
        return expr
    # Only relations touching the expression's symbols can rewrite or bound it.
    if _is_plain_symbol(expr) or _is_simplify_fixed_point(expr):
        if facts is None or not facts.about({str(free) for free in expr.free_symbols}).substitution:
            return expr
    return simplify_under(expr, facts if facts is not None else Facts.none())


#: Rounding nodes a bound proof can relax: DaCe's integer division / ceiling division, and sympy's
#: own ``floor`` / ``ceiling`` (what the two rewrite to so sympy's sign engine can see them).
ROUNDING_FUNCTIONS = (int_floor, py_floor, int_ceil, sympy.floor, sympy.ceiling)


def has_rounding(expr) -> bool:
    """Whether ``expr`` contains a rounding node."""
    if not isinstance(expr, sympy.Basic) or not expr.args:
        return False
    return bool(expr.atoms(*ROUNDING_FUNCTIONS))


#: The facts at the code being printed, for the C++ printer to prove what SymPy's assumptions cannot (a registry symbol
#: is a bare name). The code generator sets it around each node it generates; see :func:`printing_facts`.
_printing_facts: "contextvars.ContextVar[Callable[[], Facts] | None]" = contextvars.ContextVar(
    "printing_facts", default=None
)


@contextlib.contextmanager
def printing_facts(provider: Callable[[], Facts]):
    """Print C++ within the facts ``provider`` returns. It is called at most once, when a proof first needs it."""
    token = _printing_facts.set(cache(provider))
    try:
        yield
    finally:
        _printing_facts.reset(token)


def nonnegative_integers(dividend, divisor) -> bool:
    """Whether C's ``%`` and ``/`` agree with the floored ones: on a nonnegative integer dividend and a positive integer
    divisor. A zero divisor is excluded, where the floored helpers give 0 and C traps. Without SymPy assumptions, the
    proof uses the facts set by :func:`printing_facts`."""
    if (
        integer_operand(dividend)
        and integer_operand(divisor)
        and divisor.is_positive
        and (dividend.is_nonnegative or (has_rounding(dividend) and provably_nonnegative(dividend, Facts.none())))
    ):
        return True
    provider = _printing_facts.get()
    if provider is None:
        return False
    facts = provider()
    names = {str(free) for operand in (dividend, divisor) for free in sympy.sympify(operand).free_symbols}
    return (
        names <= facts.integers
        and integral_quotient(dividend)
        and integral_quotient(divisor)
        and provably_nonnegative(dividend, facts)
        and provably_nonnegative(divisor - 1, facts)
    )


#: The prelude functions SymPy prints, which a tile kernel calls under its dialect's own name.
TILE_HELPERS = (
    "py_floor",
    "int_ceil",
    "ipow",
    "Min",
    "Max",
    "Abs",
    "py_mod",
    "c_mod",
    "abort",
    "sqrt",
    "exp",
    "log",
    "sin",
    "cos",
    "tan",
    "floor",
    "ceil",
)
#: The integer helpers: floored and ceiled division, floored and truncating modulo. A tile DSL has no truncating
#: division: a truncating ``int_floor`` prints as ``py_floor`` where the facts prove the two agree, else it is refused.
TILE_INTEGER_HELPERS = ("py_floor", "int_ceil", "py_mod", "c_mod")
#: The other spellings of a helper: SymPy's and the frontends' names of the floored modulo and division, and Fortran's
#: truncating MOD.
TILE_HELPER_ALIASES = {
    "Mod": "py_mod",
    "PyMod": "py_mod",
    "PyFloor": "py_floor",
    "FtnModulo": "py_mod",
    "CMod": "c_mod",
    "FtnMod": "c_mod",
}


class DacePrinter(sympy.printing.str.StrPrinter):
    """Shared SymPy-to-text rules; target-specific spellings live in :class:`CppPrinter` and :class:`PythonPrinter`."""

    cpp_mode: bool = False

    def __init__(
        self,
        arrays,
        dialect=cpf_lowering.Dialect.RUNTIME,
        fp_ctype=None,
        reparsed=False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.arrays = arrays or set()
        # Whether this text is parsed again by the PYTHON parser before it is emitted.
        # ``static_cast<T>(x)`` does not survive that: it re-parses as ``(static_cast < T) > (x)``.
        self.reparsed = reparsed
        # Which C++ vocabulary this printer may emit; see cpf_lowering.Dialect for why the
        # dialect is threaded through as an argument rather than read from configuration.
        self.dialect = dialect
        # C++ floating type of the expression, or ``None`` when unknown/integral; keeps ``Rational`` printing from truncating or widening fp32.
        self.fp_ctype = fp_ctype

    def _mpr_call(self, name, arguments, types=None):
        """Standalone call spelling for this dialect, or ``None`` when emitted unchanged."""
        if self.dialect not in cpf_lowering.STANDALONE_DIALECTS:
            return None
        lowered = cpf_lowering.lowering_for(name, tuple(arguments), self.dialect, types)
        if lowered is not None:
            return lowered
        if cpf_lowering.needs_definition(name, self.dialect):
            return "%s(%s)" % (name, ", ".join(arguments))
        return None

    def _print_Float(self, expr):
        # Shortest round-tripping form, always keeping one fractional digit so an
        # integer-valued float stays floating-point (``5.0``, not ``5``).
        nf = sympy_numeric_fix(expr)
        if not math.isfinite(float(nf)):
            # Beyond a double (Fortran ``HUGE``): sympy's own decimal, not ``inf``
            return super()._print_Float(expr)
        return _format_float(float(nf))

    def _print_Max(self, expr):
        return self._print_minmax("Max", expr)

    def _print_Min(self, expr):
        return self._print_minmax("Min", expr)

    def _print_minmax(self, name, expr):
        """``Max``/``Min`` printer (they are ``Application`` classes, not ``Function`` classes)."""
        arguments = [self._print(argument) for argument in expr.args]
        types = (
            tuple(self.c_type(argument) for argument in expr.args)
            if self.dialect is cpf_lowering.Dialect.STANDALONE_C
            else None
        )
        lowered = self._mpr_call(name, arguments, types)
        if lowered is not None:
            return lowered
        return "%s(%s)" % (name, ", ".join(arguments))

    def c_argument_types(self, arguments) -> tuple[str | None, ...] | None:
        """Each argument's C type (:meth:`c_type`) when printing the C dialect, else ``None``."""
        if self.dialect is not cpf_lowering.Dialect.STANDALONE_C:
            return None
        return tuple(self.c_type(argument) for argument in arguments)

    def cintegral_quotient(self, expr) -> bool:
        """Whether ``expr`` prints as a C integer value."""
        dtype = self.c_type(expr)
        return dtype in cpf_lowering.C_INTEGER_RANKS or dtype in cpf_lowering.C_INTEGER_PROMOTIONS

    def double_cast(self, value: str) -> str:
        """``value`` converted to double: a functional cast in C++, a cast expression in C."""
        if self.dialect is cpf_lowering.Dialect.STANDALONE_C:
            return "((double)(%s))" % value
        return "double(%s)" % value

    def c_power_exponent_type(self, base_type: str | None) -> str:
        return cpf_lowering.pow_exponent_type(base_type, "float32" if self.fp_ctype == "float" else "float64")

    def c_power_types(self, expr) -> tuple[str | None, ...] | None:
        """The C types of a printed ``pow``'s operands. A non-integer quotient exponent prints as a
        floating quotient (see :meth:`CppPrinter._print_Pow`), not as the integer fraction its sympy atom is."""
        types = self.c_argument_types(expr.args)
        if types is not None and not expr.args[1].is_integer:
            den = sympy.denom(sympy.together(expr.args[1]))
            if den != 1:
                types = (types[0], self.c_power_exponent_type(types[0]))
        return types

    def c_type(self, expr) -> str | None:
        """C helper type name for ``expr`` under C conversion rules, or ``None``."""
        if isinstance(expr, symbol):
            return cpf_lowering.c_symbol_type(symbol_dtype(expr).to_string())
        if isinstance(expr, TypedConstant):
            return expr.dtype.to_string()
        if isinstance(expr, sympy.logic.boolalg.Boolean):
            return "int32"
        if isinstance(expr, sympy.Integer):
            return "int32" if abs(int(expr)) < 2**31 else "int64"
        if isinstance(expr, sympy.Rational):
            return {"float": "float32", "double": "float64"}.get(self.fp_ctype, "int32")
        if isinstance(expr, (sympy.Float, sympy.NumberSymbol)):
            return "float64"
        name = str(expr.func)
        name = name.removeprefix("__")
        if name in TYPECAST_CPP:
            return name
        if isinstance(expr, sympy.Pow):
            types = self.c_power_types(expr)
            if types is None or any(dtype is None for dtype in types):
                return None
            if expr.exp.is_Integer:
                if expr.exp.is_negative and self.cintegral_quotient(expr.args[0]):
                    return "float64"
                return cpf_lowering.c_common_type(types[:1])
            if expr.exp == sympy.Rational(1, 2):
                return cpf_lowering.c_math_result_type("sqrt", types[:1])
            return cpf_lowering.c_math_result_type("pow", types)
        if isinstance(expr, (sympy.floor, sympy.ceiling)):
            inner = self.c_type(expr.args[0])
            if inner is None or expr.args[0].is_integer:
                return inner
            if integral_index_expression(expr.args[0]):
                return "int64"
            return inner if inner in cpf_lowering.C_FLOATING_RANKS else "float64"
        spec = cpf_lowering.c_helper_spec(name, len(expr.args))
        if spec is not None:
            return cpf_lowering.c_helper_result_type(spec, tuple(self.c_type(argument) for argument in expr.args))
        if name in cpf_lowering.C_TYPED_MATH:
            types = tuple(self.c_type(argument) for argument in expr.args)
            if any(dtype is None for dtype in types):
                return None
            return cpf_lowering.c_math_result_type(name, types)
        operands = expr.args
        if name == "IfExpr":
            operands = expr.args[1:]
        elif not (
            isinstance(expr, (sympy.Add, sympy.Mul, sympy.Mod, sympy.Max, sympy.Min, sympy.Abs))
            or name
            in (
                "int_floor",
                "int_ceil",
                "int_sqrt",
                "int_floor_ni",
                "py_floor",
                "py_mod",
                "CMod",
                "bitwise_and",
                "bitwise_or",
                "bitwise_xor",
                "bitwise_invert",
                "left_shift",
                "right_shift",
            )
        ):
            return None
        types = tuple(self.c_type(operand) for operand in operands)
        if not types or any(dtype is None for dtype in types):
            return None
        return cpf_lowering.c_common_type(types)

    def _print_binary_call(self, name: str, expr):
        # Through the function printer, so that the dialect picks the helper's spelling
        return self._print(sympy.Function(name)(*expr.args))

    def _print_Equality(self, expr):
        return f"(({self._print(expr.args[0])}) == ({self._print(expr.args[1])}))"

    def _print_Unequality(self, expr):
        return f"(({self._print(expr.args[0])}) != ({self._print(expr.args[1])}))"

    def _print_Not(self, expr):
        return "(%s (%s))" % ("!" if self.c_operators() else "not", self._print(expr.args[0]))

    def _print_And(self, expr):
        # StrPrinter's ``&`` re-parses as a bitwise and; the keyword is the logical one, as for ``AND`` calls
        keyword = " && " if self.c_operators() else " and "
        return "(%s)" % keyword.join("(%s)" % self._print(arg) for arg in expr.args)

    def _print_Or(self, expr):
        keyword = " || " if self.c_operators() else " or "
        return "(%s)" % keyword.join("(%s)" % self._print(arg) for arg in expr.args)

    def c_operators(self) -> bool:
        """Whether logical operators must be spelled with C's symbols rather than C++/Python keywords."""
        return False

    def _fp_literal(self, value) -> str:
        """``value`` converted to ``fp_ctype``: a functional cast in C++, a cast expression in C."""
        if self.dialect is cpf_lowering.Dialect.STANDALONE_C:
            return "((%s)(%s))" % (self.fp_ctype, value)
        return "%s(%s)" % (self.fp_ctype, value)


class DaceSympyPrinter(DacePrinter):
    """Backward-compatible dispatcher to :class:`CppPrinter`, :class:`PythonPrinter` or a tile printer."""

    def __new__(
        cls,
        arrays=None,
        cpp_mode=False,
        dialect=cpf_lowering.Dialect.RUNTIME,
        fp_ctype=None,
        reparsed=False,
        *args,
        **kwargs,
    ):
        if cls is DaceSympyPrinter:
            # Build the target here: it is not a subclass of this dispatcher, so
            # Python would not call its ``__init__`` on the returned instance.
            target = _printer_for(cpp_mode, dialect)
            return target(arrays, cpp_mode, dialect, fp_ctype, reparsed, *args, **kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        arrays=None,
        cpp_mode=False,
        dialect=cpf_lowering.Dialect.RUNTIME,
        fp_ctype=None,
        reparsed=False,
        *args,
        **kwargs,
    ):
        # Only runs for instances of a subclass of this dispatcher; the dispatch
        # above builds a target printer directly instead.
        DacePrinter.__init__(self, arrays, dialect, fp_ctype, reparsed, *args, **kwargs)
        self.cpp_mode = bool(cpp_mode)


class CppPrinter(DacePrinter):
    """C++ spelling of DaCe expressions (``cpp_mode=True``)."""

    cpp_mode: bool = True

    def __init__(
        self,
        arrays=None,
        cpp_mode=True,
        dialect=cpf_lowering.Dialect.RUNTIME,
        fp_ctype=None,
        reparsed=False,
        *args,
        **kwargs,
    ):
        # ``cpp_mode`` keeps the old positional signature; this printer is always C++.
        DacePrinter.__init__(self, arrays, dialect, fp_ctype, reparsed, *args, **kwargs)

    def _print_TypedConstant(self, expr):
        value = self._print(expr.value)
        literal = dtypes.cpp_typed_literal(expr.value, expr.dtype)
        if literal is not None:
            return literal
        return f"{expr.dtype.ctype}({value})"

    def _print_Function(self, expr):
        if str(expr.func) in self.arrays:
            indices = ", ".join(self._print(arg) for arg in expr.args)
            return f"{expr.func}[{indices}]"
        # Emit explicit ``dace::<type>(x)`` casts, preserving truncating cast semantics.
        if str(expr.func) in TYPECAST_CPP:
            target = TYPECAST_CPP[str(expr.func)]
            if self.reparsed:
                return "%s(%s)" % (str(expr.func), self._print(expr.args[0]))
            if self.dialect is cpf_lowering.Dialect.STANDALONE_C:
                # C has neither ``static_cast`` nor a functional cast.
                return "((%s)(%s))" % (cpf_lowering.ctype_for(target, self.dialect), self._print(expr.args[0]))
            if self.dialect is cpf_lowering.Dialect.STANDALONE:
                return "static_cast<%s>(%s)" % (cpf_lowering.ctype_for(target, self.dialect), self._print(expr.args[0]))
            return "%s(%s)" % (target, self._print(expr.args[0]))
        # Complex conjugate: ``conj(x)`` -> ``dace::math::conj(x)`` in C++
        if str(expr.func) in ("conj", "conjugate"):
            # Typed in every standalone dialect: a real argument makes the conjugate the identity.
            types = (
                tuple(self.c_type(argument) for argument in expr.args)
                if self.dialect in cpf_lowering.STANDALONE_DIALECTS
                else None
            )
            lowered = self._mpr_call("conj", [self._print(expr.args[0])], types)
            if lowered is not None:
                return lowered
            return "dace::math::conj(%s)" % self._print(expr.args[0])
        # ``and`` / ``or`` are C++ alternative tokens; in C they are macros from ``<iso646.h>``,
        # which CPF does not include, so the C dialect spells the operators. Python text keeps them.
        if str(expr.func) == "AND":
            keyword = "&&" if self.c_operators() else "and"
            return f"(({self._print(expr.args[0])}) {keyword} ({self._print(expr.args[1])}))"
        if str(expr.func) == "OR":
            keyword = "||" if self.c_operators() else "or"
            return f"(({self._print(expr.args[0])}) {keyword} ({self._print(expr.args[1])}))"
        if str(expr.func) == "Attr":
            # TODO: We want to check that args[0] is a Structure.
            #       However, this is information is not currently passed from the code generator.
            sep = "->"
            if isinstance(expr.args[1], sympy.Function):
                attribute = f"{self._print(expr.args[1].func)}[{','.join(map(self._print, expr.args[1].args))}]"
            else:
                attribute = self._print(expr.args[1])
            return f"{self._print(expr.args[0])}{sep}{attribute}"
            # return f'{self._print(expr.args[0])}.{self._print(expr.args[1])}'
        if str(expr.func) == "Subscript":
            # rank>=2 reparses as ast.Tuple downstream -> invalid std::make_tuple on a raw
            # pointer; caller must lower the nested subscript to a flat index first.
            if len(expr.args) > 2:
                raise NotImplementedError(
                    "cpp_mode Subscript printing does not support rank>=2 indices "
                    f"({expr}); lower the nested subscript to a flat index before printing."
                )
            indices = ", ".join(self._print(a) for a in expr.args[1:])
            return f"{self._print(expr.args[0])}[{indices}]"
        # Operator-backed functions: the ``__``-prefixed variants (from the operators) and the bare
        # shift and bitwise names print as the operator (Python spells the bare names that way too).
        name = str(expr.func)
        base = name.removeprefix("__")
        as_operator = True
        if base == "bitwise_invert" and as_operator:
            return f"(~({self._print(expr.args[0])}))"
        if base in OPERATOR_SPELLINGS and as_operator:
            return "((%s) %s (%s))" % (self._print(expr.args[0]), OPERATOR_SPELLINGS[base], self._print(expr.args[1]))
        # ``int_floor`` is C's ``/``, truncating. ``py_floor`` floors: it is C's ``/`` where the facts prove the two
        # agree (a nonnegative dividend over a positive divisor), else the ``py_floor`` runtime call.
        # ``int_floor`` is C's truncating ``/`` on integers and the runtime ``int_floor`` on a floating-point quotient.
        # ``py_floor`` floors: it is C's ``/`` where the facts prove the two agree (a nonnegative dividend over a
        # positive divisor), else the ``py_floor`` runtime call.
        if base == "int_floor" and any(self.floating_operand(arg) for arg in expr.args):
            arguments = [self._print(a) for a in expr.args]
            lowered = self._mpr_call("int_floor", arguments, self.c_argument_types(expr.args))
            return lowered if lowered is not None else "int_floor(%s, %s)" % (arguments[0], arguments[1])
        if base == "int_floor" or (name == "py_floor" and nonnegative_integers(*expr.args)):
            return f"(({self._print(expr.args[0])}) / ({self._print(expr.args[1])}))"
        if str(expr.func) == "ipow":
            arguments = [self._print(a) for a in expr.args]
            lowered = self._mpr_call("ipow", arguments, self.c_argument_types(expr.args))
            if lowered is not None:
                return lowered
            return "dace::math::ipow(%s, %s)" % (arguments[0], arguments[1])
        if str(expr.func) == "IfExpr":
            cond, tval, fval = (self._print(a) for a in expr.args)
            return "((%s) ? (%s) : (%s))" % (cond, tval, fval)
        lowered = self._mpr_call(name, [self._print(a) for a in expr.args], self.c_argument_types(expr.args))
        if lowered is not None:
            return lowered
        # Qualify calls to math functions for C++ so they resolve to DaCe's overloads.
        qualified = cpf_lowering.RUNTIME_QUALIFIED_MATH.get(name)
        if qualified is not None:
            return "%s(%s)" % (qualified, ", ".join(self._print(a) for a in expr.args))
        return super()._print_Function(expr)

    def floating_operand(self, arg: sympy.Basic) -> bool:
        """Whether ``arg`` is a floating-point value, where C's ``/`` keeps the fraction: a floating C type, or a plain
        SymPy symbol declared real and not integer (a DaCe symbol takes its integer type from its dtype)."""
        if self.c_type(arg) in cpf_lowering.C_FLOATING_RANKS:
            return True
        return any(
            s.is_real and s.is_integer is not True and not isinstance(s, symbol)
            for s in arg.free_symbols
            if isinstance(s, sympy.Symbol)
        )

    def _print_ceiling(self, expr):
        """Print SymPy ``ceiling``: an integer argument stays integer, otherwise emit the math-library call."""
        # Known integer argument needs no C++ rounding call and keeps its integer type.
        if exact_integer(expr.args[0]):
            return printed_as_factor(self, expr.args[0])
        printed = rounded_quotient(self, expr.args[0])
        lowered = self._mpr_call("ceiling", [printed], self.c_argument_types(expr.args))
        if lowered is not None:
            return lowered
        rounded = "ceil(%s)" % printed
        if not integral_index_expression(expr.args[0]):
            return rounded  # a genuinely floating quantity keeps its floating type
        return "((int64_t)%s)" % rounded

    def _print_Rational(self, expr):
        """Print a SymPy ``Rational`` as a floating quotient (casting both operands) so ``1/2`` is not integer division."""
        if self.fp_ctype is not None:
            if expr.q == 1:
                return self._fp_literal(expr.p)
            return "(%s / %s)" % (self._fp_literal(expr.p), self._fp_literal(expr.q))
        if expr.q == 1:
            return super()._print_Rational(expr)
        return "(%d.0 / %d)" % (expr.p, expr.q)

    def _print_Mod(self, expr):
        # Floored. ``%`` is C's, which agrees only on a nonnegative dividend and a positive divisor.
        dividend, divisor = expr.args
        if nonnegative_integers(dividend, divisor):
            return "((%s) %% (%s))" % (self._print(dividend), self._print(divisor))
        # C++ ``%`` takes integers only; ``c_mod`` agrees here and takes a floating-point remainder too
        if dividend.is_nonnegative and divisor.is_positive:
            return self._print_binary_call("c_mod", expr)
        return self._print_binary_call("py_mod", expr)

    def _print_CMod(self, expr):
        # C has no ``%`` on floating point.
        if self.dialect is cpf_lowering.Dialect.STANDALONE_C and self.c_type(expr) in cpf_lowering.C_FLOATING_RANKS:
            return cpf_lowering.c_helper_call(
                "c_mod", tuple(self._print(a) for a in expr.args), self.c_argument_types(expr.args)
            )
        # On integers C's ``%`` is ``c_mod``; the facts can prove that where the operands carry no SymPy assumptions
        if all(integer_operand(arg) for arg in expr.args) or nonnegative_integers(*expr.args):
            return "((%s) %% (%s))" % (self._print(expr.args[0]), self._print(expr.args[1]))
        return self._print_binary_call("c_mod", expr)

    def _print_floor(self, expr):
        """Print SymPy ``floor``; recombine shared-denominator fractions into one integer division before falling back to ``floor(...)``."""
        # Known integer floor argument stays integer, like the ceiling short-circuit.
        if exact_integer(expr.args[0]):
            return printed_as_factor(self, expr.args[0])
        arg = expr.args[0]
        # Combine shared-denominator fractions into one Rational before splitting.
        try:
            arg_together = arg.together()
            num, den = arg_together.as_numer_denom()
        except Exception:
            num, den = None, None
        # Division truncates by its operands' types, so a floating numerator keeps the call
        if num is not None and den is not None and infer_fp_ctype(arg) is None:
            try:
                den_int = int(den)
            except (TypeError, ValueError):
                den_int = None
            if den_int is not None and den_int != 1 and den_int != 0:
                return "((%s) / (%s))" % (self._print(num), self._print(den))
        # Fallback: pure-real floor (e.g. ``floor(sin(x))``); emit the
        # math-library call.
        printed = rounded_quotient(self, arg)
        lowered = self._mpr_call("floor", [printed], self.c_argument_types((arg,)))
        if lowered is not None:
            return lowered
        return "floor(%s)" % printed

    def c_operators(self) -> bool:
        """Whether logical operators must be spelled with C's symbols rather than C++/Python keywords."""
        return self.dialect is cpf_lowering.Dialect.STANDALONE_C

    def _print_And(self, expr):
        # Logical, not bitwise: ``&`` would parse back as ``bitwise_and``
        return "(" + (" && " if self.cpp_mode else " and ").join(f"({self._print(arg)})" for arg in expr.args) + ")"

    def _print_Or(self, expr):
        return "(" + (" || " if self.cpp_mode else " or ").join(f"({self._print(arg)})" for arg in expr.args) + ")"

    def _print_Infinity(self, expr):
        # Print as ``inf`` so it round-trips back to ``oo`` via ``pystr_to_symbolic``.
        return "INFINITY"

    def _print_NegativeInfinity(self, expr):
        return "-INFINITY"

    def _print_NaN(self, expr):
        return "NAN"

    def _print_BooleanTrue(self, expr):
        return "true"

    def _print_BooleanFalse(self, expr):
        return "false"

    def _print_Symbol(self, expr):
        if expr.name == "NoneSymbol":
            return "nullptr"
        return super()._print_Symbol(expr)

    def _print_Pow(self, expr):
        base = self._print(expr.args[0])
        exponent = self._print(expr.args[1])

        # Detect sqrt from the SymPy exponent, not printed text, so it does not emit integer division ``1/2``.
        if expr.args[1] == sympy.Rational(1, 2):
            lowered = self._mpr_call("sqrt", [base], self.c_argument_types(expr.args[:1]))
            return lowered if lowered is not None else f"dace::math::sqrt({base})"
        try:
            if float(exponent) == 0.5:
                lowered = self._mpr_call("sqrt", [base], self.c_argument_types(expr.args[:1]))
                return lowered if lowered is not None else f"dace::math::sqrt({base})"
        except ValueError:
            pass
        if not expr.args[1].is_integer:
            num, den = sympy.fraction(sympy.together(expr.args[1]))
            if den != 1:
                if self.dialect is cpf_lowering.Dialect.RUNTIME:
                    return f"dace::math::rational_pow({base}, {self._print(num)}, {self._print(den)})"
                exponent_type = self.c_power_exponent_type(self.c_type(expr.args[0]))
                saved, self.fp_ctype = self.fp_ctype, ("float" if exponent_type == "float32" else "double")
                exponent = "(%s / %s)" % (
                    self._fp_literal(self._print(num)),
                    self._fp_literal(self._print(den)),
                )
                self.fp_ctype = saved

        # Special case for integer powers
        try:
            int_exp = int(exponent)
            if int_exp == 0:
                return "1"
            negative = int_exp < 0
            if negative:
                int_exp = -int_exp
                if self.cintegral_quotient(expr.args[0]):
                    # Python's ``int ** -k`` is a float: an integer reciprocal truncates to zero.
                    base = self.double_cast(base)
            res = f"({base})"
            for _ in range(1, int_exp):
                res += f" * ({base})"
            if int_exp > 1:
                # The product is ONE operand: bare, ``x / N**2`` prints as ``x/(N) * (N)``, which is ``x``.
                res = f"({res})"

            if negative:
                lowered = self._mpr_call("reciprocal", [res])
                res = lowered if lowered is not None else f"reciprocal({res})"
            return res
        except ValueError:
            lowered = self._mpr_call("pow", [base, exponent], self.c_power_types(expr))
            if lowered is not None:
                return lowered
            return f"dace::math::pow({base}, {exponent})"


def prints_atomically(node: sympy.Basic) -> bool:
    """Whether ``node`` prints as a single Python operand without extra parentheses."""
    return isinstance(node, (sympy.Symbol, sympy.Number, TypedConstant, sympy.core.function.Application))


class PythonPrinter(DacePrinter):
    """Python spelling of DaCe expressions (``cpp_mode=False``)."""

    cpp_mode: bool = False

    def __init__(
        self,
        arrays=None,
        cpp_mode=False,
        dialect=cpf_lowering.Dialect.RUNTIME,
        fp_ctype=None,
        reparsed=False,
        *args,
        **kwargs,
    ):
        # ``cpp_mode`` keeps the old positional signature; this printer is always Python.
        DacePrinter.__init__(self, arrays, dialect, fp_ctype, reparsed, *args, **kwargs)

    def _print_TypedConstant(self, expr):
        value = self._print(expr.value)
        return f"dace.{expr.dtype.to_string()}({value})"

    def _print_minmax(self, name, expr):
        """``Max``/``Min`` nested into two-operand calls: a tile DSL takes two operands, as C++'s ``max`` does.

        Nests left, the way the backend's rewrite did: ``Max(a, b, c)`` is ``Max(Max(a, b), c)``.
        """
        folded = self._print(expr.args[0])
        for argument in expr.args[1:]:
            folded = "%s(%s, %s)" % (name, folded, self._print(argument))
        return folded

    def _print_Function(self, expr):
        if str(expr.func) in self.arrays:
            indices = ", ".join(self._print(arg) for arg in expr.args)
            return f"{expr.func}[{indices}]"
        # ``and`` / ``or`` are C++ alternative tokens; in C they are macros from ``<iso646.h>``,
        # which CPF does not include, so the C dialect spells the operators. Python text keeps them.
        if str(expr.func) == "AND":
            keyword = "&&" if self.c_operators() else "and"
            return f"(({self._print(expr.args[0])}) {keyword} ({self._print(expr.args[1])}))"
        if str(expr.func) == "OR":
            keyword = "||" if self.c_operators() else "or"
            return f"(({self._print(expr.args[0])}) {keyword} ({self._print(expr.args[1])}))"
        if str(expr.func) == "Attr":
            # TODO: We want to check that args[0] is a Structure.
            #       However, this is information is not currently passed from the code generator.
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
        # Print operator-backed functions as operators so final Python text names no undefined helper.
        name = str(expr.func)
        base = name.removeprefix("__")
        as_operator = name.startswith("__") or base in OPERATOR_SPELLINGS or base == "bitwise_invert"
        if base == "bitwise_invert" and as_operator:
            return f"(~({self._print(expr.args[0])}))"
        if base in OPERATOR_SPELLINGS and as_operator:
            return "((%s) %s (%s))" % (self._print(expr.args[0]), OPERATOR_SPELLINGS[base], self._print(expr.args[1]))
        # ``int_floor`` truncates: its function spelling in Python, since ``//`` in an SDFG string floors (``py_floor``)
        if base == "int_floor":
            return "int_floor(%s, %s)" % (self._print(expr.args[0]), self._print(expr.args[1]))
        if str(expr.func) == "IfExpr":
            cond, tval, fval = (self._print(a) for a in expr.args)
            return "((%s) if (%s) else (%s))" % (tval, cond, fval)
        lowered = self._mpr_call(name, [self._print(a) for a in expr.args], self.c_argument_types(expr.args))
        if lowered is not None:
            return lowered
        return super()._print_Function(expr)

    def _print_ceiling(self, expr):
        """Print SymPy ``ceiling`` in Python/CPP form."""
        return super()._print_Function(expr)

    def _print_Rational(self, expr):
        """Print a SymPy ``Rational`` as a floating quotient of both operands."""
        if expr.q == 1:
            return super()._print_Rational(expr)
        return "(%d.0 / %d)" % (expr.p, expr.q)

    def _print_Mod(self, expr):
        # Floored modulo: use truncating ``c_mod`` when facts prove they agree, else keep ``%``/runtime helper.
        dividend, divisor = expr.args
        if dividend.is_integer and divisor.is_integer and dividend.is_nonnegative and divisor.is_positive:
            return "c_mod(%s, %s)" % (self._print(dividend), self._print(divisor))
        return self._print_binary_call("Mod", expr)

    def _print_CMod(self, expr):
        # C's truncating modulo, which Python's floored ``%`` miscompiles: the host prelude binds ``c_mod``.
        return "c_mod(%s, %s)" % (self._print(expr.args[0]), self._print(expr.args[1]))

    def _print_floor(self, expr):
        """Print SymPy ``floor`` in Python/CPP form."""
        return super()._print_Function(expr)

    def c_operators(self) -> bool:
        """Whether logical operators must be spelled with C's symbols rather than C++/Python keywords."""
        return False

    def _print_Infinity(self, expr):
        # Print as ``inf`` so it round-trips back to ``oo`` via ``pystr_to_symbolic``.
        return "inf"

    def _print_NegativeInfinity(self, expr):
        return "-inf"

    def _print_NaN(self, expr):
        return "nan"

    def _print_BooleanTrue(self, expr):
        return "True"

    def _print_BooleanFalse(self, expr):
        return "False"

    def _print_Symbol(self, expr):
        if expr.name == "NoneSymbol":
            return "None"
        return super()._print_Symbol(expr)

    def _print_Pow(self, expr):
        base = self._print(expr.args[0])
        exponent = self._print(expr.args[1])

        # Integer powers print as shifts; only for nonnegative exponents, and as one operand.
        if (isinstance(expr.args[0], sympy.Integer) and expr.args[0] == 2) or (
            isinstance(expr.args[0], sympy.Float) and expr.args[0] == 2.0
        ):
            nonnegative = bool(expr.args[1].is_nonnegative)
            if not nonnegative:
                try:
                    if provably_nonnegative(sympy.sympify(expr.args[1]), Facts.none()):
                        nonnegative = True
                    else:
                        provider = _printing_facts.get()
                        if provider is not None and provably_nonnegative(sympy.sympify(expr.args[1]), provider()):
                            nonnegative = True
                except Exception:
                    nonnegative = False
            if nonnegative:
                operand = exponent if prints_atomically(expr.args[1]) else "(%s)" % exponent
                return "((1 << %s))" % operand

        # Special case for integer powers
        try:
            int_exp = int(exponent)
            if int_exp == 0:
                return "1"
            negative = int_exp < 0
            if negative:
                int_exp = -int_exp
            if negative:
                # ``1.0 / x`` uses a parenthesized product operand.
                factor = base if prints_atomically(expr.args[0]) else "(%s)" % base
                if int_exp == 1:
                    return "1.0 / %s" % factor
                return "1.0 / (%s)" % " * ".join([factor] * int_exp)
            res = " * ".join(["(%s)" % base] * int_exp)
            if int_exp > 1:
                # The product is ONE operand: bare, ``x / N**2`` prints as ``x/(N) * (N)``, which is ``x``.
                res = f"({res})"

            return res
        except ValueError:
            # A non-integer Rational exponent prints as its integer quotient, which parses back to the same Rational
            # (a floating one parses to a Float); the C++ unparser lowers ``a ** (p / q)`` itself
            if isinstance(expr.args[1], sympy.Rational):
                return f"({base}) ** ({expr.args[1].p} / {expr.args[1].q})"
            return f"({base}) ** ({exponent})"


class TilePrinter(PythonPrinter):
    """Python tile-DSL printer resolving helper names through a tile ``Dialect``."""

    cpp_mode: bool = False

    tile_dialect: "TileDialect"

    def __init__(
        self,
        arrays=None,
        cpp_mode=False,
        dialect=None,
        fp_ctype=None,
        reparsed=False,
        *args,
        **kwargs,
    ):
        # ``dialect`` is the tile DSL dialect (``dace.codegen.python.kernel.Dialect``), not a
        # ``cpf_lowering`` dialect: it is required, and it travels in the ``symstr`` cache key.
        if dialect is None or isinstance(dialect, cpf_lowering.Dialect):
            raise ValueError("TilePrinter prints with a tile dialect, not %r" % (dialect,))
        self.tile_dialect = dialect
        DacePrinter.__init__(self, arrays, dialect, fp_ctype, reparsed, *args, **kwargs)

    def _tile_call(self, canonical: str, expr) -> str:
        """The dialect spelling of the helper ``canonical`` applied to ``expr.args``."""
        return "%s(%s)" % (self.tile_dialect[canonical], ", ".join(self._print(a) for a in expr.args))

    def _print_minmax(self, name, expr):
        """``Max``/``Min`` nested into two-operand calls of the dialect's spelling."""
        folded = self._print(expr.args[0])
        for argument in expr.args[1:]:
            folded = "%s(%s, %s)" % (self.tile_dialect[name], folded, self._print(argument))
        return folded

    def _print_Function(self, expr):
        if str(expr.func) in self.arrays:
            indices = ", ".join(self._print(arg) for arg in expr.args)
            return f"{expr.func}[{indices}]"
        name = str(expr.func)
        if name.removeprefix("__") == "int_floor":
            if not nonnegative_integers(*expr.args):
                raise NotImplementedError(
                    f"{expr}: a tile DSL has no truncating division, and the operands are not provably nonnegative "
                    "over a positive divisor: spell the division py_floor (Python's //) where it must floor"
                )
            return self._tile_call("py_floor", expr)
        canonical = TILE_HELPER_ALIASES.get(name, name)
        if canonical in TILE_HELPERS:
            return self._tile_call(canonical, expr)
        return super()._print_Function(expr)

    def _print_Mod(self, expr):
        # Floored. A dividend proven nonnegative over a positive divisor agrees with C's truncating
        # modulo there, so print the truncating helper directly, as the host printer does.
        dividend, divisor = expr.args
        if dividend.is_integer and divisor.is_integer and dividend.is_nonnegative and divisor.is_positive:
            return self._tile_call("c_mod", expr)
        return self._tile_call("py_mod", expr)

    def _print_CMod(self, expr):
        # C's truncating modulo, spelled by the dialect instead of the host prelude.
        return self._tile_call("c_mod", expr)

    def _print_floor(self, expr):
        """The dialect's spelling of ``floor``; ``ceiling`` keeps the host spelling (no dialect renames it)."""
        return self._tile_call("floor", expr)


class TileCppPrinter(CppPrinter):
    """CUDA Tile C++ printer qualifying dialect helper names."""

    cpp_mode: bool = True

    tile_dialect: "TileDialect"

    #: Roots the transformer qualifies with ``::`` instead of mapping through the dialect.
    scope_roots = frozenset({"ct", "dace_tile", "std"})

    def __init__(
        self,
        arrays=None,
        cpp_mode=True,
        dialect=None,
        fp_ctype=None,
        reparsed=False,
        *args,
        **kwargs,
    ):
        # ``dialect`` is the CUDA Tile C++ dialect (``dace.codegen.targets.cuda_tile.CudaTileCpp``),
        # not a ``cpf_lowering`` dialect: it is required, and it travels in the ``symstr`` cache key.
        if dialect is None or isinstance(dialect, cpf_lowering.Dialect):
            raise ValueError("TileCppPrinter prints with a tile dialect, not %r" % (dialect,))
        self.tile_dialect = dialect
        DacePrinter.__init__(self, arrays, dialect, fp_ctype, reparsed, *args, **kwargs)

    @staticmethod
    def qualify(spelling: str) -> str:
        """A tile-dialect spelling as CUDA Tile C++: ``ct.max`` is ``ct::max``, a bare helper takes ``dace_tile::``."""
        return spelling.replace(".", "::") if "." in spelling else "dace_tile::%s" % spelling

    def _tile_call(self, canonical: str, expr) -> str:
        """The qualified dialect spelling of the helper ``canonical`` applied to ``expr.args``."""
        return "%s(%s)" % (self.qualify(self.tile_dialect[canonical]), ", ".join(self._print(a) for a in expr.args))

    def _print_minmax(self, name, expr):
        """``Max``/``Min`` nested into two-operand calls of the qualified dialect spelling."""
        folded = self._print(expr.args[0])
        for argument in expr.args[1:]:
            folded = "%s(%s, %s)" % (self.qualify(self.tile_dialect[name]), folded, self._print(argument))
        return folded

    def _print_Function(self, expr):
        if str(expr.func) in self.arrays:
            indices = ", ".join(self._print(arg) for arg in expr.args)
            return f"{expr.func}[{indices}]"
        name = str(expr.func)
        base = name.removeprefix("__")
        # ``int_floor`` is C's ``/``. ``py_floor`` is ``/`` where that agrees, else the qualified helper.
        if base == "int_floor" or (name == "py_floor" and nonnegative_integers(*expr.args)):
            return f"(({self._print(expr.args[0])}) / ({self._print(expr.args[1])}))"
        canonical = TILE_HELPER_ALIASES.get(name, name)
        if canonical in TILE_HELPERS:
            return self._tile_call(canonical, expr)
        return super()._print_Function(expr)

    def _print_Mod(self, expr):
        # Floored. ``%`` is C's, which agrees only on a nonnegative dividend and a positive divisor.
        dividend, divisor = expr.args
        if nonnegative_integers(dividend, divisor):
            return "((%s) %% (%s))" % (self._print(dividend), self._print(divisor))
        return self._tile_call("py_mod", expr)

    def _print_CMod(self, expr):
        # C's truncating modulo: C's ``%`` where that agrees, else the qualified helper.
        if all(arg.is_integer for arg in expr.args) or nonnegative_integers(*expr.args):
            return "((%s) %% (%s))" % (self._print(expr.args[0]), self._print(expr.args[1]))
        return self._tile_call("c_mod", expr)

    def _print_floor(self, expr):
        # Only a floor with nothing to divide by reaches here; recombine fractions into one integer
        # division exactly as the host printer does, else the qualified dialect spelling.
        if exact_integer(expr.args[0]):
            return printed_as_factor(self, expr.args[0])
        arg = expr.args[0]
        try:
            arg_together = arg.together()
            num, den = arg_together.as_numer_denom()
        except Exception:
            num, den = None, None
        # Division truncates by its operands' types, so a floating numerator keeps the call
        if num is not None and den is not None and infer_fp_ctype(arg) is None:
            try:
                den_int = int(den)
            except (TypeError, ValueError):
                den_int = None
            if den_int is not None and den_int != 1 and den_int != 0:
                return "((%s) / (%s))" % (self._print(num), self._print(den))
        return "%s(%s)" % (self.qualify(self.tile_dialect["floor"]), rounded_quotient(self, expr.args[0]))

    def _print_ceiling(self, expr):
        # Only a ceiling with nothing to divide by reaches here; the qualified dialect spelling.
        if exact_integer(expr.args[0]):
            return printed_as_factor(self, expr.args[0])
        return "%s(%s)" % (self.qualify(self.tile_dialect["ceiling"]), rounded_quotient(self, expr.args[0]))

    def _print_Pow(self, expr):
        base = self._print(expr.args[0])
        exponent = self._print(expr.args[1])

        if expr.args[1] == sympy.Rational(1, 2):
            return self._tile_call("sqrt", sympy.Function("sqrt")(expr.args[0]))
        try:
            if float(exponent) == 0.5:
                return self._tile_call("sqrt", sympy.Function("sqrt")(expr.args[0]))
        except ValueError:
            pass
        if not expr.args[1].is_integer:
            num, den = sympy.fraction(sympy.together(expr.args[1]))
            if den != 1:
                return "%s(%s, %s, %s)" % (
                    self.qualify(self.tile_dialect["rational_pow"]),
                    base,
                    self._print(num),
                    self._print(den),
                )

        try:
            int_exp = int(exponent)
            if int_exp == 0:
                return "1"
            negative = int_exp < 0
            if negative:
                int_exp = -int_exp
                if self.cintegral_quotient(expr.args[0]):
                    base = self.double_cast(base)
            res = f"({base})"
            for _ in range(1, int_exp):
                res += f" * ({base})"
            if int_exp > 1:
                res = f"({res})"

            if negative:
                return self._tile_call("reciprocal", sympy.Function("reciprocal")(sympy.sympify(res)))
            return res
        except ValueError:
            return "%s(%s, %s)" % (self.qualify(self.tile_dialect["pow"]), base, exponent)


def _printer_for(cpp_mode: bool, dialect) -> type[DacePrinter]:
    """The printer class for ``cpp_mode`` and ``dialect``: a tile printer for a tile DSL dialect."""
    if dialect is not None and not isinstance(dialect, cpf_lowering.Dialect):
        return TileCppPrinter if cpp_mode else TilePrinter
    return CppPrinter if cpp_mode else PythonPrinter


#: Node types allowed in index expressions; unrecognized heads count as floating.
INTEGRAL_INDEX_OPS = (
    sympy.Add,
    sympy.Mul,
    sympy.Pow,
    ipow,
    sympy.Min,
    sympy.Max,
    sympy.Mod,
    sympy.Abs,
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    bitwise_invert,
    left_shift,
    right_shift,
)

#: Rounding nodes whose result is integer for any real argument.
ROUNDING_INDEX_OPS = (sympy.floor, sympy.ceiling, int_floor, py_floor, int_ceil)


def integral_index_expression(expr, rational_is_integer_division: bool = False) -> bool:
    """Whether ``expr`` is integer arithmetic (extent, range end, shape)."""
    if not isinstance(expr, sympy.Basic):
        return False
    if expr.is_integer:
        return True
    traversal = sympy.preorder_traversal(expr)
    for node in traversal:
        if isinstance(node, ROUNDING_INDEX_OPS) or (isinstance(node, sympy.Function) and node.is_integer):
            traversal.skip()  # an integer-valued call such as ``int64(x)``: its argument need not be integral
            continue
        if isinstance(node, IfExpr):
            # The predicate is no value of the expression; the arms are
            traversal.skip()
            if not all(integral_index_expression(arm, rational_is_integer_division) for arm in node.args[1:]):
                return False
            continue
        if isinstance(node, (symbol, TypedConstant)):
            if (symbol_dtype(node) if isinstance(node, symbol) else node.dtype) not in dtypes.INTEGER_TYPES:
                return False
        elif isinstance(node, sympy.Integer):
            continue
        elif rational_is_integer_division and isinstance(node, sympy.Rational):
            continue
        elif isinstance(node, sympy.Symbol):
            if node.is_integer is not True:
                return False
        elif not isinstance(node, INTEGRAL_INDEX_OPS):
            return False
    return True


def exact_integer(expr) -> bool:
    """Whether ``expr`` is an integer value: integer arithmetic (:func:`integral_index_expression`) with no ``Pow``,
    whose exponent may be negative. ``ipow(R, K)`` is one; ``R**(K - 1)`` is a fraction for ``K = 0``."""
    return expr.is_integer is True or (integral_index_expression(expr) and not expr.has(sympy.Pow))


def printed_as_factor(printer: DacePrinter, expr: sympy.Expr) -> str:
    """``expr`` where a call was: SymPy puts no parentheses around a call, so ``4 * ceiling(a + b)`` without the call
    needs them for ``4 * (a + b)``."""
    text = printer._print(expr)
    return text if expr.is_Atom else f"({text})"


def rounded_quotient(printer: DacePrinter, arg: sympy.Expr) -> str:
    """The argument of a C++ ``floor`` or ``ceil``. A floating one is a single quotient, ``(x + y) / 2``: in
    ``x/2 + y/2`` the half of an integer ``y`` would truncate."""
    numerator, denominator = sympy.fraction(sympy.together(arg))
    if denominator == 1 or infer_fp_ctype(numerator) is None:
        return printer._print(arg)
    return "((%s) / (%s))" % (printer._print(numerator), printer._print(denominator))


def infer_fp_ctype(expr) -> str | None:
    """
    The C++ floating type ``expr`` evaluates in, or ``None`` for integral expressions.

    Uses atom dtypes and promotion so a ``Rational`` can print in the surrounding type without widening an fp32 kernel.
    """
    if not isinstance(expr, sympy.Basic):
        return None
    found: list[dtypes.typeclass] = []
    for atom in expr.atoms():
        if isinstance(atom, symbol):
            found.append(symbol_dtype(atom))
        elif isinstance(atom, TypedConstant):
            found.append(atom.dtype)
        elif isinstance(atom, sympy.Float):
            found.append(dtypes.float64)
    if not found:
        return None
    result = found[0] if len(found) == 1 else dtypes.result_type_of(found[0], *found[1:])
    if not numpy.issubdtype(result.type, numpy.floating):
        return None
    return result.ctype


def printing_context() -> tuple:
    """Cache key for printing context: scope symbol types and a weak reference to the facts provider."""
    provider = _printing_facts.get()
    return (_SERIALIZATION_SYMBOL_DTYPES.cache_key(), None if provider is None else weakref.ref(provider))


@lru_cache(maxsize=16384, typed=True)
def _symstr(
    sym,
    arrayexprs: frozenset[str] | None = None,
    cpp_mode=False,
    dialect: "cpf_lowering.Dialect | TileDialect | None" = None,
    fp_ctype: str | None = None,
    reparsed: bool = False,
    context: tuple = (),
) -> str:
    """The memoized body of :func:`symstr`. Every argument reaches the cache key, ``dialect``
    included, so nothing here may read an ambient value. What the printer does read ambiently -- the symbol types and
    the printing facts -- is keyed by ``context`` (:func:`printing_context`, unused here): a modulo printed as C's
    ``%`` where the facts proved it must not be served where they do not."""

    # Infer the floating type instead of requiring callers to thread it; explicit ``fp_ctype`` wins.
    if cpp_mode and fp_ctype is None:
        fp_ctype = infer_fp_ctype(sym)

    if isinstance(sym, SymExpr):
        return symstr(sym.expr, arrayexprs, cpp_mode=cpp_mode, dialect=dialect, fp_ctype=fp_ctype, reparsed=reparsed)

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
        printer = _printer_for(cpp_mode, dialect)
        return printer(arrayexprs, cpp_mode, dialect, fp_ctype, reparsed).doprint(sym)

    try:
        sym = sympy_numeric_fix(sym)
        sym = sympy_intdiv_fix(sym)
        sym = sympy_divide_fix(sym)

        printer = _printer_for(cpp_mode, dialect)
        sstr = printer(arrayexprs, cpp_mode, dialect, fp_ctype, reparsed).doprint(sym)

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
        printer = _printer_for(cpp_mode, dialect)
        sstr = printer(arrayexprs, cpp_mode, dialect).doprint(sym)
        return "(" + sstr + ")"


def symstr(
    sym,
    arrayexprs: frozenset[str] | None = None,
    cpp_mode=False,
    dialect: "cpf_lowering.Dialect | TileDialect | None" = None,
    fp_ctype: str | None = None,
    reparsed: bool = False,
) -> str:
    """
    Convert a symbolic expression to compilable Python or C++ text.

    :param sym: Expression to convert.
    :param arrayexprs: Array names used to print SymPy functions as array accesses.
    :param cpp_mode: Emit C++ rather than Python.
    :param dialect: C++ or tile-DSL vocabulary; resolved before the memoized body.
    :param fp_ctype: Floating type for ``Rational`` printing, or ``None`` to keep integer division.
    :param reparsed: Whether Python will parse the emitted text again.
    :return: The expression string.
    """
    if dialect is None:
        dialect = cpf_lowering.active_dialect() if cpp_mode else cpf_lowering.Dialect.RUNTIME
    output = _symstr(
        sym,
        arrayexprs,
        cpp_mode,
        dialect,
        fp_ctype,
        reparsed,
        printing_context(),
    )
    return output


#: The wrapper is what callers hold, so the cache controls have to live on it too -- clearing
#: ``symstr``'s cache is what a dialect test does between primings.
symstr.cache_clear = _symstr.cache_clear
symstr.cache_info = _symstr.cache_info


def replace_array_accesses_with_connectors(
    rhs: str, arr_to_connector: dict[str, str], arrays: set[str]
) -> tuple[str, dict[str, str]]:
    """
    Replace ``A[...]`` reads named in ``arr_to_connector`` with scalar connectors.

    Returns the rewritten expression and one subset string per array name.
    """
    expr = SymExpr(rhs)
    # SymExpr may wrap; unwrap to the underlying sympy expression for traversal.
    base = expr.expr if isinstance(expr, SymExpr) else expr
    printer = DaceSympyPrinter(arrays)
    rewrites: dict[sympy.Basic, sympy.Basic] = {}
    arr_subsets: dict[str, str] = {}
    for node in sympy.preorder_traversal(base):
        # Subscripted read ``arr[i, j]`` -> connector symbol plus captured index subset; must precede generic Function.
        if isinstance(node, Subscript):
            head = str(node.args[0])
            if head in arr_to_connector:
                rewrites[node] = sympy.Symbol(arr_to_connector[head])
                if head not in arr_subsets:
                    args_str = ", ".join(printer.doprint(a) for a in node.args[1:])
                    arr_subsets[head] = f"[{args_str}]"
        # Legacy array/scalar read modelled as ``Function('arr')(...)``.
        elif isinstance(node, sympy.Function):
            fname = str(node.func)
            if fname in arr_to_connector:
                rewrites[node] = sympy.Symbol(arr_to_connector[fname])
                if fname not in arr_subsets:
                    args_str = ", ".join(printer.doprint(a) for a in node.args)
                    arr_subsets[fname] = f"[{args_str}]"
        # Bare scalar reference (no subscript): arr -> Symbol('arr')
        elif isinstance(node, sympy.Symbol):
            sname = str(node)
            if sname in arr_to_connector:
                rewrites[node] = sympy.Symbol(arr_to_connector[sname])
                # No subset captured: downstream lookup falls back to a zero-tuple.
    new_base = base.xreplace(rewrites) if rewrites else base
    return printer.doprint(new_base), arr_subsets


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


def free_symbol_like(expr: Any, sym: Any) -> sympy.Symbol | None:
    """
    Return the instance of ``sym``'s name that ``expr`` holds, or ``None``.

    SymPy identity includes assumptions and dtype, so queries by a same-named instance with different metadata need this expression's own atom.
    """
    if not isinstance(expr, sympy.Basic):
        return None
    free = expr.free_symbols
    if sym in free:
        return sym  # identical spelling, the common case: settled by one hash lookup
    matches = [s for s in free if s.name == sym.name]
    if not matches:
        return None
    # `free_symbols` is a set, so pick deterministically when one name is split across variants.
    return matches[0] if len(matches) == 1 else min(matches, key=structural_repr)


def tile_extent(max_elem: Any, min_elem: Any) -> Any:
    """Extent of the range ``[min_elem, max_elem]``; a ``Min``-bounded tile yields its static width."""
    if isinstance(max_elem, sympy.Min):
        for arg in max_elem.args:
            diff = simplify(arg - min_elem)
            if diff.is_Integer and diff >= 0:
                return diff + 1
    return max_elem + 1 - min_elem


def affine_coefficients(expr: Any, sym: Any) -> tuple[Any, Any] | None:
    """``(a, b)`` with ``expr == a*sym + b`` and neither depending on `sym` (matched by name), else ``None``."""
    expr = pystr_to_symbolic(expr)
    # A comparison or a boolean operation is no number
    if not isinstance(expr, sympy.Expr):
        return None
    var = free_symbol_like(expr, pystr_to_symbolic(sym))
    if var is None:
        return sympy.Integer(0), expr
    # Derivative and value at zero: ``expand`` + ``coeff`` hung on tiled indices. A derivative still
    # naming the variable is the degree test.
    if not expr.is_polynomial(var):
        return None
    lead = sympy.diff(expr, var)
    if any(s.name == var.name for s in lead.free_symbols):
        return None
    return lead, expr.subs(var, 0)


def symbol_merge_key(sym: Any) -> tuple[int, str, str]:
    """Total order over same-named symbol instances; declared instances sort first."""
    declared = sum(1 for k in _STRUCTURAL_ASSUMPTIONS if sym.assumptions0.get(k))
    ctype = sym.dtype.ctype if is_symbol_leaf(sym) else ""
    return (-declared, structural_repr(sym), ctype)


def equalize_symbol(sym: sympy.Expr) -> sympy.Expr:
    """Collapse same-named free-symbol groups in ``sym`` onto one instance."""
    if not isinstance(sym, sympy.Basic):
        return sym  # a plain int/float bound reaches here; nothing to merge, and it has no free_symbols
    free: set = sym.free_symbols
    by_name: dict[str, list] = {}
    for s in free:
        by_name.setdefault(s.name, []).append(s)
    if len(by_name) == len(free):
        return sym  # every name unique: nothing to merge, and no rebuild to pay for
    repl = {}
    for group in by_name.values():
        if len(group) > 1:
            keep = min(group, key=symbol_merge_key)
            repl.update({s: keep for s in group if s is not keep})
    return sym.xreplace(repl)


def has_duplicate_symbol_names(sym: Any) -> bool:
    """Whether ``sym`` holds multiple symbols sharing a name with different dtype or assumptions."""
    if not isinstance(sym, sympy.Basic):
        return False
    symbols = sym.free_symbols
    if len(symbols) < 2:
        return False
    # A dict rather than a set: insertion order is defined, so the answer cannot depend on the
    # hash seed the way a set's iteration would.
    return len({symbol_atom.name: None for symbol_atom in symbols}) != len(symbols)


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


def equalize_symbols_across(*exprs: SympyT) -> tuple[SympyT, ...]:
    """
    Equalize same-named free symbols across all input expressions as one group.

    Picks one instance per name by :func:`symbol_merge_key`; pairwise equalization is insufficient for groups.
    """
    equalized = tuple(equalize_symbol(e) for e in exprs)
    by_name: dict[str, list[sympy.Symbol]] = {}
    for e in equalized:
        # plain int/float bounds pass through untouched rather than raising on free_symbols
        if not isinstance(e, sympy.Basic):
            continue
        for s in e.free_symbols:
            by_name.setdefault(s.name, []).append(s)
    repl = {}
    for group in by_name.values():
        keep = min(group, key=symbol_merge_key)
        repl.update({s: keep for s in group if s is not keep})
    if not repl:
        return equalized
    return tuple(e.xreplace(repl) if isinstance(e, sympy.Basic) else e for e in equalized)


def shapes_equal(shape_a: Sequence[Any], shape_b: Sequence[Any]) -> bool:
    """Whether two shape/extent sequences match dimension by dimension, comparing symbol names."""
    if len(shape_a) != len(shape_b):
        return False
    return not any(inequal_symbols(a, b) for a, b in zip(shape_a, shape_b))


def inequal_symbols(a: sympy.Expr | Any, b: sympy.Expr | Any, facts: Facts | None = None) -> bool:
    """Whether two symbolic expressions are provably unequal, using the scope's ``facts`` when given."""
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
        given = (a, b)
        a, b = (comparable(x) for x in equalize_symbols(a, b))
        difference = a - b
        if facts is not None:
            difference = difference.xreplace(
                {
                    free: sympy.Symbol(free.name, **facts.assumptions(free.name))
                    for free in difference.free_symbols
                    if isinstance(free, sympy.Symbol) and not isinstance(free, sympy.Dummy)
                }
            )
        # Simplify rounding if assumptions allow, then compare the difference to zero.
        if difference.simplify() == 0:
            return False
        # The scope's relations may still equate them: 2 * (h // 16) is h // 8 where 16 divides h
        return facts is None or not holds(Relation(RelationKind.EQ, *given), facts)


def inequal_extents(a: SymbolicType, b: SymbolicType, facts: Facts | None = None) -> bool:
    """:func:`inequal_symbols` for the extents of two dimensions. An extent is never negative, so ``max(0, hi - lo)`` is
    the extent ``hi - lo``: a slice whose bounds cross is empty."""

    def length(extent: SymbolicType) -> SymbolicType:
        if isinstance(extent, sympy.Max) and len(extent.args) == 2 and sympy.S.Zero in extent.args:
            [extent] = [arg for arg in extent.args if arg != 0]
        return extent

    if not inequal_symbols(a, b, facts):
        return False
    lengths = length(a), length(b)
    return lengths == (a, b) or inequal_symbols(*lengths, facts)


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
    if isinstance(args[0], sympy.Basic):
        for atom in args[0].atoms():
            if isinstance(atom, UndefinedSymbol):
                return None
    if isinstance(args[1], sympy.Basic):
        for atom in args[1].atoms():
            if isinstance(atom, UndefinedSymbol):
                return None

    if any(args is None for args in args):
        return False

    # Equalize same-named symbols first: dtype/assumptions otherwise make SymPy treat equal values as distinct.
    if all(isinstance(arg, sympy.Basic) for arg in args):
        # Relax rounding head spellings so ``int_floor``, ``floor`` and ``ipow`` compare.
        args = [comparable(arg).replace(ipow, lambda b, e: b**e) for arg in equalize_symbols_across(*args)]

    if sympy.assumptions.global_assumptions:
        return ask_equal.__wrapped__(*args, is_length)
    return ask_equal(*args, is_length)


@lru_cache(maxsize=16384, typed=True)
def ask_equal(a: SymbolicType, b: SymbolicType, is_length: bool) -> bool | None:
    """Cached assumption-solver verdict for ``a == b`` used by :func:`equal`."""
    facts = []
    if is_length:
        # A literal's sign is known: asserting a 0 or negative one positive is inconsistent, and ``ask`` raises
        for arg in (a, b):
            if not (isinstance(arg, (int, float)) or _is_sympy_number(arg)):
                facts += [sympy.Q.integer(arg), sympy.Q.positive(arg)]

    with sympy.assuming(*facts):
        return sympy.ask(sympy.Q.is_true(sympy.Eq(a, b)))


@lru_cache(maxsize=16384, typed=True)
def name_tokens_in_code(code: str) -> frozenset[str]:
    """Identifier-like tokens in ``code``, excluding the text of literals and the ``e`` of scientific notation."""
    code = CODE_LITERAL.sub(lambda literal: literal["code"] or "''", code)
    tokens_list = re.findall(_NAME_TOKENS, code)
    token_counts = Counter(tokens_list)
    tokens = set(tokens_list)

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

    return frozenset(tokens)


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

    # Filter a copy of the cached token set; the tokenization itself is shared.
    tokens = set(name_tokens_in_code(code))
    if potential_symbols is not None:
        tokens &= potential_symbols

    if symbols_to_ignore is None:
        return tokens
    return tokens - symbols_to_ignore
