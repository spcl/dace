# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Core data descriptor classes.

This module contains the base ``Data`` class and all core descriptor classes:
``Scalar``, ``NonMaterial``, ``Array``, ``ContainerArray``, ``Stream``, ``Structure``,
``View``, ``Reference``, and their subclasses.
"""

import copy as cp
import ctypes
import dataclasses
from collections import OrderedDict
from collections.abc import Sequence
from numbers import Integral
from typing import Any, Union

import numpy as np
import sympy as sp

from dace import dtypes, placement, serialize, symbolic
from dace.properties import (
    DebugInfoProperty,
    DictProperty,
    EnumProperty,
    ListProperty,
    NestedDataClassProperty,
    OrderedDictProperty,
    Property,
    ShapeProperty,
    SymbolicProperty,
    TypeClassProperty,
    make_properties,
)
from dace.utils import prod

SymbolMapping = dict[str | sp.Basic, Any]


def _restate(expr: Any, replacements: dict[str, sp.Basic] | None) -> Any:
    """Replaces symbols in a (possibly non-symbolic) descriptor property value, for ``is_equivalent``."""
    return symbolic.replace_symbols(expr, replacements)


def same_extent(first: Any, second: Any) -> bool:
    """Whether two extents are one value. One extent can reach a descriptor through an annotation and through a
    symbol mapping in two spellings -- Python's ``//`` as ``py_floor`` or sympy ``floor``, a symbol with or without the
    assumptions it was declared with -- which plain ``==`` keeps apart; ``symbolic.equal`` compares by name."""
    if first == second:
        return True
    if not isinstance(first, sp.Basic) or not isinstance(second, sp.Basic):
        return False
    return symbolic.equal(first, second) is True


# Backward compatibility alias
_prod = prod


def _arrays_to_json(arrays):
    if arrays is None:
        return None
    return [(k, serialize.to_json(v)) for k, v in arrays.items()]


def _arrays_from_json(obj, context=None):
    if obj is None:
        return {}
    return OrderedDict((k, serialize.from_json(v, context)) for k, v in obj)


@make_properties
class Data:
    """Data type descriptors that can be used as references to memory.
    Examples: Arrays, Streams, custom arrays (e.g., sparse matrices).
    """

    def _transient_setter(self, value):
        self._transient = value
        if isinstance(self, Structure):
            for v in self.members.values():
                if isinstance(v, Data):
                    v.transient = value

    dtype = TypeClassProperty(default=dtypes.int32, category="General")
    shape = ShapeProperty(default=[], category="General")
    transient = Property(dtype=bool, default=False, setter=_transient_setter, category="Memory")
    storage = EnumProperty(
        dtype=dtypes.StorageType, category="Memory", desc="Storage location", default=dtypes.StorageType.Default
    )
    lifetime = EnumProperty(
        dtype=dtypes.AllocationLifetime,
        category="Memory",
        desc="Data allocation span",
        default=dtypes.AllocationLifetime.Scope,
    )
    location = DictProperty(
        key_type=str, value_type=str, category="Memory", desc="Full storage location identifier (e.g., rank, GPU ID)"
    )
    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")

    #: ``(shape, names)`` of the last :meth:`scaled_symbols`, so the names are derived once per shape.
    _scaled_symbols: tuple[tuple, frozenset[str]] | None = None

    def __init__(self, dtype, shape, transient, storage, location, lifetime, debuginfo):
        self.dtype = dtype
        self.shape = shape
        self.transient = transient
        self.storage = storage
        self.location = location if location is not None else {}
        self.lifetime = lifetime
        self.debuginfo = debuginfo
        self._validate()

    def __call__(self):
        # This method is implemented to support type hints
        return self

    def scaled_symbols(self) -> frozenset[str]:
        """The names of the defined symbols ``s`` the shape has a dimension ``c * s`` of, ``c`` a positive number."""
        shape = tuple(self.shape)
        if self._scaled_symbols is None or self._scaled_symbols[0] != shape:
            names = set()
            for dim in shape:
                if not isinstance(dim, sp.Expr) and (isinstance(dim, Integral) or not symbolic.issymbolic(dim)):
                    continue
                coefficient, base = dim.as_coeff_Mul()
                # An undefined symbol is a placeholder with no facts
                if (
                    coefficient.is_positive
                    and isinstance(base, symbolic.symbol)
                    and not isinstance(base, symbolic.UndefinedSymbol)
                ):
                    names.add(base.name)
            self._scaled_symbols = (shape, frozenset(names))
        return self._scaled_symbols[1]

    def validate(self):
        """Validate the correctness of this object.
        Raises an exception on error."""
        self._validate()

    # Validation of this class is in a separate function, so that this
    # class can call `_validate()` without calling the subclasses'
    # `validate` function.
    def _validate(self):
        for s in self.shape:
            if isinstance(s, Integral):
                continue
            if not isinstance(s, (symbolic.SymExpr, symbolic.symbol, symbolic.SymbolicBasic)):
                raise TypeError("Shape must be a list or tuple of integer values or symbols")
            extent = s.expr if isinstance(s, symbolic.SymExpr) else s
            if not symbolic.integral_index_expression(extent, rational_is_integer_division=True):
                raise TypeError(
                    f"Array extent {s} is not integral: a shape entry must be an int "
                    "or an integer-valued symbolic expression"
                )
        if any((shp < 0) == True for shp in self.shape):
            raise TypeError(f"Found negative shape in Data, its shape was {self.shape}")
        return True

    def to_json(self):
        attrs = serialize.all_properties_to_json(self)

        retdict = {"type": type(self).__name__, "attributes": attrs}

        return retdict

    @property
    def toplevel(self):
        return self.lifetime is not dtypes.AllocationLifetime.Scope

    def is_equivalent(self, other: "Data", symbol_mapping: SymbolMapping | None = None) -> bool:
        """
        Check for equivalence (shape and type) of two data descriptors.

        :param other: The other data descriptor to compare against.
        :param symbol_mapping: A mapping from the symbols of this descriptor to expressions (e.g., the symbol mapping of
                               a nested SDFG node). If given, this descriptor is compared as if its symbols were
                               replaced, all at once, by their mapped expressions. See ``symbolic.symbol_replacements``.
        :return: True if the two descriptors are equivalent.
        """
        raise NotImplementedError

    def __eq__(self, other):
        # Evaluate equivalence using serialized value
        return serialize.dumps(self) == serialize.dumps(other)

    def __hash__(self):
        # Compute hash using serialized value (i.e., with all properties included)
        return hash(serialize.dumps(self))

    def __or__(self, other):
        """Enables PEP 604 union type hints, e.g., ``dace.float64[N] | None``."""
        # NOTE: ``self | other`` would recurse into this method
        return Union[self, other]  # noqa: UP007

    def __ror__(self, other):
        return Union[other, self]  # noqa: UP007

    def as_arg(self, with_types=True, for_call=False, name=None):
        """Returns a string for a C++ function signature (e.g., `int *A`)."""
        raise NotImplementedError

    def as_python_arg(self, with_types=True, for_call=False, name=None):
        """Returns a string for a Data-Centric Python function signature (e.g., `A: dace.int32[M]`)."""
        raise NotImplementedError

    #: Sources of ``free_symbols``, all tuples or sympy expressions: reassigning one is the only way
    #: any can change, so that is what drops the memo. Structure overrides and computes fresh.
    SYMBOL_SOURCE_ATTRIBUTES = frozenset(
        {"_shape", "_strides", "_offset", "_total_size", "_transient", "_dtype", "_buffer_size"}
    )
    _free_symbols_memo = None

    def used_symbols(self, all_symbols: bool) -> set[symbolic.SymbolicType]:
        """
        Returns a set of symbols that are used by this data descriptor.

        :param all_symbols: Include not-strictly-free symbols that are used by this data descriptor,
                            e.g., shape and size of a global array.
        :return: A set of symbols that are used by this data descriptor. NOTE: The results are symbolic
                 rather than a set of strings.
        """
        result = set()
        if (self.transient and not isinstance(self, (View, Reference))) or all_symbols:
            for s in self.shape:
                if isinstance(s, symbolic.SymbolicBasic):
                    result |= set(s.free_symbols)
        return result

    @property
    def free_symbols(self) -> set[symbolic.SymbolicType]:
        """Returns a set of undefined symbols in this data descriptor."""
        if self._free_symbols_memo is None:
            # Frozen: the answer is shared, so one caller's edit would be every later caller's.
            self._free_symbols_memo = frozenset(self.used_symbols(all_symbols=True))
        return self._free_symbols_memo

    def __setattr__(self, name, value):
        if name in Data.SYMBOL_SOURCE_ATTRIBUTES:
            object.__setattr__(self, "_free_symbols_memo", None)
        object.__setattr__(self, name, value)

    def __repr__(self):
        return "Abstract Data Container, DO NOT USE"

    @property
    def veclen(self):
        return self.dtype.veclen

    @property
    def ctype(self):
        return self.dtype.ctype

    def num_elements(self):
        """The number of elements in this data descriptor, i.e., the product of its shape. Unlike ``total_size``,
        this does not include any pre- or post-padding."""
        return _prod(self.shape)

    @property
    def total_size_in_bytes(self) -> symbolic.SymbolicType:
        """The total allocated size of this data descriptor in bytes, i.e., ``total_size`` times the size of its
        element type, including any padding."""
        return self.total_size * self.dtype.bytes

    def strides_from_layout(
        self,
        *dimensions: int,
        alignment: symbolic.SymbolicType = 1,
        only_first_aligned: bool = False,
    ) -> tuple[tuple[symbolic.SymbolicType], symbolic.SymbolicType]:
        """
        Returns the absolute strides and total size of this data descriptor,
        according to the given dimension ordering and alignment.

        :param dimensions: A sequence of integers representing a permutation
                           of the descriptor's dimensions.
        :param alignment: Padding (in elements) at the end, ensuring stride
                          is a multiple of this number. 1 (default) means no
                          padding.
        :param only_first_aligned: If True, only the first dimension is padded
                                   with ``alignment``. Otherwise all dimensions
                                   are.
        :return: A 2-tuple of (tuple of strides, total size).
        """
        # Verify dimensions
        if tuple(sorted(dimensions)) != tuple(range(len(self.shape))):
            raise ValueError("Every dimension must be given and appear once.")
        if (alignment < 1) == True or (alignment < 0) == True:
            raise ValueError("Invalid alignment value")

        strides = [1] * len(dimensions)
        total_size = 1
        first = True
        for dim in dimensions:
            strides[dim] = total_size
            if not only_first_aligned or first:
                dimsize = symbolic.align(self.shape[dim], alignment)
            else:
                dimsize = self.shape[dim]
            total_size *= dimsize
            first = False

        return (tuple(strides), total_size)

    def set_strides_from_layout(
        self, *dimensions: int, alignment: symbolic.SymbolicType = 1, only_first_aligned: bool = False
    ):
        """
        Sets the absolute strides and total size of this data descriptor,
        according to the given dimension ordering and alignment.

        :param dimensions: A sequence of integers representing a permutation
                           of the descriptor's dimensions.
        :param alignment: Padding (in elements) at the end, ensuring stride
                          is a multiple of this number. 1 (default) means no
                          padding.
        :param only_first_aligned: If True, only the first dimension is padded
                                   with ``alignment``. Otherwise all dimensions
                                   are.
        """
        strides, totalsize = self.strides_from_layout(
            *dimensions, alignment=alignment, only_first_aligned=only_first_aligned
        )
        self.strides = strides
        self.total_size = totalsize

    def __matmul__(self, storage: dtypes.StorageType):
        """
        Syntactic sugar for specifying the storage of a data descriptor.
        This enables controlling the storage location as follows:

        .. code-block:: python

            @dace
            def add(X: dace.float32[10, 10] @ dace.StorageType.GPU_Global):
                return X + 1
        """
        new_desc = cp.deepcopy(self)
        new_desc.storage = storage
        return new_desc


@make_properties
class Scalar(Data):
    """Data descriptor of a scalar value."""

    allow_conflicts = Property(dtype=bool, default=False, category="Code Generation")

    def __init__(
        self,
        dtype,
        transient=False,
        storage=dtypes.StorageType.Default,
        allow_conflicts=False,
        location=None,
        lifetime=dtypes.AllocationLifetime.Scope,
        debuginfo=None,
    ):
        self.allow_conflicts = allow_conflicts
        shape = [1]
        super().__init__(dtype, shape, transient, storage, location, lifetime, debuginfo)

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "Scalar":
            raise TypeError("Invalid data type")

        # Create dummy object
        ret = Scalar(dtypes.int8)
        serialize.set_properties_from_json(ret, json_obj, context=context)

        return ret

    def __repr__(self):
        return f"Scalar (dtype={self.dtype})"

    def is_packed_fortran_strides(self) -> bool:
        # A scalar is a single element; any layout question is trivially yes.
        return True

    def is_packed_c_strides(self) -> bool:
        return True

    def clone(self):
        return Scalar(
            self.dtype, self.transient, self.storage, self.allow_conflicts, self.location, self.lifetime, self.debuginfo
        )

    @property
    def strides(self):
        return [1]

    @property
    def total_size(self):
        return 1

    def num_elements(self):
        return 1

    @property
    def offset(self):
        return [0]

    @property
    def start_offset(self):
        return 0

    @property
    def alignment(self):
        return 0

    @property
    def optional(self) -> bool:
        return False

    @property
    def pool(self) -> bool:
        return False

    @property
    def may_alias(self) -> bool:
        return False

    def is_equivalent(self, other: Data, symbol_mapping: SymbolMapping | None = None) -> bool:
        # A scalar has no symbols to map
        # Special case: array of size 1
        if isinstance(other, Array) and other.shape == (1,) and other.dtype == self.dtype:
            return True

        if not isinstance(other, Scalar):
            return False
        if self.dtype != other.dtype:
            return False
        return True

    def as_arg(self, with_types=True, for_call=False, name=None):
        if self.storage is dtypes.StorageType.GPU_Global:
            return Array(self.dtype, [1]).as_arg(with_types, for_call, name)
        if not with_types or for_call:
            return name
        return self.dtype.as_arg(name)

    def as_python_arg(self, with_types=True, for_call=False, name=None):
        if self.storage is dtypes.StorageType.GPU_Global:
            return Array(self.dtype, [1]).as_python_arg(with_types, for_call, name)
        if not with_types or for_call:
            return name
        return f"{name}: {dtypes.TYPECLASS_TO_STRING[self.dtype].replace('::', '.')}"

    def sizes(self):
        return None

    def covers_range(self, rng):
        if len(rng) != 1:
            return False

        rng = rng[0]

        try:
            if (rng[1] - rng[0]) > rng[2]:
                return False
        except TypeError:  # cannot determine truth value of Relational
            pass
            # print('WARNING: Cannot evaluate relational expression %s, assuming true.' % ((rng[1] - rng[0]) > rng[2]),
            #      'If this expression is false, please refine symbol definitions in the program.')

        return True


def packed_c_strides(shape: Sequence[Any]) -> tuple[Any, ...]:
    """Row-major strides for ``shape``, with the trailing dimension contiguous.

    Free-standing because packedness is a property of a REGION, not only of a container: a library
    node moving a subset has to ask about the extents its memlet carries, which no descriptor holds.
    """
    strides = [1]
    accum = 1
    # Iterate in reversed order except the first dimension
    for s in reversed(shape[1:]):
        accum *= s
        strides.insert(0, accum)
    return tuple(strides)


def packed_fortran_strides(shape: Sequence[Any]) -> tuple[Any, ...]:
    """Column-major strides for ``shape``, with the leading dimension contiguous."""
    strides = [1]
    accum = 1
    for s in shape[:-1]:
        accum *= s
        strides.append(accum)
    return tuple(strides)


def extent_cmp(a: Any, b: Any) -> int | None:
    """``-1`` / ``0`` / ``1`` for ``a`` less than / equal to / greater than ``b``, or None if undecidable.

    The reshape factoring below has to know which side of a running product to grow. Concrete extents
    compare directly; symbolic ones fall back to a RATIO, which needs no ordering assumption on the
    symbols and refuses anything that is not a whole multiple.
    """
    if symbolic.equal(a, b) is True:
        return 0
    sa, sb = sp.sympify(a), sp.sympify(b)
    if sa.is_Number and sb.is_Number:
        return -1 if sa < sb else 1
    if extent_multiple(a, b):
        return -1
    if extent_multiple(b, a):
        return 1
    return None


def extent_multiple(small: Any, large: Any) -> bool:
    """True when ``large`` is provably ``small`` times an integer factor of at least two.

    The reshape factoring below has to know which side of a product to grow, and extents are
    symbolic often enough that a subtraction's sign is undecidable. A RATIO needs no ordering
    assumption: ``B*OH*OW`` over ``B`` is ``OH*OW``, and a concrete pair like 6 and 4 is rejected by
    the denominator test rather than mistaken for a multiple.
    """
    if symbolic.equal(small, large) is True:
        return False
    ratio = symbolic.simplify(sp.sympify(large) / sp.sympify(small))
    if sp.denom(ratio) != 1:
        return False
    if ratio.is_Integer:
        return ratio >= 2
    return bool(ratio.free_symbols)  # a symbolic factor: provably a whole multiple, size unknown


def nocopy_reshape_strides(
    old_shape: Sequence[Any], old_strides: Sequence[Any], new_shape: Sequence[Any], fortran_order: bool = False
) -> tuple[list[Any] | None, bool]:
    """Strides viewing ``old_shape``/``old_strides`` as ``new_shape``, as ``(strides, decided)``.

    numpy's own rule (``_attempt_nocopy_reshape``), not the far stricter "the source is packed": the
    source axes collapse into maximal stride-contiguous groups, and the reshape is a view exactly when
    the new shape factors into those groups. Splitting the contiguous trailing axis of a strided slice
    stays a view, and answering "copy" there is not merely slower -- a write through the result has to
    reach the source, and a copy silently drops it.

    Three outcomes, and the third exists only because extents here are SYMBOLIC:

    * ``([...], True)``  -- a view, with these strides;
    * ``(None, True)``   -- provably a copy, exactly as numpy would copy;
    * ``(None, False)``  -- undecidable. A read may copy, since the values are the same either way,
      but a WRITE through the result is a coin flip between two different programs and is refused.
    """
    # A contiguous source in the REQUESTED order reshapes to anything of the same size, whatever the
    # extents are -- numpy takes this path before it ever tries to factor. Without it every symbolic
    # pair the factoring cannot order, ``(N, M) -> (M, N)`` among them, comes back "undecidable" for
    # a source that is not ambiguous at all.
    if fortran_order:
        if strides_equal(packed_fortran_strides(old_shape), old_strides):
            return [prod(new_shape[:i]) for i in range(len(new_shape))], True
    elif strides_equal(packed_c_strides(old_shape), old_strides):
        return [prod(new_shape[i + 1 :]) for i in range(len(new_shape))], True

    # A length-1 axis has an arbitrary stride and constrains nothing, so numpy drops it first.
    kept = [(e, st) for e, st in zip(old_shape, old_strides) if symbolic.equal(e, 1) is not True]
    olddims = [e for e, _ in kept]
    oldstrides = [st for _, st in kept]
    newstrides: list[Any] = [1] * len(new_shape)

    oi, oj, ni, nj = 0, 1, 0, 1
    while ni < len(new_shape) and oi < len(olddims):
        np_, op = new_shape[ni], olddims[oi]
        order = extent_cmp(np_, op)
        while order != 0:
            if order is None:
                return None, False  # cannot tell which side of the product to grow
            if order < 0:
                if nj >= len(new_shape):
                    return None, True  # the new shape ran out: it does not factor into the source
                np_ *= new_shape[nj]
                nj += 1
            else:
                if oj >= len(olddims):
                    return None, True
                op *= olddims[oj]
                oj += 1
            order = extent_cmp(np_, op)

        # The source axes this group spans must be contiguous AMONG THEMSELVES, or no stride walks it.
        for ok in range(oi, oj - 1):
            if fortran_order:
                contiguous = symbolic.equal(oldstrides[ok + 1], olddims[ok] * oldstrides[ok])
            else:
                contiguous = symbolic.equal(oldstrides[ok], olddims[ok + 1] * oldstrides[ok + 1])
            if contiguous is not True:
                # False is numpy's own "these axes cannot be combined"; None is ours alone.
                return None, contiguous is False

        if fortran_order:
            newstrides[ni] = oldstrides[oi]
            for nk in range(ni + 1, nj):
                newstrides[nk] = newstrides[nk - 1] * new_shape[nk - 1]
        else:
            newstrides[nj - 1] = oldstrides[oj - 1]
            for nk in range(nj - 1, ni, -1):
                newstrides[nk - 1] = newstrides[nk] * new_shape[nk]
        ni, nj = nj, nj + 1
        oi, oj = oj, oj + 1

    # Trailing length-1 axes of the new shape: any stride walks them, so reuse the last one.
    last = newstrides[ni - 1] if ni >= 1 else 1
    if fortran_order and ni >= 1:
        last = last * new_shape[ni - 1]
    for nk in range(ni, len(new_shape)):
        newstrides[nk] = last
    return newstrides, True


def strides_equal(packed, actual) -> bool:
    """Stride-tuple equality that survives canonicalization.

    ``RelaxIntegerPowers`` respells a packed ``N**2`` stride as ``ipow(N, 2)``, which is structurally
    unequal but the same value -- comparing raw would misread a genuinely packed array as padded. The
    structural fast path keeps the common case off sympy; an un-comparable expression refuses conservatively.
    """
    packed, actual = tuple(packed), tuple(actual)
    if packed == actual:
        return True
    if len(packed) != len(actual):
        return False
    try:
        return all(
            symbolic.simplify(symbolic.relax_ipow(p) - symbolic.relax_ipow(a)).is_zero for p, a in zip(packed, actual)
        )
    except (TypeError, AttributeError):
        return False


@make_properties
class NonMaterial(Data):
    """Base class for descriptors that carry semantics without occupying memory.

    Non-materialized containers have a scalar-like shape for dataflow analysis,
    but zero allocation size. They are always transient and cannot be function
    arguments.

    :param dtype: Element type required by the base descriptor interface.
    :param storage: Storage location, ignored for allocation.
    :param location: Full storage location identifier.
    :param lifetime: Allocation lifetime metadata.
    :param debuginfo: Source location information.
    """

    def __init__(
        self,
        dtype: dtypes.typeclass | None = None,
        storage: dtypes.StorageType = dtypes.StorageType.Default,
        location: dict[str, str] | None = None,
        lifetime: dtypes.AllocationLifetime = dtypes.AllocationLifetime.Scope,
        debuginfo: dtypes.DebugInfo | None = None,
    ) -> None:
        super().__init__(
            dtype if dtype is not None else dtypes.int32, [1], True, storage, location, lifetime, debuginfo
        )

    @classmethod
    def from_json(cls, json_obj: dict[str, Any], context: Any = None) -> "NonMaterial":
        if json_obj["type"] != cls.__name__:
            raise TypeError("Invalid data type")
        ret = cls()
        serialize.set_properties_from_json(ret, json_obj, context=context)
        return ret

    def __repr__(self) -> str:
        return f"NonMaterial (ordering-only container, dtype={self.dtype})"

    def clone(self) -> "NonMaterial":
        return NonMaterial(self.dtype, self.storage, self.location, self.lifetime, self.debuginfo)

    @property
    def strides(self) -> list[int]:
        return []

    @property
    def total_size(self) -> int:
        return 0

    @property
    def offset(self) -> list[int]:
        return [0]

    @property
    def start_offset(self) -> int:
        return 0

    @property
    def alignment(self) -> int:
        return 0

    @property
    def optional(self) -> bool:
        return False

    @property
    def pool(self) -> bool:
        return False

    @property
    def may_alias(self) -> bool:
        return False

    def sizes(self) -> None:
        return None

    def covers_range(self, rng: Any) -> bool:
        if len(rng) != 1:
            return False
        rng = rng[0]
        try:
            if (rng[1] - rng[0]) > rng[2]:
                return False
        except TypeError:
            pass
        return True

    def is_equivalent(self, other: Data, symbol_mapping: SymbolMapping | None = None) -> bool:
        return type(self) is type(other)


@make_properties
class Token(NonMaterial):
    """A non-materialized descriptor that carries one code-to-code ordering obligation.

    Tokens are created by :meth:`dace.sdfg.state.SDFGState.add_dependency`. They serialize and clone as tokens rather
    than generic non-materialized descriptors.
    """

    def clone(self) -> "Token":
        return Token(self.dtype, self.storage, self.location, self.lifetime, self.debuginfo)


@make_properties
class Array(Data):
    """
    Array data descriptor. This object represents a multi-dimensional data container in SDFGs that can be accessed and
    modified. The definition does not contain the actual array, but rather a description of how to construct it and
    how it should behave.

    The array definition is flexible in terms of data allocation, it allows arbitrary multidimensional, potentially
    symbolic shapes (e.g., an array with size ``N+1 x M`` will have ``shape=(N+1, M)``), of arbitrary data
    typeclasses (``dtype``). The physical data layout of the array is controlled by several properties:

       * The ``strides`` property determines the ordering and layout of the dimensions --- it specifies how many
         elements in memory are skipped whenever one element in that dimension is advanced. For example, the contiguous
         dimension always has a stride of ``1``; a C-style MxN array will have strides ``(N, 1)``, whereas a
         FORTRAN-style array of the same size will have ``(1, M)``. Strides can be larger than the shape, which allows
         post-padding of the contents of each dimension.
       * The ``start_offset`` property is a number of elements to pad the beginning of the memory buffer with. This is
         used to ensure that a specific index is aligned as a form of pre-padding (that element may not necessarily be
         the first element, e.g., in the case of halo or "ghost cells" in stencils).
       * The ``total_size`` property determines how large the total allocation size is. Normally, it is the product of
         the ``shape`` elements, but if pre- or post-padding is involved it may be larger. The number of elements
         without padding is available from ``num_elements()``.
       * ``alignment`` serves as an alignment _hint_ that might or might not be honored, depending on the backend and
         selected standard. A value of ``0``, the default, indicates "default alignment", a negative value indicates
         no alignment requirements.
         The GPU backend ignores the alignment hint entirely. The CPU backend will use aligned ``new`` allocations if
         requested and C++17 and later is used, otherwise normal ``new`` expressions are used.
       * Lastly, a property called ``offset`` controls the logical access of the array, i.e., what would be the first
         element's index after padding and alignment. This mimics a language feature prominent in scientific languages
         such as FORTRAN, where one could set an array to begin with 1, or any arbitrary index. By default this is set
         to zero.

    To summarize with an example, a two-dimensional array with pre- and post-padding looks as follows:

    .. code-block:: text

        [xxx][          |xx]
             [          |xx]
             [          |xx]
             [          |xx]
             ---------------
             [xxxxxxxxxxxxx]

        shape = (4, 10)
        strides = (12, 1)
        start_offset = 3
        total_size = 63   [= 3 + 12 * 5]
        offset = (0, 0, 0)


    Notice that the last padded row does not appear in strides, but is a consequence of ``total_size`` being larger.


    Apart from memory layout, other properties of ``Array`` help the data-centric transformation infrastructure make
    decisions about the array. ``allow_conflicts`` states that warnings should not be printed if potential conflicted
    acceses (e.g., data races) occur. ``may_alias`` inhibits transformations that may assume that this array does not
    overlap with other arrays in the same context (e.g., function).
    """

    # Properties
    allow_conflicts = Property(
        dtype=bool,
        default=False,
        category="Code Generation",
        desc="If enabled, allows more than one "
        "memlet to write to the same memory location without conflict "
        "resolution.",
    )

    strides = ShapeProperty(
        # element_type=symbolic.pystr_to_symbolic,
        category="Memory",
        desc="For each dimension, the number of elements to "
        "skip in order to obtain the next element in "
        "that dimension.",
    )

    total_size = SymbolicProperty(
        default=0, category="Memory", desc="The total allocated size of the array. Can be used for padding."
    )

    offset = ShapeProperty(category="Memory", desc="Initial offset to translate all indices by.")

    may_alias = Property(
        dtype=bool,
        default=False,
        category="Memory",
        desc="This pointer may alias with other pointers in the same function",
    )

    alignment = Property(dtype=int, default=0, category="Memory", desc="Allocation alignment hint in bytes.")

    start_offset = Property(
        dtype=int, default=0, category="Memory", desc="Allocation offset elements for manual alignment (pre-padding)"
    )
    optional = Property(
        dtype=bool,
        default=None,
        allow_none=True,
        category="General",
        desc="Specifies whether this array may have a value of None. "
        "If False, the array must not be None. If option is not set, "
        "it is inferred by other properties and the OptionalArrayInference pass.",
    )
    pool = Property(
        dtype=bool, default=False, category="Memory", desc="Hint to the allocator that using a memory pool is preferred"
    )
    placement = Property(
        dtype=placement.Placement,
        default=None,
        allow_none=True,
        category="Memory",
        desc="Distribution of the elements over memory nodes; None places the array in one flat memory",
    )

    def __init__(
        self,
        dtype,
        shape,
        transient=False,
        allow_conflicts=False,
        storage=dtypes.StorageType.Default,
        location=None,
        strides=None,
        offset=None,
        may_alias=False,
        lifetime=dtypes.AllocationLifetime.Scope,
        alignment=0,
        debuginfo=None,
        total_size=None,
        start_offset=None,
        optional=None,
        pool=False,
    ):

        super().__init__(dtype, shape, transient, storage, location, lifetime, debuginfo)

        self.allow_conflicts = allow_conflicts
        self.may_alias = may_alias
        self.alignment = alignment

        if start_offset is not None:
            self.start_offset = start_offset
        self.optional = optional
        if optional is None and self.transient:
            self.optional = False
        self.pool = pool

        if strides is not None:
            self.strides = cp.copy(strides)
        else:
            self.strides = [_prod(shape[i + 1 :]) for i in range(len(shape))]

        if strides is not None and shape is not None and total_size is None:
            # Compute the minimal total_size that could be used with strides and shape
            self.total_size = sum(((shp - 1) * s for shp, s in zip(shape, strides))) + 1
        else:
            self.total_size = total_size or _prod(shape)

        if offset is not None:
            self.offset = cp.copy(offset)
        else:
            self.offset = [0] * len(shape)

        self._packed_c_strides = None
        self._packed_fortran_strides = None
        self._packed_strides_shape = tuple(shape)

        self.validate()

    def __repr__(self):
        return f"{type(self).__name__} (dtype={self.dtype}, shape={self.shape})"

    def clone(self):
        ret = type(self)(
            self.dtype,
            self.shape,
            self.transient,
            self.allow_conflicts,
            self.storage,
            self.location,
            self.strides,
            self.offset,
            self.may_alias,
            self.lifetime,
            self.alignment,
            self.debuginfo,
            self.total_size,
            self.start_offset,
            self.optional,
            self.pool,
        )
        ret.placement = self.placement
        return ret

    def to_json(self):
        attrs = serialize.all_properties_to_json(self)

        retdict = {"type": type(self).__name__, "attributes": attrs}

        return retdict

    @classmethod
    def from_json(cls, json_obj, context=None):
        # Create dummy object
        ret = cls(dtypes.int8, ())
        serialize.set_properties_from_json(ret, json_obj, context=context)

        # Default shape-related properties
        if not ret.offset:
            ret.offset = [0] * len(ret.shape)
        if not ret.strides:
            # Default strides are C-ordered
            ret.strides = [_prod(ret.shape[i + 1 :]) for i in range(len(ret.shape))]
        if ret.total_size == 0:
            ret.total_size = _prod(ret.shape)

        # Check validity now
        ret.validate()
        return ret

    def validate(self):
        super().validate()
        if len(self.strides) != len(self.shape):
            raise TypeError("Strides must be the same size as shape")
        if len(self.offset) != len(self.shape):
            raise TypeError("Offset must be the same size as shape")

        if any(
            not isinstance(s, (Integral, symbolic.SymExpr, symbolic.symbol, symbolic.SymbolicBasic))
            for s in self.strides
        ):
            raise TypeError("Strides must be a list or tuple of integer values or symbols")
        if any(
            not isinstance(off, (Integral, symbolic.SymExpr, symbolic.symbol, symbolic.SymbolicBasic))
            for off in self.offset
        ):
            raise TypeError("Offset must be a list or tuple of integer values or symbols")

        # Actually it would be enough to only enforce the non negativity only if the shape is larger than one.
        if any((stride < 0) == True for stride in self.strides):
            raise TypeError(f"Found negative strides in array, they were {self.strides}")
        if (self.total_size < 0) == True:
            raise TypeError(f"The total size of an array must be positive but it was negative {self.total_size}")

    def covers_range(self, rng):
        if len(rng) != len(self.shape):
            return False

        for s, (rb, re, rs) in zip(self.shape, rng):
            # Shape has to be positive
            if isinstance(s, sp.Basic):
                olds = s
                if "positive" in s.assumptions0:
                    s = sp.Symbol(str(s), **s.assumptions0)
                else:
                    s = sp.Symbol(str(s), positive=True, **s.assumptions0)
                if isinstance(rb, sp.Basic):
                    rb = rb.subs({olds: s})
                if isinstance(re, sp.Basic):
                    re = re.subs({olds: s})
                if isinstance(rs, sp.Basic):
                    rs = rs.subs({olds: s})

            try:
                if rb < 0:  # Negative offset
                    return False
            except TypeError:  # cannot determine truth value of Relational
                pass
                # print('WARNING: Cannot evaluate relational expression %s, assuming true.' % (rb > 0),
                #      'If this expression is false, please refine symbol definitions in the program.')
            try:
                if re > s:  # Beyond shape
                    return False
            except TypeError:  # cannot determine truth value of Relational
                pass
                # print('WARNING: Cannot evaluate relational expression %s, assuming true.' % (re < s),
                #      'If this expression is false, please refine symbol definitions in the program.')

        return True

    # Checks for equivalent shape and type
    def is_equivalent(self, other: Data, symbol_mapping: SymbolMapping | None = None) -> bool:
        replacements = symbolic.symbol_replacements(symbol_mapping)
        shape = tuple(_restate(s, replacements) for s in self.shape)

        # Special case: Scalar
        if isinstance(other, Scalar) and shape == (1,) and self.dtype == other.dtype:
            return True

        if not isinstance(other, Array):
            return False

        # Test type
        if self.dtype != other.dtype:
            return False

        # Test dimensionality
        if len(shape) != len(other.shape):
            return False

        # Test shape
        for dim, otherdim in zip(shape, other.shape):
            # Any other case (constant vs. constant), check for equality
            if not same_extent(otherdim, dim):
                return False

        # Test strides
        for stride, otherstride in zip(self.strides, other.strides):
            if not same_extent(otherstride, _restate(stride, replacements)):
                return False

        return True

    def as_arg(self, with_types=True, for_call=False, name=None):
        arrname = name

        if not with_types or for_call:
            return arrname
        if self.may_alias:
            return str(self.dtype.ctype) + " *" + arrname
        return str(self.dtype.ctype) + " * __restrict__ " + arrname

    def as_python_arg(self, with_types=True, for_call=False, name=None):
        arrname = name

        if not with_types or for_call:
            return arrname
        return f"{arrname}: {dtypes.TYPECLASS_TO_STRING[self.dtype].replace('::', '.')}{list(self.shape)}"

    def sizes(self):
        return [d.name if isinstance(d, symbolic.symbol) else str(d) for d in self.shape]

    def used_symbols(self, all_symbols: bool) -> set[symbolic.SymbolicType]:
        result = super().used_symbols(all_symbols)
        for s in self.strides:
            if isinstance(s, symbolic.SymbolicExpr):
                result |= set(s.free_symbols)
        for o in self.offset:
            if isinstance(o, symbolic.SymbolicExpr):
                result |= set(o.free_symbols)
        if (self.transient and not isinstance(self, (View, Reference))) or all_symbols:
            if isinstance(self.total_size, symbolic.SymbolicExpr):
                result |= set(self.total_size.free_symbols)
        return result

    def _set_shape_dependent_properties(self, shape, strides, total_size, offset):
        """
        Used to set properties which depend on the shape of the array
        either to their default value, which depends on the shape, or
        if explicitly provided to the given value. For internal use only.
        """
        if shape is None:
            raise IndexError("Shape must not be None")

        if strides is not None:
            self.strides = cp.copy(strides)
        else:
            self.strides = [_prod(shape[i + 1 :]) for i in range(len(shape))]

        if strides is not None and shape is not None and total_size is None:
            # Compute the minimal total_size that could be used with strides and shape
            self.total_size = sum(((shp - 1) * s for shp, s in zip(shape, strides))) + 1
        else:
            self.total_size = total_size or _prod(shape)

        if offset is not None:
            self.offset = cp.copy(offset)
        else:
            self.offset = [0] * len(shape)

        # Clear cached values and recompute
        self._packed_c_strides = None
        self._packed_fortran_strides = None
        self._packed_strides_shape = tuple(self.shape)
        self._packed_c_strides = self._get_packed_c_strides()
        self._packed_fortran_strides = self._get_packed_fortran_strides()

    def set_shape(
        self,
        new_shape,
        strides=None,
        total_size=None,
        offset=None,
    ):
        """
        Updates the shape of an array.
        """
        self.shape = new_shape
        self._set_shape_dependent_properties(new_shape, strides, total_size, offset)
        self.validate()

    def refresh_packed_strides_cache(self) -> None:
        """Drop both cached packed-stride tuples if they were built from a different shape.

        Only ``set_shape`` refreshed them before, but plenty of passes assign ``.shape`` directly -- and a
        symbol replacement (canonicalize re-registers symbols carrying nonnegative assumptions) rebuilds the
        shape entries as NEW sympy objects even where the names are unchanged. A stale cache then compares
        unequal to identical strides, so a packed array reads as padded and callers such as ``copy_node`` /
        ``subsets`` choose a layout path on a false answer.
        """
        if self._packed_strides_shape != tuple(self.shape):
            self._packed_c_strides = None
            self._packed_fortran_strides = None
            self._packed_strides_shape = tuple(self.shape)

    def _get_packed_fortran_strides(self) -> tuple[int]:
        """Compute packed strides for Fortran-style (column-major) layout."""
        # Strides increase along the leading dimensions
        self.refresh_packed_strides_cache()
        if self._packed_fortran_strides is None:
            strides = [1]
            accum = 1
            # Iterate in reversed order except the first dimension
            for s in self.shape[:-1]:
                accum *= s
                strides.append(accum)
            self._packed_fortran_strides = tuple(strides)
        return self._packed_fortran_strides

    def _get_packed_c_strides(self) -> tuple[int]:
        """Compute packed strides for C-style (row-major) layout."""
        self.refresh_packed_strides_cache()
        if self._packed_c_strides is None:
            self._packed_c_strides = packed_c_strides(self.shape)
        return self._packed_c_strides

    def is_packed_fortran_strides(self) -> bool:
        """Return True if strides match Fortran-contiguous (column-major) layout."""
        return strides_equal(self._get_packed_fortran_strides(), self.strides)

    def is_packed_c_strides(self) -> bool:
        """Return True if strides match C-contiguous (row-major) layout."""
        return strides_equal(self._get_packed_c_strides(), self.strides)


@make_properties
class ContainerArray(Array):
    """An array that may contain other data containers (e.g., Structures, other arrays)."""

    stype = NestedDataClassProperty(allow_none=True, default=None, category="General")

    def __init__(
        self,
        stype: Data,
        shape,
        transient=False,
        allow_conflicts=False,
        storage=dtypes.StorageType.Default,
        location=None,
        strides=None,
        offset=None,
        may_alias=False,
        lifetime=dtypes.AllocationLifetime.Scope,
        alignment=0,
        debuginfo=None,
        total_size=None,
        start_offset=None,
        optional=None,
        pool=False,
    ):

        self.stype = stype
        if stype:
            if isinstance(stype, Structure):
                dtype = stype.dtype
            else:
                dtype = dtypes.pointer(stype.dtype)
        else:
            dtype = dtypes.pointer(dtypes.typeclass(None))  # void*
        super().__init__(
            dtype,
            shape,
            transient,
            allow_conflicts,
            storage,
            location,
            strides,
            offset,
            may_alias,
            lifetime,
            alignment,
            debuginfo,
            total_size,
            start_offset,
            optional,
            pool,
        )

    @classmethod
    def from_json(cls, json_obj, context=None):
        # Create dummy object
        ret = cls(None, ())
        serialize.set_properties_from_json(ret, json_obj, context=context)

        # Default shape-related properties
        if not ret.offset:
            ret.offset = [0] * len(ret.shape)
        if not ret.strides:
            # Default strides are C-ordered
            ret.strides = [_prod(ret.shape[i + 1 :]) for i in range(len(ret.shape))]
        if ret.total_size == 0:
            ret.total_size = _prod(ret.shape)

        return ret


@make_properties
class Stream(Data):
    """Stream (or stream array) data descriptor."""

    # Properties
    offset = ListProperty(element_type=sp.Basic, category="Memory")
    buffer_size = SymbolicProperty(category="Memory", desc="Size of internal buffer.", default=0)

    def __init__(
        self,
        dtype,
        buffer_size,
        shape=None,
        transient=False,
        storage=dtypes.StorageType.Default,
        location=None,
        offset=None,
        lifetime=dtypes.AllocationLifetime.Scope,
        debuginfo=None,
    ):

        if shape is None:
            shape = (1,)

        self.buffer_size = buffer_size

        if offset is not None:
            if len(offset) != len(shape):
                raise TypeError("Offset must be the same size as shape")
            self.offset = cp.copy(offset)
        else:
            self.offset = [0] * len(shape)

        super().__init__(dtype, shape, transient, storage, location, lifetime, debuginfo)

    def to_json(self):
        attrs = serialize.all_properties_to_json(self)

        retdict = {"type": type(self).__name__, "attributes": attrs}

        return retdict

    @classmethod
    def from_json(cls, json_obj, context=None):
        # Create dummy object
        ret = cls(dtypes.int8, 1)
        serialize.set_properties_from_json(ret, json_obj, context=context)

        return ret

    def __repr__(self):
        return f"{type(self).__name__} (dtype={self.dtype}, shape={self.shape})"

    @property
    def total_size(self):
        return _prod(self.shape)

    @property
    def strides(self):
        return [_prod(self.shape[i + 1 :]) for i in range(len(self.shape))]

    @property
    def start_offset(self):
        return 0

    @property
    def optional(self) -> bool:
        return False

    @property
    def may_alias(self) -> bool:
        return False

    def clone(self):
        return type(self)(
            self.dtype,
            self.buffer_size,
            self.shape,
            self.transient,
            self.storage,
            self.location,
            self.offset,
            self.lifetime,
            self.debuginfo,
        )

    # Checks for equivalent shape and type
    def is_equivalent(self, other: Data, symbol_mapping: SymbolMapping | None = None) -> bool:
        if not isinstance(other, type(self)):
            return False

        # Test type
        if self.dtype != other.dtype:
            return False

        # Test dimensionality
        if len(self.shape) != len(other.shape):
            return False

        # Test shape
        replacements = symbolic.symbol_replacements(symbol_mapping)
        for dim, otherdim in zip(self.shape, other.shape):
            if _restate(dim, replacements) != otherdim:
                return False

        # Test buffer size
        if _restate(self.buffer_size, replacements) != other.buffer_size:
            return False

        return True

    def as_arg(self, with_types=True, for_call=False, name=None):
        if not with_types or for_call:
            return name
        if self.storage in [dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared]:
            return "dace::GPUStream<{}, {}> {}".format(
                str(self.dtype.ctype),
                "true" if sp.log(self.buffer_size, 2).is_Integer else "false",
                name,
            )

        return f"dace::Stream<{str(self.dtype.ctype)}> {name}"

    def sizes(self):
        return [d.name if isinstance(d, symbolic.symbol) else str(d) for d in self.shape]

    def is_stream_array(self):
        return _prod(self.shape) != 1

    def covers_range(self, rng):
        if len(rng) != len(self.shape):
            return False

        for s, (rb, re, rs) in zip(self.shape, rng):
            # Shape has to be positive
            if isinstance(s, sp.Basic):
                olds = s
                if "positive" in s.assumptions0:
                    s = sp.Symbol(str(s), **s.assumptions0)
                else:
                    s = sp.Symbol(str(s), positive=True, **s.assumptions0)
                if isinstance(rb, sp.Basic):
                    rb = rb.subs({olds: s})
                if isinstance(re, sp.Basic):
                    re = re.subs({olds: s})
                if isinstance(rs, sp.Basic):
                    rs = rs.subs({olds: s})

            try:
                if rb < 0:  # Negative offset
                    return False
            except TypeError:  # cannot determine truth value of Relational
                pass
                # print('WARNING: Cannot evaluate relational expression %s, assuming true.' % (rb > 0),
                #      'If this expression is false, please refine symbol definitions in the program.')
            try:
                if re > s:  # Beyond shape
                    return False
            except TypeError:  # cannot determine truth value of Relational
                pass
                # print('WARNING: Cannot evaluate relational expression %s, assuming true.' % (re < s),
                #      'If this expression is false, please refine symbol definitions in the program.')

        return True

    def used_symbols(self, all_symbols: bool) -> set[symbolic.SymbolicType]:
        result = super().used_symbols(all_symbols)
        if (self.transient or all_symbols) and isinstance(self.buffer_size, symbolic.SymbolicExpr):
            result |= set(self.buffer_size.free_symbols)
        for o in self.offset:
            if isinstance(o, symbolic.SymbolicExpr):
                result |= set(o.free_symbols)

        return result


@make_properties
class Structure(Data):
    """Base class for structures."""

    members = OrderedDictProperty(
        default=OrderedDict(),
        category="General",
        desc="Dictionary of structure members",
        from_json=_arrays_from_json,
        to_json=_arrays_to_json,
    )
    name = Property(dtype=str, category="General", desc="Structure type name")

    def __init__(
        self,
        members: dict[str, Data] | list[tuple[str, Data]],
        name: str = "Structure",
        transient: bool = False,
        storage: dtypes.StorageType = dtypes.StorageType.Default,
        location: dict[str, str] = None,
        lifetime: dtypes.AllocationLifetime = dtypes.AllocationLifetime.Scope,
        debuginfo: dtypes.DebugInfo = None,
    ):

        self.members = OrderedDict(members)
        for k, v in self.members.items():
            if isinstance(v, dtypes.typeclass):
                v = Scalar(v)
                self.members[k] = v
            v.transient = transient

        self.name = name
        fields_and_types = OrderedDict()
        symbols = set()
        for k, v in self.members.items():
            if isinstance(v, Structure):
                symbols |= v.free_symbols
                fields_and_types[k] = (v.dtype, str(v.total_size))
            elif isinstance(v, Array):
                symbols |= v.free_symbols
                fields_and_types[k] = (dtypes.pointer(v.dtype), str(_prod(v.shape)))
            elif isinstance(v, Scalar):
                symbols |= v.free_symbols
                fields_and_types[k] = v.dtype
            elif isinstance(v, dtypes.typeclass):
                fields_and_types[k] = v
            elif isinstance(v, (symbolic.SymbolicBasic, symbolic.SymExpr)):
                symbols |= v.free_symbols
                # Types a symbol object by its declaration
                fields_and_types[k] = v.declaration.dtype if isinstance(v, symbolic.symbol) else symbolic.symtype(v, {})
            elif isinstance(v, (int, np.integer)):
                fields_and_types[k] = dtypes.typeclass(type(v))
            else:
                raise TypeError(f"Attribute {k}'s value {v} has unsupported type: {type(v)}")

        # NOTE: We will not store symbols in the dtype for now, but leaving it as a comment to investigate later.
        # NOTE: See discussion about data/object symbols.
        # for s in symbols:
        #     if str(s) in fields_and_types:
        #         continue
        #     if hasattr(s, "dtype"):
        #         fields_and_types[str(s)] = s.dtype
        #     else:
        #         fields_and_types[str(s)] = dtypes.int32

        dtype = dtypes.pointer(dtypes.struct(name, **fields_and_types))
        dtype.base_type.__descriptor__ = self
        shape = (1,)
        super().__init__(dtype, shape, transient, storage, location, lifetime, debuginfo)

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "Structure":
            raise TypeError("Invalid data type")

        # Create dummy object
        ret = Structure({})
        serialize.set_properties_from_json(ret, json_obj, context=context)

        return ret

    @staticmethod
    def from_dataclass(cls, **overrides) -> "Structure":
        """
        Creates a Structure data descriptor from a dataclass instance.

        :param cls: The dataclass to convert.
        :param overrides: Optional overrides for the structure fields.
        :return: A Structure data descriptor.
        """
        members = {}
        for field in dataclasses.fields(cls):
            # Recursive structures
            if dataclasses.is_dataclass(field.type):
                members[field.name] = Structure.from_dataclass(field.type)
                continue
            members[field.name] = field.type

        members.update(overrides)
        return Structure(members, name=cls.__name__)

    @property
    def total_size(self):
        return -1

    @property
    def offset(self):
        return [0]

    @property
    def start_offset(self):
        return 0

    @property
    def strides(self):
        return [1]

    @property
    def free_symbols(self) -> set[symbolic.SymbolicType]:
        """Returns a set of undefined symbols in this data descriptor."""
        result = set()
        for v in self.members.values():
            result |= v.free_symbols
        return result

    def __repr__(self):
        return f"{self.name} ({', '.join([f'{k}: {v}' for k, v in self.members.items()])})"

    def as_arg(self, with_types=True, for_call=False, name=None):
        if self.storage is dtypes.StorageType.GPU_Global:
            return Array(self.dtype, [1]).as_arg(with_types, for_call, name)
        if not with_types or for_call:
            return name
        return self.dtype.as_arg(name)

    def __getitem__(self, s):
        """This is syntactic sugar that allows us to define an array type
        with the following syntax: ``Structure[N,M]``
        :return: A ``data.ContainerArray`` data descriptor.
        """
        if isinstance(s, list) or isinstance(s, tuple):
            return ContainerArray(self, tuple(s))
        return ContainerArray(self, (s,))

    # NOTE: Like Scalars?
    @property
    def may_alias(self) -> bool:
        return False

    # TODO: Can Structures be optional?
    @property
    def optional(self) -> bool:
        return False

    def is_equivalent(self, other: Data, symbol_mapping: SymbolMapping | None = None) -> bool:
        """
        Checks whether two structures describe the same data.

        Two structures are equivalent when they have the same member names and each pair of
        members is itself equivalent. The structure type name is deliberately not compared: it
        names the generated C type, not the data, and the same layout reached through different
        declarations still describes the same memory.

        :param other: The other data descriptor to compare against.
        :param symbol_mapping: A mapping from the symbols of this descriptor to expressions (e.g., the symbol mapping of
                               a nested SDFG node). If given, this descriptor is compared as if its symbols were
                               replaced, all at once, by their mapped expressions. See ``symbolic.symbol_replacements``.
        :return: True if the two descriptors are equivalent.
        """
        if not isinstance(other, Structure):
            return False
        if self.members.keys() != other.members.keys():
            return False
        # Convert the mapping once rather than in every member
        replacements = symbolic.symbol_replacements(symbol_mapping)
        return all(v.is_equivalent(other.members[k], replacements) for k, v in self.members.items())

    def keys(self):
        result = self.members.keys()
        for k, v in self.members.items():
            if isinstance(v, Structure):
                result |= {f"{k}.{x}" for x in v.keys()}
        return result

    def clone(self):
        return Structure(
            self.members, self.name, self.transient, self.storage, self.location, self.lifetime, self.debuginfo
        )

    # NOTE: Like scalars?
    @property
    def pool(self) -> bool:
        return False

    def make_argument(self, **fields) -> ctypes.Structure:
        """
        Creates a structure instance from the given field values, which can be used as
        an argument for DaCe programs.

        :param fields: Dictionary of field names to values.
        :return: A ctypes Structure instance.
        """
        # Import here to avoid circular import
        from dace.data.ctypes_interop import make_ctypes_argument

        struct_type: dtypes.struct = self.dtype.base_type
        struct_ctype = struct_type.as_ctypes()

        def _make_arg(arg: Any, expected_type: Data, name: str) -> Any:
            if isinstance(expected_type, Structure):
                return ctypes.pointer(expected_type.make_argument_from_object(arg))
            return make_ctypes_argument(arg, expected_type, name)

        args = {
            field_name: _make_arg(field_value, self.members[field_name], field_name)
            for field_name, field_value in fields.items()
            if field_name in self.members
        }

        struct_instance = struct_ctype(**args)
        return struct_instance

    def make_argument_from_object(self, obj) -> ctypes.Structure:
        """
        Creates a structure instance from the given object, which can be used as
        an argument for DaCe programs. If the object has attributes matching the field names,
        those attributes are used as field values. Other attributes are ignored.

        :param obj: Object containing field values.
        :return: A ctypes Structure instance.
        """
        return self.make_argument(**{field_name: getattr(obj, field_name) for field_name in self.members})


class View:
    """
    Data descriptor that acts as a static reference (or view) of another data container.
    Can be used to reshape or reinterpret existing data without copying it.

    To use a View, it needs to be referenced in an access node that is directly
    connected to another access node. The rules for deciding which access node
    is viewed are:

      * If there is one edge (in/out) that leads (via memlet path) to an access
        node, and the other side (out/in) has a different number of edges.
      * If there is one incoming and one outgoing edge, and one leads to a code
        node, the one that leads to an access node is the viewed data.
      * If both sides lead to access nodes, if one memlet's data points to the
        view it cannot point to the viewed node.
      * If both memlets' data are the respective access nodes, the access
        node at the highest scope is the one that is viewed.
      * If both access nodes reside in the same scope, the input data is viewed.

    Other cases are ambiguous and will fail SDFG validation.
    """

    @staticmethod
    def view(viewed_container: Data, debuginfo=None):
        """
        Create a new View of the specified data container.

        :param viewed_container: The data container properties of this view
        :param debuginfo: Specific source line information for this view, if
                          different from ``viewed_container``.
        :return: A new subclass of View with the appropriate viewed container
                 properties, e.g., ``StructureView`` for a ``Structure``.
        """
        debuginfo = debuginfo or viewed_container.debuginfo
        # Construct the right kind of view from the input data container
        if isinstance(viewed_container, Structure):
            result = StructureView(
                members=cp.deepcopy(viewed_container.members),
                name=viewed_container.name,
                storage=viewed_container.storage,
                location=viewed_container.location,
                lifetime=dtypes.AllocationLifetime.Scope,
                debuginfo=debuginfo,
            )
        elif isinstance(viewed_container, ContainerArray):
            result = ContainerView(
                stype=cp.deepcopy(viewed_container.stype),
                shape=viewed_container.shape,
                allow_conflicts=viewed_container.allow_conflicts,
                storage=viewed_container.storage,
                location=viewed_container.location,
                strides=viewed_container.strides,
                offset=viewed_container.offset,
                may_alias=viewed_container.may_alias,
                lifetime=dtypes.AllocationLifetime.Scope,
                alignment=viewed_container.alignment,
                debuginfo=debuginfo,
                total_size=viewed_container.total_size,
                start_offset=viewed_container.start_offset,
                optional=viewed_container.optional,
                pool=viewed_container.pool,
            )
        elif isinstance(viewed_container, (Array, Scalar)):
            result = ArrayView(
                dtype=viewed_container.dtype,
                shape=viewed_container.shape,
                allow_conflicts=viewed_container.allow_conflicts,
                storage=viewed_container.storage,
                location=viewed_container.location,
                strides=viewed_container.strides,
                offset=viewed_container.offset,
                may_alias=viewed_container.may_alias,
                lifetime=dtypes.AllocationLifetime.Scope,
                alignment=viewed_container.alignment,
                debuginfo=debuginfo,
                total_size=viewed_container.total_size,
                start_offset=viewed_container.start_offset,
                optional=viewed_container.optional,
                pool=viewed_container.pool,
            )
        else:
            # In undefined cases, make a container array view of size 1
            result = ContainerView(cp.deepcopy(viewed_container), [1], debuginfo=debuginfo)

        # Views are always transient
        result.transient = True
        return result


class Reference:
    """
    Data descriptor that acts as a dynamic reference of another data descriptor. It can be used just like a regular
    data descriptor, except that it could be set to an arbitrary container (or subset thereof) at runtime. To set a
    reference, connect another access node to it and use the "set" connector.

    In order to enable data-centric analysis and optimizations, avoid using References as much as possible.
    """

    @staticmethod
    def view(viewed_container: Data, debuginfo=None):
        """
        Create a new Reference of the specified data container.

        :param viewed_container: The data container properties of this reference.
        :param debuginfo: Specific source line information for this reference, if
                          different from ``viewed_container``.
        :return: A new subclass of View with the appropriate viewed container
                 properties, e.g., ``StructureReference`` for a ``Structure``.
        """
        result = cp.deepcopy(viewed_container)

        # Assign the right kind of reference from the input data container
        # NOTE: The class assignment below is OK since the Reference class is a subclass of the instance,
        # and those should not have additional fields.
        if isinstance(viewed_container, ContainerArray):
            result.__class__ = ContainerArrayReference
        elif isinstance(viewed_container, Structure):
            result.__class__ = StructureReference
        elif isinstance(viewed_container, Array):
            result.__class__ = ArrayReference
        elif isinstance(viewed_container, Scalar):
            result = ArrayReference(
                dtype=viewed_container.dtype,
                shape=[1],
                storage=viewed_container.storage,
                lifetime=viewed_container.lifetime,
                alignment=viewed_container.alignment,
                debuginfo=viewed_container.debuginfo,
                total_size=1,
                start_offset=0,
                optional=viewed_container.optional,
                pool=False,
                byval=False,
            )
        else:  # In undefined cases, make a container array reference of size 1
            result = ContainerArrayReference(result, [1], debuginfo=debuginfo)

        if debuginfo is not None:
            result.debuginfo = debuginfo

        # References are always transient and bound where they are used
        result.transient = True
        result.lifetime = dtypes.AllocationLifetime.Scope
        return result


@make_properties
class ArrayView(Array, View):
    """
    Data descriptor that acts as a static reference (or view) of another array. Can
    be used to reshape or reinterpret existing data without copying it.

    In the Python frontend, ``numpy.reshape`` and ``numpy.ndarray.view`` both
    generate ArrayViews.
    """

    def validate(self):
        super().validate()

        # We ensure that allocation lifetime is always set to Scope, since the
        # view is generated upon "allocation"
        if self.lifetime != dtypes.AllocationLifetime.Scope:
            raise ValueError("Only Scope allocation lifetime is supported for Views")

    def as_array(self):
        copy = cp.deepcopy(self)
        copy.__class__ = Array
        return copy


@make_properties
class StructureView(Structure, View):
    """
    Data descriptor that acts as a view of another structure.
    """

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "StructureView":
            raise TypeError("Invalid data type")

        # Create dummy object
        ret = StructureView({})
        serialize.set_properties_from_json(ret, json_obj, context=context)

        return ret

    def validate(self):
        super().validate()

        # We ensure that allocation lifetime is always set to Scope, since the
        # view is generated upon "allocation"
        if self.lifetime != dtypes.AllocationLifetime.Scope:
            raise ValueError("Only Scope allocation lifetime is supported for Views")

    def as_structure(self):
        copy = cp.deepcopy(self)
        copy.__class__ = Structure
        return copy


@make_properties
class ContainerView(ContainerArray, View):
    """
    Data descriptor that acts as a view of another container array. Can
    be used to access nested container types without a copy.
    """

    def __init__(
        self,
        stype: Data,
        shape=None,
        transient=True,
        allow_conflicts=False,
        storage=dtypes.StorageType.Default,
        location=None,
        strides=None,
        offset=None,
        may_alias=False,
        lifetime=dtypes.AllocationLifetime.Scope,
        alignment=0,
        debuginfo=None,
        total_size=None,
        start_offset=None,
        optional=None,
        pool=False,
    ):
        shape = [1] if shape is None else shape
        super().__init__(
            stype,
            shape,
            transient,
            allow_conflicts,
            storage,
            location,
            strides,
            offset,
            may_alias,
            lifetime,
            alignment,
            debuginfo,
            total_size,
            start_offset,
            optional,
            pool,
        )

    def validate(self):
        super().validate()

        # We ensure that allocation lifetime is always set to Scope, since the
        # view is generated upon "allocation"
        if self.lifetime != dtypes.AllocationLifetime.Scope:
            raise ValueError("Only Scope allocation lifetime is supported for ContainerViews")

    def as_array(self):
        copy = cp.deepcopy(self)
        copy.__class__ = ContainerArray
        return copy


@make_properties
class ArrayReference(Array, Reference):
    """
    Data descriptor that acts as a dynamic reference of another array. See ``Reference`` for more information.

    In order to enable data-centric analysis and optimizations, avoid using References as much as possible.
    """

    def validate(self):
        super().validate()

        # We ensure that allocation lifetime is always set to Scope, since the
        # view is generated upon "allocation"
        if self.lifetime != dtypes.AllocationLifetime.Scope:
            raise ValueError("Only Scope allocation lifetime is supported for References")

    def as_array(self):
        copy = cp.deepcopy(self)
        copy.__class__ = Array
        return copy


@make_properties
class StructureReference(Structure, Reference):
    """
    Data descriptor that acts as a dynamic reference of another Structure. See ``Reference`` for more information.

    In order to enable data-centric analysis and optimizations, avoid using References as much as possible.
    """

    def validate(self):
        super().validate()

        # We ensure that allocation lifetime is always set to Scope, since the
        # view is generated upon "allocation"
        if self.lifetime != dtypes.AllocationLifetime.Scope:
            raise ValueError("Only Scope allocation lifetime is supported for References")

        if "set" in self.members:
            raise NameError('A structure that is referenced may not contain a member called "set" (reserved keyword).')

    def as_structure(self):
        copy = cp.deepcopy(self)
        copy.__class__ = Structure
        return copy


@make_properties
class ContainerArrayReference(ContainerArray, Reference):
    """
    Data descriptor that acts as a dynamic reference of another data container array. See ``Reference`` for more
    information.

    In order to enable data-centric analysis and optimizations, avoid using References as much as possible.
    """

    def validate(self):
        super().validate()

        # We ensure that allocation lifetime is always set to Scope, since the
        # view is generated upon "allocation"
        if self.lifetime != dtypes.AllocationLifetime.Scope:
            raise ValueError("Only Scope allocation lifetime is supported for References")

    def as_array(self):
        copy = cp.deepcopy(self)
        copy.__class__ = ContainerArray
        return copy
