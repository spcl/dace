# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The result of type inference, and rules for types and shapes that do not depend on the program.
"""

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy
import sympy

from dace import data, dtypes, symbolic
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.folding import has_special_methods
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
)

#: The storages that temporaries can inherit from operands. Others, such as ``CPU_ThreadLocal``, may be freed too early
INHERITABLE_STORAGE = frozenset(
    {
        dtypes.StorageType.CPU_Heap,
        dtypes.StorageType.CPU_Pinned,
        dtypes.StorageType.GPU_Global,
        dtypes.StorageType.Snitch_L2,
    }
)


def with_operand_storage(result: "Inferred", data_operands: list["Inferred"]) -> "Inferred":
    """
    Places a result in the storage of its first operand in the memory of a CPU or GPU, unless its storage is already
    set.
    """
    descriptor = result.descriptor
    if descriptor is None or getattr(descriptor, "storage", None) != dtypes.StorageType.Default:
        return result
    for operand in data_operands:
        storage = getattr(operand.descriptor, "storage", dtypes.StorageType.Default)
        if storage in INHERITABLE_STORAGE:
            descriptor.storage = storage
            break
    return result


def is_none_literal(node: ast.expr) -> bool:
    """Whether an expression is the literal ``None``."""
    return isinstance(node, ast.Constant) and node.value is None


@dataclass
class Inferred:
    """
    The kind, type and value of a canonical expression.

    :param kind: ``'data'`` (a container), ``'symbolic'``, ``'constant'`` (a compile-time value), ``'static'`` (a tuple
    or
                 list, see :class:`.values.StaticSequence`), ``'data-tuple'`` (several containers, as returned by
                 ``numpy.split``), or ``'none'`` (a call that returns nothing, such as ``A.fill(0)``).
    :param descriptor: The descriptor of ``'data'``.
    :param value: The value of ``'symbolic'``, ``'constant'`` and ``'static'``.
    :param descriptors: The descriptors of ``'data-tuple'``.
    :param value_dtype: The type of ``'symbolic'`` if it is the result of an operator. An expression such as ``N / N``
                        or ``N < 5`` does not contain its type.
    """

    kind: str
    descriptor: data.Data | None = None
    value: Any = None
    descriptors: tuple[data.Data, ...] | None = None
    value_dtype: dtypes.typeclass | None = None

    @property
    def is_data(self) -> bool:
        return self.kind == "data"

    @property
    def is_data_tuple(self) -> bool:
        """Whether a call returns several containers."""
        return self.kind == "data-tuple"

    @property
    def is_none_output(self) -> bool:
        return self.kind == "none"

    @property
    def is_pyobject(self) -> bool:
        return self.kind == "data" and isinstance(self.descriptor.dtype, dtypes.pyobject)

    @property
    def has_operator_methods(self) -> bool:
        """Whether this is an object that is known at compile time, and whose methods define what operators do."""
        return self.kind == "constant" and has_special_methods(self.value)

    @property
    def dtype(self) -> dtypes.typeclass | None:
        if self.descriptor is not None:
            return self.descriptor.dtype
        if self.value_dtype is not None:
            return self.value_dtype
        if self.kind == "symbolic":
            try:
                return symbolic.symtype(self.value)
            except (TypeError, AttributeError) as error:
                raise UnsupportedFeatureError(
                    f'Cannot infer symbolic expression type of "{self.value}": {error}', category="type-inference"
                )
        if self.kind == "constant" and isinstance(self.value, tuple(dtypes.dtype_to_typeclass().keys())):
            return dtypes.dtype_to_typeclass(type(self.value))
        return None


def symbolic_number(value: Any) -> Any | None:
    """Returns a symbolic expression without symbols as a Python number, or None if it contains symbols."""
    if isinstance(value, (bool, numpy.bool_)):
        return None
    if isinstance(value, (int, float, complex)):
        return value
    if getattr(value, "free_symbols", None):
        return None
    try:
        if value.is_Integer:
            return int(value)
        if value.is_Float or value.is_Rational:
            return float(value)
    except AttributeError:
        return None
    return None


def is_fractional(value: Any) -> bool:
    """Whether a symbolic expression over integers has a floating-point type in Python (``1.0 * N``, ``N / 2``)."""
    if isinstance(value, sympy.Rational):  # Includes integers
        return not value.is_Integer
    if isinstance(value, sympy.Float):
        return True
    if isinstance(value, sympy.Pow) and value.exp.is_negative:
        return True
    # Functions, such as rounding, and comparisons have their own type
    return isinstance(value, (sympy.Add, sympy.Mul, sympy.Pow)) and any(is_fractional(each) for each in value.args)


def is_literal_constant(value: Any) -> bool:
    """Whether the value of a constant is a Python literal, as opposed to an object that preprocessing inserted."""
    if value is None or value is Ellipsis:
        return True
    if isinstance(value, (bool, int, float, complex, str, bytes)):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(is_literal_constant(element) for element in value)
    return False


def is_symbolic_slice(value: Any) -> bool:
    """Whether a value is a ``slice`` object whose bounds or step are only known at run time."""
    return isinstance(value, slice) and any(map(symbolic.issymbolic, (value.start, value.stop, value.step)))


#: Ranks of kinds: a literal only changes the type of other operands if its own kind is higher (see NEP 50)
_WEAK_SCALAR_RANKS = {bool: 0, int: 1, float: 2, complex: 3}


WEAK_KIND_DEFAULTS = {0: dtypes.bool_, 1: dtypes.int64, 2: dtypes.float64, 3: dtypes.complex128}


_DTYPE_KIND_RANKS = {"b": 0, "i": 1, "u": 1, "f": 2, "c": 3}


def weak_scalar_rank(operand: "Inferred") -> int | None:
    """The rank of the kind of a Python literal, or None for all other operands, including NumPy scalars."""
    if operand.kind != "constant":
        return None
    return _WEAK_SCALAR_RANKS.get(type(operand.value))


def dtype_kind_rank(dtype: dtypes.typeclass) -> int:
    """The rank of the kind of a type, where unknown kinds are the highest, so that literals do not change them."""
    try:
        return _DTYPE_KIND_RANKS.get(numpy.dtype(dtype.type).kind, len(WEAK_KIND_DEFAULTS))
    except TypeError:
        return len(WEAK_KIND_DEFAULTS)


def broadcast_shapes(first: Sequence[Any], second: Sequence[Any]) -> tuple[Any, ...]:
    """
    Broadcasts two shapes as in NumPy. Different symbolic sizes are either equal, or one of them is 1, which the program
    has to check when it runs (see ``elementwise.iteration_shape``). The result has the larger size in both cases.

    :raises DaceSyntaxError: If the shapes cannot be broadcast.
    """
    result: list[Any] = []
    for dim_a, dim_b in zip(_padded(first, second), _padded(second, first)):
        if dim_a is None:
            result.append(dim_b)
        elif dim_b is None:
            result.append(dim_a)
        elif dim_a == dim_b or dim_b == 1:
            result.append(dim_a)
        elif dim_a == 1:
            result.append(dim_b)
        elif _definitely_unequal(dim_a, dim_b):
            # The program is invalid, so that this is not an ``UnsupportedFeatureError``, which would create a callback
            raise DaceSyntaxError(
                None, None, f"Operands could not be broadcast together with shapes {tuple(first)} {tuple(second)}"
            )
        elif symbolic.as_number(dim_a - dim_b) == 0:
            result.append(dim_a)
        else:  # A constant size is not 1 here
            constants = [size for size in (dim_a, dim_b) if not symbolic.issymbolic(size)]
            result.append(constants[0] if constants else sympy.Max(dim_a, dim_b))
    return tuple(result)


def _definitely_unequal(dim_a: Any, dim_b: Any) -> bool:
    """Whether two sizes are known at compile time and differ."""
    try:
        return int(dim_a) != int(dim_b)
    except (TypeError, ValueError):
        return False  # At least one extent is symbolic


def _padded(shape: Sequence[Any], other: Sequence[Any]) -> list[Any]:
    pad = max(len(other) - len(shape), 0)
    return [None] * pad + list(shape)
