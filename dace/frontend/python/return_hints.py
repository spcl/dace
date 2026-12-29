# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Type hints of the return value of a program.

A program without a hint can return anything, as a Python object if necessary. If there is a hint, a ``return`` statement
whose value does not fit is an error, regardless of who computes the value: the frontend checks what it knows when it
parses the program (:meth:`ReturnHint.fit`), and :class:`ReturnCheck` the rest when the program runs. Numbers are only
converted if this keeps their value, except that floating-point numbers can lose precision, as for callback results.

Compiled programs return numbers as arrays with one element, so ``dace.float64`` and ``dace.float64[1]`` are the same.
"""

import dataclasses
import functools
import types
import typing
from collections.abc import Callable
from typing import Any

import numpy

from dace import data, dtypes, symbolic
from dace.frontend.python.common import DaceUsageError


class ReturnMismatch(DaceUsageError):
    """Raised if a value cannot fit a type hint. The message is the end of a sentence about the value."""

    def __init__(self, message: str) -> None:
        super().__init__(None, None, message)


@dataclasses.dataclass(frozen=True)
class ReturnHint:
    """The type hint of the return value of a program."""

    text: str
    program: str
    is_none: bool = False  #: Whether the program returns None
    is_tuple: bool = False
    types: tuple[data.Data | None, ...] = ()  #: The type of each value, or None if it can be anything

    @staticmethod
    def create(hint: Any, program: str) -> "ReturnHint | None":
        """
        Interprets a type hint, which is not a string.

        :return: The hint, or None if it does not define a type that DaCe knows.
        """
        if hint is None or hint is type(None):
            return ReturnHint("None", program, is_none=True)
        elements = tuple_elements(hint)
        if elements is not None:
            text = f"({', '.join(map(describe_hint, elements))}{',' if len(elements) == 1 else ''})"
            return ReturnHint(text, program, is_tuple=True, types=tuple(map(_numeric_descriptor, elements)))
        descriptor = _numeric_descriptor(hint)
        return None if descriptor is None else ReturnHint(describe_hint(hint), program, types=(descriptor,))

    def of_container(self, name: str) -> data.Data | None:
        """The type that the hint declares for a return container (``__return``, ``__return_1``), or None."""
        index = name.rpartition("__return")[2].removeprefix("_")
        position = int(index) if index else 0
        return self.types[position] if position < len(self.types) else None

    def with_symbols(self, replace: Callable[[str], Any | None]) -> "ReturnHint":
        """
        Replaces the symbols in the shapes.

        :param replace: Returns the value of a symbol, or None if it is not known, so that the size can be anything.
        """
        result = []
        for each in self.types:
            if isinstance(each, data.Array) and each.free_symbols:
                shape = []
                for size in each.shape:
                    names = [str(symbol) for symbol in getattr(size, "free_symbols", ())]
                    values = {name: replace(name) for name in names}
                    is_known = all(value is not None for value in values.values())
                    if is_known and names:
                        size = symbolic.pystr_to_symbolic(size).subs(
                            {symbol: symbolic.pystr_to_symbolic(values[str(symbol)]) for symbol in size.free_symbols}
                        )
                        size = int(size) if getattr(size, "is_Integer", False) else size
                    shape.append(size if is_known else symbolic.UndefinedSymbol())
                each = data.Array(each.dtype, shape)
            result.append(each)
        return dataclasses.replace(self, types=tuple(result))


def tuple_elements(hint: Any) -> tuple[Any, ...] | None:
    """The type of each element, if a hint describes a tuple of a known length."""
    if isinstance(hint, tuple):
        return hint
    if typing.get_origin(hint) is tuple and Ellipsis not in typing.get_args(hint):
        return typing.get_args(hint)
    return None


def describe_hint(hint: Any) -> str:
    """The source code of a type hint."""
    if isinstance(hint, data.Array):
        return f"dace.{hint.dtype.to_string()}[{', '.join(map(str, hint.shape))}]"
    if isinstance(hint, data.Scalar):
        hint = hint.dtype
    if isinstance(hint, dtypes.typeclass):
        return f"dace.{hint.to_string()}"
    if isinstance(hint, type) and not isinstance(hint, types.GenericAlias):
        return hint.__name__ if hint.__module__ == "builtins" else f"{hint.__module__}.{hint.__name__}"
    return str(hint)


def _numeric_descriptor(hint: Any) -> data.Data | None:
    try:
        descriptor = data.create_datadescriptor(hint)
    except Exception:  # Any object may be a type hint
        return None
    if type(descriptor) not in (data.Array, data.Scalar) or not is_numeric(descriptor.dtype):
        return None
    return descriptor


def is_numeric(dtype: Any) -> bool:
    """Whether a type is a number or a truth value in Python and NumPy."""
    if type(dtype) is not dtypes.typeclass or not isinstance(dtype.type, type):
        return False
    return issubclass(dtype.type, (numpy.number, numpy.bool_))


def fit(expected: data.Data, dtype: Any, shape: list[Any], value: Any = None) -> str:
    """
    Compares a value with a type hint.

    :param expected: The type in the hint.
    :param dtype: The type of the value or its elements.
    :param shape: The shape, which is empty for a number.
    :param value: The value itself, if it is a known number.
    :return: ``"same"``, ``"convert"`` if the elements have another type but keep their values, or ``"unknown"`` if this
        depends on values that are only known while the program runs.
    :raises ReturnMismatch: If the value cannot fit.
    """
    result = _fit_shape(list(expected.shape) if isinstance(expected, data.Array) else [], list(shape))
    if value is not None:
        try:
            dtypes._checked_result(value, expected.dtype)
        except TypeError:
            raise ReturnMismatch(f"is the number {value!r}") from None
        return result
    if dtype == expected.dtype:
        return result
    if not is_numeric(dtype):
        return "unknown"
    given, target = numpy.dtype(dtype.type), numpy.dtype(expected.dtype.type)
    is_safe = numpy.can_cast(given, target, casting="safe")
    if is_safe or (target.kind in "fc" and numpy.can_cast(given, target, casting="same_kind")):
        return "convert" if result == "same" else result
    if given.kind in "iu" and target.kind in "iu":
        return "unknown"
    raise ReturnMismatch(f"has the type {describe_hint(dtype)}")


def _fit_shape(expected: list[Any], given: list[Any]) -> str:
    if expected == [1]:
        expected = []
    if given == [1]:
        given = []
    if len(expected) != len(given):
        kind = f"is an array of shape {_describe_shape(given)}" if given else "is a number, and not an array"
        raise ReturnMismatch(kind)
    result = "same"
    for first, second in zip(expected, given):
        if isinstance(first, symbolic.UndefinedSymbol):
            continue  # Nothing defines the size
        difference = symbolic.simplify(symbolic.pystr_to_symbolic(first) - symbolic.pystr_to_symbolic(second))
        if difference == 0:
            continue
        if difference.is_number:
            raise ReturnMismatch(f"has the shape {_describe_shape(given)}")
        result = "unknown"
    return result


def _describe_shape(shape: list[Any]) -> str:
    return f"({', '.join(map(str, shape))}{',' if len(shape) == 1 else ''})"


@dataclasses.dataclass(frozen=True)
class ReturnCheck:
    """
    Checks a returned value in the Python interpreter, and converts it to the type in the hint. An object of this class is
    a function, which callbacks call.
    """

    hint: str
    program: str
    location: str  #: The ``return`` statement, for error messages
    dtype: str
    __dace_readonly__ = True

    @staticmethod
    def create(hint: ReturnHint, expected: data.Data, location: str) -> "ReturnCheck":
        return ReturnCheck(hint.text, hint.program, location, numpy.dtype(expected.dtype.type).name)

    def __call__(self, value: Any, shape: tuple[int | None, ...]) -> Any:
        """
        :param value: The returned value.
        :param shape: The shape in the hint, with None for sizes that can be anything.
        :return: The value with the type in the hint.
        :raises TypeError: If the value does not fit.
        """
        dtype = dtypes.typeclass(numpy.dtype(self.dtype).type)
        array = value
        try:
            if not isinstance(value, numpy.ndarray):
                array = numpy.asarray(value)
            given = array.shape
        except ValueError:  # For example, nested lists of different lengths
            raise self._error(value) from None
        if array.dtype.kind not in "biufc":
            raise self._error(value)
        is_single = shape in ((), (1,)) and given in ((), (1,))
        is_same = len(given) == len(shape) and all(b is None or a == b for a, b in zip(given, shape))
        if not is_single and not is_same:
            raise self._error(value)
        try:
            if is_single:
                result = dtypes._checked_result(value, dtype)
                return numpy.full(1, result, dtype.type) if shape else result
            if array.dtype == numpy.dtype(self.dtype):
                return array
            return numpy.asarray(dtypes._checked_elements(array, numpy.empty(0, self.dtype)), self.dtype)
        except TypeError:
            raise self._error(value) from None

    def _error(self, value: Any) -> TypeError:
        if isinstance(value, numpy.ndarray) and value.shape:
            description = f"an array of shape {value.shape} and type {value.dtype}"
        else:
            description = f"{value!r} ({type(value).__name__})"
        return TypeError(
            f'"{self.program}" has the return type hint "{self.hint}", but {self.location} returns {description}. '
            f"The program declares the type of the result as {self.hint}, and only converts values that fit. Change the "
            "hint or the returned value, or remove the hint to return any Python object."
        )


@dataclasses.dataclass(frozen=True)
class TupleCheck:
    """Checks in the Python interpreter that a returned value is a tuple with the number of elements in the hint."""

    hint: str
    program: str
    location: str
    length: int
    __dace_readonly__ = True

    def __call__(self, value: Any) -> tuple[Any, ...]:
        if isinstance(value, tuple) and len(value) == self.length:
            return value
        raise ReturnCheck(self.hint, self.program, self.location, "")._error(value)


def check_result(result: Any, hint: ReturnHint | None, location: str) -> Any:
    """
    Checks the result of a program that ran in the Python interpreter.

    :return: The result, with the types in the hint.
    :raises TypeError: If the result does not fit.
    """
    if hint is None:
        return result
    general = ReturnCheck(hint.text, hint.program, location, "float64")
    if hint.is_none:
        if result is not None:
            raise general._error(result)
        return None
    if hint.is_tuple:
        if not isinstance(result, tuple) or len(result) != len(hint.types):
            raise general._error(result)
        return tuple(_check(each, expected, hint, location) for each, expected in zip(result, hint.types))
    return _check(result, hint.types[0], hint, location)


class CheckedFunction:
    """The Python function of a program with a return type hint, which checks the result."""

    def __init__(self, function: Callable[..., Any], hint: ReturnHint) -> None:
        functools.update_wrapper(self, function, updated=())
        self.hint = hint

    def __call__(self, *args, **kwargs) -> Any:
        code = getattr(self.__wrapped__, "__code__", None)
        location = f'the function (File "{code.co_filename}", line {code.co_firstlineno})' if code is not None else "it"
        return check_result(self.__wrapped__(*args, **kwargs), self.hint, location)

    def with_sizes(self, sizes: dict[str, int]) -> "CheckedFunction":
        """The function with the values of the symbols in the hint."""
        return CheckedFunction(self.__wrapped__, self.hint.with_symbols(sizes.get))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CheckedFunction) and (self.__wrapped__, self.hint.text) == (
            other.__wrapped__,
            other.hint.text,
        )

    def __hash__(self) -> int:
        return hash((self.__wrapped__, self.hint.text))


def _check(value: Any, expected: data.Data | None, hint: ReturnHint, location: str) -> Any:
    if expected is None:
        return value
    shape = expected.shape if isinstance(expected, data.Array) else ()
    sizes = tuple(None if symbolic.issymbolic(size) else int(size) for size in shape)
    return ReturnCheck.create(hint, expected, location)(value, sizes)
