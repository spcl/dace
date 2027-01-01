# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Types of values that only the Python interpreter knows, as far as type hints define them.
"""

import copy
import typing
from collections.abc import Callable, Iterable
from typing import Any

from dace import data, dtypes


def return_hint(function: Callable[..., Any]) -> Any | None:
    """The type hint of the result of a function, or None."""
    try:
        return typing.get_type_hints(function).get("return")
    except (AttributeError, NameError, SyntaxError, TypeError):
        # Not a function, or the hints refer to names that are not defined
        return None


def item_hint(hint: Any) -> Any | None:
    """
    The type hint of the items that iterating over an object yields, or None.

    :param hint: The type of the object: a class, or a type hint such as ``Iterator[int]``.
    """
    origin, arguments = typing.get_origin(hint), typing.get_args(hint)
    if isinstance(origin, type) and issubclass(origin, Iterable) and arguments:
        is_uniform = origin is not tuple or arguments[1:] == (...,)
        return arguments[0] if is_uniform else None
    if not isinstance(hint, type):
        return None
    if not issubclass(hint, Iterable):  # Objects can also be iterated by position
        return return_hint(getattr(hint, "__getitem__", None))
    iterator = return_hint(hint.__iter__)
    return return_hint(getattr(hint, "__next__", None)) or (item_hint(iterator) if iterator is not hint else None)


def is_declaration(hint: Any) -> bool:
    """
    Whether a type hint of a local variable declares its type, i.e., is a DaCe type (``dace.float64``,
    ``dace.float64[20]``) or an object that defines a descriptor. Python ignores all other hints, such as ``int``, so
    that the value can have another type.
    """
    return isinstance(hint, (dtypes.typeclass, data.Data)) or hasattr(hint, "__descriptor__")


def hint_descriptor(hint: Any) -> data.Data | None:
    """
    The data descriptor of a value that a Python function returns, according to its type hint, or None if generated code
    cannot use the value. Any hint defines the type, such as ``float``, and Python checks the value when the function runs.
    """
    if hint is None:
        return None
    try:
        descriptor = data.create_datadescriptor(hint)
    except Exception:  # Any object may be a type hint
        return None
    if descriptor.dtype is None or isinstance(descriptor.dtype, (dtypes.pyobject, dtypes.callback)):
        return None
    return copy.deepcopy(descriptor)
