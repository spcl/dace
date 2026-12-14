# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Insertion-ordered set with membership ``==``; main's direct ``ordered_set.OrderedSet`` users stay order-sensitive."""

from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Any, TypeVar

from ordered_set import OrderedSet as SequenceOrderedSet

T = TypeVar("T")
U = TypeVar("U")


class OrderedSet(SequenceOrderedSet[T]):
    """Iterates in insertion order, ``==`` compares membership with sets and order with lists."""

    def __init__(self, initial: Iterable[T] | None = None) -> None:
        super().__init__(initial)  # type: ignore[arg-type]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SequenceOrderedSet):
            return len(self) == len(other) and all(item in self for item in other)
        return super().__eq__(other)

    if TYPE_CHECKING:

        def __or__(self, other: AbstractSet[U]) -> "OrderedSet[T | U]": ...

        def __sub__(self, other: AbstractSet[Any]) -> "OrderedSet[T]": ...

        def __xor__(self, other: AbstractSet[U]) -> "OrderedSet[T | U]": ...

        def __and__(self, other: Iterable[Any]) -> "OrderedSet[T]": ...

        def copy(self) -> "OrderedSet[T]": ...

        def union(self, *sets: Iterable[U]) -> "OrderedSet[T | U]": ...

        def intersection(self, *sets: Iterable[Any]) -> "OrderedSet[T]": ...

        def difference(self, *sets: Iterable[Any]) -> "OrderedSet[T]": ...
