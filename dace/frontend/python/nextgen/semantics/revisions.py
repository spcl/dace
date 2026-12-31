# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Records changes of the program state. The results of analyses can be reused until something changes, and an attempt to
lower a statement that failed can be undone (see :meth:`~dace.frontend.python.nextgen.lowering.registry.Transaction`).
"""

import copy
import functools
from collections.abc import Callable
from typing import Any

from dace.sdfg.sdfg import NestedDict

#: Stands for a key or attribute that did not exist
_MISSING = object()


class Revision:
    """
    A number that increases with every change, and the changes themselves while there is a transaction.

    Every change is stored as a function that reverts it. The cost of a transaction thus depends on what it changes, and
    not on the size of the program.
    """

    def __init__(self):
        self.number = 0
        self._transactions = 0  #: The number of transactions that are active
        self._changes: list[Callable[[], None]] = []

    def begin(self) -> int:
        """Starts a transaction. Transactions can be nested. Returns a mark for :meth:`revert`."""
        self._transactions += 1
        return len(self._changes)

    def end(self) -> None:
        """Ends the innermost transaction and keeps its changes, which surrounding transactions can still revert."""
        self._transactions -= 1
        if not self._transactions:
            self._changes.clear()

    def revert(self, mark: int) -> None:
        """Reverts all changes since the given mark."""
        self.number += 1
        while len(self._changes) > mark:
            self._changes.pop()()

    def record(self, revert: Callable[[], None]) -> None:
        """Records a change that is about to happen."""
        self.number += 1
        if self._transactions:
            self._changes.append(revert)

    def record_attributes(self, value: Any, *names: str) -> None:
        """
        Records the attributes of an object that are about to change. Other objects than the program state, such as
        descriptors and nodes that exist already, must not be changed without it.
        """
        previous = [(name, copy.copy(getattr(value, name))) for name in names]

        def revert() -> None:
            for name, content in previous:
                setattr(value, name, content)

        self.record(revert)


def _recorded_key(kind: type[dict], method: Callable) -> Callable:
    """A method of a dictionary that changes one key, and also records the change."""

    @functools.wraps(method)
    def recorded(self, key, *args):
        previous = dict.get(self, key, _MISSING)
        if previous is _MISSING:
            self.revision.record(lambda: dict.pop(self, key, None))
        else:
            self.revision.record(lambda: dict.__setitem__(self, key, previous))
        return method(self, key, *args)

    return recorded


def _recorded(kind: type, method: Callable) -> Callable:
    """A method of a container that can change all of it, and also records the change."""

    @functools.wraps(method)
    def recorded(self, *args, **kwargs):
        content = kind(self)

        def revert() -> None:
            kind.clear(self)
            (kind.extend if kind is list else kind.update)(self, content)

        self.revision.record(revert)
        return method(self, *args, **kwargs)

    return recorded


def _observed(kind: type, name: str, doc: str, keyed: tuple[str, ...], others: tuple[str, ...]) -> type:
    """
    Creates a subclass of a container that records its changes, but not those within its elements.

    :param keyed: The methods that change the element with the key in their first argument.
    :param others: The other methods that change the container.
    """

    def __init__(self, revision: Revision, content: Any = ()) -> None:
        kind.__init__(self, content)
        self.revision = revision

    base = dict if issubclass(kind, dict) else kind
    methods = {each: _recorded_key(base, getattr(kind, each)) for each in keyed}
    methods.update({each: _recorded(base, getattr(kind, each)) for each in others})
    return type(name, (kind,), {"__doc__": doc, "__module__": __name__, "__init__": __init__, **methods})


_KEYED = ("__setitem__", "__delitem__", "pop", "setdefault")
_OTHERS = ("__ior__", "clear", "popitem", "update")

ObservedDict = _observed(dict, "ObservedDict", "A dictionary that records changes of its values.", _KEYED, _OTHERS)
ObservedNestedDict = _observed(
    NestedDict, "ObservedNestedDict", "The same as ObservedDict for a dictionary with dotted paths.", _KEYED, _OTHERS
)
ObservedSet = _observed(
    set,
    "ObservedSet",
    "A set that records changes.",
    (),
    ("add", "clear", "discard", "pop", "remove", "update", "__ior__"),
)
ObservedList = _observed(
    list,
    "ObservedList",
    "A list that records changes.",
    (),
    ("__delitem__", "__iadd__", "__setitem__", "append", "clear", "extend", "insert", "pop", "remove"),
)

_OBSERVED = {dict: ObservedDict, NestedDict: ObservedNestedDict, set: ObservedSet, list: ObservedList}


def observed(revision: Revision, value: Any) -> Any:
    """Returns a copy of a container that records its changes, or the unchanged value if it is something else."""
    kind = _OBSERVED.get(type(value))
    return value if kind is None else kind(revision, value)


class Observed:
    """
    An object that records changes of its attributes, and of the containers in them. The attribute ``revision`` must be
    set first.
    """

    #: Attributes that are not part of the program state, which transactions do not revert
    _unrecorded: frozenset[str] = frozenset()
    #: Containers that belong to someone else
    _shared: frozenset[str] = frozenset()

    def __setattr__(self, name: str, value: Any) -> None:
        if name != "revision" and name not in self._unrecorded:
            if name in self.__dict__:
                previous = self.__dict__[name]
                self.revision.record(lambda: object.__setattr__(self, name, previous))
            else:
                self.revision.number += 1
            if name not in self._shared:
                value = observed(self.revision, value)
        object.__setattr__(self, name, value)
