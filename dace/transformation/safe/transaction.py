# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Transactions on SDFGs: groups of changes that are kept as a whole or undone as a whole.
"""

from types import TracebackType
from typing import Any

from typing_extensions import Self

from dace import SDFG, journal, serialize
from dace.sdfg import nodes

#: The attributes of nodes and scopes that say how a program is named and run, not what it computes.
FREE_ATTRIBUTES = frozenset({"_label", "_schedule"})

#: Stands for an attribute that an object does not have.
MISSING = object()


def same_items(before: Any, after: Any) -> bool:
    """
    Tells whether a collection holds the same objects as before.

    :param before: The items of a dictionary, list or set at one time.
    :param after: Its items at a later time.
    :return: True if no item was added, removed or replaced.
    """
    if len(before) != len(after):
        return False
    if isinstance(before, dict):
        return all(key in after and after[key] is value for key, value in before.items())
    if isinstance(before, list):
        return all(one is other for one, other in zip(before, after))
    return before == after


def changes_computation(element: Any, before: tuple[Any, Any] | None, after: tuple[Any, Any] | None) -> bool:
    """
    Tells whether the difference between two states of an object can matter for what a program computes.

    :param element: The object.
    :param before: Its attributes and items at one time, or None for a collection that gained or lost an item.
    :param after: Its attributes and items at a later time.
    :return: False if nothing differs, or if the object is a node or scope of which only the label and the
             schedule differ.
    """
    if before is None or after is None:
        return True
    (attributes_before, items_before), (attributes_after, items_after) = before, after
    if items_before is not None and not same_items(items_before, items_after):
        return True
    if attributes_before is None or attributes_after is None:
        return False
    differing = {
        name
        for name in attributes_before.keys() | attributes_after.keys()
        if attributes_before.get(name, MISSING) is not attributes_after.get(name, MISSING)
    }
    if isinstance(element, (nodes.Node, nodes.Map, nodes.Consume)):
        differing -= FREE_ATTRIBUTES
    return bool(differing)


class RollbackError(Exception):
    """A transaction was rolled back, and the program is not what it was when the transaction began."""


class Transaction:
    """
    A group of changes to an SDFG that is either kept as a whole or undone as a whole.

    Used as a context manager::

        with Transaction(sdfg) as transaction:
            ...  # change the SDFG
            if something_does_not_fit:
                transaction.rollback()

    The changes are kept when the block ends, unless :meth:`rollback` was called or the block ends with an exception;
    in both cases the SDFG is returned to the state it had when the block began. A transaction that begins inside
    another one can be rolled back on its own.

    The methods of SDFGs, states, control flow regions, nodes and properties report what they change. A value that is
    changed in place (an item of a dictionary or list that a property holds, for example) must be reported with
    :meth:`touch` before the change.

    :param sdfg: The SDFG to change. Only ``check_rollback`` needs it.
    :param check_rollback: If True, a rollback compares the serialized SDFG with the one at the beginning, and raises
                           :class:`RollbackError` if they differ: some change was not reported. This serializes the
                           whole SDFG twice and is meant for tests and for debugging.
    :param vouched: True if the code in the block is a safe change. :meth:`direct_changes` of the transactions
                    around this one then leaves out what the block changes.
    """

    def __init__(self, sdfg: SDFG | None = None, check_rollback: bool = False, vouched: bool = False) -> None:
        if check_rollback and sdfg is None:
            raise ValueError("A transaction needs the SDFG to check a rollback")
        self.sdfg = sdfg
        self.check_rollback = check_rollback
        self.journal = journal.Journal(vouched)
        self.serialized_at_beginning: str | None = None

    def root(self) -> SDFG:
        """
        Finds the outermost SDFG that contains the SDFG of this transaction.

        :return: The top-level SDFG.
        """
        root = self.sdfg
        while root.parent_sdfg is not None:
            root = root.parent_sdfg
        return root

    def __enter__(self) -> Self:
        if self.check_rollback:
            self.serialized_at_beginning = serialize.dumps(self.root().to_json())
        self.journal.open()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        try:
            if exception_type is not None:
                self.rollback()
        finally:
            self.journal.close()
        return False

    def touch(self, *elements: Any) -> None:
        """
        Reports objects that are about to be changed in place, so that a rollback can restore them.

        :param elements: The objects that are about to change.
        """
        for element in elements:
            self.journal.touch(element)

    def touched(self) -> list[Any]:
        """
        Lists the objects that were reported as changed since the transaction began (or since its last rollback), in
        the order of their first report. Functions that replace names report every node, memlet, descriptor, block
        and interstate edge in which they replace something, so this is also the record of what a replacement
        reached.

        :return: The reported objects.
        """
        return self.journal.touched()

    def direct_changes(self) -> list[Any]:
        """
        Lists the objects that were changed since the transaction began (or since its last rollback) by code that
        is not a safe change: everything that was not changed inside of a transaction that vouches for its
        changes. The labels and the schedules of nodes and scopes do not count: they are not part of what a program
        computes, and may be set directly.

        :return: The objects, each once, in the order of their first such change.
        """
        changed: dict[int, Any] = {}
        for element, before, after in self.journal.unvouched():
            if changes_computation(element, before, after):
                changed.setdefault(id(element), element)
        return list(changed.values())

    def rollback(self) -> None:
        """
        Returns the SDFG to the state it had when the transaction began. The transaction stays open.

        :raises RollbackError: If ``check_rollback`` is set and the SDFG differs from the one at the beginning.
        """
        self.journal.rollback()
        if self.check_rollback and serialize.dumps(self.root().to_json()) != self.serialized_at_beginning:
            raise RollbackError("The SDFG after the rollback differs from the SDFG at the beginning of the transaction")
