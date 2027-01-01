# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Transactions on SDFGs: groups of changes that are kept as a whole or undone as a whole.
"""

from types import TracebackType
from typing import Any

from typing_extensions import Self

from dace import SDFG, journal, serialize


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
        Lists the objects that were reported as changed since the transaction began (or since its last rollback)
        by code that is not a safe change: everything that was not changed inside of a transaction that vouches
        for its changes.

        :return: The objects, in the order of their first such report.
        """
        return self.journal.unvouched()

    def rollback(self) -> None:
        """
        Returns the SDFG to the state it had when the transaction began. The transaction stays open.

        :raises RollbackError: If ``check_rollback`` is set and the SDFG differs from the one at the beginning.
        """
        self.journal.rollback()
        if self.check_rollback and serialize.dumps(self.root().to_json()) != self.serialized_at_beginning:
            raise RollbackError("The SDFG after the rollback differs from the SDFG at the beginning of the transaction")
