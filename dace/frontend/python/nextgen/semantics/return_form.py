# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The common form of all ``return`` statements of a function.

The results of a compiled program are containers that its caller allocates before the call. This requires that all
``return`` statements agree on the number of values, and on the type and shape of each of them. A value for which they do
not agree becomes a Python object, which can be anything.
"""

from dace.frontend.python.nextgen.semantics.revisions import Observed, Revision


class ReturnForm(Observed):
    """
    What is known about the results of a function. A result is only known to be a Python object after all ``return``
    statements were lowered, so lowering starts again with the same form if a result changes that was already stored.
    Transactions revert what discarded statements add.
    """

    def __init__(self, revision: Revision | None = None, whole: bool = False, objects: set[int] | None = None) -> None:
        """
        :param revision: Records the changes, so that transactions can revert them.
        """
        self.revision = revision or Revision()
        #: Whether the function returns one Python object, because the statements return a different number of values
        self.whole = whole
        #: The positions of results that are Python objects. The position is 0 if the function does not return a tuple.
        self.objects: set[int] = objects or set()
        #: The type (``"value"``, ``"tuple"`` or ``"list"``) and number of the values, or None before the first ``return``
        self.kind: tuple[str, int] | None = None
        #: The positions of results that an earlier ``return`` stored in an array
        self.stored: set[int] = set()
        #: Whether an earlier ``return`` stored its results differently, so that the function has to be lowered again
        self.changed = False

    def restarted(self, revision: Revision) -> "ReturnForm":
        """The form to start with when the function is lowered again, in a new context."""
        return ReturnForm(revision, self.whole, set(self.objects))

    def join_kind(self, kind: str, length: int) -> None:
        """Adds the type and number of values of a ``return`` statement."""
        if self.whole:
            return
        if self.kind is None:
            self.kind = kind, length
        elif self.kind != (kind, length):
            self.whole = self.changed = True

    def is_object(self, index: int) -> bool:
        """Whether a result is a Python object."""
        return self.whole or index in self.objects

    def widen(self, index: int) -> None:
        """Makes a result a Python object."""
        self.objects.add(index)
        self.changed |= index in self.stored
