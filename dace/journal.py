# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
An undo journal for changes to SDFGs.

While a journal is open, the methods of DaCe that change a program report what they change, and
:meth:`Journal.rollback` undoes the reported changes in reverse order. There are two kinds of report:

* :func:`touch` records the state of an object before it changes: its attributes and, for a dictionary, list or set,
  its items. The record is shallow, so it costs as much as the object has attributes or items, whatever their size.
  A value that is changed in place has to be reported itself; assigning a new value to a property needs no report by
  the caller, because the property reports its owner.
* :func:`added`, :func:`removing` and :func:`appended` record one change to a collection. The graph classes use them
  for the collections of all nodes and all edges, which are too large to copy for every change.

This module imports nothing from DaCe, so that every module of DaCe can report to it.
"""

import contextvars
import threading
from collections import OrderedDict
from typing import Any

#: The number of journals that are open, in all threads together. Code that changes a program reads this first,
#: because it costs less than a look at the context variable: ``if journal.open_journals: journal.touch(element)``.
open_journals: int = 0

open_journals_lock = threading.Lock()

# The kinds of entries in the log of a journal
STATE = 0  # (STATE, object, attributes or None, items or None)
ADDED = 1  # (ADDED, dictionary, key)
REMOVED = 2  # (REMOVED, dictionary, key, value)
ORDER = 3  # (ORDER, dictionary, keys in order)
APPENDED = 4  # (APPENDED, list)
AGAIN = 5  # (AGAIN, object, attributes or None, items or None): the state at a report after a vouched journal's


class Journal:
    """
    A log of the changes to mutable objects, from which the changes can be undone.

    A journal that is opened while another one is open in the same context becomes its child: rolling the child back
    returns to the moment at which the child was opened, and closing it hands its log to the parent.
    """

    __slots__ = (
        "log",
        "recorded",
        "ordered",
        "parent",
        "token",
        "vouched",
        "vouched_spans",
        "vouched_objects",
    )

    def __init__(self, vouched: bool = False) -> None:
        #: The reported changes, oldest first. An entry holds the objects it refers to, which keeps them alive and
        #: their identities unique.
        self.log: list[tuple[Any, ...]] = []
        #: The identities of the objects whose state is in the log.
        self.recorded: set[int] = set()
        #: The identities of the dictionaries whose order of keys is in the log.
        self.ordered: set[int] = set()
        self.parent: Journal | None = None
        self.token: contextvars.Token | None = None
        #: True if the code that opened the journal vouches for every change that is reported while it is open.
        self.vouched = vouched
        #: The parts of the log (first index, index after the last) that vouched journals handed over when they
        #: closed, in the order of the log.
        self.vouched_spans: list[tuple[int, int]] = []
        #: The identities of the objects whose latest record is one of a vouched journal.
        self.vouched_objects: set[int] = set()

    def touch(self, element: Any) -> None:
        """
        Records the state of an object that is about to change, unless this journal already recorded it.

        The record consists of the attributes of the object and, for a dictionary, list or set, of its items.

        :param element: The object that is about to change.
        """
        key = id(element)
        if key in self.recorded:
            if self.vouched_objects and key in self.vouched_objects:
                # The object changes again outside of the vouched journal: what it is now tells the two apart
                self.vouched_objects.discard(key)
                self.log.append((AGAIN, element, *snapshot(element)))
            return
        attributes, items = snapshot(element)
        if items is None and attributes is None:
            raise TypeError(f"An object of type {type(element).__name__} has no state that a journal can record")
        self.recorded.add(key)
        self.log.append((STATE, element, attributes, items))

    def added(self, container: dict, key: Any) -> None:
        """
        Records that a key was added at the end of a dictionary.

        :param container: The dictionary.
        :param key: The key that it did not have before.
        """
        self.log.append((ADDED, container, key))

    def removing(self, container: dict, key: Any) -> None:
        """
        Records that a key is about to be removed from a dictionary. The first report for a dictionary also records
        the order of its keys, because a key that is put back goes to the end.

        Does nothing if the dictionary does not have the key, so that the removal itself fails as it would have.

        :param container: The dictionary.
        :param key: The key that is about to be removed.
        """
        if key not in container:
            return
        if id(container) not in self.ordered:
            self.ordered.add(id(container))
            self.log.append((ORDER, container, list(container)))
        self.log.append((REMOVED, container, key, container[key]))

    def appended(self, container: list) -> None:
        """
        Records that an item was appended to a list.

        :param container: The list.
        """
        self.log.append((APPENDED, container))

    def has_record_of(self, element: Any) -> bool:
        """
        Tells whether this journal recorded the state of an object.

        :param element: The object in question.
        :return: True if the object was reported with :meth:`touch`.
        """
        return id(element) in self.recorded

    def unvouched(self) -> list[tuple[Any, tuple[Any, Any] | None, tuple[Any, Any] | None]]:
        """
        Lists what was reported as changed outside of vouched journals, since this journal was opened or last
        rolled back.

        :return: One entry for every stretch of time in which an object was reported outside of vouched journals:
                 the object, its state (attributes, items) when the stretch began, and its state when a vouched
                 journal recorded it next or, if none did, its state now. For a collection that gained or lost an
                 item, the two states are None.
        """
        result: list[tuple[Any, tuple[Any, Any] | None, tuple[Any, Any] | None]] = []
        began: dict[int, tuple[Any, tuple[Any, Any]]] = {}
        spans = iter(self.vouched_spans)
        span = next(spans, None)
        for index, entry in enumerate(self.log):
            while span is not None and index >= span[1]:
                span = next(spans, None)
            in_vouched_span = span is not None and span[0] <= index
            if entry[0] == STATE or entry[0] == AGAIN:
                key = id(entry[1])
                if in_vouched_span:
                    if key in began:
                        element, state_before = began.pop(key)
                        result.append((element, state_before, (entry[2], entry[3])))
                elif key not in began:
                    began[key] = (entry[1], (entry[2], entry[3]))
            elif not in_vouched_span:
                result.append((entry[1], None, None))
        for element, state_before in began.values():
            result.append((element, state_before, snapshot(element)))
        return result

    def touched(self) -> list[Any]:
        """
        Lists the objects whose state this journal recorded, in the order of their first report. These are the
        objects that may have changed since the journal was opened, apart from the collections of nodes and edges.

        :return: The reported objects.
        """
        return [entry[1] for entry in self.log if entry[0] == STATE]

    def rollback(self) -> None:
        """
        Undoes every reported change, the latest first, and empties the log.

        The objects keep their identity: attributes and items are put back into the objects that were reported. The
        iteration order of dictionaries and lists is restored; that of sets is not defined and may differ.
        """
        # Putting things back can run methods that report changes; those reports must not reach any journal
        suspended = active_journal.set(None)
        try:
            for entry in reversed(self.log):
                kind = entry[0]
                if kind == STATE:
                    restore_state(entry[1], entry[2], entry[3])
                elif kind == ADDED:
                    del entry[1][entry[2]]
                elif kind == REMOVED:
                    entry[1][entry[2]] = entry[3]
                elif kind == ORDER:
                    restore_order(entry[1], entry[2])
                elif kind == AGAIN:
                    # The first record of the object, earlier in the log, holds the state to return to
                    continue
                else:
                    entry[1].pop()
        finally:
            active_journal.reset(suspended)
        self.log.clear()
        self.recorded.clear()
        self.ordered.clear()
        self.vouched_spans.clear()
        self.vouched_objects.clear()

    def open(self) -> None:
        """Makes this journal the one that receives the reports of the current context."""
        global open_journals
        if self.token is not None:
            raise RuntimeError("The journal is already open")
        self.parent = active_journal.get()
        self.token = active_journal.set(self)
        with open_journals_lock:
            open_journals += 1

    def close(self) -> None:
        """
        Stops receiving reports. What remains in the log goes to the end of the log of the parent journal, where it
        belongs in time.
        """
        global open_journals
        if self.token is None:
            raise RuntimeError("The journal is not open")
        if active_journal.get() is not self:
            raise RuntimeError("A journal that was opened after this one is still open")
        active_journal.reset(self.token)
        self.token = None
        with open_journals_lock:
            open_journals -= 1
        if self.parent is not None:
            # An object that only this journal recorded did not change in the parent before, so the record also
            # holds for the parent. The same goes for the order of keys.
            # What a vouched journal recorded is vouched for in the parent; another journal passes on what the
            # vouched journals below it recorded.
            first = len(self.parent.log)
            if self.vouched:
                self.parent.vouched_spans.append((first, first + len(self.log)))
                self.parent.vouched_objects |= self.recorded
            else:
                self.parent.vouched_spans.extend((first + begin, first + end) for begin, end in self.vouched_spans)
                self.parent.vouched_objects -= self.recorded - self.vouched_objects
                self.parent.vouched_objects |= self.vouched_objects
            self.parent.log.extend(self.log)
            self.parent.recorded |= self.recorded
            self.parent.ordered |= self.ordered
        self.log.clear()
        self.recorded.clear()
        self.ordered.clear()
        self.vouched_spans.clear()
        self.vouched_objects.clear()
        self.parent = None


def snapshot(element: Any) -> tuple[dict[str, Any] | None, Any]:
    """
    Copies the state of an object: its attributes and, for a dictionary, list or set, its items.

    :param element: The object.
    :return: The attributes, or None if the object has none, and the items, or None if it is not a collection.
    """
    if isinstance(element, dict):
        # A plain dictionary keeps the order of the items, and copying into one is the fastest way to record them
        items = dict(element)
    elif isinstance(element, list):
        items = list(element)
    elif isinstance(element, set):
        items = set(element)
    else:
        items = None
    try:
        attributes = dict(vars(element))
    except TypeError:
        attributes = None
    return attributes, items


def restore_state(element: Any, attributes: dict[str, Any] | None, items: Any) -> None:
    """
    Puts recorded attributes and items back into an object.

    :param element: The object.
    :param attributes: Its attributes at the time of the record, or None if the object has no attributes.
    :param items: Its items at the time of the record, if the object is a dictionary, list or set; otherwise None.
    """
    if attributes is not None:
        current = vars(element)
        current.clear()
        current.update(attributes)
    if items is None:
        return
    if isinstance(element, list):
        element[:] = items
    else:
        element.clear()
        element.update(items)


def restore_order(container: dict, keys: list[Any]) -> None:
    """
    Puts the keys of a dictionary into a recorded order.

    :param container: The dictionary, which has exactly the recorded keys.
    :param keys: The keys in the order to restore.
    """
    if isinstance(container, OrderedDict):
        for key in keys:
            container.move_to_end(key)
    else:
        items = {key: container[key] for key in keys}
        container.clear()
        container.update(items)


#: The journal that receives the reports of the current context (thread or task), if one is open.
active_journal: contextvars.ContextVar[Journal | None] = contextvars.ContextVar("dace_active_journal", default=None)


def touch(*elements: Any) -> None:
    """
    Reports objects that are about to change to the journal of the current context. Does nothing if none is open.

    :param elements: The objects that are about to change. ``None`` is skipped, so that an optional cache can be
                     reported without a test.
    """
    journal = active_journal.get()
    if journal is None:
        return
    for element in elements:
        if element is not None:
            journal.touch(element)


def added(container: dict | None, key: Any) -> None:
    """
    Reports to the journal of the current context that a key was added at the end of a dictionary.

    :param container: The dictionary, or None for an optional cache that does not exist.
    :param key: The key that the dictionary did not have before.
    """
    journal = active_journal.get()
    if journal is not None and container is not None:
        journal.added(container, key)


def removing(container: dict, key: Any) -> None:
    """
    Reports to the journal of the current context that a key is about to be removed from a dictionary.

    :param container: The dictionary.
    :param key: The key that is about to be removed.
    """
    journal = active_journal.get()
    if journal is not None:
        journal.removing(container, key)


def appended(container: list | None) -> None:
    """
    Reports to the journal of the current context that an item was appended to a list.

    :param container: The list, or None for an optional cache that does not exist.
    """
    journal = active_journal.get()
    if journal is not None and container is not None:
        journal.appended(container)
