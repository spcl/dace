# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
How safe changes are written and composed.

A safe change is a function that either changes the program and returns its result, or returns a
:class:`~dace.transformation.refusal.Refusal` and leaves the program as it was. There is no separate test of
applicability: the function checks its conditions as it goes. A function composes other safe changes by calling them
and passing a refusal on; whatever it had changed before is undone.

Two decorators make a function all-or-nothing:

* :func:`atom` is for the safe changes of this package. The package vouches for what such a function changes.
* :func:`transactional` is for everything else: code that is written from safe changes, but may also change the
  program directly. :func:`checking_direct_changes` shows where it does.

A transformation or pass whose class says that it is ``certified`` must not change the program directly at all;
:func:`transactional_method` enforces that every time it is applied.
"""

import contextlib
import contextvars
import functools
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from dace import SDFG
from dace.sdfg.state import ControlFlowBlock
from dace.transformation.refusal import Refusal
from dace.transformation.safe import placement
from dace.transformation.safe.transaction import Transaction

Function = TypeVar("Function", bound=Callable[..., Any])

#: While intermediate validity is checked: the safe changes after which the SDFG was not valid, with the error.
invalid_intermediates: contextvars.ContextVar[list[tuple[str, Exception]] | None] = contextvars.ContextVar(
    "dace_invalid_intermediates", default=None
)


@contextlib.contextmanager
def checking_intermediate_validity() -> Iterator[list[tuple[str, Exception]]]:
    """
    Validates the SDFG after every safe change that is applied inside the ``with`` block, also after the changes that
    a composition applies on its way, and collects the cases in which the SDFG is not valid. Nothing is raised: a
    composition may pass through an SDFG that is not valid, and this shows where it does.

    The SDFG is found through the first argument of the change, which must be an SDFG or one of its blocks.

    :return: A list that receives the name of each change that left an SDFG that is not valid, with the error.
    """
    failures: list[tuple[str, Exception]] = []
    token = invalid_intermediates.set(failures)
    try:
        yield failures
    finally:
        invalid_intermediates.reset(token)


def validate_after(function: Callable[..., Any], arguments: tuple[Any, ...]) -> None:
    """
    Validates the SDFG that a safe change was applied to, if intermediate validity is being checked.

    :param function: The change.
    :param arguments: The positional arguments it was called with.
    """
    failures = invalid_intermediates.get()
    if failures is None or not arguments:
        return
    owner = arguments[0]
    if isinstance(owner, SDFG):
        sdfg = owner
    elif isinstance(owner, ControlFlowBlock):
        sdfg = owner.sdfg
    else:
        return
    while sdfg.parent_sdfg is not None:
        sdfg = sdfg.parent_sdfg
    try:
        sdfg.validate()
    except Exception as error:  # Validation of a broken graph does not always end in an ``InvalidSDFGError``
        failures.append((function.__name__, error))


#: While direct changes are checked: the code that changed a program outside of a safe change, with what it changed.
direct_changes: contextvars.ContextVar[list[tuple[str, Any]] | None] = contextvars.ContextVar(
    "dace_direct_changes", default=None
)

#: True while a direct change is an error and not only reported.
direct_changes_are_errors: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "dace_direct_changes_are_errors", default=False
)


class UncertifiedChangeError(RuntimeError):
    """
    Code that may only change a program through safe changes changed it directly.

    :param name: The name of the code.
    :param changed: The objects that it changed directly.
    """

    def __init__(self, name: str, changed: list[Any]) -> None:
        listed = ", ".join(f"{type(element).__name__} {element!r}"[:80] for element in changed[:5])
        more = "" if len(changed) <= 5 else f" and {len(changed) - 5} more"
        super().__init__(f"{name} changed the program outside of safe changes: {listed}{more}")
        self.name = name
        self.changed = changed


@contextlib.contextmanager
def checking_direct_changes(strict: bool = False) -> Iterator[list[tuple[str, Any]]]:
    """
    Collects the changes that transactional code makes to a program outside of safe changes, inside the ``with``
    block: direct calls of the methods of SDFGs, states, nodes and properties, instead of calls of safe changes.
    Code without such changes is as safe as the safe changes that it calls. Setting an attribute that is not part of
    what a program computes, such as a label, a schedule or an instrumentation, is not such a change.

    A change is listed for every transactional function around it that is not itself a safe change. A change that
    is not reported to the journal at all cannot be seen here; ``Transaction(check_rollback=True)`` finds those.

    :param strict: If True, the first function with a direct change raises :class:`UncertifiedChangeError`, and
                   its changes are undone.
    :return: A list that receives the name of the code and each object that it changed directly.
    """
    found: list[tuple[str, Any]] = []
    token = direct_changes.set(found)
    strict_token = direct_changes_are_errors.set(strict)
    try:
        yield found
    finally:
        direct_changes_are_errors.reset(strict_token)
        direct_changes.reset(token)


def report_direct_changes(name: str, transaction: Transaction, certified: bool = False) -> None:
    """
    Looks at what code changed outside of safe changes, when that is asked for or the code is certified not to.

    :param name: The name of the code, for the report.
    :param transaction: The transaction of the code, before it ends.
    :param certified: True if the code must not change the program directly.
    :raises UncertifiedChangeError: If the code changed the program directly and is certified, or direct changes
                                    are checked strictly.
    """
    found = direct_changes.get()
    if found is None and not certified:
        return
    changed = transaction.direct_changes()
    if not changed:
        return
    if found is not None:
        found.extend((name, element) for element in changed)
    if certified or direct_changes_are_errors.get():
        raise UncertifiedChangeError(name, changed)


def undo_for(refusal: Refusal, transaction: Transaction) -> Refusal:
    """
    Undoes what a function changed before it refused. If it changed anything, the refusal may refer to parts of the
    program that are undone with it: those are put into words first.

    :param refusal: The refusal of the function.
    :param transaction: The transaction of the function.
    :return: The refusal to hand on.
    """
    if transaction.journal.log:
        refusal = refusal.described()
    transaction.rollback()
    return refusal


def transactional(function: Function) -> Function:
    """
    Makes a function that changes a program all-or-nothing: if the function returns a refusal or raises an exception,
    everything it changed is undone.

    :param function: A function that changes a program and returns its result, or a refusal.
    :return: The function, wrapped in a transaction.
    """

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with Transaction() as transaction:
            result = function(*args, **kwargs)
            if isinstance(result, Refusal):
                result = undo_for(result, transaction)
            else:
                report_direct_changes(function.__qualname__, transaction)
                validate_after(function, args)
        return result

    return wrapper


def atom(function: Function) -> Function:
    """
    Makes a safe change of this package all-or-nothing, like :func:`transactional`, and vouches for what it changes:
    code that calls it has not changed the program directly.

    :param function: A safe change: a function that changes a program without changing what it computes, and
                     returns its result, or returns a refusal.
    :return: The function, wrapped in a transaction.
    """

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with Transaction(vouched=True) as transaction:
            result = function(*args, **kwargs)
            if isinstance(result, Refusal):
                result = undo_for(result, transaction)
            else:
                validate_after(function, args)
        return result

    return wrapper


def program_of(arguments: tuple[Any, ...]) -> SDFG | None:
    """
    Finds the SDFG that a change was applied to, through its first argument.

    :param arguments: The positional arguments of the change.
    :return: The SDFG, or None if the first argument is not an SDFG or one of its blocks.
    """
    if not arguments:
        return None
    owner = arguments[0]
    if isinstance(owner, SDFG):
        return owner
    if isinstance(owner, ControlFlowBlock):
        return owner.sdfg
    return None


def transactional_method(function: Function) -> Function:
    """
    Makes a method that changes a program all-or-nothing, like :func:`transactional`. If the class of the object
    sets ``certified``, the method may change the program through safe changes only, and the schedules and storage
    types that it sets itself must fit where they are used
    (:func:`~dace.transformation.safe.placement.placement_refusal`): if they do not, everything is undone and the
    method returns the reason as a refusal.

    :param function: A method that changes a program and returns its result, or a refusal.
    :return: The method, wrapped in a transaction.
    :raises UncertifiedChangeError: If the class is certified and the method changed the program directly. The
                                    changes are undone.
    """

    @functools.wraps(function)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with Transaction() as transaction:
            result = function(self, *args, **kwargs)
            if isinstance(result, Refusal):
                result = undo_for(result, transaction)
            else:
                certified = type(self).certified
                report_direct_changes(type(self).__name__, transaction, certified)
                sdfg = program_of(args)
                if certified and sdfg is not None:
                    misplaced = placement.placement_refusal(sdfg, transaction.placement_changes())
                    if misplaced is not None:
                        return undo_for(misplaced, transaction)
                validate_after(function, args)
        return result

    return wrapper


class RefusedError(ValueError):
    """
    A safe change was asked for by a caller that cannot take a refusal, and did not apply.

    :param refusal: The reason for which the change did not apply.
    """

    def __init__(self, refusal: Refusal) -> None:
        super().__init__(str(refusal))
        self.refusal = refusal


def apply_or_raise(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """
    Makes a safe change, and raises an exception if the change does not apply. For callers that have asked before
    whether it applies, such as the ``apply`` method of a transformation.

    :param function: A safe change.
    :param args: Its arguments.
    :param kwargs: Its keyword arguments.
    :return: The result of the change.
    :raises RefusedError: If the change returns a refusal.
    """
    result = function(*args, **kwargs)
    if isinstance(result, Refusal):
        raise RefusedError(result)
    return result


def can_be_applied(function: Callable[..., Any], *args: Any, **kwargs: Any) -> bool | Refusal:
    """
    Tells whether a safe change applies, without keeping the change: the change is made and then undone.

    :param function: A safe change.
    :param args: Its arguments.
    :param kwargs: Its keyword arguments.
    :return: True if the change applies, otherwise its refusal.
    """
    with Transaction() as transaction:
        result = function(*args, **kwargs)
        if isinstance(result, Refusal):
            return undo_for(result, transaction)
        transaction.rollback()
    return True
