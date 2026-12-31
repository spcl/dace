# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
How safe changes are written and composed.

A safe change is a function that either changes the program and returns its result, or returns a
:class:`~dace.transformation.refusal.Refusal` and leaves the program as it was. There is no separate test of
applicability: the function checks its conditions as it goes. A function composes other safe changes by calling them
and passing a refusal on; whatever it had changed before is undone.
"""

import contextlib
import contextvars
import functools
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from dace import SDFG
from dace.sdfg.state import ControlFlowBlock
from dace.transformation.refusal import Refusal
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
                transaction.rollback()
            else:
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
        transaction.rollback()
    return result if isinstance(result, Refusal) else True
