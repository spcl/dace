# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
How safe changes are written and composed.

A safe change is a function that either changes the program and returns its result, or returns a
:class:`~dace.transformation.refusal.Refusal` and leaves the program as it was. There is no separate test of
applicability: the function checks its conditions as it goes. A function composes other safe changes by calling them
and passing a refusal on; whatever it had changed before is undone.
"""

import functools
from collections.abc import Callable
from typing import Any, TypeVar

from dace.transformation.refusal import Refusal
from dace.transformation.safe.transaction import Transaction

Function = TypeVar("Function", bound=Callable[..., Any])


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
        return result

    return wrapper


def would_apply(function: Callable[..., Any], *args: Any, **kwargs: Any) -> bool | Refusal:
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
