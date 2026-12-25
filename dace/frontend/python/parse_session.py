# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
What the programs that are parsed for one outermost program share.

Programs can call each other many times and in many levels. Without a shared session, each level would resolve the
closures of all programs below it again, and each call would parse the called program again.
"""

import contextlib
from collections.abc import Callable, Hashable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from dace.config import Config
from dace.frontend.python.common import SDFGClosure
from dace.sdfg.copying import StoredSDFG

if TYPE_CHECKING:
    from dace.frontend.python.cached_program import ProgramCacheKey
    from dace.frontend.python.parser import DaceProgram


@dataclass
class _ResolvedClosure:
    """A closure with what decides whether it is valid for another call."""

    closure: SDFGClosure
    functions: frozenset[int]  #: The ``id`` of each function in the call tree
    depth: int  #: The number of levels in the call tree
    arguments: Any  #: The constant arguments, whose ``id`` is part of the key


@dataclass
class ParseSession:
    """The programs and closures of one outermost program."""

    programs: "dict[DaceProgram, dict[ProgramCacheKey, StoredSDFG]]" = field(default_factory=dict)
    _closures: dict[Hashable, _ResolvedClosure] = field(default_factory=dict)

    def resolve_closure(
        self,
        program: "DaceProgram",
        constant_args: dict[int | str, Any] | None,
        given_args: set[str] | None,
        parent_closure: SDFGClosure,
        resolve: Callable[[], SDFGClosure],
    ) -> SDFGClosure:
        """
        Returns the closure of a program for the given arguments, which is only resolved once.

        :param program: The program.
        :param constant_args: The compile-time arguments of the call, by position or name.
        :param given_args: The names of the arguments that the call specifies.
        :param parent_closure: The closure of the caller. Whether its functions are called again decides whether an
                               existing closure is valid.
        :param resolve: Resolves the closure.
        :return: The closure, which must not be modified.
        """
        key = (program, id(program.methodobj), _value_key(constant_args or {}), frozenset(given_args or ()))
        existing = self._closures.get(key)
        if existing is not None:
            levels = len(parent_closure.callstack) + existing.depth
            if existing.functions.isdisjoint(parent_closure.callstack) and levels <= Config.get(
                "frontend", "implicit_recursion_depth"
            ):
                return existing.closure
        closure = resolve()
        if not closure.depends_on_callers:
            functions, depth = _call_tree(closure)
            self._closures[key] = _ResolvedClosure(closure, functions, depth, constant_args)
        return closure


def _call_tree(closure: SDFGClosure) -> tuple[frozenset[int], int]:
    """The functions in the call tree of a nested closure, and its number of levels."""
    functions, depth = set(closure.callstack[-1:]), 0
    for _, child in closure.nested_closures:
        child_functions, child_depth = _call_tree(child)
        functions |= child_functions
        depth = max(depth, child_depth)
    return frozenset(functions), depth + 1


def _value_key(value: Any) -> Hashable:
    """Identifies a compile-time value: basic types and containers by value, other objects by identity."""
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return type(value), repr(value)  # ``0.0 == -0.0``, and NaN is not equal to itself
    if type(value) in (tuple, list):
        return type(value), tuple(_value_key(each) for each in value)
    if type(value) is dict:
        return dict, tuple((_value_key(name), _value_key(each)) for name, each in value.items())
    return type(value), id(value)


_SESSION: ContextVar[ParseSession | None] = ContextVar("parse_session", default=None)


def current_session() -> ParseSession | None:
    """The session of the outermost program that is being parsed with the next-generation frontend, if any."""
    return _SESSION.get()


@contextlib.contextmanager
def parse_session() -> Iterator[ParseSession]:
    """Starts a session for an outermost program."""
    session = ParseSession()
    token = _SESSION.set(session)
    try:
        yield session
    finally:
        _SESSION.reset(token)
