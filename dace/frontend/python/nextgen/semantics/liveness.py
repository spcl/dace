# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds the names whose value the program can still use after each canonical statement.

A name that is never read again does not keep an array alive, so that ``A = A + 1`` can reuse the memory of ``A`` although
a view of it (``b = A[1:3]``) still has a name. The result is stored in attributes of the statements, which lowering
passes on when it copies or moves them:

- ``live_after``: the names that are live after the statement, before the next one runs.
- ``live_in_next_iteration``: for loops, the names whose value an iteration takes from the previous one.
- ``followed_by``: for loops, the statements that can run after it.

Statements that lowering creates do not have these attributes. All names are considered live after them.
"""

import ast
from collections.abc import Iterator
from contextlib import contextmanager

from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.semantics.revisions import Revision, observed

_NOTHING: frozenset[str] = frozenset()


def annotate_liveness(body: list[ast.stmt]) -> frozenset[str]:
    """
    Sets the attributes of all statements.

    :param body: The canonical statements of a function.
    :return: All names that occur in the function.
    """
    analysis = _Liveness()
    analysis.annotate(body, _NOTHING, _NOTHING, _NOTHING)
    _annotate_loops(body, [])
    return frozenset(analysis.names)


def _annotate_loops(body: list[ast.stmt], following: list[ast.stmt]) -> None:
    """Sets the ``followed_by`` attribute of all loops in a list of statements."""
    for i, statement in enumerate(body):
        nested = [*(getattr(statement, "body", None) or ()), *(getattr(statement, "orelse", None) or ())]
        if not nested:
            continue
        after = [*body[i + 1 :], *following]
        if isinstance(statement, (ast.For, ast.While)):
            statement.followed_by = (*statement.orelse, *after)  # Not a list, whose statements would be copied as well
            _annotate_loops(statement.body, [statement, *after])
            _annotate_loops(statement.orelse, after)
        else:
            _annotate_loops(statement.body, after)
            _annotate_loops(getattr(statement, "orelse", None) or [], after)


def live_after(statement: ast.stmt) -> frozenset[str] | None:
    """The names that are live after a statement, or None if this is not known."""
    return getattr(statement, "live_after", None)


def live_in_next_iteration(loop: ast.stmt) -> frozenset[str] | None:
    """The names whose value an iteration of a loop takes from the previous one, or None if this is not known."""
    return getattr(loop, "live_in_next_iteration", None)


def inherit_liveness(new: ast.stmt, old: ast.stmt) -> ast.stmt:
    """Declares that a statement replaces another one, and returns it."""
    for name in ("live_after", "live_in_next_iteration", "followed_by"):
        if hasattr(old, name):
            setattr(new, name, getattr(old, name))
    return new


class LiveNames:
    """The names whose value the current function can still use, during its lowering."""

    def __init__(self, known: frozenset[str] | None = None, revision: Revision | None = None) -> None:
        """
        :param known: The names in the function, or None if its statements have no attributes.
        :param revision: Records the changes, as discarded code frees the names of its temporary containers.
        """
        self.known = known
        self._current: frozenset[str] | None = None  #: None if all names are live
        self._statement = 0  #: The number of statements so far that have attributes
        self._temporary: dict[str, int] = observed(revision or Revision(), {})

    @contextmanager
    def during(self, statement: ast.stmt) -> Iterator[None]:
        """Lowers a statement. While it runs, the names that are live after it are live."""
        previous = self._current
        self._current = live_after(statement)
        if self._current is not None:
            self._statement += 1
        try:
            yield
        finally:
            self._current = previous

    def add_temporary(self, name: str) -> None:
        """Declares that only the current statement uses a name that does not occur in the function."""
        self._temporary[name] = self._statement

    def current(self) -> frozenset[str] | None:
        """The names that are live after the current statement, or None if this is not known."""
        return self._current if self.known is not None else None

    def contains(self, name: str, live: frozenset[str] | None) -> bool:
        """
        Whether a name is live.

        :param name: The name, which lowering may have created.
        :param live: The live names of the function, or None if they are not known.
        """
        if live is None or self.known is None or name in live:
            return True
        if name in self.known:
            return False
        return self._temporary.get(name, self._statement) == self._statement


class _Liveness:
    """
    Computes for each statement the names that it reads before it assigns them, and those that it always assigns. These
    sets do not depend on the code around the statement, so that nested loops do not need a fixed-point iteration.
    """

    def __init__(self) -> None:
        self.names: set[str] = set()
        self._effects: dict[int, tuple[frozenset[str], frozenset[str]]] = {}

    def annotate(
        self,
        body: list[ast.stmt],
        live: frozenset[str],
        after_loop: frozenset[str],
        next_iteration: frozenset[str],
    ) -> frozenset[str]:
        """
        Sets the attributes of statements that run in this order.

        :param live: The names that are live after the last one.
        :param after_loop: The names that are live after the surrounding loop.
        :param next_iteration: The names that are live at the end of an iteration of the surrounding loop.
        :return: The names that are live before the first statement.
        """
        for statement in reversed(body):
            statement.live_after = live
            if isinstance(statement, (ast.For, ast.While)):
                read, assigned = self._effects_of_loop_body(statement)
                assigned = _NOTHING if _leaves_iteration(statement.body) else assigned
                statement.live_in_next_iteration = read | (live - assigned)
                self.annotate(statement.body, read | live, live, read | live)
                self.annotate(statement.orelse, live, after_loop, next_iteration)
            elif isinstance(statement, cpa.OpaqueStmt) and statement.native is not None:
                results = {statement.native.name, statement.native.item}
                self.annotate(statement.native.statements, live | results, _NOTHING, _NOTHING)
            if isinstance(statement, ast.If):
                before = [
                    self.annotate(branch, live, after_loop, next_iteration)
                    for branch in (statement.body, statement.orelse)
                ]
                updated = self._flow(statement.test).reads | before[0] | before[1]
            elif isinstance(statement, cpa.NamedRegionStmt):
                updated = self.annotate(statement.body, live, after_loop, next_iteration)
            elif isinstance(statement, ast.Break):
                updated = after_loop
            elif isinstance(statement, ast.Continue):
                updated = next_iteration
            else:
                read, assigned = self._effects_of(statement)
                updated = read if isinstance(statement, ast.Return) else read | (live - assigned)
            live = live if updated == live else frozenset(updated)  # Most statements can share a set
        return live

    def _effects_of(self, statement: ast.stmt) -> tuple[frozenset[str], frozenset[str]]:
        """The names that a statement reads before it assigns them, and the names that it always assigns."""
        result = self._effects.get(id(statement))
        if result is None:
            result = self._effects[id(statement)] = self._compute_effects(statement)
        return result

    def _compute_effects(self, statement: ast.stmt) -> tuple[frozenset[str], frozenset[str]]:
        if isinstance(statement, ast.If):
            test = self._flow(statement.test).reads
            first, assigned = self._effects_of_body(statement.body)
            second, others = self._effects_of_body(statement.orelse)
            return test | first | second, assigned & others
        if isinstance(statement, (ast.For, ast.While)):
            read = self._effects_of_loop_body(statement)[0] | self._effects_of_body(statement.orelse)[0]
            if isinstance(statement, ast.For):
                read |= self._flow(statement.iter).reads
            return read, _NOTHING
        if isinstance(statement, cpa.NamedRegionStmt):
            return self._effects_of_body(statement.body)
        flow = self._flow(statement)
        if isinstance(statement, (ast.Assign, ast.Delete)):
            return frozenset(flow.reads), frozenset(flow.bound - flow.reads)
        return frozenset(flow.reads | flow.modified), _NOTHING

    def _effects_of_loop_body(self, loop: ast.For | ast.While) -> tuple[frozenset[str], frozenset[str]]:
        """The effects of one iteration of a loop."""
        read, assigned = self._effects_of_body(loop.body)
        if isinstance(loop, ast.For):
            flow = self._flow(loop.target)
            return (read - flow.bound) | flow.reads, assigned | flow.bound
        return read | self._flow(loop.test).reads, assigned

    def _effects_of_body(self, body: list[ast.stmt]) -> tuple[frozenset[str], frozenset[str]]:
        read: set[str] = set()
        assigned: set[str] = set()
        for statement in body:
            reads, assigns = self._effects_of(statement)
            read |= reads - assigned
            assigned |= assigns
        return frozenset(read), frozenset(assigned)

    def _flow(self, node: ast.AST):
        flow = name_flow(node)
        self.names |= flow.reads | flow.writes
        return flow


def _leaves_iteration(body: list[ast.stmt]) -> bool:
    """Whether an iteration of a loop can end before all of its statements ran."""
    for statement in body:
        if isinstance(statement, (ast.Break, ast.Continue)):
            return True
        if isinstance(statement, (ast.For, ast.While)):
            continue  # Its own ``break`` does not leave this loop
        if _leaves_iteration([*getattr(statement, "body", ()), *getattr(statement, "orelse", ())]):
            return True
    return False
