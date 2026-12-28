# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Registry of lowering rules, and the function that applies them to statements.

Each type of statement in the Canonical Python AST has exactly one :class:`LoweringRule`. Canonicalization supports all
programs, so a missing rule is a bug in the frontend and not a user error.
"""

import ast
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from dace.frontend.python.nextgen import provenance
from dace.frontend.python.nextgen.common import CanonicalViolationError, UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.emitter import Checkpoint, TreeEmitter
from dace.frontend.python.nextgen.semantics.context import ProgramContext
from dace.frontend.python.nextgen.semantics.inference import InferenceService
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: A lowering rule takes (statement, state) and emits schedule tree nodes.
LoweringRule = Callable[[ast.stmt, "LoweringState"], None]

_RULES: dict[type[ast.stmt], LoweringRule] = {}


@dataclass
class RecordedCall:
    """A call that results in an SDFG, which was not created."""

    callee: Any
    arguments: tuple[Any, ...]  #: The types or values of the arguments
    keywords: dict[str, Any]
    convert: Callable[[], Any]  #: Creates the SDFG


class LoweringState:
    """The state that lowering rules use: the context, type inference, and the emitter."""

    def __init__(self, context: ProgramContext, emitter: TreeEmitter):
        self.context = context
        self.emitter = emitter
        self.inference = InferenceService(context)
        #: Optional progress bar (dace.cli.progress.OptionalProgressBar), which advances with each lowered statement
        self.progress = None
        #: The symbol that was defined from each scalar expression in a range. Reusing it gives both sides of
        #: ``O[0:n] = A[0:n] + 1.0`` the same size (see :meth:`reusable_index_symbol`).
        self.index_symbols: dict[str, str] = {}
        #: For each :attr:`index_symbols` entry, the scope, the position after the definition, and the names that it
        #: reads
        self.index_symbol_sites: dict[str, tuple[Any, int, frozenset[str]]] = {}
        #: The containers that store index expressions of the current statement, so that each is only computed once
        self.index_arrays: dict[str, str] = {}
        #: Names that refer to a symbol instead of a scalar in the current statement, and their previous meaning. Later
        #: statements must read the scalar, as a called function can change it.
        self.promoted_scalars: list[tuple[str, Any]] = []
        #: For each loop around the current statement, the points at which an iteration ends
        #: (``mechanisms.loop_carried.LoopExit``).
        self.loop_exits: list[list[Any]] = []
        #: If not None, calls that result in an SDFG are added to this list instead of creating the SDFG
        self.recorded_calls: list[RecordedCall] | None = None

    def lower_body(self, body) -> None:
        """Lower a list of canonical statements into the current scope."""
        nonnegative_expressions = self.context.nonnegative_expressions
        try:
            for statement in body:
                lower_statement(statement, self)
                nodes = self.emitter.current_scope.children
                if nodes and isinstance(nodes[-1], (tn.ReturnNode, tn.BreakNode, tn.ContinueNode)):
                    return  # The remaining statements never run
        finally:
            self.context.nonnegative_expressions = nonnegative_expressions

    def record_index_symbol(self, expression: str, symbol_name: str, sources: Iterable[str]) -> None:
        """
        Records the symbol that was just defined from a scalar expression. Must run directly after emitting the
        definition.

        :param expression: The expression that defines the symbol.
        :param symbol_name: The name of the symbol.
        :param sources: The names of the containers that the expression reads.
        """
        scope = self.emitter.current_scope
        self.index_symbols[expression] = symbol_name
        self.index_symbol_sites[expression] = (scope, len(scope.children), frozenset(sources))

    def reusable_index_symbol(self, expression: str) -> str | None:
        """
        Returns the symbol that was defined from an expression, or None if the value may have changed since then.

        The definition must be in the current scope, because a loop can run its body again with other values. Since the
        definition, the scope may only contain other symbol definitions and views, which do not change containers.
        """
        symbol_name = self.index_symbols.get(expression)
        site = self.index_symbol_sites.get(expression)
        if symbol_name is None or site is None:
            return None
        scope, position, sources = site
        if scope is not self.emitter.current_scope:
            return None
        for node in scope.children[position:]:
            if isinstance(node, tn.AssignNode):
                continue
            if isinstance(node, tn.ViewNode) and node.target not in sources:
                continue
            return None
        return symbol_name

    def forget_index_symbol(self, expression: str) -> None:
        """Removes an entry of :attr:`index_symbols`."""
        self.index_symbols.pop(expression, None)
        self.index_symbol_sites.pop(expression, None)

    def discard_after(self, mark: Checkpoint) -> None:
        """Discards the nodes that were emitted into the current scope after a checkpoint, but keeps the names."""
        self.emitter.rollback(mark)
        self.forget_index_symbols_after(mark)

    def forget_index_symbols_after(self, mark: Checkpoint) -> None:
        """
        Removes the :attr:`index_symbols` entries whose definition was discarded by ``TreeEmitter.rollback(mark)``.
        """
        scope = self.emitter.current_scope
        for expression, (site_scope, position, _) in list(self.index_symbol_sites.items()):
            if site_scope is scope and position > mark.position:
                self.forget_index_symbol(expression)


def rule(*statement_types: type[ast.stmt]) -> Callable[[LoweringRule], LoweringRule]:
    """Register a lowering rule for one or more canonical statement types."""

    def decorator(function: LoweringRule) -> LoweringRule:
        for statement_type in statement_types:
            if statement_type in _RULES:
                raise ValueError(f"Duplicate lowering rule for {statement_type.__name__}")
            _RULES[statement_type] = function
        return function

    return decorator


def lower_statement(statement: ast.stmt, state: LoweringState) -> None:
    """
    Applies the lowering rule of a canonical statement.

    If the rule raises an :class:`UnsupportedFeatureError`, its nodes are discarded and the statement becomes a
    callback. Rules can catch the error themselves to use a smaller callback.

    :raises CanonicalViolationError: If no rule exists for the type of statement, which is a bug in the frontend.
    """
    handler = _RULES.get(type(statement))
    if handler is None:
        raise CanonicalViolationError(
            f"No lowering rule registered for canonical statement type {type(statement).__name__}",
            state.context.filename,
            statement,
        )
    if state.progress is not None:
        state.progress.next()
    with state.context.live_names.during(statement):
        _apply_rule(handler, statement, state)


def _apply_rule(handler: LoweringRule, statement: ast.stmt, state: LoweringState) -> None:
    """Runs a rule, or replaces its nodes by a callback. See :func:`lower_statement`."""
    # Must precede the rule, which may need the source expression for an error message
    provenance.adopt_statement_source(statement, state.context.expression_sources)
    statement = state.inference.accesses.replace_index_objects(statement)
    mark = state.emitter.checkpoint()
    saved_bindings = state.context.snapshot()
    state.index_arrays = {}
    state.promoted_scalars = []
    try:
        handler(statement, state)
        for source_name, previous in state.promoted_scalars:
            if previous is None:
                state.context.bindings.pop(source_name, None)
            else:
                state.context.bindings[source_name] = previous
    except UnsupportedFeatureError as reason:
        from dace.frontend.python.nextgen.lowering import fallback  # Avoid import loop

        state.emitter.rollback(mark)
        state.forget_index_symbols_after(mark)
        state.context.restore(saved_bindings)
        # The category shows that no rule expected this error, which makes a bug more likely
        fallback.fallback_to_callback(statement, state, reason, category="safety-net")
