# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Registry of lowering rules, and the function that applies them to statements.

Each type of statement in the Canonical Python AST has exactly one :class:`LoweringRule`. Canonicalization supports all
programs, so a missing rule is a bug in the frontend and not a user error.
"""

import ast
import copy
import os
import traceback
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from dace import data, dtypes
from dace.config import Config
from dace.frontend.python.common import DaceSyntaxError, DaceUsageError, InvalidProgram
from dace.frontend.python.nextgen import provenance
from dace.frontend.python.nextgen.common import CanonicalViolationError, UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.emitter import TreeEmitter
from dace.frontend.python.nextgen.semantics.context import ProgramContext
from dace.frontend.python.nextgen.semantics.inference import InferenceService
from dace.frontend.python.nextgen.semantics.revisions import ObservedDict
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: A lowering rule takes (statement, state) and emits schedule tree nodes.
LoweringRule = Callable[[ast.stmt, "LoweringState"], None]

_RULES: dict[type[ast.stmt], LoweringRule] = {}


#: Errors in the program itself, which a callback to the interpreter must not hide
PROGRAM_ERRORS = (DaceSyntaxError, InvalidProgram)

#: The directory of the frontend, whose stack frames are named in the messages of internal errors
_FRONTEND_DIRECTORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + os.sep


def internal_error(error: Exception) -> UnsupportedFeatureError:
    """
    Converts an exception that is a bug in the frontend to the reason of a callback.

    :raises Exception: The exception itself, if ``frontend.strict_fallback`` is set.
    """
    if Config.get_bool("frontend", "strict_fallback"):
        raise error
    location = ""
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        if frame.filename.startswith(_FRONTEND_DIRECTORY):
            location = f" (in {frame.filename[len(_FRONTEND_DIRECTORY):]}, line {frame.lineno}, {frame.name})"
            break
    return UnsupportedFeatureError(f"{type(error).__name__}: {error}{location}", category="internal-error")


class Transaction:
    """
    Lowering that can be discarded, which restores the entire state: the tree, the context, and the tables of the
    emitter. Only generated names are not used again. Created by :meth:`LoweringState.transaction`.
    """

    def __init__(self, state: "LoweringState"):
        self._state = state
        self._mark = state.context.revision.begin()
        self._scope = state.emitter.current_scope
        self._position = state.emitter.position
        self._loop_exits = [len(points) for points in state.loop_exits]
        self._index_arrays = dict(state.index_arrays)
        self._promoted_scalars = list(state.promoted_scalars)
        self._typed_targets = dict(state.typed_targets)
        self.failed = False  #: Whether an error discarded the transaction (see :meth:`LoweringState.speculate`)
        self.reason: UnsupportedFeatureError | None = None  #: The error

    @property
    def emitted(self) -> list[tn.ScheduleTreeNode]:
        """The nodes that were added to the scope in which the transaction started."""
        return self._scope.children[self._position :]

    def rollback(self) -> None:
        """Discards everything since the start of the transaction, which can then be used for another try."""
        state = self._state
        if state.emitter.current_scope is not self._scope:
            raise CanonicalViolationError("A transaction must be discarded in the scope in which it started")
        state.emitter.discard_nodes(self._position)
        state.context.revision.revert(self._mark)
        for points, count in zip(state.loop_exits, self._loop_exits):
            del points[count:]
        state.index_arrays = dict(self._index_arrays)
        state.promoted_scalars = list(self._promoted_scalars)
        state.typed_targets = dict(self._typed_targets)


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
        self.index_symbols: dict[str, str] = ObservedDict(context.revision)
        #: For each :attr:`index_symbols` entry, the scope, the position after the definition, and the names that it
        #: reads
        self.index_symbol_sites: dict[str, tuple[Any, int, frozenset[str]]] = ObservedDict(context.revision)
        #: The containers that store index expressions of the current statement, so that each is only computed once.
        #: Statements in the current one have their own (see :func:`lower_statement`).
        self.index_arrays: dict[str, str] = {}
        #: Names that refer to a symbol instead of a scalar in the current statement, with their previous and their
        #: temporary meaning. Later statements must read the scalar, as a called function can change it.
        self.promoted_scalars: list[tuple[str, Any, Any]] = []
        #: Names that the current statement assigns, and their containers, whose type was inferred from the statement
        self.typed_targets: dict[str, str] = {}
        #: For each loop around the current statement, the points at which an iteration ends
        #: (``mechanisms.loop_carried.LoopExit``).
        self.loop_exits: list[list[Any]] = []
        #: The containers that loops needed when they were lowered before (see ``mechanisms.loop_carried.LoopTypes``)
        self.loop_types: dict[int, Any] = {}
        #: Statements that must run in the interpreter, because generating code for them failed before, as a mapping from
        #: their location (see :func:`location_key`) to the error
        self.interpreted: dict[tuple[Any, ...], Exception] = {}
        #: If not None, calls that result in an SDFG are added to this list instead of creating the SDFG. This includes
        #: calls in discarded code.
        self.recorded_calls: list[RecordedCall] | None = None
        #: Whether an explicit tasklet is lowered. The subsets of its memlets are symbolic expressions instead of Python
        #: code, so that they can contain divisions (``a << A[i / 2]``).
        self.in_tasklet = False
        #: The checks of slices by the ``id`` of their branch (``mechanisms.slice_bounds.SliceCheck``)
        self.slice_checks: dict[int, Any] = {}

    @contextmanager
    def transaction(self) -> Iterator[Transaction]:
        """
        Starts a transaction, whose ``rollback`` method discards what was lowered since then. This is the only way to
        discard code. Errors do not discard anything by themselves, see :meth:`speculate` and :meth:`attempt`.
        """
        transaction = Transaction(self)
        try:
            yield transaction
        finally:
            self.context.revision.end()

    @contextmanager
    def speculate(self, *errors: type[Exception]) -> Iterator[Transaction]:
        """
        Lowers something that may not be supported. If it is not, the state does not change, and ``failed`` is set.

        This also applies to unexpected exceptions, which are bugs in the frontend, unless ``frontend.strict_fallback``
        is set. Errors in the program itself are still raised.

        :param errors: Other exceptions that mean that something is not supported. This never includes wrong uses of DaCe
            constructs.
        """
        with self.transaction() as transaction:
            try:
                yield transaction
                return
            except DaceUsageError:
                raise
            except (UnsupportedFeatureError, *errors) as error:
                reason = error
            except PROGRAM_ERRORS:
                raise
            except Exception as error:
                # Raised by the code of a user (``__sdfg__``), or a warning that the user turned into an error
                if getattr(error, "__noskipcall__", False) or isinstance(error, Warning):
                    raise
                reason = internal_error(error)
            transaction.failed, transaction.reason = True, reason
            transaction.rollback()

    @contextmanager
    def attempt(
        self, statement: ast.stmt, category: str | None = None, keep_type: bool = False
    ) -> Iterator[Transaction]:
        """
        Tries to lower a statement natively, and discards the result and creates a callback if that is not possible
        (see :meth:`speculate`).

        :param statement: The statement that runs in the callback.
        :param category: The category of the reason, unless the error has one (see :mod:`.fallback`).
        :param keep_type: Whether the callback assigns a variable of the type that the attempt chose for its name. It
            always does if the type was inferred from the statement (see :attr:`typed_targets`).
        """
        from dace.frontend.python.nextgen.lowering import fallback  # Avoid import loop

        results, before = {}, self.context.bindings.get(_target_name(statement))
        returned = len(self.context.return_names)
        with self.speculate() as transaction:
            try:
                yield transaction
            except Exception:
                results = _descriptors_of_results(statement, returned, before if keep_type else _ANY, self)
                raise
        if not transaction.failed:
            return
        # Statements that the fallback generates have the same location, but are not responsible for the earlier error
        interpreted, self.interpreted = self.interpreted, {}
        reports = self.emitter.kept_reports
        try:
            fallback.fallback_to_callback(statement, self, transaction.reason, category, results)
        except UnsupportedFeatureError as error:  # A surrounding statement becomes a callback for the same reason
            self.emitter.discard_kept_reports(reports)
            if error is not transaction.reason and error.__cause__ is None:
                raise error from transaction.reason
            raise
        finally:
            self.interpreted = interpreted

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
        definition, the scope may only contain other symbol definitions, views and checks, which do not change containers.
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
            if isinstance(node, tn.IfScope) and isinstance(node.children[0], tn.RaiseNode):  # Changes nothing
                continue
            return None
        return symbol_name


def location_key(location: dtypes.DebugInfo) -> tuple[Any, ...]:
    """Identifies the statements that were generated from one expression of a program."""
    return location.filename, location.start_line, location.start_column, location.end_line, location.end_column


def rule(*statement_types: type[ast.stmt]) -> Callable[[LoweringRule], LoweringRule]:
    """Register a lowering rule for one or more canonical statement types."""

    def decorator(function: LoweringRule) -> LoweringRule:
        for statement_type in statement_types:
            if statement_type in _RULES:
                raise ValueError(f"Duplicate lowering rule for {statement_type.__name__}")
            _RULES[statement_type] = function
        return function

    return decorator


#: Stands for any binding in :func:`_descriptors_of_results`
_ANY = object()


def _target_name(statement: ast.stmt) -> str | None:
    """The name that a statement assigns, if it does nothing else."""
    if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
        return statement.targets[0].id
    return None


def _descriptors_of_results(
    statement: ast.stmt, returned: int, previous: Any, state: LoweringState
) -> dict[str, data.Data]:
    """
    The types of what a statement returns and assigns, as far as they are known when lowering it fails.

    :param statement: The statement.
    :param returned: The number of return values before the statement.
    :param previous: The meaning of the assigned name before the statement, or ``_ANY`` to ignore the name unless its type
        was inferred from the statement.
    :param state: The lowering state, before anything is discarded.
    :return: The descriptors by the name of the return value (without the prefix of the function) or assigned name.
    """
    context, result = state.context, {}
    # Another ``return`` in the statement can have another type, so all of them must be lowered already
    returns = [node for node in ast.walk(statement) if isinstance(node, ast.Return) and node.value is not None]
    count = sum(len(node.value.elts) if isinstance(node.value, ast.Tuple) else 1 for node in returns)
    if isinstance(statement, ast.Return) or (returns and len(context.return_names) - returned == count):
        start = f"{context.return_prefix}__return"
        for name, descriptor in context.containers.items():
            if name.startswith(start) and not isinstance(descriptor, data.View):
                result[name[len(context.return_prefix) :]] = copy.deepcopy(descriptor)
    name = _target_name(statement)
    binding = context.bindings.get(name)
    is_new = binding is not None and binding.kind == "container" and binding is not previous
    if is_new and (previous is not _ANY or state.typed_targets.get(name) == binding.container):
        descriptor = context.containers.get(binding.container)
        if type(descriptor) in (data.Array, data.Scalar):
            result[name] = copy.deepcopy(descriptor)
    return result


def lower_statement(statement: ast.stmt, state: LoweringState) -> None:
    """
    Applies the lowering rule of a canonical statement.

    If the rule raises an :class:`UnsupportedFeatureError`, or fails because of a bug, everything that it did is
    discarded and the statement becomes a callback (see :meth:`LoweringState.attempt`). Rules can use smaller attempts.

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
    outer = state.index_arrays, state.promoted_scalars, state.typed_targets
    state.index_arrays, state.promoted_scalars, state.typed_targets = {}, [], {}
    outer_location = state.emitter.location
    if hasattr(statement, "lineno"):
        functions = state.context.inline_stack
        filename = functions[-1].__code__.co_filename if functions else state.context.filename
        start, end = (statement.lineno, statement.col_offset), (statement.end_lineno, statement.end_col_offset)
        if end[0] is None:
            end = start
        state.emitter.location = dtypes.DebugInfo(*start, *end, filename=filename)
    earlier_error = state.interpreted.get(location_key(state.emitter.location)) if state.interpreted else None
    # Must precede the rule, which may need the source expression for an error message
    provenance.adopt_statement_source(statement, state.context.expression_sources)
    try:
        # The category shows that no rule expected the error, which makes a bug more likely
        with (
            state.context.live_names.during(statement),
            state.attempt(statement, category="safety-net", keep_type=earlier_error is not None),
        ):
            handler(state.inference.accesses.replace_index_objects(statement), state)
            for source_name, previous, promoted in reversed(state.promoted_scalars):
                if state.context.bindings.get(source_name) is not promoted:
                    continue  # The statement assigns the name (``n = numpy.ones(n).sum()``)
                if previous is None:
                    state.context.bindings.pop(source_name, None)
                else:
                    state.context.bindings[source_name] = previous
            if earlier_error is not None:  # After the rule, so that the types of the results are known
                message = str(earlier_error).splitlines()[:1]
                raise UnsupportedFeatureError(
                    f"{type(earlier_error).__name__}: {''.join(message)}", category="code-generation"
                )
    finally:
        state.emitter.location = outer_location
        state.index_arrays, state.promoted_scalars, state.typed_targets = outer
