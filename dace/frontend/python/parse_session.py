# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
What the programs that are parsed for one outermost program share.

Programs can call each other many times and in many levels. Without a shared session, each level would resolve the
closures of all programs below it again, and each call would parse the called program again.
"""

import ast
import contextlib
import threading
import types
from collections.abc import Callable, Hashable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy

from dace import data
from dace.config import Config
from dace.frontend.python import parse_workers
from dace.frontend.python.cached_program import is_python_number
from dace.frontend.python.call_analysis import CallAnalysis
from dace.frontend.python.common import SDFGClosure, closure_array_identities, interpreter_callable
from dace.sdfg.copying import StoredSDFG, paused_garbage_collection

if TYPE_CHECKING:
    from dace.frontend.python.cached_program import ProgramCacheKey
    from dace.frontend.python.parser import DaceProgram
    from dace.frontend.python.preprocessing import PreprocessedAST


@dataclass
class _ResolvedClosure:
    """A closure with what decides whether it is valid for another call."""

    closure: SDFGClosure
    functions: frozenset[int]  #: The ``id`` of each function in the call tree
    depth: int  #: The number of levels in the call tree
    program: "DaceProgram"
    constant_args: dict[str, Any]  #: The constant arguments by name, whose ``id`` is part of the key
    given_args: frozenset[str]


@dataclass
class ParsedProgram:
    """The SDFG of a program that a worker parsed."""

    program: int  #: The ``id`` of the program
    arguments: Hashable  #: See :func:`arguments_key`
    sdfg: StoredSDFG


@dataclass
class ParsedCall:
    """What a worker sends back for a call of an object that can be converted to an SDFG."""

    #: The programs that the call parsed, without those that they call in turn. If there are any, the call runs again and
    #: finds them, so that the state of the objects is the same as without workers.
    programs: list[ParsedProgram]
    sdfg: StoredSDFG | None  #: The result of the call otherwise


@dataclass
class ParseSession:
    """The programs and closures of one outermost program."""

    #: The SDFGs of the programs that were already parsed
    programs: "dict[DaceProgram, dict[ProgramCacheKey, StoredSDFG]]" = field(default_factory=dict)
    #: The SDFGs of the same programs by their contents, see :func:`preprocessed_program_key`
    equal_programs: dict[Hashable, StoredSDFG] = field(default_factory=dict)
    #: The kind and number of workers, or None if everything runs in the current thread
    workers: tuple[parse_workers.WorkerKind, parse_workers.WorkerBudget] | None = None
    #: The programs that workers parsed and that were not needed yet, by the ``id`` of the program and its arguments
    received: dict[tuple[int, Hashable], StoredSDFG] = field(default_factory=dict)
    #: The results of calls that ran in workers, by the ``id`` of the called object and its arguments
    calls: dict[tuple[int, Hashable], list[parse_workers.TaskResult]] = field(default_factory=dict)
    #: Which warnings of workers were already shown
    shown_warnings: dict[Any, Any] = field(default_factory=dict)
    #: What the functions assign that programs call
    call_analysis: CallAnalysis = field(default_factory=CallAnalysis)
    _closures: dict[Hashable, _ResolvedClosure] = field(default_factory=dict)
    _locks: dict[int, threading.RLock] = field(default_factory=dict)
    #: The locks of the programs that a thread is parsing, by their contents
    _in_progress: dict[Hashable, threading.RLock] = field(default_factory=dict)

    def for_worker_thread(self) -> "ParseSession":
        """
        A session for a thread. All threads share closures and parsed programs, which do not change once they are
        complete, but each has its own results of calls.
        """
        return ParseSession(
            programs=self.programs,
            equal_programs=self.equal_programs,
            workers=self.workers,
            call_analysis=self.call_analysis,
            _closures=self._closures,
            _locks=self._locks,
            _in_progress=self._in_progress,
        )

    def lock_of(self, callee: Any) -> contextlib.AbstractContextManager:
        """
        Prevents that two threads parse a called object at the same time, which changes its attributes.

        The order of locks follows the calls between programs, which contain no cycles, so there is no deadlock.
        """
        return self._lock(self._locks, id(callee))

    def lock_of_equal_programs(self, key: Hashable | None) -> contextlib.AbstractContextManager:
        """
        Prevents that two threads parse equal programs at the same time, so that the second one finds the result.

        :param key: The key of the program, see :func:`preprocessed_program_key`. Such programs do not call others, so a
                    thread that holds this lock does not wait for a program that another thread is parsing.
        """
        return contextlib.nullcontext() if key is None else self._lock(self._in_progress, key)

    def _lock(self, locks: dict[Hashable, threading.RLock], key: Hashable) -> contextlib.AbstractContextManager:
        if self.workers is None or self.workers[0] is not parse_workers.WorkerKind.THREAD:
            return contextlib.nullcontext()
        return self.workers[1].wait_for(locks.setdefault(key, threading.RLock()))

    def take_call(self, callee: Any, arguments: Hashable) -> ParsedCall | None:
        """
        Returns the result of a call that ran in a worker, if there is one, and shows its warnings. Each result is only
        returned once, as another call could have another result.
        """
        results = self.calls.get((id(callee), arguments))
        if not results:
            return None
        result = results.pop(0)
        result.show_warnings(self.shown_warnings)
        for parsed in result.value.programs:
            self.received[parsed.program, parsed.arguments] = parsed.sdfg
        return result.value

    def share_callbacks(
        self, program: "DaceProgram", constant_args: dict[str, Any], given_args: set[str], closure: SDFGClosure
    ) -> None:
        """
        Uses the functions of an existing closure of the same program for its callbacks.

        Preprocessing creates new objects each time, for example of the context manager in ``with timer.clock("a")``.
        Workers can only refer to functions that existed before they started.

        :param program: The program.
        :param constant_args: The compile-time arguments by name.
        :param given_args: The names of the arguments that the call specifies.
        :param closure: The new closure of the program, which is modified.
        """
        if not closure.callbacks:
            return
        constants = {name: value_key(value) for name, value in constant_args.items()}
        for resolved in list(self._closures.values()):
            if resolved.program is not program or resolved.given_args != given_args:
                continue
            existing = {name: value_key(value) for name, value in resolved.constant_args.items()}
            if any(existing.get(name) != value for name, value in constants.items()):
                continue
            for name, (qualname, function, nested) in closure.callbacks.items():
                known = resolved.closure.callbacks.get(name)
                if known is not None and known[0] == qualname:
                    closure.callbacks[name] = (qualname, known[1], nested)
            return

    def shared_objects(self) -> dict[int, Any]:
        """
        The Python objects that the callbacks of parsed programs can refer to, by their ``id``.

        A worker process has the same objects at the same addresses, so it only needs to send their ``id``.
        """
        result: dict[int, Any] = {}
        for resolved in self._closures.values():
            objects = [resolved.program.methodobj, *resolved.program.global_vars.values()]
            objects += resolved.closure.closure_constants.values()
            for _, function, _ in resolved.closure.callbacks.values():
                objects += [function, interpreter_callable(function)]
            result.update((id(each), each) for each in objects)
        return result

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
        # The caller gives the positions of positional arguments
        named = {
            program.argnames[name] if isinstance(name, int) and name < len(program.argnames) else name: value
            for name, value in (constant_args or {}).items()
        }
        given = frozenset(given_args or ())
        key = (program, id(program.methodobj), value_key(named), given)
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
            self._closures[key] = _ResolvedClosure(closure, functions, depth, program, named, given)
        return closure


def _call_tree(closure: SDFGClosure) -> tuple[frozenset[int], int]:
    """The functions in the call tree of a nested closure, and its number of levels."""
    functions, depth = set(closure.callstack[-1:]), 0
    for _, child in closure.nested_closures:
        child_functions, child_depth = _call_tree(child)
        functions |= child_functions
        depth = max(depth, child_depth)
    return frozenset(functions), depth + 1


def arguments_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Hashable:
    """Identifies the arguments of a call: data descriptors by their properties, and other values as such."""
    return tuple(map(_argument_key, args)), tuple(
        (name, _argument_key(value)) for name, value in sorted(kwargs.items())
    )


def _argument_key(value: Any) -> Hashable:
    if isinstance(value, data.Data):
        properties = [(name.attr_name, each) for name, each in value.properties() if name.attr_name != "debuginfo"]
        return (
            type(value),
            tuple(
                # The members of a structure
                (name, arguments_key((), each) if isinstance(each, dict) else repr(each))
                for name, each in properties
            ),
            is_python_number(value),
        )
    return value_key(value)


def preprocessed_program_key(
    name: str,
    program: "PreprocessedAST",
    closure: SDFGClosure,
    arguments: dict[str, data.Data],
    removed_arguments: set[str],
) -> Hashable | None:
    """
    Identifies a program by everything that its SDFG depends on, so that methods of different objects with the same
    values are only parsed once.

    :param name: The name of the program.
    :param program: The preprocessed program, in which the values of constants are already part of the syntax tree.
    :param closure: The closure of the program.
    :param arguments: The data descriptors of the arguments.
    :param removed_arguments: The arguments that are constants.
    :return: The key, or None if the SDFG depends on objects that no other program has, such as callbacks.
    """
    if (
        closure.callbacks
        or closure.closure_sdfgs
        or closure.nested_closures
        or closure.function_args
        or closure.fixed_values
        or closure.depends_on_callers
    ):
        return None
    names = {node.id for node in ast.walk(program.preprocessed_ast) if isinstance(node, ast.Name)}
    if closure.closure_arrays:
        # Other arrays could have the same names in another program, but be the same array
        identities = closure_array_identities(closure)
        arrays = {
            each: (qualified_name, _argument_key(descriptor), identities.get(each))
            for each, (qualified_name, descriptor, _, _) in closure.closure_arrays.items()
        }
    else:
        arrays = {}
    return (
        name,
        program.filename,
        program.src_line,
        _syntax_tree_key(program.preprocessed_ast),
        # Lowering can evaluate names. Objects are only equal to themselves
        tuple(
            (each, value_key(program.program_globals[each])) for each in sorted(names & program.program_globals.keys())
        ),
        arguments_key((), arguments),
        tuple(arguments),
        tuple(arrays.items()),
        tuple((each, value_key(value)) for each, value in closure.closure_constants.items()),
        frozenset(removed_arguments),
    )


def _syntax_tree_key(value: Any) -> Hashable:
    """Identifies a syntax tree, including attributes that preprocessing added to its nodes."""
    if isinstance(value, ast.AST):
        return type(value), tuple((name, _syntax_tree_key(each)) for name, each in value.__dict__.items())
    if isinstance(value, list):
        return tuple(_syntax_tree_key(each) for each in value)
    return value_key(value)


def value_key(value: Any) -> Hashable:
    """Identifies a compile-time value: basic types and containers by value, other objects by identity."""
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes, numpy.generic)):
        return type(value), repr(value)  # ``0.0 == -0.0``, and NaN is not equal to itself
    if type(value) in (tuple, list):
        return type(value), tuple(value_key(each) for each in value)
    if type(value) is dict:
        return dict, tuple((value_key(name), value_key(each)) for name, each in value.items())
    if isinstance(value, types.MethodType):  # Python creates a new object for each access
        return types.MethodType, id(value.__func__), id(value.__self__)
    return type(value), id(value)


def global_names(code: types.CodeType) -> Iterator[str]:
    """The names of the global variables that a function can use, and those of attributes."""
    yield from code.co_names
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):  # Functions within the function
            yield from global_names(constant)


_SESSION: ContextVar[ParseSession | None] = ContextVar("parse_session", default=None)

#: Collects the programs that a worker parses. None outside of workers, and within another program.
_PARSED: ContextVar[list[ParsedProgram] | None] = ContextVar("parsed_programs", default=None)


def current_session() -> ParseSession | None:
    """The session of the outermost program that is being parsed with the next-generation frontend, if any."""
    return _SESSION.get()


@contextlib.contextmanager
def parse_session() -> Iterator[ParseSession]:
    """
    Starts a session for an outermost program.

    Python's garbage collection is paused meanwhile. It would visit all SDFGs again and again, although nearly all of them
    are still used. Objects without circular references are still deleted as usual.
    """
    session = ParseSession()
    jobs = parse_workers.configured_jobs()
    kind = parse_workers.available_worker_kind() if jobs > 1 else None
    if kind is not None:
        session.workers = kind, parse_workers.WorkerBudget(jobs)
    token = _SESSION.set(session)
    try:
        with paused_garbage_collection():
            yield session
    finally:
        _SESSION.reset(token)
        if session.workers is not None:
            session.workers[1].close()


@contextlib.contextmanager
def record_parsed_program(program: "DaceProgram", args: tuple[Any, ...], kwargs: dict[str, Any]) -> Iterator[list]:
    """
    Records a program that is parsed or that was already parsed, if this is part of a call in a worker.

    :return: A context manager whose value is a list, to which the caller adds the resulting :class:`StoredSDFG`.
    """
    recorded, stored = _PARSED.get(), []
    token = _PARSED.set(None)  # The other process does not need the programs that this one calls
    try:
        yield stored
    finally:
        _PARSED.reset(token)
    if recorded is not None and stored:
        recorded.append(ParsedProgram(id(program), arguments_key(args, kwargs), stored[0]))


def run_call(callee: Any, convert: Callable[[], Any]) -> ParsedCall:
    """
    Runs a call in a worker.

    :param callee: The called object.
    :param convert: Creates the SDFG of the call.
    """
    session = current_session()
    in_thread = session.workers[0] is parse_workers.WorkerKind.THREAD
    tokens = _SESSION.set(session.for_worker_thread() if in_thread else session), _PARSED.set([])
    try:
        with session.lock_of(callee):
            sdfg = convert()
        parsed = _PARSED.get()
        return ParsedCall(parsed, None if parsed else StoredSDFG(sdfg))
    finally:
        _SESSION.reset(tokens[0])
        _PARSED.reset(tokens[1])
