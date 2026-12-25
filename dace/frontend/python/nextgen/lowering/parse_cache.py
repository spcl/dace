# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Cache of preprocessed and canonicalized callees, which belongs to the context of a program.

Each nested ``@dace.program`` is parsed once for every specialization, i.e., combination of argument descriptors,
constant values, and bound object. The cache is safe to use from several threads, as :func:`warm_nested_parses` fills it
in parallel. Errors are stored as well, and raised for every call.
"""

import ast
import threading
from collections.abc import Callable, Hashable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


@dataclass
class CalleeParse:
    """The result of parsing a specialized callee, which does not depend on the caller."""

    canonical_body: list[ast.stmt]  #: Canonical statements, which must be copied before lowering changes them
    program_globals: dict[str, Any]  #: The global variables of the callee
    closure: Any  #: The preprocessing closure (callbacks, constants, and arrays), shared by all calls
    filename: str  #: Source filename of the callee


@dataclass
class CalleeParseCache:
    """Cache of specialized callees."""

    _lock: threading.Lock = field(default_factory=threading.Lock)
    _entries: dict[Hashable, Future] = field(default_factory=dict)

    def get_or_parse(self, key: Hashable, parse: Callable[[], CalleeParse]) -> CalleeParse:
        """Returns the result (or raises the exception) of ``parse``, which is only called once for each key."""
        with self._lock:
            future = self._entries.get(key)
            owner = future is None
            if owner:
                future = Future()
                self._entries[key] = future
        if not owner:
            return future.result()
        try:
            result = parse()
        except BaseException as error:
            future.set_exception(error)
            raise
        future.set_result(result)
        return result


def warm_nested_parses(body: list[ast.stmt], context) -> None:
    """
    Parses the nested ``@dace.program`` callees of a program in parallel before lowering.

    Only calls whose arguments are known before lowering are included, others are parsed when they are lowered. Lowering
    computes the key again, so a wrong assumption only leads to a missing cache entry. Each thread also parses the
    callees of its own callee, since submitting them to the thread pool could lead to a deadlock.

    :param body: The canonical statements of the program.
    :param context: The :class:`~dace.frontend.python.nextgen.semantics.context.ProgramContext`, whose cache is filled.
    """
    from dace.cli.progress import optional_progressbar

    tasks = _collect_warm_tasks(body, context, visited=set())
    if not tasks:
        return
    if len(tasks) == 1:
        _run_warm_task(context.parse_cache, *tasks[0])
        return
    with ThreadPoolExecutor() as pool:
        futures = [pool.submit(_run_warm_task, context.parse_cache, key, thunk) for key, thunk in tasks]
        for _ in optional_progressbar(as_completed(futures), title="Parsing nested DaCe functions", n=len(futures)):
            pass


def _run_warm_task(cache: CalleeParseCache, key: Hashable, thunk: Callable[[], CalleeParse]) -> None:
    try:
        cache.get_or_parse(key, thunk)
    except Exception:
        pass  # The error is in the cache, and lowering creates a callback


def _collect_warm_tasks(
    body: list[ast.stmt], context, visited: set[int]
) -> list[tuple[Hashable, Callable[[], CalleeParse]]]:
    """
    Collects the cache keys and parse functions of the ``@dace.program`` calls whose arguments are known.

    :param body: The canonical statements.
    :param context: The context of the program that contains the statements.
    :param visited: The functions that are currently being parsed, to stop at recursive calls.
    """
    # Avoid import loop
    from dace.frontend.python.nextgen.lowering.rules import calls
    from dace.frontend.python.nextgen.semantics.inference import InferenceService

    state = SimpleNamespace(context=context, inference=InferenceService(context))
    tasks: list[tuple[Hashable, Callable[[], CalleeParse]]] = []
    seen: set[Hashable] = set()
    repositories = [(names, set(names)) for names in (context.containers, context.symbols)]
    for call, callee in _dace_program_calls(body, context):
        if id(callee.f) in visited:
            continue
        try:
            argtypes, callee_globals, _, _, injected_defaults, spec_key, _, _, names = calls._map_arguments(
                call, callee, state
            )
        except Exception:
            continue  # The arguments are not known yet
        key = (id(callee), callee.resolve_functions, id(callee.methodobj), spec_key)
        if key in seen:
            continue
        seen.add(key)
        tasks.append(
            (
                key,
                _warm_thunk(
                    callee,
                    argtypes,
                    callee_globals,
                    injected_defaults,
                    names,
                    context.parse_cache,
                    visited | {id(callee.f)},
                ),
            )
        )
    # Arguments with another shape have added views, which lowering adds again
    for repository, previous in repositories:
        for name in set(repository) - previous:
            del repository[name]
    return tasks


def _warm_thunk(
    callee: Any,
    argtypes: dict[str, Any],
    callee_globals: dict[str, Any],
    injected_defaults: set,
    local_names: Any,
    cache: CalleeParseCache,
    visited: set[int],
) -> Callable[[], CalleeParse]:
    """Creates a function that parses a callee, and then the callees of that callee in the same thread."""

    def parse() -> CalleeParse:
        from dace.frontend.python.nextgen.lowering.rules import calls
        from dace.frontend.python.nextgen.semantics.context import ProgramContext

        result = calls._parse_callee(callee, argtypes, callee_globals, injected_defaults, local_names)
        child_context = ProgramContext(callee.name, result.filename, argtypes, result.program_globals, {})
        for child_key, child_thunk in _collect_warm_tasks(result.canonical_body, child_context, visited):
            _run_warm_task(cache, child_key, child_thunk)
        return result

    return parse


def _dace_program_calls(body: list[ast.stmt], context) -> Iterator[tuple[ast.Call, Any]]:
    """
    Finds the ``@dace.program`` calls in canonical statements. The callee is either a constant that preprocessing
    embedded or a global variable. Opaque statements and tasklets have no AST fields, so their contents are not
    included. Programs with ``inline=False`` are converted to their own SDFG instead.
    """
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    for statement in body:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Call):
                continue
            callee = None
            if isinstance(node.func, ast.Constant) and isinstance(node.func.value, DaceProgram):
                callee = node.func.value
            elif isinstance(node.func, ast.Name):
                value = context.globals.get(node.func.id)
                if isinstance(value, DaceProgram):
                    callee = value
            if callee is not None and callee.inline:
                yield node, callee
