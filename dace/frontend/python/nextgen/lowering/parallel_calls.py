# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Parses the callees of a program in workers before the program itself is lowered.

This includes calls that result in an SDFG of their own: objects with ``__sdfg__``, and programs with ``inline=False``.
The program is lowered in a separate context first, in which these calls are only recorded. The actual lowering looks
their results up by the arguments, so a difference only leads to a result that is never used.

Programs that are inlined are only parsed at the same time by threads, since their syntax trees refer to Python objects
that another process cannot send back.
"""

import ast
import builtins
import contextlib
import importlib
import io
import marshal
import pickle
import types
import warnings
from collections.abc import Callable, Hashable
from typing import Any

import numpy
import sympy

from dace import dtypes
from dace.frontend.python import astutils, parse_session, parse_workers
from dace.frontend.python.common import SDFGClosure
from dace.frontend.python.nextgen.lowering import parse_cache, registry
from dace.frontend.python.nextgen.semantics.context import ProgramContext
from dace.sdfg.copying import StoredSDFG

#: The smallest size of the callees in bytes of Python code for which workers save time. They need the arguments of all
#: calls, for which the program is lowered twice.
MINIMUM_CODE_SIZE = 16384

#: Stands for the code of an object that creates its SDFG without a DaCe program
_CONVERTIBLE_CODE_SIZE = 1024


def parse_callees(
    body: list[ast.stmt], context: ProgramContext, create_state: Callable[[], registry.LoweringState]
) -> None:
    """
    Parses the callees of a program in workers, if the configuration allows it and there is enough work.

    :param body: The canonical statements of the program, which are not modified.
    :param context: The context of the program, whose cache of inlined programs is filled.
    :param create_state: Creates a separate lowering state for the program.
    """
    session = parse_session.current_session()
    if session is None or session.workers is None or _code_size(context.closure, set()) < MINIMUM_CODE_SIZE:
        return
    kind, budget = session.workers
    calls = _find_calls(body, context, create_state) if _number_of_callees(context.closure) > 1 else []

    groups: dict[int, list[parse_workers.Task]] = {}  # Calls of the same object run one after the other
    results_of: list[tuple[tuple[int, Hashable], int, int]] = []  # The key, object, and position in the group
    for call in calls:
        group = groups.setdefault(id(call.callee), [])
        key = id(call.callee), parse_session.arguments_key(call.arguments, call.keywords)
        results_of.append((key, id(call.callee), len(group)))
        group.append(_task(call))
    # The largest first, so that no worker starts it when all others are almost done
    closures = context.closure.callee_closures
    sizes = {callee: closures[callee][1].call_tree_length() if callee in closures else 1 for callee in groups}
    order = sorted(groups, key=lambda callee: -sizes[callee])
    tasks = [groups[callee] for callee in order]
    if kind is parse_workers.WorkerKind.THREAD:
        tasks += [[task] for task in parse_cache.inlined_parses(body, context)]
    if len(tasks) < 2:
        return

    shared = session.shared_objects() if kind is parse_workers.WorkerKind.PROCESS else {}
    results = parse_workers.run_groups(
        tasks, kind, budget, lambda result: _serialize(result, shared), lambda message: _deserialize(message, shared)
    )
    numbers = {callee: number for number, callee in enumerate(order)}
    for key, callee, position in results_of:
        result = results.get((numbers[callee], position))
        if result is not None:
            session.calls.setdefault(key, []).append(result)


def _task(call: registry.RecordedCall) -> parse_workers.Task:
    return lambda: parse_session.run_call(call.callee, call.convert)


def _code_size(closure: SDFGClosure, visited: set[int]) -> int:
    """
    The size of the Python code of all programs that a program calls, directly or indirectly.

    :param closure: The closure of the program.
    :param visited: The ``id`` of each object that was already counted, as each is only parsed once for most arguments.
    """
    from dace.frontend.python.parser import DaceProgram  # The parser uses this package

    size = 0
    for callee, nested in closure.callee_closures.values():
        if id(callee) not in visited:
            visited.add(id(callee))
            size += len(callee.f.__code__.co_code) if isinstance(callee, DaceProgram) else _CONVERTIBLE_CODE_SIZE
            size += _code_size(nested, visited)
    return size


def _number_of_callees(closure: SDFGClosure) -> int:
    """The number of objects that a program and its inlined functions call, and whose SDFG workers can create."""
    from dace.frontend.python.nextgen.lowering.rules import calls  # The rules use this package

    return sum(
        _number_of_callees(nested) if calls.is_inlined(callee) else calls.can_parse_in_worker(callee)
        for callee, nested in closure.callee_closures.values()
    )


def _find_calls(
    body: list[ast.stmt], context: ProgramContext, create_state: Callable[[], registry.LoweringState]
) -> list[registry.RecordedCall]:
    """
    Finds the calls that result in an SDFG, by lowering the program without them. This gives the same arguments as
    lowering it, unless they depend on the result of a call.
    """
    state = create_state()
    state.context.parse_cache = context.parse_cache  # Inlined programs do not need to be parsed again
    state.recorded_calls = []
    # Lowering the program shows warnings and errors, unless they are the result of a missing call
    with warnings.catch_warnings(), contextlib.suppress(Exception):
        warnings.simplefilter("ignore")
        state.lower_body(astutils.copy_tree(body))
    return state.recorded_calls


# Results of worker processes

#: Types whose objects can be sent by value, as programs cannot tell a copy from the original
_VALUE_TYPES = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    tuple,
    frozenset,
    type,
    types.CodeType,
    numpy.generic,
    numpy.dtype,
    sympy.Basic,
    dtypes.typeclass,
)

#: Containers that a program can modify. A copy would not contain the changes.
_MUTABLE_TYPES = (list, dict, set, bytearray)

#: Types of the results themselves
_RESULT_TYPES = (
    Warning,
    StoredSDFG,
    parse_workers.TaskResult,
    parse_session.ParsedCall,
    parse_session.ParsedProgram,
)


class _ResultPickler(pickle.Pickler):
    """
    Serializes the result of a worker. Python objects that the process shares with the other one are sent as references.

    :raises pickle.PicklingError: If the result refers to another object, since a copy could behave differently.
    """

    def __init__(self, file: io.BytesIO, shared: dict[int, Any]):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self._shared = shared

    def persistent_id(self, value: Any) -> int | None:
        return id(value) if self._shared.get(id(value)) is value and value is not None else None

    def reducer_override(self, value: Any) -> Any:
        if isinstance(value, types.ModuleType):
            return importlib.import_module, (value.__name__,)
        # A decorator can give a method a name that belongs to another one
        if isinstance(value, types.MethodType) and getattr(value.__self__, value.__name__, None) == value:
            return getattr, (value.__self__, value.__name__)
        if isinstance(value, types.FunctionType):
            return self._reduce_function(value)
        if isinstance(value, types.BuiltinFunctionType) and isinstance(value.__self__, types.ModuleType):
            return NotImplemented
        if not isinstance(value, _VALUE_TYPES + _RESULT_TYPES):
            raise pickle.PicklingError(f"Object of type {type(value).__name__} is not known to the other process")
        return NotImplemented

    # ``pickle`` does not call ``reducer_override`` for the built-in containers, only for classes that extend them
    def _reduce_function(self, function: types.FunctionType) -> Any:
        if "__name__" in function.__globals__ or function.__closure__:
            return NotImplemented  # A function in a module, which is imported by its name
        # A callback that the frontend created, whose global variables are the names that it uses
        used = {}
        for name in dict.fromkeys(parse_session.global_names(function.__code__)):
            if name in function.__globals__:
                used[name] = value = function.__globals__[name]
                if self._contains_mutable(value):
                    raise pickle.PicklingError(f'"{name}" could be modified')
        return _create_function, (marshal.dumps(function.__code__), function.__name__, function.__defaults__, used)

    def _contains_mutable(self, value: Any) -> bool:
        if self._shared.get(id(value)) is value:
            return False
        if isinstance(value, (tuple, frozenset)):
            return any(map(self._contains_mutable, value))
        return isinstance(value, _MUTABLE_TYPES)


class _ResultUnpickler(pickle.Unpickler):
    def __init__(self, file: io.BytesIO, shared: dict[int, Any]):
        super().__init__(file)
        self._shared = shared

    def persistent_load(self, identity: int) -> Any:
        return self._shared[identity]


def _create_function(
    code: bytes, name: str, defaults: tuple[Any, ...] | None, global_values: dict[str, Any]
) -> types.FunctionType:
    environment = {"__builtins__": builtins.__dict__, **global_values}
    return types.FunctionType(marshal.loads(code), environment, name, defaults)


def _serialize(result: Any, shared: dict[int, Any]) -> bytes:
    file = io.BytesIO()
    _ResultPickler(file, shared).dump(result)
    return file.getvalue()


def _deserialize(message: bytes, shared: dict[int, Any]) -> Any:
    return _ResultUnpickler(io.BytesIO(message), shared).load()
