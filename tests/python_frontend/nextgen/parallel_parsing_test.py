# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for parsing the callees of a program in worker processes or threads (``frontend.parse_jobs``).
"""

import copy
import os
import pickle
import threading
import time
import types
import warnings

import numpy as np
import pytest

import dace
from dace.frontend.python import parse_session, parse_workers, parser
from dace.frontend.python.common import SDFGConvertible
from dace.frontend.python.nextgen.lowering import parallel_calls
from dace.frontend.python.parse_workers import WorkerKind
from dace.sdfg.sdfg import SDFG

SIZE = 8

with dace.config.set_temporary("frontend", "parse_workers", value="fork"):
    needs_processes = pytest.mark.skipif(
        parse_workers.available_worker_kind() is None, reason="This platform or process cannot start worker processes"
    )
all_kinds = pytest.mark.parametrize(
    "kind", [pytest.param(WorkerKind.PROCESS, marks=needs_processes), pytest.param(WorkerKind.THREAD)]
)


@pytest.fixture(autouse=True)
def use_workers_for_small_programs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(parallel_calls, "MINIMUM_CODE_SIZE", 0)
    # ``_Workers`` replaces the number of jobs
    with (
        dace.config.set_temporary("frontend", "parse_workers", value="fork"),
        dace.config.set_temporary("frontend", "parse_jobs", value=1),
    ):
        yield


class _Workers:
    """Sets the kind and number of workers, and counts the results that they return."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, kind: WorkerKind, jobs: int = 3):
        self.results = 0
        run_groups = parse_workers.run_groups

        def counting(*args, **kwargs):
            results = run_groups(*args, **kwargs)
            self.results += len(results)
            return results

        monkeypatch.setattr(parse_workers, "run_groups", counting)
        monkeypatch.setattr(parse_workers, "available_worker_kind", lambda: kind)
        monkeypatch.setattr(parse_workers, "configured_jobs", lambda: jobs)


class _Scale:
    """A method that keeps its own SDFG."""

    def __init__(self, factor: float):
        self.factor = factor
        self.offsets = np.full((SIZE,), factor / 2)

    @dace.method(inline=False)
    def __call__(self, field):
        for i in range(SIZE):
            field[i] = field[i] * self.factor + self.offsets[i]


class _Outer:
    """A method that calls others, of which one gets a part of an array."""

    def __init__(self):
        self.first, self.second, self.third = _Scale(2.0), _Scale(3.0), _Scale(5.0)

    @dace.method(inline=False)
    def __call__(self, field, table):
        self.first(field)
        self.second(table[1])
        self.third(field)


class _Program:
    def __init__(self):
        self.outer, self.last = _Outer(), _Scale(7.0)

    @dace.method
    def __call__(self, field, table):
        self.outer(field, table)
        self.last(field)


class _ConvertibleBase(SDFGConvertible):
    """An object that creates its SDFG without the Python frontend."""

    def __init__(self, value: float):
        self.value = value
        self.conversions = 0

    def __sdfg__(self, *args, **kwargs) -> SDFG:
        self.conversions += 1
        sdfg = dace.SDFG("fill")
        sdfg.add_array("field", args[0].shape, dace.float64)
        state = sdfg.add_state()
        state.add_mapped_tasklet(
            "fill",
            {"i": f"0:{SIZE}"},
            {"__in": dace.Memlet("field[i]")},
            f"__out = __in + {self.value}",
            {"__out": dace.Memlet("field[i]")},
            external_edges=True,
        )
        return sdfg

    def __sdfg_closure__(self, reevaluate=None):
        return {}

    def __sdfg_signature__(self):
        return ["field"], []


class _LocalConvertible(_ConvertibleBase):
    can_parse_in_worker = False


def _without_identifiers(value):
    """The JSON representation of an SDFG without the properties that differ in every run."""
    if isinstance(value, dict):
        ignored = ("guid", "hash", "timestamp")
        return {name: _without_identifiers(each) for name, each in value.items() if name not in ignored}
    if isinstance(value, (list, tuple)):
        return [_without_identifiers(each) for each in value]
    return value


def _arguments():
    return np.arange(SIZE, dtype=np.float64), np.ones((2, SIZE))


@all_kinds
def test_same_sdfg_and_results(monkeypatch, kind):
    program = _Program()
    expected_sdfg = program.__call__.to_sdfg(*_arguments(), simplify=False)

    workers = _Workers(monkeypatch, kind)
    sdfg = program.__call__.to_sdfg(*_arguments(), simplify=False)
    assert workers.results >= 2  # The calls of the outermost program. Those of worker processes are not counted
    assert _without_identifiers(sdfg.to_json()) == _without_identifiers(expected_sdfg.to_json())

    field, table = _arguments()
    program(field, table)
    expected, expected_table = _arguments()
    for factor in (2.0, 5.0, 7.0):
        expected = expected * factor + factor / 2
    expected_table[1] = expected_table[1] * 3.0 + 1.5
    assert np.allclose(field, expected)
    assert np.allclose(table, expected_table)


@all_kinds
def test_convertible_objects_are_converted_once_per_call(monkeypatch, kind):
    first, second = _ConvertibleBase(1.0), _ConvertibleBase(2.0)

    @dace.program
    def caller(field: dace.float64[SIZE]):
        first(field)
        second(field)
        first(field)

    workers = _Workers(monkeypatch, kind)
    sdfg = caller.to_sdfg()
    assert workers.results == 3
    # Changes in other processes are not visible here
    assert (first.conversions, second.conversions) == ((2, 1) if kind is WorkerKind.THREAD else (0, 0))

    field = np.zeros((SIZE,))
    sdfg(field=field)
    assert np.allclose(field, 4.0)


@needs_processes
def test_convertible_objects_can_opt_out(monkeypatch):
    first, second = _LocalConvertible(1.0), _LocalConvertible(2.0)
    third, fourth = _ConvertibleBase(3.0), _ConvertibleBase(4.0)

    @dace.program
    def caller(field: dace.float64[SIZE]):
        first(field)
        second(field)
        third(field)
        fourth(field)

    workers = _Workers(monkeypatch, WorkerKind.PROCESS)
    caller.to_sdfg()
    assert workers.results == 2
    assert [each.conversions for each in (first, second, third, fourth)] == [1, 1, 0, 0]


@all_kinds
def test_errors_are_the_same(monkeypatch, kind):

    class Failing(_ConvertibleBase):
        def __sdfg__(self, *args, **kwargs):
            raise ValueError("This object has no SDFG")

    failing, other = Failing(1.0), _ConvertibleBase(2.0)

    @dace.program
    def caller(field: dace.float64[SIZE]):
        other(field)
        failing(field)

    _Workers(monkeypatch, kind)
    with pytest.raises(ValueError, match="This object has no SDFG"):
        caller.to_sdfg()


@needs_processes
def test_warnings_in_the_order_of_calls(monkeypatch):

    class Noisy(_ConvertibleBase):
        def __sdfg__(self, *args, **kwargs):
            time.sleep(0.2 / self.value)  # The first one is the last to finish
            warnings.warn(f"Warning {self.value}")
            return super().__sdfg__(*args, **kwargs)

    first, second, third = Noisy(1.0), Noisy(2.0), Noisy(3.0)

    @dace.program
    def caller(field: dace.float64[SIZE]):
        first(field)
        second(field)
        third(field)

    workers = _Workers(monkeypatch, WorkerKind.PROCESS)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        caller.to_sdfg()
    assert workers.results == 3
    messages = [str(each.message) for each in recorded if str(each.message).startswith("Warning ")]
    assert messages == ["Warning 1.0", "Warning 2.0", "Warning 3.0"]


@all_kinds
def test_callbacks_use_the_objects_of_this_process(monkeypatch, kind):
    received = []

    class Reporter:
        def __init__(self, name: str):
            self.name = name

        @dace.method(inline=False)
        def __call__(self, field):
            field[:] = field + 1.0
            received.append((self.name, field[0]))

    class Program:
        def __init__(self):
            self.first, self.second = Reporter("first"), Reporter("second")

        @dace.method
        def __call__(self, field):
            self.first(field)
            self.second(field)

    workers = _Workers(monkeypatch, kind)
    program = Program()
    field = np.zeros((SIZE,))
    program(field)
    assert workers.results == 2
    assert np.allclose(field, 2.0)
    assert received == [("first", 1.0), ("second", 2.0)]


@all_kinds
def test_same_program_in_several_workers(monkeypatch, kind):
    """Two workers parse the same program with a callback, which must have one name in the caller."""
    calls = []

    @dace.program(inline=False)
    def report(field):
        calls.append(float(field[0]))

    @dace.program(inline=False)
    def increment(field):
        field[:] = field + 1.0
        report(field)

    @dace.program(inline=False)
    def double(field):
        field[:] = field * 2.0
        report(field)

    @dace.program
    def caller(field: dace.float64[SIZE]):
        increment(field)
        double(field)

    expected = caller.to_sdfg(simplify=False)
    workers = _Workers(monkeypatch, kind)
    sdfg = caller.to_sdfg(simplify=False)
    assert workers.results == 2
    assert len(sdfg.callback_objects) == 1
    assert sdfg.callback_objects.keys() == expected.callback_objects.keys()

    field = np.ones((SIZE,))
    sdfg(field=field)
    assert calls == [2.0, 4.0]


def test_different_callbacks_with_one_name():
    """The same method of two objects results in callbacks with one name, which call different objects."""
    received = []

    class Reporter:
        def __init__(self, name: str):
            self.name = name

        @dace.method(inline=False)
        def __call__(self, field):
            received.append((self.name, float(field[0])))

    first, second = Reporter("first"), Reporter("second")

    @dace.program
    def caller(field: dace.float64[SIZE]):
        first(field)
        second(field)

    caller(np.ones((SIZE,)))
    assert received == [("first", 1.0), ("second", 1.0)]


def test_objects_are_not_copied():
    """Callbacks must not use a copy of an object that the program can change, so such results are not sent."""

    class Settings(dict):
        def update_all(self):
            pass

    items, settings = [], Settings()
    template = compile("def callback(): return value", "callback", "exec").co_consts[0]

    def callback(value):
        return types.FunctionType(template, {"value": value}, "callback")

    refused = [items.append, settings, settings.get, settings.update_all, np.zeros(3)]
    for value in refused + [items, (1, items), bytearray(b"1")]:
        with pytest.raises((pickle.PicklingError, TypeError)):
            parallel_calls._serialize(callback(value), {})
        # The other process has the same object
        shared = {id(value): value}
        received = parallel_calls._deserialize(parallel_calls._serialize(callback(value), shared), shared)
        assert received() is value
    shared = {id(settings): settings}  # Python creates a new object for each access to a method
    received = parallel_calls._deserialize(parallel_calls._serialize(callback(settings.update_all), shared), shared)
    assert received().__self__ is settings
    for value in (3, 1.5, "text", (1, 2), None, len, dict, NotImplementedError, np.float32(2)):
        assert parallel_calls._deserialize(parallel_calls._serialize(callback(value), {}), {})() == value


def _run(groups, kind, jobs):
    budget = parse_workers.WorkerBudget(jobs)
    try:
        return parse_workers.run_groups(groups, kind, budget)
    finally:
        budget.close()


@all_kinds
def test_groups_run_in_order(kind):
    def task(group, position):
        return lambda: (group, position, os.getpid(), threading.get_ident())

    groups = [[task(group, position) for position in range(3)] for group in range(5)]
    results = _run(groups, kind, jobs=2)
    assert {key: result.value[:2] for key, result in results.items()} == {
        (group, position): (group, position) for group in range(5) for position in range(3)
    }
    for group in range(5):  # The tasks of a group run in one worker
        assert len({results[group, position].value[2:] for position in range(3)}) == 1
    here = os.getpid(), threading.get_ident()
    assert all(result.value[2:] != here for result in results.values())


@all_kinds
def test_failed_tasks_have_no_result(kind):
    def failing():
        raise ValueError

    results = _run([[lambda: 1, failing, lambda: 3], [lambda: 4]], kind, jobs=2)
    assert {key: result.value for key, result in results.items()} == {(0, 0): 1, (0, 2): 3, (1, 0): 4}


@needs_processes
def test_crashed_worker():
    results = _run([[lambda: os._exit(1)], [lambda: 2], [lambda: 3]], WorkerKind.PROCESS, jobs=2)
    assert {key: result.value for key, result in results.items()} == {(1, 0): 2, (2, 0): 3}


@all_kinds
def test_nested_workers_share_the_limit(kind, tmp_path):
    """Workers start workers, and the total number of tasks that run at the same time stays within the limit."""
    jobs = 3
    budget = parse_workers.WorkerBudget(jobs)

    def leaf(name):
        def run():
            (tmp_path / name).touch()
            running = len(os.listdir(tmp_path))
            time.sleep(0.02)
            (tmp_path / name).unlink()
            return running

        return run

    def nested(outer):
        def run():
            groups = [[leaf(f"{outer}_{inner}")] for inner in range(4)]
            return [each.value for each in parse_workers.run_groups(groups, kind, budget).values()]

        return run

    try:
        results = parse_workers.run_groups([[nested(outer)] for outer in range(4)], kind, budget)
    finally:
        budget.close()
    running = [number for result in results.values() for number in result.value]
    assert len(running) == 16
    assert 1 < max(running) <= jobs


def _count_down(field):
    """A function that calls itself, which runs in Python."""
    if field[0] > 0:
        field[0] -= 1
        _count_down(field)


class _Countdown:
    def __init__(self, factor: float):
        self.scale = _Scale(factor)

    @dace.method(inline=False)
    def __call__(self, field):
        self.scale(field)
        _count_down(field)


@all_kinds
def test_recursion(monkeypatch, kind):
    first, second = _Countdown(2.0), _Countdown(3.0)

    @dace.program
    def program(field):
        first(field)
        second(field)

    field = np.arange(3, SIZE + 3, dtype=np.float64)
    expected_sdfg = program.to_sdfg(field, simplify=False)
    workers = _Workers(monkeypatch, kind)
    sdfg = program.to_sdfg(field, simplify=False)
    assert workers.results >= 2
    assert len(list(sdfg.all_sdfgs_recursive())) == len(list(expected_sdfg.all_sdfgs_recursive()))
    assert len(sdfg.callback_mapping) == len(expected_sdfg.callback_mapping) > 0

    expected = field.copy()
    for factor in (2.0, 3.0):
        expected = expected * factor + factor / 2
        expected[0] -= np.ceil(expected[0])
    program(field)
    assert np.allclose(field, expected)


class _Multiply:
    """A method without arrays of its own, which is equal for objects with the same factor."""

    def __init__(self, factor: float):
        self.factor = factor

    @dace.method(inline=False)
    def __call__(self, field):
        field[:] = field * self.factor


class _Reports:
    """A method that calls Python several times in a row."""

    def __init__(self, factor: float):
        self.scale = _Scale(factor)

    @dace.method(inline=False)
    def __call__(self, field):
        self.scale(field)
        print(end="")
        print(end="")


@all_kinds
@pytest.mark.parametrize("separate", (False, True))
def test_workers_use_the_current_configuration(monkeypatch, kind, separate):
    first, second = _Reports(2.0), _Reports(3.0)

    @dace.program
    def program(field):
        first(field)
        second(field)

    field = np.ones(SIZE)
    with dace.config.set_temporary("frontend", "dont_fuse_callbacks", value=separate):
        expected_sdfg = program.to_sdfg(field, simplify=False)
        workers = _Workers(monkeypatch, kind)
        sdfg = program.to_sdfg(field, simplify=False)
    assert workers.results >= 2
    calls = [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and "callback" in node.code.as_string
    ]
    assert len(calls) == (4 if separate else 2)
    assert _without_identifiers(sdfg.to_json()) == _without_identifiers(expected_sdfg.to_json())


class _Wrapper:
    """An object that adds the closure of a program to its arguments, which is only known after parsing it once."""

    def __init__(self, program):
        self.program = program

    def __sdfg__(self, *args, **kwargs):
        return self.program.to_sdfg(*args, simplify=False, save=False, **self.program.__sdfg_closure__(), **kwargs)

    def __sdfg_closure__(self, reevaluate=None):
        return self.program.__sdfg_closure__(reevaluate)

    def __sdfg_signature__(self):
        return self.program.argnames, self.program.constant_args

    def closure_resolver(self, constant_args, given_args, parent_closure=None):
        return self.program.closure_resolver(constant_args, given_args, parent_closure)


@pytest.mark.parametrize("kind", [None, pytest.param(WorkerKind.PROCESS, marks=needs_processes), WorkerKind.THREAD])
def test_programs_are_parsed_once(monkeypatch, kind):
    objects = [_Multiply(2.0), _Multiply(2.0), _Outer(), _Reports(3.0)]
    first, second, outer, last = (_Wrapper(each.__call__) for each in objects)

    @dace.program
    def program(field, table):
        first(field)
        second(field)
        outer(field, table)
        last(field)
        first(field)

    expected_sdfg = program.to_sdfg(*_arguments(), simplify=False)
    parsed = []
    parse = parser.DaceProgram._parse_preprocessed

    def recording(self, *args):
        parsed.append(self.name)
        return parse(self, *args)

    monkeypatch.setattr(parser.DaceProgram, "_parse_preprocessed", recording)
    if kind is not None:
        workers = _Workers(monkeypatch, kind)
    sdfg = program.to_sdfg(*_arguments(), simplify=False)
    assert kind is None or workers.results >= 4
    if kind is not WorkerKind.PROCESS:  # The list does not contain what other processes parse
        assert sum("_Multiply_" in name for name in parsed) == 1
        assert sum("_Scale_" in name for name in parsed) == 4  # Each object has another array
        assert sum("_Reports_" in name for name in parsed) == 1
        assert sum("_Outer_" in name for name in parsed) == 1
    assert _without_identifiers(sdfg.to_json()) == _without_identifiers(expected_sdfg.to_json())


def test_waiting_for_a_lock_does_not_block_other_workers():
    """A worker holds a lock and waits for the budget, while another one waits for the lock."""
    budget = parse_workers.WorkerBudget(2)  # One worker in addition to the current thread
    lock = threading.RLock()
    is_waiting = threading.Event()

    def other():
        budget.acquire()
        is_waiting.set()
        with budget.wait_for(lock):
            pass
        budget.release()

    thread = threading.Thread(target=other, daemon=True)
    with budget.wait_for(lock):
        thread.start()
        assert is_waiting.wait(timeout=30)
        acquired = threading.Event()

        def acquire():
            budget.acquire()
            acquired.set()

        threading.Thread(target=acquire, daemon=True).start()
        assert acquired.wait(timeout=30)
        budget.release()
    thread.join(timeout=30)
    assert not thread.is_alive()
    budget.close()


def test_small_programs_do_not_use_workers(monkeypatch):
    monkeypatch.setattr(parallel_calls, "MINIMUM_CODE_SIZE", 10000)
    workers = _Workers(monkeypatch, WorkerKind.THREAD)
    _Program().__call__.to_sdfg(*_arguments(), simplify=False)
    assert workers.results == 0


@needs_processes
def test_processes_are_only_used_if_selected():
    if parse_workers.available_worker_kind() is WorkerKind.THREAD:
        return
    threads = (each for each in threading.enumerate() if each is not threading.current_thread())
    if any(not parse_workers.is_progress_thread(each) for each in threads):
        # The condition of ``needs_processes`` when the test runs. See ``test_other_threads_prevent_processes``
        pytest.skip("A thread of an earlier test is still alive, so that this process cannot be copied")
    assert parse_workers.available_worker_kind() is WorkerKind.PROCESS
    with dace.config.set_temporary("frontend", "parse_workers", value="auto"):
        assert parse_workers.available_worker_kind() is None


def test_other_threads_prevent_processes():
    if parse_workers.available_worker_kind() is WorkerKind.THREAD:
        return
    finish = threading.Event()
    thread = threading.Thread(target=finish.wait)
    thread.start()
    try:
        assert parse_workers.available_worker_kind() is None
    finally:
        finish.set()
        thread.join()


def test_arguments_key():
    first, second = dace.float64[SIZE], dace.data.Array(dace.float64, (SIZE,))
    key = parse_session.arguments_key
    assert key((second,), {}) == key((copy.deepcopy(second),), {})
    assert key((dace.data.Array(dace.float32, (SIZE,)),), {}) != key((second,), {})
    assert key((1,), {}) != key((1.0,), {}) != key((True,), {})
    assert key((), {"a": 1, "b": 2}) == key((), {"b": 2, "a": 1})
    assert hash(key((first,), {})) is not None


def test_save_replaces_the_file(tmp_path):
    """Other processes never see an incomplete file."""
    sdfg = dace.SDFG("saved")
    sdfg.add_state()
    path = tmp_path / "saved.sdfg"
    path.write_text("previous")
    path.chmod(0o640)
    sdfg.save(str(path))
    assert SDFG.from_file(str(path)).name == "saved"
    assert os.listdir(tmp_path) == ["saved.sdfg"]
    assert path.stat().st_mode & 0o777 == 0o640


if __name__ == "__main__":
    pytest.main([__file__])
