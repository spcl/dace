# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Regression tests for defects that were found while the work packages of the new frontend were integrated. Every program is
compared with the same function in the Python interpreter: results, arguments, and what its functions recorded.
"""

import contextlib
import copy
import functools
import warnings

import numpy as np
import pytest

import dace
from dace.frontend.python.common import KeptArrayWarning

N = dace.symbol("N")
seen = []
kept = []


def note(x):
    seen.append(float(np.sum(x)))


def note_and_add(x):
    seen.append(float(np.sum(x)))
    return x + 9


def keep(x):
    kept.append(x)


class Note:
    def __call__(self, x):
        seen.append(float(np.sum(x)))


class NoteAndDouble:
    def __call__(self, x):
        seen.append(float(np.sum(x)))
        return x * 2


class CallableProgram:
    @dace.method
    def __call__(self, x: dace.float64[4]):
        return x * 3


class Timer:
    def __init__(self, value, label="timer"):
        seen.append(("init", value, label))
        self.value = value

    def __enter__(self):
        seen.append(("enter", self.value))
        return self

    def __exit__(self, *_):
        seen.append(("exit", self.value))


@contextlib.contextmanager
def section(name, *more, factor=1):
    seen.append(("enter", name, more, factor))
    yield len(more)
    seen.append(("exit", name))


def run(function, arguments, calls):
    seen.clear()
    kept.clear()
    results = []
    for _ in range(calls):
        given = copy.deepcopy(arguments)
        results.append((function(*given), given))
    return results, list(seen), [np.array(each) for each in kept]


def flat(value):
    """Programs return numbers as arrays with one element."""
    if isinstance(value, (list, tuple)):
        return [flat(each) for each in value]
    return np.asarray(value).reshape(-1).tolist() if isinstance(value, (np.ndarray, np.generic, int, float)) else value


def compare(function, *arguments, program=None, calls=2):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled = run(program or dace.program(function), arguments, calls)
    expected = run(function, arguments, calls)
    for actual, reference in zip(compiled, expected):
        assert flat(actual) == flat(reference)


# Functions of the user with the names of built-in replacements

log = Note()
exp = NoteAndDouble()
sin = functools.partial(note_and_add)
tanh = CallableProgram()
sqrt = note_and_add


def calls_log(A):
    log(A)
    return A + 1


def calls_exp(A):
    b = exp(A)
    return b + 1


def calls_sin(A):
    b = sin(A)
    return b + 1


def calls_sqrt(A):
    b = sqrt(A)
    return b + 1


def calls_program(A):
    return tanh(A) + 1


@pytest.mark.parametrize("use_nextgen", [True, False])
@pytest.mark.parametrize("function", [calls_log, calls_exp, calls_sin, calls_sqrt, calls_program])
def test_names_of_replacements(function, use_nextgen):
    if function is calls_sin and not use_nextgen:
        pytest.skip("The classic frontend needs a type hint for the results of callbacks")
    with dace.config.set_temporary("frontend", "use_nextgen", value=use_nextgen):
        compare(function, np.arange(4.0) + 1)


def test_functions_of_libraries_are_still_replaced():
    from math import exp as math_exp

    from numpy import log as numpy_log
    from numpy import sum  # noqa: A004

    def program(A):
        return numpy_log(A) + sum(A) + math_exp(1.0) + abs(-2.0) + max(A[0], 3.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = dace.program(program)(np.arange(4.0) + 1)
    np.testing.assert_allclose(result, program(np.arange(4.0) + 1))


# Values that read what their target referred to before


def length_plus_element(A):
    values = [1, 3]
    n = len(values)
    n = n + A[2]
    return n


def updated_length(A):
    n = len(A)
    n += A[1]
    n = -n
    return n


def maximum_of_integer(A):
    n = 3
    n = max(n, A[1])
    n = np.maximum(n, A)
    n = np.dot(n, n)
    n = np.maximum(A, n)
    return n


def array_with_its_size(A):
    n = len(A)
    n = np.full(n, n)
    return n


@pytest.mark.parametrize("function", [length_plus_element, updated_length, maximum_of_integer, array_with_its_size])
def test_previous_value_of_target(function):
    compare(function, np.arange(4.0) + 0.5)


# Kept arrays


def declared_in_loop(A):
    x: dace.float64[4] = A * 1.0
    for _ in range(3):
        x = x + 1
        keep(x)
    x += 1
    return x


def declared_in_branch(A):
    x: dace.float64[4] = A * 1.0
    if A[1] > 0:
        for _ in range(3):
            x = x + 1
            keep(x)
    else:
        x = x * 3
    x[1] = 9
    return x


@pytest.mark.parametrize("function", [declared_in_loop, declared_in_branch])
def test_declared_and_kept(function):
    compare(function, np.arange(4.0))


class Box:
    def __init__(self, value):
        self.value = value


def test_persistent_arrays():
    """The next call does not overwrite an array that Python received or that is part of a returned object."""
    lifetime = dace.AllocationLifetime.Persistent

    @dace.program
    def in_object(A: dace.float64[4]):
        B = dace.define_local([4], dace.float64, lifetime=lifetime)
        B[:] = A * 2
        return Box(B)

    @dace.program
    def in_list(A: dace.float64[4]):
        B = dace.define_local([4], dace.float64, lifetime=lifetime)
        B[:] = A * 2
        return {"parts": [B[1:3]]}

    @dace.program
    def not_kept(A: dace.float64[4]):
        B = dace.define_local([4], dace.float64, lifetime=lifetime)
        B[:] = A * 2
        return B + 1

    boxes = [in_object(np.arange(4.0) + i) for i in range(3)]
    parts = [in_list(np.arange(4.0) + i)["parts"][0] for i in range(3)]
    for i in range(3):
        assert np.array_equal(boxes[i].value, (np.arange(4.0) + i) * 2)
        assert np.array_equal(parts[i], (np.arange(4.0) + i)[1:3] * 2)
    lifetimes = [
        each.lifetime for _, name, each in not_kept.to_sdfg(simplify=False).arrays_recursive() if name[0] == "B"
    ]
    assert lifetimes == [lifetime]


FACTOR = 5


def new_manager(A):
    with Timer(3.0) as timer:
        A += timer.value
    return A


def manager_with_break(A):
    for i in range(4):
        with Timer(i % 2, label="loop"):
            if A[i] > 1:
                break
            A[i] = 7
    return A


def generators(A):
    with section("first", 1, 2, factor=FACTOR) as count, section("second"):
        A[0] += count
    return A


def nested_calls(A):
    with Timer(note_and_add(1.0)):
        with np.errstate(divide="ignore"):
            A += 1
    return A


def manager_depends_on_data(A):
    with Timer(A[1]):
        A += 1
    return A


@pytest.mark.parametrize(
    "function", [new_manager, manager_with_break, generators, nested_calls, manager_depends_on_data]
)
def test_context_managers(function):
    """The program creates a context manager whenever it reaches the statement."""
    compare(function, np.arange(4.0), calls=3)


# Loops


def rebound(A, n: dace.int64):
    x = A
    for _ in range(n):
        x = x + 1
    x[0] = 7
    return x


def rebound_before_break(A, n: dace.int64):
    for _ in range(n):
        A = A * 2
        if A[2] > 5:
            break
        A = A + 1
    A[1:3] = 9
    return A


def rebound_conditionally(A, n: dace.int64):
    x = A
    while n > 0:
        if n == 2:
            x = x + 1
        n -= 1
    y = x
    y += 1
    return x


def argument_changes_after_loop(A, n: dace.int64):
    x = A
    for _ in range(n):
        x = x + 1
    A[0] = 7
    return x


def rebound_in_else(A, n: dace.int64):
    x = A
    for _ in range(n):
        x = x + 1
    else:
        x = x * 2
    x[0] = 7
    return x


def add_repeatedly(u, n):
    for _ in range(n):
        u = u + 1
    return u


def rebound_in_callee(A, n: dace.int64):
    v = add_repeatedly(A, n)
    v[0] = 7
    return v


def rebound_in_nested_loops(A, n: dace.int64):
    for t in range(3):
        for _ in range(n):
            A = A + 1
        A[t] = 5
    return A


@pytest.mark.parametrize("n", [0, 1, 3])
@pytest.mark.parametrize(
    "function",
    [
        rebound,
        rebound_before_break,
        rebound_conditionally,
        argument_changes_after_loop,
        rebound_in_else,
        rebound_in_callee,
        rebound_in_nested_loops,
    ],
)
def test_loop_that_may_not_rebind(function, n):
    compare(function, np.arange(4.0) + 1, n, calls=1)


def test_loop_without_later_changes_is_not_tracked():
    @dace.program
    def program(A: dace.float64[4], n: dace.int64):
        for _ in range(n):
            A = A + 1
        return A

    @dace.program
    def always_runs(A: dace.float64[4]):
        for _ in range(3):
            A = A + 1
        A[0] = 7
        return A

    assert "__assigned" not in program.to_schedule_tree().as_string()
    assert "__assigned" not in always_runs.to_schedule_tree().as_string()


def variable_of_empty_loop(A):
    for i in range(3):
        pass
    try:
        i = int(note_and_add(A[0]))
    except ValueError:
        pass
    return A + 1


def variable_after_empty_loop(A):
    for i in range(3):
        pass
    try:
        if A[0] > 5:
            i = int(note_and_add(A[0]))
    except ValueError:
        pass
    return A + i


def variable_in_callback(A):
    for i in range(3):
        x = A[i]
    note(i)
    return A + x


@pytest.mark.parametrize("function", [variable_of_empty_loop, variable_after_empty_loop, variable_in_callback])
def test_variable_after_loop(function):
    compare(function, np.arange(4.0))


class Item:
    def __init__(self, skip, value):
        self.skip = skip
        self.value = value


KNOWN_ITEMS = [Item(False, 1.0), Item(False, 2.0)]
SKIPPED_ITEMS = [Item(False, 1.0), Item(True, 2.0), Item(False, 4.0)]


def break_in_nested_loop(A):
    for _ in range(3):
        for x in [A[1], 4.0]:
            if x > 3:
                break
            A[0] += 1
        A[2] += 1
    return A


def continue_and_else(A):
    for i in (1, 2, 3):
        if i == 2:
            continue
        A[i] += 1
    else:
        A[0] = 9
    return A


def skipped_items(A):
    for _ in range(2):
        for item in SKIPPED_ITEMS:
            if item.skip:
                continue
            A[0] += item.value
        A[1] += 1
    return A


def known_items(A):
    for item in KNOWN_ITEMS:
        if item.skip:
            continue
        A[0] += item.value
    return A


@pytest.mark.parametrize("function", [break_in_nested_loop, continue_and_else, skipped_items, known_items])
def test_loop_over_list(function):
    """``break`` and ``continue`` belong to the loop over the list, which must not be unrolled."""
    compare(function, np.arange(4.0))


def test_loop_with_known_conditions_is_unrolled():
    code = dace.program(known_items).to_schedule_tree(np.arange(4.0)).as_string()
    assert "for " not in code and "callback" not in code


@pytest.mark.parametrize("dtype", [np.int32, np.bool_])
def test_sum_of_scalar(dtype):
    """The result has another type than the operand, although there is nothing to add."""

    def scalar(A):
        x = A[1, 0]
        return np.sum(x)

    def axis_of_size_one(A):
        return np.sum(A, axis=1)

    values = np.ones((4, 1), dtype)
    for function in (scalar, axis_of_size_one):
        result = dace.program(function)(values)
        assert result.dtype == function(values).dtype
        assert np.array_equal(result.reshape(-1), np.reshape(function(values), -1))


# Names and sizes


def keywords(double: dace.float64[4], int: dace.int64, new=3.0):
    double[1:] = double[:-1] * 2
    return double * int + new


def size_named_like_keyword(double: dace.float64[4], int: dace.int64):
    return np.zeros(int) + double[0]


def loop_named_like_keyword(double: dace.float64[4], int: dace.int64):
    for short in range(int):
        double[short] += short
    for long in dace.map[0:4]:
        double[long] += 1
    return double


@pytest.mark.parametrize("function", [keywords, size_named_like_keyword])
def test_cpp_keywords(function):
    compare(function, np.arange(4.0), 3)


def test_cpp_keywords_as_loop_variables():
    result = dace.program(loop_named_like_keyword)(np.arange(4.0), 3)
    assert np.array_equal(result, [1, 3, 5, 4])


def test_cpp_keywords_of_called_programs():
    @dace.program(inline=False)
    def nested(double: dace.float64[4], short: dace.float64):
        double += short

    @dace.program
    def program(new: dace.float64[4], double_: dace.float64[4]):
        nested(new, 2.0)
        nested(double_, short=3.0)
        return new + double_

    result = program(double_=np.ones(4), new=np.arange(4.0))
    assert np.array_equal(result, np.arange(4.0) + 6)


@dace.program(inline=False)
def plus_one(A: dace.float64[N]):
    return A + 1


@dace.program(inline=False)
def first_half(A: dace.float64[N]):
    return A[: N // 2] * 2


def test_size_of_nested_results():
    @dace.program
    def program(A: dace.float64[6]):
        return first_half(plus_one(A)) + plus_one(A[:3] * 2)

    A = np.arange(6.0)
    assert np.array_equal(program(A), (A + 1)[:3] * 2 + A[:3] * 2 + 1)


# Cost and messages


@pytest.fixture
def compilations(monkeypatch):
    counted, original = [], dace.SDFG.compile

    def counting(self, *args, **kwargs):
        counted.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(dace.SDFG, "compile", counting)
    return counted


def test_growing_list_does_not_compile_again(compilations):
    history = []

    def record(x):
        history.append(Item(False, float(x)))

    @dace.program
    def program(A: dace.float64[4]):
        record(A[0])
        return A + 1

    for i in range(4):
        program(np.full(4, float(i)))
    assert [item.value for item in history] == [0, 1, 2, 3]
    assert len(compilations) == 1


def test_contents_of_used_list_are_part_of_the_key():
    """The function changes the attribute that the program reads, once the list contains the object."""

    class Model:
        scale = 1.0

    model, models = Model(), [Model()]

    def change_last():
        models[-1].scale = models[-1].scale + 1

    def program(A):
        B = A * model.scale
        change_last()
        return B + model.scale

    compiled = dace.program(program)
    assert np.array_equal(compiled(np.ones(4)), np.full(4, 2.0))
    models.append(model)
    assert np.array_equal(compiled(np.ones(4)), np.full(4, 3.0))


def test_size_of_program_cache():
    scale = 0

    def program(A):
        return A * scale

    with dace.config.set_temporary("frontend", "cache_size", value=2):
        compiled = dace.program(program)
        for scale in range(4):
            assert np.array_equal(compiled(np.ones(4)), np.full(4, scale))
    assert len(compiled._cache.cache) == 2


def test_failure_is_retried_if_a_global_changes(monkeypatch):
    mode, attempts, original = "bad", [], dace.SDFG.compile

    def compile_unless_bad(self, *args, **kwargs):
        attempts.append(mode)
        if mode == "bad":
            raise RuntimeError("late failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(dace.SDFG, "compile", compile_unless_bad)

    @dace.program
    def program(A: dace.float64[4]):
        return A + 1 if mode == "bad" else A + 2

    with dace.config.set_temporary("frontend", "strict_fallback", value=False), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = [program(np.zeros(4))[0] for _ in range(3)]
        mode = "good"
        results += [program(np.zeros(4))[0] for _ in range(3)]
    assert results == [1, 1, 1, 2, 2, 2]
    assert attempts == ["bad", "good"]


def test_warnings_after_late_failure(monkeypatch):
    """A program that is converted again does not repeat its warnings."""
    from dace.frontend.python.nextgen import late_failures

    @dace.program
    def program(A: dace.float64[4]):
        note(A)
        return A

    parsed, original = [], program._schedule_tree_from_closure

    def fail_once(*args, **kwargs):
        parsed.append(original(*args, **kwargs))
        if len(parsed) == 1:
            raise RuntimeError("late failure")
        return parsed[-1]

    monkeypatch.setattr(program, "_schedule_tree_from_closure", fail_once)
    monkeypatch.setattr(late_failures, "responsible_statement", lambda *_: ("file", 1, 0, 1, 0))
    with dace.config.set_temporary("frontend", "strict_fallback", value=False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            program(np.arange(4.0))
    messages = [str(each.message) for each in caught if "creating callback" in str(each.message)]
    assert len(parsed) == 2 and messages and len(messages) == len(set(messages))


def _kept_warnings(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dace.program(function)(np.arange(4.0))
    return [str(each.message) for each in caught if each.category is KeptArrayWarning]


def test_advice_for_containers():
    """``append`` keeps its argument, so that ``dace.readonly`` would be wrong for it."""

    @dace.readonly
    def keep_copy(x):
        kept.append(x.copy())

    def in_function(A):
        for i in range(3):
            B = A + i
            keep(B)

    def in_program(A):
        B = A + 1
        kept.append(B)

    def as_advised(A):
        for i in range(3):
            B = A + i
            keep_copy(B)

    def only_read(A):
        for i in range(3):
            B = A + i
            seen.append(sum(B.tolist()))

    (message,) = _kept_warnings(in_function)
    assert '"kept.append" in the function "keep" stores the array "x"' in message
    assert "dace.readonly(kept.append)" not in message and "store a copy" in message
    (message,) = _kept_warnings(in_program)
    assert "readonly" not in message and "in an array instead" in message
    assert not _kept_warnings(as_advised)
    assert not _kept_warnings(only_read)


if __name__ == "__main__":
    pytest.main([__file__])
