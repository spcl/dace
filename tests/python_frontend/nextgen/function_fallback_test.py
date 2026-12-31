# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests the levels at which code that cannot be compiled runs in the Python interpreter: statements, assignments to
variables of other scopes, called functions, and entire programs. Each test compares a program with the same function in
CPython.
"""

import asyncio
import copy
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

import dace
from dace.frontend.python.common import CallbackNotAllowedError, DaceSyntaxError

COUNTER = 1
VALUES = np.arange(3.0)
WHOLE_PROGRAM = "runs the entire program"


class Counter:
    def __init__(self) -> None:
        self.count = 0
        self.items = [1, 2, 3]
        self.names = {"a": 1}
        self.first, self.second = np.ones(4), np.full(4, 5.0)

    def swap(self) -> None:
        self.first, self.second = self.second, self.first

    @dace.method
    def countdown(self, a: dace.float64[4], n: dace.int64):
        self.count += 1
        if n > 0:
            self.countdown(a, n - 1)
        a[0] += n


OBJECT = Counter()


def reset() -> None:
    global COUNTER, VALUES
    COUNTER, VALUES = 1, np.arange(3.0)
    OBJECT.__init__()
    globals().pop("CREATED", None)


def state() -> Any:
    return copy.deepcopy([COUNTER, VALUES, vars(OBJECT), globals().get("CREATED")])


@contextmanager
def fallback_allowed() -> Iterator[list[str]]:
    """Allows running entire programs in the interpreter, and yields the list of warnings about it."""
    messages: list[str] = []
    with dace.config.set_temporary("frontend", "strict_fallback", value=False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield messages
    messages += [str(each.message) for each in caught if WHOLE_PROGRAM in str(each.message)]


def compare(function: Callable[..., Any], *arguments: Any) -> None:
    """Calls a function with each argument in CPython, and as one program."""
    results = []
    for callee in (function, dace.program(function)):
        reset()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            returned = [callee(argument) for argument in arguments]
        results.append((returned, state()))
    (expected, expected_state), (actual, actual_state) = results
    for first, second in zip(expected, actual):
        first, second = (each if isinstance(each, tuple) else (each,) for each in (first, second))
        assert len(first) == len(second)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(np.ravel(left), np.ravel(right))
    np.testing.assert_equal(actual_state, expected_state)


# Statements


def scaled(n, k=1, m=0):
    return n * k + m


def test_double_starred_call():

    def function(n):
        options = {"k": 2}
        return scaled(n, **options, **{"m": n})

    compare(function, 3, 4)


def test_forwarded_keywords():

    @dace.program
    def forward(n: dace.int64, **options):
        return scaled(n, **options)

    assert forward(3, k=5) == 15


def test_nested_generator():

    def function(n):
        def pairs():
            received = yield n
            yield received * 2

        generator = pairs()
        first = next(generator)
        return first, generator.send(21)

    compare(function, 3)


def test_generator_is_lazy():

    def function(n):
        log = []

        def source():
            for i in range(n):
                log.append(i)
                yield i

        generator = source()
        next(generator)
        next(generator)
        return len(log)

    compare(function, 5)


def test_nested_coroutine():

    def function(n):
        async def work():
            await asyncio.sleep(0)
            return n * 2

        return asyncio.run(work())

    compare(function, 4)


async def scale_later(a):
    await asyncio.sleep(0)
    return 2.0 * a


def test_coroutine_is_not_awaited():
    """As in Python, calling an ``async`` function returns a coroutine."""

    def function(n):
        coroutine = scale_later(n)
        return asyncio.run(coroutine)

    compare(function, 4)


def test_index_of_augmented_assignment_runs_once():

    def function(n):
        a = np.zeros(n)
        calls = [0]

        def index():
            calls[0] += 1
            return calls[0]

        a[index()] += 10
        return calls[0], a[1], a[2]

    compare(function, 5)


def test_list_changed_by_nested_function():

    def function(n):
        values = [1]
        if n > 2:

            def extend():
                values.append(4)

            extend()
        return len(values)

    compare(function, 1, 3)


def test_alias_of_list_changed_by_nested_function():

    def function(n):
        values = [1, 2]
        other = values
        nested = [values, n]

        def change():
            values[0] = n

        change()
        return other[0], values[0], len(nested), nested[0][0]

    compare(function, 3)


def test_alias_of_list_changed_by_method():

    def function(n):
        values = [1, 2, 3]
        other = values
        other.append(n)
        part = values[:]
        part.append(99)
        part[0] = 7
        return len(values), values[3], len(part), part[0], values[0]

    compare(function, 3)


# Global variables


def read_counter():
    return COUNTER * 10


def set_counter(value):
    global COUNTER
    COUNTER = value


def test_global_update():

    def function(n):
        global COUNTER
        for i in range(n):
            COUNTER += i + 1
        return COUNTER

    compare(function, 3, 4)


def test_global_changes_type():

    def function(n):
        global COUNTER
        before = COUNTER
        COUNTER = COUNTER + 0.5
        return before, COUNTER

    compare(function, 3, 4)


def test_global_is_visible_to_callees():

    def function(n):
        global COUNTER
        before = COUNTER
        set_counter(n)
        COUNTER += 1
        return before, COUNTER, read_counter()

    compare(function, 3, 4)


def test_global_in_nested_function():

    def function(n):
        COUNTER = 100  # noqa: F841

        def update():
            global COUNTER
            COUNTER += n
            return COUNTER

        result = update()
        return result, COUNTER

    compare(function, 3, 4)


def test_new_global():

    def function(n):
        global CREATED
        CREATED = n
        CREATED += 1
        return CREATED

    compare(function, 3, 4)


def test_global_array():

    def function(n):
        global VALUES
        VALUES = VALUES + n
        return VALUES.sum()

    compare(function, 3, 4)


def test_global_loop_variable():

    def function(n):
        global COUNTER
        for COUNTER in range(n):
            pass
        return COUNTER

    compare(function, 3, 4)


# Nonlocal variables


def test_nonlocal_evaluation_order():

    def function(n):
        count = 0

        def bump(by):
            nonlocal count
            count += by
            return count

        return count + bump(n), bump(1) + count, count

    compare(function, 3, 4)


def test_nonlocal_parameter():

    def function(n):
        def twice():
            nonlocal n
            n = n * 2

        twice()
        twice()
        return n

    compare(function, 3, 4)


def test_nonlocal_in_control_flow():

    def function(n):
        value = 0.5

        def twice():
            nonlocal value
            value *= 2

        for _ in range(n):
            twice()
        if value > 3:
            value = value + 1
        return value

    compare(function, 2, 4)


def test_nonlocal_array():

    def function(n):
        a = np.zeros(3)

        def replace(value):
            nonlocal a
            a = np.full(3, value)

        replace(4.0)
        b = np.zeros(3)
        b[:] = a + n
        return b

    compare(function, 3)


def test_nonlocal_of_another_function():
    """The variable ``x`` of the program is not the one that the innermost function assigns."""

    def function(n):
        def outer():
            x = 1

            def inner():
                nonlocal x
                x += n

            inner()
            inner()
            return x

        x = 50
        return outer(), x

    compare(function, 3)


def test_nonlocal_of_enclosing_function():
    count = 0

    @dace.program
    def function(n: dace.int64):
        nonlocal count
        count += n
        count = count * 2

    function(3)
    function(1)
    assert count == 14


# Attributes


def test_assigned_attributes():

    def function(n):
        OBJECT.count += n
        OBJECT.count = OBJECT.count * 2
        OBJECT.items[1] = n
        OBJECT.names["a"] += n
        OBJECT.names["b"] = 5
        OBJECT.first += 1
        return OBJECT.count, OBJECT.items[1], OBJECT.names["a"], OBJECT.first[0]

    compare(function, 3, 4)


# Called functions


class Model:
    def __init__(self) -> None:
        self.calls = []

    @dace.method
    def create(self, a: dace.float64[4]):
        self.created = a * 2
        self.calls.append(1)
        return a[0]

    @dace.method
    def run(self, a: dace.float64[4]):
        return self.create(a) + 1


@pytest.mark.parametrize("strict", [False, True])
def test_callee_that_cannot_be_inlined(strict):
    """The interpreter runs the original method, instead of trying to compile it again."""
    model = Model()
    with dace.config.set_temporary("frontend", "strict_fallback", value=strict):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert model.run(np.ones(4)) == 2
    messages = [str(each.message) for each in caught]
    assert sum("cannot compile the function" in each for each in messages) == 1
    assert not any(WHOLE_PROGRAM in each for each in messages)
    assert np.all(model.created == 2) and model.calls == [1]


@dace.program
def flatten(a):
    a.shape = 4
    a[0] = 5


def test_callee_that_changes_shape_of_argument():
    """A callback would not change the shape in the calling program."""

    @dace.program
    def function(a):
        b = a * 2
        flatten(b)
        return b

    with pytest.raises(DaceSyntaxError, match="Cannot change the shape"):
        function(np.ones((2, 2)))
    with fallback_allowed() as messages:
        result = function(np.ones((2, 2)))
    assert "shape" in messages[0]
    assert result.shape == (4,) and np.all(result == [5, 2, 2, 2])


@dace.program
def update_global(a: dace.float64[4]):
    global COUNTER
    COUNTER += 1
    a[0] += COUNTER


def test_callee_that_assigns_global():

    def function(n):
        a = np.zeros(4)
        update_global(a)
        update_global(a)
        return a[0] + COUNTER

    compare(function, 3)


@dace.program
def generate(a: dace.float64[4]):
    yield a[1] + 1


def test_generator_callee():

    @dace.program
    def function(a: dace.float64[4]):
        values = list(generate(a))
        return values[0]

    assert function(np.ones(4)) == 2


@dace.program
def countdown(a: dace.float64[4], n: dace.int64):
    if n > 0:
        a[0] += n
        countdown(a, n - 1)


def test_recursive_program():
    for n in (4, 2):
        a = np.zeros(4)
        countdown(a, n)
        assert a[0] == n * (n + 1) / 2


def test_recursive_method():
    reset()
    a = np.zeros(4)
    OBJECT.countdown(a, 3)
    assert a[0] == 6 and OBJECT.count == 4


# Programs


def test_generator_program():

    @dace.program
    def function(n):
        for i in range(n):
            yield i * 2

    with fallback_allowed() as messages:
        assert list(function(4)) == [0, 2, 4, 6]
        assert list(function(4)) == [0, 2, 4, 6]
    assert len(messages) == 1 and "Yield" in messages[0]
    with pytest.raises(TypeError, match="Yield"):
        function(4)
    with pytest.raises(TypeError, match="Yield"):
        function.to_sdfg(4)


def test_coroutine_program():

    @dace.program
    async def function(n):
        await asyncio.sleep(0)
        return n + 1

    with fallback_allowed() as messages:
        assert asyncio.run(function(4)) == 5
    assert len(messages) == 1


def test_program_that_cannot_be_compiled():
    calls = []

    @dace.program
    def function(a: dace.float64[4], n: dace.int64):
        global CREATED
        import math as CREATED

        calls.append(n)
        if n > 5:
            raise ValueError("too large")
        return a[0] + n

    with fallback_allowed() as messages:
        assert function(np.ones(4), 1) == 2
        assert function(np.ones(4), n=2) == 3
        with pytest.raises(ValueError, match="too large") as error:
            function(np.ones(4), 9)
        assert error.value.__context__ is None
    assert len(messages) == 1 and "CREATED" in messages[0]
    assert calls == [1, 2, 9]
    reset()


def test_method_that_cannot_be_compiled():

    class Solver:
        def __init__(self) -> None:
            self.first, self.second = np.ones(4), np.zeros(4)
            self.calls = 0

        @dace.method
        def step(self, out: dace.float64[4]):
            global CREATED
            import math as CREATED

            self.calls += 1
            out[:] = self.first + self.calls

    solver, out = Solver(), np.zeros(4)
    with fallback_allowed():
        solver.step(out)
        solver.step(out)
    assert solver.calls == 2 and np.all(out == 3)
    reset()


def test_program_does_not_run_twice():
    """An exception while the program runs is not a reason to run it again."""
    calls = []

    def fail(a):
        calls.append(1)
        raise KeyError("failed")

    @dace.program
    def function(a: dace.float64[4]):
        fail(a)

    with fallback_allowed() as messages:
        with pytest.raises(KeyError, match="failed"):
            function(np.ones(4))
    assert calls == [1] and not messages


N = dace.symbol("N")


def test_no_fallback_for_symbols():
    """The interpreter does not know the values of symbols."""

    @dace.program
    def function(a: dace.float64[N]):
        global CREATED
        import math as CREATED

        return a[0] * N

    with fallback_allowed():
        with pytest.raises(DaceSyntaxError, match="CREATED"):
            function(np.ones(4))


def test_no_fallback_without_callbacks():

    @dace.program(no_callbacks=True)
    def function(a: dace.float64[4], n: dace.int64):
        global COUNTER
        COUNTER += n
        return a[0]

    with fallback_allowed():
        with pytest.raises(CallbackNotAllowedError):
            function(np.ones(4), 1)


if __name__ == "__main__":
    pytest.main([__file__])
