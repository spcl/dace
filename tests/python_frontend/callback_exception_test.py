# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Exceptions that Python callbacks raise reach the caller of the program.
"""

import numpy as np
import pytest

import dace


def fail(value):
    try:
        return 1 / float(value - value)
    except ZeroDivisionError:
        raise ValueError("raised by callback") from None


def make_object(value):
    try:
        return {"value": 1 / float(value - value)}
    except ZeroDivisionError:
        raise KeyError("no object") from None


def read_object(value):
    try:
        return value["value"]
    except KeyError:
        return 5.0


calls = []


def record(value):
    try:
        calls.append(value)
    except AttributeError:
        pass


def test_scalar_callback():
    @dace.program
    def program(a: dace.float64[4]):
        value: dace.float64 = fail(a[0])
        a[1] = value

    with pytest.raises(ValueError, match="raised by callback"):
        program(np.ones(4))


def test_object_callback():
    @dace.program
    def program(a: dace.float64[4]):
        result = make_object(a[0])
        value: dace.float64 = read_object(result)
        a[1] = value

    with pytest.raises(KeyError, match="no object"):
        program(np.ones(4))


def test_callback_without_arguments_or_results():
    def interrupt():
        try:
            raise KeyboardInterrupt
        finally:
            calls.append("interrupted")

    @dace.program
    def program(a: dace.float64[4]):
        interrupt()
        a[1] = 2

    with pytest.raises(KeyboardInterrupt):
        program(np.ones(4))


def test_callback_in_parallel_map():
    @dace.program
    def program(a: dace.float64[20]):
        for i in dace.map[0:20]:
            value: dace.float64 = fail(a[i])
            a[i] = value

    with pytest.raises(ValueError, match="raised by callback"):
        program(np.ones(20))


def test_no_callbacks_after_exception():
    @dace.program
    def program(a: dace.float64[4]):
        record(a[0])
        value: dace.float64 = fail(a[0])
        record(value)

    calls.clear()
    with pytest.raises(ValueError, match="raised by callback"):
        program(np.ones(4))
    assert calls == [1.0]


def test_call_after_exception():
    """The compiled program remains usable."""

    def reciprocal(value):
        try:
            return 1 / int(value)
        finally:
            calls.append(value)

    @dace.program
    def program(a: dace.float64[4]):
        value: dace.float64 = reciprocal(a[0])
        a[1] = value

    a = np.zeros(4)
    with pytest.raises(ZeroDivisionError):
        program(a)
    a[0] = 4
    program(a)
    assert a[1] == 0.25


if __name__ == "__main__":
    test_scalar_callback()
    test_object_callback()
    test_callback_without_arguments_or_results()
    test_callback_in_parallel_map()
    test_no_callbacks_after_exception()
    test_call_after_exception()
