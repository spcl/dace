# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of programs that need the mechanisms of several work packages of the fix plan at once. Every program must have the
same results as in CPython, and as many statements that become callbacks as given.
"""

import warnings

import numpy as np
import pytest

import dace

PROGRAMS = []


def program(callbacks=0):
    """Registers a program with one array argument, and its expected number of callbacks."""

    def register(function):
        PROGRAMS.append(pytest.param(function, callbacks, id=function.__name__))
        return function

    return register


# WP1 and WP3: aliases in code that is discarded and lowered again


@program(callbacks=1)
def view_used_in_loop(A: dace.float64[6]):
    """The loop must not write to a copy of ``a``, although nothing uses the view after the loop."""
    a = A + 0.0
    v = a[1:3]
    s = 0.0
    for i in range(3):
        v[0] += 1.0
        s += a[1]
        a = a * 2.0
    return s


@program(callbacks=1)
def identity_in_elif(A: dace.float64[6]):
    """The callback for ``c is b`` cannot run between two branches."""
    a = A + 0.0
    b = A * 2.0
    n = 0
    for i in range(3):
        c = a if A[0] > i else b
        if A[1] > 100:
            n += 1
        elif c is b:
            n += 10
        else:
            n += 100
    return n + 0.5


@program(callbacks=2)
def nested_exchange(A: dace.float64[6]):
    u = A + 0.0
    v = A * 2.0
    for k in range(2):
        for i in range(3):
            u[1:] = v[:-1] + 1.0
            u, v = v, u
    return u - v


@program(callbacks=1)
def view_of_previous_iteration(A: dace.float64[6]):
    a = A + 0.0
    x = a
    n = 0
    s = 0.0
    for i in range(4):
        v = a[0:5]
        if x is a:
            n += 1
        x = v
        x[0] = i
        s += a[0]
    return n + s


@program()
def reference_without_value(A: dace.float64[6]):
    """The reference ``tmp`` only gets a source in the loop, which the next iteration has to know."""
    B = A + 1.0
    ref1: dace.data.ArrayReference(dace.float64, [6]) = A
    ref2: dace.data.ArrayReference(dace.float64, [6]) = B
    tmp: dace.data.ArrayReference(dace.float64, [6])
    for i in range(3):
        ref2[1:] = ref1[:-1] + i
        tmp = ref1
        ref1 = ref2
        ref2 = tmp
    return ref1 + 0.0


@program()
def gather_from_reversed_view(A: dace.float64[6]):
    r = A[::-1]
    indices = np.array([1, 2, 0])
    B = r[indices] * 2.0
    r[0] = 99.0
    return B + A[5]


# WP1 and WP2: arrays in lists and tuples


@program(callbacks=4)
def array_in_list_is_not_overwritten(A: dace.float64[6]):
    a = A + 0.0
    values = []
    values.append(a)
    a = a * 2.0
    return values[0][1] + a[1]


@program(callbacks=5)
def array_in_list_is_the_same_object(A: dace.float64[6]):
    a = A + 0.0
    v = a[1:3]
    values = [0, 0]
    values[1] = (v, 1)
    a[1] = 50.0
    a = a * 2.0
    return values[1][0][0] + a[1]


@program(callbacks=7)
def array_in_nested_list(A: dace.float64[6]):
    a = A + 0.0
    outer = []
    inner = []
    outer.append(inner)
    inner.append(a)
    a = a * 2.0
    return outer[0][0][1] + a[1]


@program(callbacks=4)
def reversed_view_in_list(A: dace.float64[6]):
    a = A + 0.0
    values = []
    values.append(a[::-1])
    a[0] = 77.0
    return values[0][5]


@program(callbacks=9)
def list_of_new_arrays(A: dace.float64[6]):
    """Generated code would use the same memory for ``t`` in each iteration."""
    values = []
    for i in range(3):
        t = A * i
        values.append(t)
    return values[0][1] + 10 * values[1][1] + 100 * values[2][1]


@program(callbacks=9)
def list_of_rebound_array(A: dace.float64[6]):
    a = A + 0.0
    values = []
    for i in range(3):
        values.append(a)
        a = a + 1.0
    return values[0][1] + 10 * values[1][1] + 100 * values[2][1]


@program(callbacks=7)
def list_of_one_array(A: dace.float64[6]):
    """``b`` can still reuse its memory."""
    a = A + 0.0
    b = A + 1.0
    values = []
    for i in range(3):
        a[0] += 1.0
        b = b * 2.0
        values.append(a)
    return values[0][0] + 10 * values[2][0] + b[1]


@program(callbacks=9)
def assignment_before_append_in_loop(A: dace.float64[6]):
    """When ``a`` is assigned, it is only known from the previous iteration that the list contains its array."""
    a = A + 0.0
    values = []
    for i in range(3):
        a = a + 1.0
        values.append(a)
    return values[0][1] + 10 * values[1][1] + 100 * values[2][1]


@program(callbacks=6)
def array_moved_between_lists(A: dace.float64[6]):
    """One callback assigns the list ``last``, and another one stores its array in another list."""
    a = A + 0.0
    first = [a]
    second = [1]
    last = first.pop()
    second.append(last)
    a = a * 2.0
    return second[1][1] + a[1]


@program(callbacks=6)
def array_in_list_of_dictionary(A: dace.float64[6]):
    a = A + 0.0
    values = []
    named = dict(values=values)
    named["values"].append(a)
    a = a * 2.0
    return values[0][1] + a[1]


@program()
def view_in_tuple(A: dace.float64[6]):
    a = A + 0.0
    t = (a, a[::-1], 2.0)
    r = t[1]
    r[0] = 9.0
    a = a * t[2]
    return t[0][5] + t[1][0] + a[5]


@program()
def exchange_through_tuple(A: dace.float64[6]):
    u = A + 0.0
    v = A * 2.0
    for i in range(3):
        t = (v, u)
        u = t[0]
        v = t[1]
        u[0] += 1.0
    return u - v


@dace.program
def _two_results(A: dace.float64[6]):
    b = A * 2.0
    c = A * 3.0
    return b, c


@program()
def write_to_result_in_tuple(A: dace.float64[6]):
    """An element of the results of a call is the same array, also if the call becomes a nested SDFG."""
    t = _two_results(A)
    d = t[0]
    d[0] = 7.0
    e = t[1]
    e[:] = e + d
    return t[0][0] + t[1][0] + d[1]


@pytest.mark.parametrize("function, callbacks", PROGRAMS)
def test_program(function, callbacks):
    expected_argument, argument = np.arange(1.0, 7.0), np.arange(1.0, 7.0)
    expected = function(expected_argument)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = dace.program(function)(argument)
    np.testing.assert_allclose(np.squeeze(result), expected)
    np.testing.assert_allclose(argument, expected_argument)
    assert sum("creating callback" in str(each.message) for each in caught) == callbacks


if __name__ == "__main__":
    for each in PROGRAMS:
        test_program(*each.values)
