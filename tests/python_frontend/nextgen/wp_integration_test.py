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


# WP7 together with the alias registry, lists and transactions


def _twice(x):
    return eval("lambda y: y * 2")(x)


def _to_list(x):
    return eval("lambda y: list(y)")(x)


def _increment_first(x):
    eval("lambda y: y.__setitem__(0, y[0] + 100)")(x)
    return x


@program(callbacks=3)
def callback_rebinds_viewed_array(A: dace.float64[6]):
    """The result has its own container, and the view still refers to the previous array."""
    a = A + 0.0
    v = a[1:3]
    a = _twice(a)
    v[0] = 50.0
    a[1] = 7.0
    return v + a[1]


@program(callbacks=1)
def callback_returns_its_argument(A: dace.float64[6]):
    """The object that replaces ``a`` is still the array of ``b``."""
    a = A + 0.0
    b = a
    a = _increment_first(a)
    b[1] = 9.0
    a[2] = 3.0
    return b


@program(callbacks=1)
def reversed_view_updated_in_callback(A: dace.float64[6]):
    r = A[::-1]
    try:
        r += np.arange(6)
        r = r * 2
    except ValueError:
        pass
    return A


@program(callbacks=3)
def none_or_the_same_array(A: dace.float64[6]):
    x = None
    if A[0] > 0.5:
        x = A
    n = 0
    if x is A:
        n = 1
    if x is None:
        n = n + 10
    return A * n


@program(callbacks=6)
def optional_list(A: dace.float64[6]):
    xs = None
    if A[1] > 100:
        xs = [1.0]
    if xs is None:
        xs = []
    xs.append(A[2])
    return A * len(xs)


@program(callbacks=11)
def callback_rebinds_shared_list(A: dace.float64[6]):
    xs = [1.0, 2.0]
    ys = xs
    xs = _to_list(xs)
    xs.append(5.0)
    ys.append(6.0)
    ys.append(6.0)
    return A * (10 * len(xs) + len(ys))


@program()
def constant_in_loop_with_exchange(A: dace.float64[6]):
    """The loop is lowered again for the references, and the branches assign different numbers."""
    u, v = A + 1.0, A * 2.0
    k = 0
    for i in range(3):
        u, v = v, u
        if A[i] > 1.5:
            k = 1
        else:
            k = 2
        u[k] = k + 0.5
    return u - v + k


@program(callbacks=3)
def python_object_in_sequence_of_branch(A: dace.float64[6]):
    """A sequence with a number and a Python object cannot be stored in an array."""
    x = _twice(A[0])
    pair = [1, 3]
    n = A[1]
    if A[2] > 0.5:
        pair = [n, x]
    return A * pair[1]


@program(callbacks=1)
def view_modified_in_loop_with_unseen_number(A: dace.float64[6]):
    n = 0
    a = A + 0.0
    v = a[2:4]
    for i in range(3):
        try:
            n = n + 1
            a[n] = 100.0 * n
        except ValueError:
            n = 0
        v[0] += 1
    return a + n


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
