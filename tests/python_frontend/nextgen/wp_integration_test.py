# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of programs that need the mechanisms of several work packages of the fix plan at once. Every program must have the
same results as in CPython, and as many statements that become callbacks as given.
"""

import copy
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


# WP9 with the other packages: the Python type of results. Each entry is a function and an argument.

RESULTS = []


def returns(function):
    RESULTS.append(pytest.param(function, id=function.__name__))
    return function


@returns
def nested_tuple(A):
    x, y = 1, A[1]
    return A + 1, (x, y)


@returns
def nested_name(A):
    pair = (1, 2.5)
    return A + 1, pair, [1, 2]


@returns
def constant_tuple(A):
    pair = (1, 2)
    return pair


@returns
def constant_list(A):
    """The array of the result must not be the constant itself, which the program never writes."""
    values = [1, 2]
    return values


@returns
def list_of_tuples(A):
    values = [(1, 2), (3, 4)]
    return values[0], values


@returns
def empty_tuple(A):
    if A[0] > 3:
        return ()
    return (), A


@returns
def list_with_array(A):
    a = A * 2
    values = [a]
    values.append(1)
    a = a + 1
    return a, values


@returns
def arrays_in_list(A):
    values = []
    for i in range(3):
        t = A * i
        values.append(t)
    return values


@returns
def view_and_base(A):
    a = A + 0.0
    v = a[1:3]
    a[2] = 9.0
    return {"v": v, "a": a}


@returns
def reversed_view_or_none(A):
    a = A + 0.0
    if A[0] > 3:
        return None
    return a[::-1]


@returns
def optional_in_tuple(A):
    x = None
    if A[0] > 3:
        x = 3
    return x, A[0]


@returns
def number_in_loop_or_none(A):
    for i in range(6):
        if A[i] > 8:
            return i, A[i]
    return None


@returns
def try_in_loop(A):
    for i in range(6):
        try:
            if A[i] > 8:
                return A[i] * 2
        except ValueError:
            return None
    return -1


@returns
def return_in_infinite_loop(A):
    i = 0
    while True:
        i += 1
        if _twice(i) > 5:
            return {"i": i}


@returns
def return_in_region(A):
    with dace.named("region"):
        if A[0] > 3:
            return A
        else:
            return None


def _pick(a, b, c):
    if c > 3:
        return a
    return b


def _stored(a):
    values = []
    values.append(a)
    return values, (a[0], 2)


@returns
def inlined_alias_or_number(A, pick=dace.program(_pick)):
    a = A + 1.0
    first = pick(a, a, A[0])
    second = pick(a, 1, A[0])
    first[0] = 100.0
    return a, first, second


@returns
def inlined_list(A, stored=dace.program(_stored)):
    a = A + 1.0
    values, pair = stored(a)
    a[0] = 55.0
    a = a * 2
    return values, a, pair


# WP8 with the other packages: unpacking and temporaries that keep the order of evaluation


def _add_one(x):
    x[0] += 1
    return 2.0


def _append_index(values):
    values.append(1)
    return len(values)


@returns
def chained_arrays_rebound_in_loop(A):
    previous = current = np.zeros(6)
    for i in range(3):
        previous = current
        current = previous + A
    return previous, current


@returns
def unpacking_in_branches(A):
    if A[0] < 3:
        a, b = A[:2]
    else:
        a, b = 1.0, 2.0
    return a - b


@returns
def unpacked_arrays_are_the_same_objects(A):
    a, b = A + 1, A + 2
    pair = (b, a)
    a, b = pair
    a[1] = -1.0
    b = b * 3
    return a, b, pair[0], pair[1]


@returns
def unpacked_views_keep_the_array(A):
    a = A.reshape(2, 3) + 1
    x, y = a
    a = a * 2
    x[0] = 50.0
    return x, y, a


@returns
def unpacking_exchanges_arrays_in_loop(A):
    a, b = A + 1, A + 2
    for i in range(3):
        pair = (b, a)
        a, b = pair
        a[i] = -1.0
    return a, b


@returns
def unpacked_elements_of_modified_list(A):
    values = [[1.0], [2.0]]
    a, b = values
    a.append(A[0])
    return len(values[0]), values[0][1] + b[0]


@returns
def chained_names_of_modified_list(A):
    a = b = []
    a.append(A[0])
    b.append(A[1])
    return len(a), a[1] + b[0]


@returns
def unpacking_error_in_try(A):
    try:
        a, b = A[:3]
        result = a + b
    except ValueError:
        result = 5.0
    return result


@returns
def shape_and_method_in_tuple(A):
    C = A.reshape(2, 3) + 0
    return C.shape, C.sum()


@returns
def elements_before_call_in_nested_tuple(A):
    a = A + 0
    return a[0], (a[1], _add_one(a)), a[0], a


@returns
def update_reads_target_before_call(A):
    a, indices = A + 0, []
    view = a[1:3]
    a[0] += _add_one(a)
    view += _add_one(view)
    a[_append_index(indices)] *= _add_one(a)
    return a, view, len(indices)


@returns
def loop_variable_after_named_region(A):
    total = 0.0
    with dace.named("region"):
        for i in range(4):
            total += A[i]
    return i, total + i


def _assert_same(result, expected):
    if isinstance(expected, list) and isinstance(result, np.ndarray):  # Lists of constants
        assert result.tolist() == expected
    elif isinstance(expected, (list, tuple)):
        # Python objects with these types, or several results of a program
        assert isinstance(result, (list, tuple)) and len(result) == len(expected)
        for each, other in zip(result, expected):
            _assert_same(each, other)
    elif isinstance(expected, dict):
        assert isinstance(result, dict) and list(result) == list(expected)
        for key in expected:
            _assert_same(result[key], expected[key])
    elif isinstance(expected, np.ndarray):
        assert isinstance(result, np.ndarray) and result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)
    elif expected is None:
        assert result is None
    else:
        assert np.size(result) == 1
        assert np.reshape(result, -1)[0] == expected


@pytest.mark.parametrize("function", RESULTS)
def test_result(function):
    program = dace.program(function)
    callees = [callee.f for callee in function.__defaults__ or ()]
    results = []
    for start in (0.0, 5.0, 0.0):  # The program can only use different paths in different calls
        argument = np.arange(6.0) + start
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.append((program(argument.copy()), function(argument, *callees)))
    for result, expected in results:  # After the memory of the first call could be used again
        _assert_same(result, expected)


# WP5 with the other packages: arrays that Python functions keep, exceptions, and declared types of callback results

KEPT = []
KEEPING = []


def keeps(callbacks):
    """Registers a program that can pass arrays to functions that keep them, and its number of callbacks."""

    def register(function):
        KEEPING.append(pytest.param(function, callbacks, id=function.__name__))
        return function

    return register


def _in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@_in_python
def _keep(array):
    KEPT.append(array)


@_in_python
def _increment(array):
    return array + 1


@_in_python
def _change_kept():
    KEPT[0][1] = 50.0


@_in_python
def _fail_at(i, n):
    if i == n:
        raise ValueError(f"at {i}")


@keeps(callbacks=1)
def array_of_kept_view(A):
    B = A * 2
    view = B[2:5]
    _keep(view)
    B = B * 3
    return B


@keeps(callbacks=2)
def callback_assigns_declared_array(A):
    B: dace.float64[6] = A * 2
    _keep(B)
    B = _increment(B)
    B[0] = 1.0
    return B


@keeps(callbacks=1)
def loops_after_kept_array(A):
    """The loops are compiled, and use new arrays."""
    x = A * 1.0
    _keep(x)
    for i in range(3):
        for _ in range(2):
            x = x * 2
        x = x + i
    x[0] = 3.0
    return x


@keeps(callbacks=2)
def kept_array_changes_in_loop(A):
    """The loop must not use a copy of ``x`` when a function modifies the array that it kept."""
    x = A * 3
    _keep(x)
    for i in range(2):
        _change_kept()
        x = A + x
    return x


@_in_python
def _modify(array):
    array[0] = array[0] + 1


@keeps(callbacks=1)
def array_received_in_loop(A):
    """The function could keep ``x``, for which each iteration needs new memory, so the loops run in Python."""
    x = A * 1.0
    for i in range(2):
        for _ in range(3):
            _modify(x)
            x = x + 1
        x = x * 2
    return x


@keeps(callbacks=1)
def printed_array(A):
    """``print`` does not keep the array."""
    x = A * 1.0
    print(x)
    for i in range(3):
        x[1] = i + 5.0
        x = x + 1
    return x


@keeps(callbacks=7)
def kept_array_in_list(A):
    B = A + 1
    values = [B]
    _keep(B)
    B = B * 2
    values.append(B)
    _change_kept()
    return values[0][1] + values[1][1]


@keeps(callbacks=1)
def exchange_after_kept_array(A):
    u = A * 1.0
    v = A * 2.0
    _keep(u)
    for i in range(3):
        v[1:5] = u[0:4] + 1
        u, v = v, u
    return u


@keeps(callbacks=1)
def exception_in_loop(A):
    for i in range(6):
        A[i] = i + 10.0
        _fail_at(i, 3)
        A[i] = 0.0
    A[5] = 99.0


def _callee_with_exception(X, k):
    X[0] = k
    _fail_at(k, 2)
    X[1] = k
    return X[0], X[1]


@keeps(callbacks=1)
def exception_in_inlined_function(A):
    total = 0.0
    for k in range(4):
        first, second = _callee_with_exception(A, k)
        total = total + first * second
        A[5] = total
    return total


@keeps(callbacks=2)
def exception_before_returned_object(A):
    A[0] = 1.0
    if A[1] > 0:
        _fail_at(1, 1)
        A[2] = 77.0
        return {"A": A}
    A[3] = 88.0
    return None


@pytest.mark.parametrize("function, callbacks", KEEPING)
def test_kept_arrays_and_exceptions(function, callbacks):
    def run(function):
        KEPT.clear()
        argument, result, error = np.arange(1.0, 7.0), None, None
        try:
            result = function(argument)
        except ValueError as raised:
            error = str(raised)
        junk = [np.full(6, 7.0) for _ in range(50)]  # Uses the memory of arrays that do not exist anymore
        arrays = [np.copy(each) for each in KEPT]
        del junk
        return result, error, [argument, *arrays]

    expected = run(function)
    program = dace.program(function)
    for call in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = run(program)
        if call == 0:
            messages = [str(each.message) for each in caught]
            assert sum("creating callback" in message for message in messages) == callbacks
            is_loop_in_python = function in (kept_array_changes_in_loop, array_received_in_loop)
            assert any("[loop-stability]" in message for message in messages) == is_loop_in_python
        assert result[1] == expected[1]
        if expected[0] is not None:
            np.testing.assert_allclose(np.squeeze(result[0]), expected[0])
        assert len(result[2]) == len(expected[2])
        for each, other in zip(result[2], expected[2]):
            np.testing.assert_allclose(each, other)


def test_returned_object_shares_kept_array():
    """Objects that a program returns refer to its arrays without a copy, which stay allocated (WP9)."""

    def function(A):
        B = A * 2
        _keep(B)
        return {"B": B, "part": B[1:3]}

    program = dace.program(function)
    for _ in range(2):
        KEPT.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = program(np.arange(6.0))
        KEPT[0][1] = 50.0
        junk = [np.full(6, 7.0) for _ in range(50)]
        assert result["B"][1] == 50 and result["part"][0] == 50 and result["B"][5] == 10
        del junk


RESULT = []


@_in_python
def _result(array):
    return RESULT[0]


@dace.program
def declared_number(A: dace.float64[6]):
    y: dace.int64 = _result(A)
    return y + 1


@dace.program
def declared_before(A: dace.float64[6]):
    y: dace.int64 = 3
    y = _result(A)
    return y + 1


@dace.program
def declared_array(A: dace.float64[6]):
    y: dace.int64[6] = _result(A)
    return y + 1


@dace.program
def declared_return(A: dace.float64[6]) -> dace.int64:
    return _result(A)


@pytest.mark.parametrize(
    "program, fits, others",
    [
        (declared_number, 3, [2.5, None]),
        (declared_before, 3, [2.5]),
        (declared_array, np.arange(6.0), [np.full(6, 1.5)]),
        (declared_return, 3, [2.5]),
    ],
)
def test_callback_result_of_declared_type(program, fits, others):
    """A result is never converted silently, as opposed to values that generated code computes."""
    RESULT[:] = [fits]
    offset = 0 if program is declared_return else 1
    np.testing.assert_array_equal(np.squeeze(program(np.ones(6))), fits + offset)
    for value in others:
        RESULT[:] = [value]
        with pytest.raises(TypeError, match="declares the type of the result as"):
            program(np.ones(6))


# WP6 with the other packages: what runs while a program is parsed, and names of imports

CALLS = []
SCALES = [5.0]


def record(value):
    CALLS.append(value)
    return float(value) + len(CALLS)


class _Box:
    def items(self):
        return [record(1.0), 2.0]


def make_box():
    CALLS.append("box")
    return _Box()


def make_function(factor):
    CALLS.append(factor)
    return lambda value: value * factor


def nested_calls_with_literals(A):
    return A + record(record(3.0))


def literal_in_index(A):
    return A * [1.0, 2.0, 3.0][int(record(0.0)) - 1]


def literal_in_condition(A):
    if record(1.0) > 1.5:
        A += 1
    return A * (2.0 if record(1.0) > 5 else 3.0)


def loop_over_result_of_call(A):
    for value in make_box().items():
        A += value
    return A


def result_of_call_is_called(A):
    return make_function(2.0)(A)


def unrolled_loop_with_unknown_values(A):
    """The element of the array depends on data, and the type of the value is not known."""
    for i, value in zip(range(3), [record(1.0), record(2.0)]):
        A[i] += value
    return A


def total_of_calls() -> dace.float64:
    return float(sum(each for each in CALLS))


def result_of_unknown_type_in_array(A):
    """The list can change in the program, so that the type of its elements is not known."""
    record(A[0])
    A[1] = total_of_calls()
    return A


def default_list(A, values=[1, 2, 3]):
    for value in values:
        A += value
    return A * len(values)


def default_tuple_is_assigned(A, values=(1, 2)):
    if A[0] > 0:
        values = (3, 4)
    return A * values[0] + values[1]


def parameter_is_imported(A, module=None):
    if A[0] > 0:
        import math as module
    return 0.0 if module is None else 1.0


def nested_function_imports_name_of_global(A):
    def scale():
        from math import tau as SCALES

        return SCALES

    return A * scale() + SCALES[0]


@pytest.mark.parametrize(
    "function",
    [
        nested_calls_with_literals,
        literal_in_index,
        literal_in_condition,
        loop_over_result_of_call,
        result_of_call_is_called,
        unrolled_loop_with_unknown_values,
        result_of_unknown_type_in_array,
        default_list,
        default_tuple_is_assigned,
        parameter_is_imported,
        nested_function_imports_name_of_global,
    ],
    ids=lambda function: function.__name__,
)
def test_calls_run_only_when_the_program_runs(function):
    """Compares results, arguments and the order of all calls with CPython. The second call uses the cached program."""
    program = dace.program(function)
    expected_argument, argument = np.arange(1.0, 4.0), np.arange(1.0, 4.0)
    for _ in range(2):
        CALLS.clear()
        expected, expected_calls = np.copy(function(expected_argument)), list(CALLS)
        CALLS.clear()
        result = np.copy(program(argument))
        np.testing.assert_allclose(np.squeeze(result), expected)
        np.testing.assert_allclose(argument, expected_argument)
        assert CALLS == expected_calls


# WP4: variables of other scopes, attributes, and functions that cannot be compiled

TOTAL = 1
KEPT = []
SHARED = np.arange(6.0)


class _Model:
    def __init__(self):
        self.count = 1
        self.values = [1, 2]
        self.data = np.ones(6)

    def next(self):
        self.count += 1
        return self.count

    def grow(self):
        self.values[0] += 100
        return 1


MODEL = _Model()


def _append(values, value):
    values.append(value)


def _scaled(A, k=1, **others):
    return A * k + sum(others.values())


def list_in_modifying_function(A):
    values = [1.0, 2.0]
    other = values
    _append(values, A[0])
    _append(other, 3.0)
    return len(values) + other[2]


def list_kept_by_callback(A):
    values = [1.0]
    KEPT.append(values)
    values.append(5.0)
    values[0] = A[1]
    return len(values)


def global_of_different_types(A):
    global TOTAL
    if A[0] > 0:
        TOTAL = A[1]
        return TOTAL
    TOTAL = "none"
    return None


def global_in_handler(A):
    global TOTAL
    try:
        TOTAL += 1
        record(1 / (TOTAL - 2))
    except ZeroDivisionError:
        TOTAL = 100
    return TOTAL, A.sum()


def global_array_with_alias(A):
    global SHARED
    old = SHARED
    SHARED = SHARED * 2
    SHARED[0] = 50
    old[1] = 7
    return SHARED.sum() + old.sum()


def global_in_chain(A):
    global TOTAL
    x = TOTAL = A[2]
    TOTAL += x
    a, TOTAL = TOTAL, record(A[0])
    return a, TOTAL, x


def nonlocal_array_kept_by_callback(A):
    a = A * 2

    def update():
        nonlocal a
        a = a + 1
        return 3

    KEPT.append(a)
    k = update()
    a[0] = 100.0
    return a * k


def nonlocal_and_exception(A):
    n = 0

    def add(i):
        nonlocal n
        n += i
        if n > 4:
            raise ValueError(n)

    for i in range(10):
        add(i)
        A[0] = n
    return n


def generator_reads_later_value(A):
    a = A * 2

    def elements():
        for i in range(4):
            yield a[i]

    iterator = elements()
    first = next(iterator)
    a[1] = 99.0
    return first, next(iterator)


def double_starred_calls_run_once(A):
    options = dict(k=3)
    options["z"] = record(1.5)
    x = _scaled(A, **options)
    options["k"] = 1
    return x + _scaled(A, **options) + _scaled(A, **{"k": record(2)}, m=record(3))


def attribute_is_read_before_value(A):
    A[MODEL.next() % 4] += MODEL.next()
    MODEL.count += MODEL.next()
    MODEL.values[0] += MODEL.grow()
    return MODEL.count, MODEL.values[0]


def attributes_in_loop(A):
    for i in range(3):
        MODEL.count += i
        MODEL.data = MODEL.data * 2
        MODEL.data[i] += 1
        MODEL.values.append(MODEL.count)
    return MODEL.count + MODEL.data[0]


def _plain(value):
    if isinstance(value, (tuple, list)):
        return [_plain(each) for each in value]
    return value if value is None or isinstance(value, str) else np.squeeze(np.array(value))


def _run_twice(function):
    """Runs a function twice, and returns the results or exceptions, and what the function changed."""
    global TOTAL, SHARED
    TOTAL, SHARED = 1, np.arange(6.0)
    KEPT.clear()
    CALLS.clear()
    MODEL.__init__()
    outcome, argument = [], np.arange(6.0)
    for _ in range(2):
        try:
            result = _plain(function(argument))
        except ValueError as error:
            result = [type(error).__name__, str(error)]
        state = [argument, TOTAL, SHARED, KEPT, CALLS, vars(MODEL)]
        outcome.append(copy.deepcopy([result, state]))
        TOTAL, MODEL.count = 5, 7  # Cached programs must use the new values
    return outcome


@pytest.mark.parametrize(
    "function",
    [
        list_in_modifying_function,
        list_kept_by_callback,
        global_of_different_types,
        global_in_handler,
        global_array_with_alias,
        global_in_chain,
        nonlocal_array_kept_by_callback,
        nonlocal_and_exception,
        generator_reads_later_value,
        double_starred_calls_run_once,
        attribute_is_read_before_value,
        attributes_in_loop,
    ],
    ids=lambda function: function.__name__,
)
def test_outer_variables(function):
    expected = _run_twice(function)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = _run_twice(dace.program(function))
    np.testing.assert_equal(actual, expected)


# WP11 and WP16: the types of what callbacks receive


class _Recorder:
    """Has the name of a replacement below, and stores the types and values of its arguments."""

    def __call__(self, scalar, array):
        CALLS.append((type(scalar).__name__, float(scalar), type(array).__name__, array.tolist()))


class _Timer:
    def __init__(self, value):
        CALLS.append(value)

    def __enter__(self):
        CALLS.append("enter")
        return self

    def __exit__(self, *_):
        CALLS.append("exit")


log = _Recorder()


def object_named_log(A: dace.float64[6]):
    s = A[0]
    for i in range(3):
        s = s + A[i + 1]
        log(s, A)
        A[i] += 1
    log(2.5, A)
    return s


def class_in_with(A: dace.float64[6]):
    class Vector:
        def __init__(self, x):
            self.x = x

        def twice(self):
            return self.x * 2

    with _Timer(3.0):
        v = Vector(A[1])
        log(v.twice(), A)
        B = A * 2
    log(v.x, B)
    return B


def nested_function_and_kept_array(A: dace.float64[6]):
    factor = A[1]

    def store(x):
        KEPT.append(x)
        log(factor, x)

    for i in range(3):
        t = A + i
        store(t)
        t[0] = 9
    factor = 2.0
    store(A * 3)
    return A * 2


def list_named_like_keyword(double, A: dace.float64[6]):
    """The elements are Python numbers, although the container has another name."""
    log(double[1], A)
    return A * double[0]


@pytest.mark.parametrize(
    "function", [object_named_log, class_in_with, nested_function_and_kept_array, list_named_like_keyword]
)
def test_types_in_callbacks(function):
    def run(program):
        CALLS.clear()
        KEPT.clear()
        array, outcome = np.arange(6.0), []
        arguments = [[1.5, 2.5], array] if function is list_named_like_keyword else [array]
        for _ in range(2):
            outcome.append(_plain(program(*arguments)))
        return copy.deepcopy([outcome, array, CALLS, KEPT])

    expected = run(function)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = run(dace.program(function))
    np.testing.assert_equal(actual, expected)


# WP10 with the objects and kept arrays of the other packages


def sizes_of_slices(A: dace.float64[6]):
    """The sizes contain functions that the interpreter does not have (``pyindex``, and the maximum of a broadcast)."""
    n = int(A[5]) - 7
    v = A[1:n]
    CALLS.append((len(v), v.tolist()))
    s = v.shape
    CALLS.append(s)
    CALLS.append(A[1:n][::-1].tolist())
    w = A[: int(A[3])] + A[: int(A[1])]
    CALLS.append(len(w))
    return A * v.shape[0] + np.mean(v) + float(len(v))


def error_with_size(A: dace.float64[6]):
    n = int(A[5])
    v = A[1:n]
    if v.shape[0] < 100:
        raise ValueError(f"{v.shape[0]} elements")


def absolute_boolean(A: dace.float64[6]):
    flag = True
    CALLS.append(abs(flag))
    CALLS.append(-flag)
    CALLS.append(flag + flag + 1)
    return A * abs(flag)


def kept_part_of_split(A: dace.float64[6]):
    B = A * 2
    for i in range(3):
        parts = np.split(B, 2)
        KEPT.append(parts[1])
        parts[1][0] += i
        log(parts[1][0], parts[0])
        first, second = np.split(A * i, [2])
        KEPT.append(second)
        second[0] = -i
    B[5] = 50
    return B


def reductions_of_small_integers(A: dace.float64[6]):
    small = (A * 100).astype(np.uint8)
    n = int(A[1])
    row = (A * 100).astype(np.int32).reshape(1, 6)
    CALLS.append((np.sum(n).item(), np.sum(row, axis=0).tolist(), row.sum(axis=0, dtype=np.uint8).tolist()))
    log(small.sum(dtype=np.uint8), small)
    log(A.sum(dtype=np.uint8), np.sum(row, axis=0))
    log(np.sum(small[1]), A)
    return A * 1


def numpy_integer_overflow(A: dace.float64[6]):
    """NumPy raises an error for the integer, so that the statement must receive a NumPy scalar."""
    s = A.astype(np.int8)[2]
    s * 2**30
    return A * 1


@pytest.mark.parametrize(
    "function",
    [
        sizes_of_slices,
        error_with_size,
        absolute_boolean,
        kept_part_of_split,
        reductions_of_small_integers,
        numpy_integer_overflow,
    ],
)
def test_numpy_rules_and_objects(function):
    def run(program):
        CALLS.clear()
        KEPT.clear()
        array, outcome = np.arange(6.0), []
        for _ in range(2):
            try:
                outcome.append(_plain(program(array)))
            except (ValueError, OverflowError) as error:
                outcome.append([type(error).__name__, str(error)])
        return copy.deepcopy([outcome, array, CALLS, KEPT])

    expected = run(function)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = run(dace.program(function))
    np.testing.assert_equal(actual, expected)


# WP11, WP16 and WP18: sequences in arguments


def sequence_named_like_keyword(double, A: dace.float64[6]):
    log(double[1], A)
    return A * double[0]


def hinted_sequence_named_like_keyword(double: list[float], A: dace.float64[6]):
    log(double[1], A)
    return A * double[0]


def union_named_like_keyword(double: list[int | float], A: dace.float64[6]):
    log(double[1], A)
    return A * double[0]


@pytest.mark.parametrize("sequence", [[1.5, 2.5], [1, 2.5], (1, 2.5)], ids=str)
@pytest.mark.parametrize(
    "function", [sequence_named_like_keyword, hinted_sequence_named_like_keyword, union_named_like_keyword]
)
def test_sequence_arguments(function, sequence):
    """The elements are Python numbers in callbacks, and the memory of converted sequences stays valid."""

    def run(program):
        CALLS.clear()
        array = np.arange(6.0)
        return copy.deepcopy([_plain(program(sequence, array)), _plain(program(sequence, array)), CALLS])

    expected = run(function)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = run(dace.program(function))
    np.testing.assert_equal(actual, expected)


# WP10 and WP12: updates whose operator is not a conflict resolution


def updates_of_selected_elements(A: dace.int64[6], indices: dace.int64[3], values: dace.int64[3]):
    A[A > 20] //= 3
    A[A < 12] %= -5
    A[A > 25] **= 2
    A[A > 90] >>= 1
    A[A < 0] <<= 2
    A[indices] //= values
    A[indices] **= 2


def test_updates_with_ordered_operators():
    """WP12 removed these operators from the table of conflict resolutions, which the updates of WP10 used as well."""
    arguments = np.array([10, 13, 17, 24, 77, 100]), np.array([1, 4, 4]), np.array([1, 2, 3])
    expected, actual = copy.deepcopy(arguments), copy.deepcopy(arguments)
    updates_of_selected_elements(*expected)
    sdfg = dace.program(updates_of_selected_elements).to_sdfg()
    assert not sdfg.callback_mapping
    sdfg(**dict(zip(("A", "indices", "values"), actual)))
    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("masked", [False, True])
def test_type_of_update_with_ordered_operator(masked):
    @dace.program
    def with_mask(A: dace.int64[4], indices: dace.int64[2]):
        A[A > 1] //= 2.5

    @dace.program
    def with_indices(A: dace.int64[4], indices: dace.int64[2]):
        A[indices] //= 2.5

    with pytest.raises(TypeError):
        (with_mask if masked else with_indices)(np.arange(4), np.array([1, 2]))


# WP12 and WP17: updates that count every occurrence, next to other updates of the same elements


def _add_in_map(A, indices, values):
    for i in dace.map[0:30]:
        np.add.at(A, indices, values[i])


def _add_and_multiply(A, indices, values):
    for i in dace.map[0:30]:
        np.add.at(A, indices, values[i])
        np.multiply.at(A, indices, 3)


def _add_and_read(A, indices, values):
    for i in dace.map[0:30]:
        np.add.at(A, indices, values[i])
        values[i] = A[1]


def _add_and_reset(A, indices, values):
    for i in dace.map[0:30]:
        A[1] = 0
        np.add.at(A, indices, values[i])


def _ordered_update(A, indices, values):
    """WP12 only found out that the new value depends on ``A`` if the same map reads it."""
    for i in dace.map[0:30]:
        A[indices] //= values[i]


@pytest.mark.parametrize(
    "function, is_sequential",
    [
        (_add_in_map, False),
        (_add_and_multiply, True),
        (_add_and_read, True),
        (_add_and_reset, True),
        (_ordered_update, True),
    ],
)
def test_updates_at_indices_in_map(function, is_sequential):
    arguments = np.arange(5) + 10**15, np.array([0, 1, 1, 3]), np.arange(30) % 4 + 1
    expected = copy.deepcopy(arguments)
    function(*expected)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sdfg = dace.program(function).to_sdfg(*arguments)
    assert not sdfg.callback_mapping
    schedules = [
        node.map.schedule
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]
    ]
    assert (dace.ScheduleType.Sequential in schedules) == is_sequential
    compiled = sdfg.compile()
    for _ in range(5):
        actual = copy.deepcopy(arguments)
        compiled(**dict(zip(("A", "indices", "values"), actual)))
        np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("function", [np.minimum, np.maximum, np.logical_and, np.logical_or])
def test_updates_with_values_of_wider_type(function):
    """The type of the array cannot represent the values, which only matters for comparisons."""
    name = function.__name__

    @dace.program
    def update(A, indices, values):
        if name == "minimum":
            np.minimum.at(A, indices, values)
        elif name == "maximum":
            np.maximum.at(A, indices, values)
        elif name == "logical_and":
            np.logical_and.at(A, indices, values)
        else:
            np.logical_or.at(A, indices, values)

    expected = np.array([10, 20, 0], dtype=np.int8)
    actual, indices, values = expected.copy(), np.array([0, 1, 2]), np.array([200, -200, 256])
    function.at(expected, indices, values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        update(actual, indices, values)
    np.testing.assert_equal(actual, expected)


# WP13 with the conflict resolution of WP12, the slices of WP17, and the callbacks of WP11 and WP16


def test_memlets_between_containers():
    @dace.program
    def program(A: dace.float64[10], B: dace.float64[10], C: dace.float64[12], n: dace.int64):
        total = np.zeros(2)
        for i in dace.map[0:9]:
            A >> B(1, lambda x, y: x + y)[:]
            A[0:4] >> C(1, lambda x, y: x + y)[i : i + 4]
            A[i] >> total(1, lambda x, y: x + y)[0]
            total[1] += A[i]
        A[n:] >> C[:3]
        try:
            raise ValueError
        except ValueError:
            A[:n] >> B[3:]
        return total

    A, B, C = np.arange(10.0), np.ones(10), np.zeros(12)
    expected_B, expected_C = B + 9 * A, C.copy()
    for i in range(9):
        expected_C[i : i + 4] += A[0:4]
    expected_C[:3], expected_B[3:] = A[-3:], A[:-3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        total = program(A, B, C, -3)
    np.testing.assert_equal((total, B, C), (np.array([36.0, 36.0]), expected_B, expected_C))


if __name__ == "__main__":
    for each in PROGRAMS:
        test_program(*each.values)
    for each in RESULTS:
        test_result(*each.values)
