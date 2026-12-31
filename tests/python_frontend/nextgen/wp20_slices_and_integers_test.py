# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Slices outside of arrays, and floating-point numbers where a program needs integers."""

import contextlib
import copy
import warnings

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceUsageError
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.state import ConditionalBlock
from dace.transformation.interstate import LoopToMap

N = dace.symbol("N")
P = dace.symbol("P")


@contextlib.contextmanager
def _options(checks=True, nextgen=True):
    with (
        dace.config.set_temporary("frontend", "strict_fallback", value=True),
        dace.config.set_temporary("frontend", "runtime_slice_checks", value=checks),
        dace.config.set_temporary("frontend", "use_nextgen", value=nextgen),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        yield


def _compare(function, *args, checks=True):
    expected, actual = copy.deepcopy(args), copy.deepcopy(args)
    result = function(*expected)
    with _options(checks):
        compiled = dace.program(function)(*actual)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)
    if result is not None:
        np.testing.assert_array_equal(np.squeeze(compiled), np.squeeze(result))


def _error(function, *args) -> str:
    """The message of the error when a function is parsed."""
    with _options(), pytest.raises(DaceUsageError) as error:
        dace.program(function).to_sdfg(*args)
    return str(error.value)


def _checks(function, *args) -> int:
    with _options():
        sdfg = dace.program(function).to_sdfg(*args, simplify=False)
    return sum(isinstance(each, ConditionalBlock) for each in sdfg.all_control_flow_regions(recursive=True))


# Slices


def test_constant_bound_out_of_range():
    def end(A: dace.float64[10]):
        A[2:100] = 0

    def start(A: dace.float64[10]):
        A[-11:3] = 0

    def reverse(A: dace.float64[10]):
        return A[20::-1]

    def matrix(A: dace.float64[10, 5]):
        return A[2:4, 1:6]

    message = _error(end)
    assert 'The slice "A[2:100]" is out of range: the bound 100 is not in a dimension of size 10' in message
    assert "line" in message
    for each in (start, reverse, matrix):
        assert "is out of range" in _error(each)


def test_symbolic_bound_out_of_range():
    def end(A: dace.float64[N]):
        A[0 : N + 1] = 0

    def start(A: dace.float64[N]):
        return A[N + 1 :]

    def loop(A: dace.float64[N]):
        for i in range(3):
            A[i : N + i + 1] = i

    assert "the bound N + 1 is not in a dimension of size N" in _error(end)
    assert "is out of range" in _error(start)
    assert "is out of range" in _error(loop)


def test_slices_in_range():
    """Bounds that are equal to the size, and slices without elements, are in range."""

    def program(A: dace.float64[N], B: dace.float64[8]):
        n = A.shape[0]
        A[n:] = 1
        A[: n - 1] += 1
        A[0:n] += 1
        B[8:] = 5
        B[5:3] = 5
        B[-8:] += 1
        for i in range(0, 8, 4):
            B[i : i + 4] += i
        for i in range(1, n - 1):
            A[i - 1 : i + 1] += i

    assert _checks(program) == 0
    _compare(program, np.arange(6.0), np.arange(8.0))


def _blocks(A, B, n, k):
    for i in range(0, n, k):
        B[i : i + k] = A[i : i + k] * 2


def test_incomplete_last_block():
    _compare(_blocks, np.arange(12.0), np.zeros(12), 12, 4)
    program = dace.program(_blocks)
    A, B = np.arange(10.0), np.zeros(10)
    with (
        _options(),
        pytest.raises(IndexError, match=r'"[AB]\[i:i \+ k\]" is out of range: 8:12 in dimension 0 of size 10'),
    ):
        program(A, B, 10, 4)
    assert not B.any()  # The program checks the last block before the loop


def _loops(function, *args, checks=True) -> tuple[int, int]:
    """The number of checks in loops and maps, and how often ``LoopToMap`` applies to the loops."""
    with _options(checks):
        program = dace.program(function)
        tree = program.to_schedule_tree(*args)
        sdfg = program.to_sdfg(*args)
    raises = [node for node in tree.preorder_traversal() if isinstance(node, tn.RaiseNode)]
    inside = [node for node in raises if any(isinstance(each, (tn.LoopScope, tn.MapScope)) for each in _scopes(node))]
    return len(inside), sdfg.apply_transformations_repeated(LoopToMap)


def _constant_bounds(A, B, k):
    for i in range(4):
        B[i, :k] = A[i, :k] * 2


def _stencil(A: dace.float64[4, N], B: dace.float64[4, N], k):
    for i in range(4):
        B[i, 2:-2] = A[i, 2:-2] * k


def _symbolic_blocks(A: dace.float64[4, N], B: dace.float64[4, N], k):
    assert k > 0
    for i in range(0, A.shape[1], k):
        B[:, i : i + k] = A[:, i : i + k]


@pytest.mark.parametrize("function", (_constant_bounds, _stencil))
def test_loop_to_map_with_hoisted_check(function):
    arguments = np.arange(32.0).reshape(4, 8), np.zeros((4, 8)), 4
    assert _loops(function, *arguments) == _loops(function, *arguments, checks=False) == (0, 1)
    _compare(function, *arguments)


def _sparse_product(A_row: dace.uint32[N + 1], A_col: dace.uint32[P], A_val: dace.float64[P], x: dace.float64[N]):
    y = np.empty(A_row.size - 1, A_val.dtype)
    for i in range(A_row.size - 1):
        cols = A_col[A_row[i] : A_row[i + 1]]
        vals = A_val[A_row[i] : A_row[i + 1]]
        y[i] = vals @ x[cols]
    return y


def test_loop_to_map_with_bounds_from_data():
    """The rows of a sparse matrix are computed in parallel: bounds that are read in each iteration are not checked."""
    assert _loops(_sparse_product) == _loops(_sparse_product, checks=False) == (0, 1)
    rows, columns = np.array([0, 2, 3, 5], np.uint32), np.array([0, 2, 0, 1, 2], np.uint32)
    _compare(_sparse_product, rows, columns, np.arange(1.0, 6.0), np.array([1.0, 2.0, 3.0]))


def test_hoisted_check_raises():
    A, B = np.ones((4, 8)), np.zeros((4, 8))
    for function in (_constant_bounds, _symbolic_blocks):
        assert _loops(function, A, B, 4)[0] == 0
        _compare(function, A, B, 4)
    with _options():
        with pytest.raises(IndexError, match=r'"[AB]\[i, :k\]" is out of range: 0:9 in dimension 1 of size 8'):
            dace.program(_constant_bounds)(A, B, 9)
        with pytest.raises(IndexError, match=r"6:9 in dimension 1 of size 8"):
            dace.program(_symbolic_blocks)(A, B, 3)
        with pytest.raises(IndexError, match=r"2:-1 in dimension 1 of size 1"):
            dace.program(_stencil)(A[:, :1].copy(), B[:, :1].copy(), 1)


def test_hoisted_check_of_loop_without_iterations():
    """Python does not evaluate a slice if the loop has no iterations."""

    def forwards(A: dace.float64[N], n: dace.int64, k: dace.int64):
        for i in range(n):
            A[:k] += i
            for j in range(i, i):
                A[j : j + 50] = 1

    def step(A: dace.float64[N], n: dace.int64, k: dace.int64):
        for i in range(n, 0, k):
            A[i : i + 2] += i

    assert _loops(forwards, np.zeros(5), 0, 20)[0] == _loops(step, np.zeros(5), 3, -1)[0] == 0
    _compare(forwards, np.arange(5.0), 0, 20)
    _compare(step, np.arange(5.0), 3, -1)
    _compare(step, np.arange(5.0), 9, 1)
    with _options():
        with pytest.raises(IndexError, match="0:20 in dimension 0 of size 5"):
            dace.program(forwards)(np.arange(5.0), 1, 20)
        with pytest.raises(IndexError, match="4:6 in dimension 0 of size 5"):
            dace.program(step)(np.arange(5.0), 4, -1)


def test_no_checks_in_loops():
    """A check that cannot run before a loop is not made, as it would prevent transformations such as ``LoopToMap``."""

    def branch(A: dace.float64[N], n: dace.int64):
        for i in range(4):
            if A[i] > 100:
                A[:n] = 1

    def early_exit(A: dace.float64[N], n: dace.int64):
        for i in range(8):
            if i == n:
                break
            A[i : i + 2] += 1

    def later_exit(A: dace.float64[N], n: dace.int64):
        for i in range(8):
            A[i : i + 2] += 1
            if i == n:
                break

    def changing(A: dace.float64[N], n: dace.int64):
        for i in range(3):
            A[:n] += i
            n = n + 1

    def nonlinear(A: dace.float64[N], n: dace.int64):
        for i in range(4):
            A[i * (3 - i) : i * (3 - i) + n] += 1

    def data(A: dace.float64[N], n: dace.int64):
        ends = np.arange(4) + n
        for i in range(4):
            A[: ends[i]] += 1

    def condition(A: dace.float64[N], n: dace.int64):
        i = 0
        while i < 3:
            A[i : i + n] += 1
            i += 1

    for function in (branch, early_exit, later_exit, changing, nonlinear, data, condition):
        assert _loops(function, np.zeros(6), 2)[0] == 0
        _compare(function, np.arange(6.0), 2)
    _compare(branch, np.arange(6.0), 20)


def test_hoisted_check_of_element():
    """The element that is a bound is read before the loop, unless the loop changes it."""

    def constant(A: dace.float64[N], ends: dace.int64[2]):
        for i in range(4):
            A[: ends[1]] += i

    def changing(A: dace.float64[N], ends: dace.int64[2]):
        for i in range(3):
            A[: ends[1]] += i
            ends[1] += 1

    assert _checks(constant, np.zeros(6), np.array([1, 2])) == 1
    assert _checks(changing, np.zeros(6), np.array([1, 2])) == 0  # Not known before the loop
    assert _loops(constant, np.zeros(6), np.array([1, 2]))[0] == _loops(changing, np.zeros(6), np.array([1, 2]))[0] == 0
    _compare(constant, np.arange(6.0), np.array([1, 5]))
    _compare(changing, np.arange(6.0), np.array([1, 4]))
    with _options(), pytest.raises(IndexError, match="0:7 in dimension 0 of size 6"):
        dace.program(constant)(np.arange(6.0), np.array([1, 7]))


def test_nested_loops_and_maps():
    def program(A: dace.float64[N, N], n: dace.int64, k: dace.int64):
        for i in range(n):
            for j in dace.map[0:n]:
                A[i : i + k, j : j + 1] += 1

    assert _loops(program, np.zeros((6, 6)), 3, 2)[0] == 0
    with _options():
        A = np.zeros((6, 6))
        dace.program(program)(A, 5, 2)
        with pytest.raises(IndexError, match="4:7 in dimension 0 of size 6, 0:1 in dimension 1 of size 6"):
            dace.program(program)(A, 5, 3)
        with pytest.raises(IndexError, match="is out of range"):
            dace.program(program)(A, 7, 0)


def test_minimum_as_bound():
    """The size is larger than one of the arguments of ``min``, so that no check is necessary."""

    def program(A: dace.float64[N], k: dace.int64):
        assert k > 0
        for i in range(0, A.shape[0], k):
            A[i : min(i + k, A.shape[0])] = i

    assert _checks(program, np.zeros(10), 3) == 1  # The assertion
    _compare(program, np.arange(10.0), 3)


@pytest.mark.parametrize("n", (3, 2))
def test_negative_bound_before_start(n):
    def constant(A: dace.float64[2]):
        return A[-3:]

    def symbolic(A: dace.float64[N]):
        A[-3:] += 1

    assert "the bound -3 is not in a dimension of size 2" in _error(constant)
    if n == 3:
        _compare(symbolic, np.arange(3.0))
    else:
        with _options(), pytest.raises(IndexError, match="-1:2 in dimension 0 of size 2"):
            dace.program(symbolic)(np.arange(2.0))


def test_blocks_without_check():
    _compare(_blocks, np.arange(10.0), np.zeros(10), 10, 5, checks=False)
    with _options(checks=False):
        sdfg = dace.program(_blocks).to_sdfg(np.zeros(10), np.zeros(10), 10, 5)
    assert not any(isinstance(each, ConditionalBlock) for each in sdfg.all_control_flow_regions(recursive=True))


@pytest.mark.parametrize("bounds, valid", [((-3, 6), True), ((0, 0), True), ((2, 7), False), ((-7, 3), False)])
def test_runtime_bounds(bounds, valid):
    def program(A: dace.float64[N], n: dace.int64, m: dace.int64):
        A[n:m] += 1

    if valid:
        _compare(program, np.arange(6.0), *bounds)
    else:
        with _options(), pytest.raises(IndexError, match=f"{bounds[0]}:{bounds[1]} in dimension 0 of size 6"):
            dace.program(program)(np.arange(6.0), *bounds)


def test_one_check_for_equal_slices():
    def program(A: dace.float64[N], B: dace.float64[N], n: dace.int64):
        B[:n] = A[:n] + 1

    assert _checks(program, np.zeros(5), np.zeros(5), 3) == 1
    _compare(program, np.arange(6.0), np.zeros(6), 4)


def test_check_is_outside_of_elementwise_map():
    def program(A: dace.float64[N], n: dace.int64):
        A[:n] += 1

    with _options():
        tree = dace.program(program).to_schedule_tree(np.zeros(5), 3)
    raises = [node for node in tree.preorder_traversal() if isinstance(node, tn.RaiseNode)]
    assert len(raises) == 1 and not any(isinstance(scope, tn.MapScope) for scope in _scopes(raises[0]))


def _scopes(node):
    while node.parent is not None:
        node = node.parent
        yield node


def test_check_in_map_and_nested_program():
    @dace.program
    def inner(A: dace.float64[N], n: dace.int64):
        return A[:n].sum()

    def program(A: dace.float64[N], B: dace.float64[4], n: dace.int64):
        for i in dace.map[0:4]:
            B[i] = A[i : i + n].sum()
        B[0] += inner(A, n)

    with _options():
        A, B = np.arange(8.0), np.zeros(4)
        compiled = dace.program(program)
        compiled(A, B, 5)
        assert np.array_equal(B, [20, 15, 20, 25])
        with pytest.raises(IndexError, match="is out of range"):
            compiled(A, B, 6)


def test_masks_and_index_arrays():
    def program(A: dace.float64[N, N], B: dace.float64[N], indices: dace.int64[2], n: dace.int64):
        A[indices, :n] += 1
        B[:n] = A[1, :n]

    indices = np.array([0, 2])
    _compare(program, np.ones((4, 4)), np.zeros(4), indices, 3)
    with _options(), pytest.raises(IndexError, match="0:5 in dimension 1 of size 4"):
        dace.program(program)(np.ones((4, 4)), np.zeros(4), indices, 5)


def test_assertions_replace_check():
    def program(A: dace.float64[N], n: dace.int64):
        assert 0 <= n
        assert n <= A.shape[0]
        A[:n] = 1

    assert _checks(program, np.zeros(5), 3) == 2  # The assertions
    _compare(program, np.zeros(5), 5)


def test_option_changes_cached_program():
    def program(A: dace.float64[N], n: dace.int64):
        return A[:n].sum()

    compiled = dace.program(program)
    with _options(checks=False):
        assert compiled(np.ones(6)[:4].copy(), 4) == 4
    with _options(), pytest.raises(IndexError):
        compiled(np.ones(4), 5)


# Integers


def _size_int(n):
    return np.zeros(int(2**n))


def _size_dace(n):
    return np.zeros(dace.int64(2**n))


def _size_numpy(n):
    return np.zeros(np.int64(2**n))


def _size_declared(n):
    m: dace.int64 = 2**n
    return np.zeros(m)


def _computed(n):
    k = n * 2 - 3
    m: dace.int64 = 2**k
    return np.zeros(m), np.ones(int(2**k)), np.ones(dace.int64(2**k)), np.ones(np.int64(2**k))


@pytest.mark.parametrize("function", (_size_int, _size_dace, _size_numpy, _size_declared))
@pytest.mark.parametrize("n", (0, 3))
def test_outlets_for_sizes(function, n):
    _compare(function, n)


def test_outlets_for_computed_sizes():
    expected = _computed(3)
    with _options():
        result = dace.program(_computed)(3)
    assert [each.shape for each in result] == [each.shape for each in expected] == [(8,)] * 4


def _index(A, n):
    m: dace.int64 = 2**n
    return A[int(2**n)] + A[dace.int64(2**n)] + A[np.int64(2**n)] + A[m]


def _loop(A, n):
    total = 0.0
    m: dace.int64 = 2**n
    for i in range(int(2**n)):
        total += A[i]
    for i in range(dace.int64(2**n)):
        total += A[i]
    for i in range(np.int64(2**n)):
        total += A[i]
    for i in range(m):
        total += A[i]
    return total


# The classic frontend does not convert the declared variable that ``_index`` uses
@pytest.mark.parametrize("function, nextgen", [(_index, True), (_loop, True), (_loop, False)])
def test_outlets_for_indices(function, nextgen):
    A = np.arange(10.0)
    with _options(nextgen=nextgen):
        assert np.squeeze(dace.program(function)(A, 3)) == function(A, 3)


def test_power_with_proof():
    def program(A: dace.float64[20], n: dace.int64, u: dace.uint32):
        A[2 ** abs(n)] = 1
        m = abs(n) + 1
        A[2**m] += 2
        A[: 2**u] += 1
        for i in range(4):
            A[2**i] += i
            A[2**i : 2 ** (i + 1)] *= 2
        assert n >= 0
        B = np.ones(2**n)
        for i in range(2**n):
            B[i] += A[i]
        return B

    _compare(program, np.arange(20.0), 3, np.uint32(2))


@pytest.mark.parametrize(
    "function, purpose",
    [
        (lambda A, n: np.zeros(2**n), "the size of an array"),
        (lambda A, n: np.ones((3, 2**n)), "the size of an array"),
        (lambda A, n: A[2**n], "an index"),
        (lambda A, n: A[: 2**n], "a bound of a slice"),
        (lambda A, n: np.repeat(A, 2**n), "a number of repetitions"),
    ],
)
def test_float_for_integer(function, purpose):
    message = _error(function, np.zeros(20), 3)
    assert f'Expected an integer as {purpose}, but "2 ** n" has type float64.' in message
    assert "convert it (int(...), dace.int64(...), np.int64(...)) or assign it to an integer variable" in message


def test_division_for_integer():
    def size(A: dace.float64[N]):
        return np.zeros(N / 2)

    def simplified(A: dace.float64[N]):
        return np.zeros(4 * N / 2)

    def bound(A: dace.float64[N]):
        A[: N / 2] = 1

    def loop(A: dace.float64[N]):
        for i in range(A.shape[0] / 2):
            A[i] = 1

    def correct(A: dace.float64[N]):
        return np.zeros(A.shape[0] // 2) + np.zeros(int(A.shape[0] / 2))

    message = _error(size)
    assert 'Expected an integer as the size of an array, but "N / 2" has type float64.' in message
    assert 'If it is an integer, use "N // 2", convert it (int(...),' in message
    assert 'use "4 * N // 2"' in _error(simplified)
    assert 'as a bound of a slice, but "N / 2" has type float64' in _error(bound)
    assert 'use "A.shape[0] // 2"' in _error(loop)
    _compare(correct, np.ones(7))


_ = np.zeros(1)  # Stands for the ranges of ``@dace.map`` functions


def _divided_input(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N:2]:
        with dace.tasklet:
            a << A[i / 2]
            b >> B[i]
            b = a


def _divided_output(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:4]:
        with dace.tasklet:
            a << A[i]
            b >> B(1, lambda x, y: x + y)[i / 2]
            b = a


def _divided_slice(A: dace.float64[N], B: dace.float64[N]):
    @dace.tasklet
    def part():
        a << A[0 : N / 2]
        b >> B[N / 2]
        b = a[1]


def _divided_range(A: dace.float64[N], B: dace.float64[N]):
    @dace.map
    def part(i: _[0 : N / 2]):
        a << A[i]
        b >> B[i]
        b = a


@pytest.mark.parametrize("function", (_divided_input, _divided_output, _divided_slice, _divided_range))
def test_division_in_dace_syntax(function):
    """Subsets of memlets and ranges of ``@dace.map`` functions are symbolic expressions, as in the classic frontend."""
    results = []
    for nextgen in (True, False):
        B = np.zeros(8)
        with _options(nextgen=nextgen):
            dace.program(function)(np.arange(1.0, 9.0), B)
        results.append(B)
    assert np.array_equal(*results) and results[0].any()


def test_division_in_python_code():
    def index(A: dace.float64[N], B: dace.float64[N]):
        for i in dace.map[0:N:2]:
            B[i] = A[i / 2]

    def after_tasklet(A: dace.float64[N], B: dace.float64[N]):
        for i in dace.map[0:N:2]:
            with dace.tasklet:
                a << A[i / 2]
                b >> B[i]
                b = a
            B[i] = A[i / 2]

    def parallel(A: dace.float64[N]):  # The classic frontend generates invalid code
        for i in dace.map[0 : N / 2]:
            A[i] = 1

    for function in (index, after_tasklet):
        assert 'Expected an integer as an index, but "i / 2" has type float64.' in _error(function)
    assert 'as a bound of a dace.map, but "N / 2" has type float64' in _error(parallel)


def test_float_for_integer_in_loops():
    def loop(A, n):
        for i in range(2**n):
            A[i] = 1

    def parallel(A, n):
        for i in dace.map[0 : 2**n]:
            A[i] = 1

    def element(A, n):
        x = A[0]
        A[x] = 1

    assert 'Expected an integer as a bound of a range, but "2 ** n" has type float64.' in _error(loop, np.zeros(20), 3)
    assert "Expected an integer as a bound of a dace.map" in _error(parallel, np.zeros(20), 3)
    assert 'Expected an integer as an index, but "x" has type float64.' in _error(element, np.zeros(20), 3)


def test_power_in_place():
    def array(A, n):
        A **= n

    def part(A, n):
        A[1:] **= n

    def element(A, n):
        A[1] **= n

    def variable(A, n):
        m: dace.int64 = 3
        m **= n
        A[0] = m

    for function in (array, part, element, variable):
        message = _error(function, np.arange(4), 3)
        assert 'as int64: it is a floating-point number, as "n" may be negative' in message
        assert "Declare the exponent as nonnegative" in message
        _compare(function, np.arange(4), np.uint32(3))
        if function is not variable:
            _compare(function, np.arange(4.0), 3)


def _power_warnings(function) -> list[str]:
    with _options(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dace.program(function).to_sdfg(simplify=False)
    return [str(each.message) for each in caught if "assumptions" in str(each.message)]


def test_warning_about_symbol_without_assumptions():
    def program(A: dace.float64[3]):
        for i in range(3):
            A[i] = 2 ** (P + i)

    (message,) = _power_warnings(program)
    assert (
        'The result of "2 ** (P + i)" is a floating-point number, because the symbol "P" has no assumptions' in message
    )
    assert 'dace.symbol("P", positive=True) or nonnegative=True' in message
    assert f"{__file__}:" in message


@pytest.mark.parametrize("assumption", ("positive", "nonnegative"))
def test_symbol_with_assumption(assumption):
    Q = dace.symbol("Q", **{assumption: True})

    def program():
        return np.zeros(2**Q)

    assert not _power_warnings(program)
    with _options():
        assert dace.program(program)(Q=3).shape == (8,)


def test_no_warning_about_power():
    def floating_base(A: dace.float64[3]):
        A[0] = A[1] ** P

    def runtime_scalar(A: dace.float64[3], n: dace.int64):
        A[0] = 2**n

    def size(A: dace.float64[N]):
        A[0] = 2**N

    for each in (floating_base, runtime_scalar, size):
        assert not _power_warnings(each)


if __name__ == "__main__":
    pytest.main([__file__])
