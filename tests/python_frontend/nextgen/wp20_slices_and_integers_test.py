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
    assert np.array_equal(B, [*range(0, 16, 2), 0, 0])  # The blocks before it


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
