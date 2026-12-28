# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Facts about names that are known at compile time (values, symbols, None, types) have to hold on all paths of a program.
Every test runs the same function in Python and compares the results.
"""

import copy

import numpy as np
import pytest

import dace


def check(function, *calls, callbacks=None):
    """
    Runs a function in Python and as a program, and compares results and arguments.

    :param calls: Tuples of arguments.
    :param callbacks: The expected number of callbacks, if any.
    """
    program = dace.program(function)
    for arguments in calls:
        expected_arguments, given = copy.deepcopy(arguments), copy.deepcopy(arguments)
        expected = function(*expected_arguments)
        result = program(*given)
        if isinstance(expected, str) or expected is None:
            assert result == expected
        else:
            np.testing.assert_allclose(np.squeeze(np.asarray(result)), np.squeeze(np.asarray(expected)))
            kinds = np.asarray(result).dtype.kind, np.asarray(expected).dtype.kind
            assert kinds[0] == kinds[1] or "b" in kinds, f"{result!r} has another type than {expected!r}"
        for left, right in zip(given, expected_arguments):
            if isinstance(right, np.ndarray):
                np.testing.assert_allclose(left, right)
    if callbacks is not None:
        assert len(program.to_sdfg(*copy.deepcopy(calls[0]), simplify=False).callback_mapping) == callbacks


# Values in statements that the interpreter runs


def test_index_assigned_in_try():
    def program(A):
        k = 0
        try:
            k = k + 3
        except ValueError:
            k = 9
        return A[k]

    check(program, (np.arange(5.0) * 10,), callbacks=1)


def test_size_assigned_in_try():
    def program(A):
        k = 2
        try:
            k = int("4")
        except ValueError:
            pass
        total = 0.0
        for i in range(k):
            total += A[i]
        return total

    check(program, (np.arange(5.0),))


def test_index_assigned_only_in_try_of_branch():
    def program(A, c):
        k = 1
        if c > 0:
            try:
                k = k + 1
            except ValueError:
                pass
        return A[k]

    check(program, (np.arange(5.0) * 10, 1), (np.arange(5.0) * 10, 0))


def test_index_reassigned_in_named_region():
    def program(A):
        k = 0
        with dace.named("region"):
            k = 3
        return A[k]

    check(program, (np.arange(5.0) * 10,), callbacks=0)


def test_known_sign_after_try():
    def program(A, k):
        if k > 0:
            try:
                k = k - 5
            except ValueError:
                pass
            return A[k]
        return A[0]

    check(program, (np.arange(5.0), 2), (np.arange(5.0), 0))


def test_index_written_by_tasklet():
    @dace.program
    def program(A: dace.float64[5]):
        k = 0
        with dace.tasklet:
            out >> k
            out = 3
        return A[k]

    assert program(np.arange(5.0) * 10) == 30.0


def test_argument_read_before_assignment_in_loop():
    def program(A, k):
        total = 0.0
        for i in range(3):
            total += A[k] * (i + 1)
            k = 4
        return total

    check(program, (np.arange(5.0) * 10, 1), callbacks=0)


def test_value_of_iteration_is_folded():
    def program(A):
        total = 0.0
        for i in range(4):
            j = i * 2
            total += A[j] - A[j + 1]
        return total

    check(program, (np.arange(8.0) ** 2,), callbacks=0)


if __name__ == "__main__":
    pytest.main([__file__])
