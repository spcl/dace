# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Facts about names that are known at compile time (values, symbols, None, types) have to hold on all paths of a program.
Every test runs the same function in Python and compares the results.
"""

import copy
from typing import Optional

import numpy as np
import pytest

import dace
from dace.frontend.python import nextgen
from dace.sdfg.analysis.schedule_tree import treenodes as tn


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
        nodes = nextgen.parse_program(program, *copy.deepcopy(calls[0])).preorder_traversal()
        assert len([node for node in nodes if isinstance(node, tn.PythonCallbackNode)]) == callbacks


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


# Branches that give a name different values


def test_merge_null_tests():
    def program(A, B, c):
        if c > 0:
            present = A is not None
        else:
            present = B is not None
        r = 0
        if present:
            r = 1
        return r

    check(program, (np.arange(4.0), np.arange(4.0), 0), (np.arange(4.0), np.arange(4.0), 1), callbacks=0)


def test_merge_sizes():
    def program(A, B, c):
        n = 1
        if c == 1:
            n = len(A)
        elif c == 2:
            n = len(B) + 1
        total = 0.0
        for i in range(n):
            total += i
        return total

    calls = [(np.arange(4.0), np.arange(6.0), c) for c in range(3)]
    check(program, *calls, callbacks=0)


def test_merge_size_with_float():
    def program(A, c):
        if c > 0:
            n = len(A)
        else:
            n = 0.5
        return n * 2.0

    check(program, (np.arange(4.0), 0), (np.arange(4.0), 1), callbacks=0)


def test_merge_equal_sizes():
    def program(A, c):
        if c > 0:
            n = len(A)
            x = 1.0
        else:
            n = len(A)
            x = 2.0
        return A[n - 1] * x

    check(program, (np.arange(4.0), 0), (np.arange(4.0), 1), callbacks=0)


def test_loop_variables_in_branches():
    def program(A, c):
        total = 0.0
        for j in range(2):
            if c > 0:
                for i in range(3):
                    total += A[i]
            else:
                for i in range(1, 4):
                    total += A[i] * 2
        return total

    check(program, (np.arange(4.0), 0), (np.arange(4.0), 1), callbacks=0)


def test_loop_variable_read_after_branches():
    def program(A, c):
        if c > 0:
            for i in range(3):
                A[i] += 1
        else:
            i = 1
        return A[i]

    check(program, (np.arange(4.0), 0), (np.arange(4.0), 1))


def test_unused_names_of_branches_do_not_need_a_callback():
    def program(A, c):
        if c > 0:
            t = A[:2] * 2
            r = t[0] + t[1]
        else:
            t = A[:3] + 1
            r = t[2]
        return r

    check(program, (np.arange(4.0), 0), (np.arange(4.0), 1), callbacks=0)


def test_name_read_by_other_branch_in_next_iteration():
    def program(A):
        t = A[0]
        total = 0.0
        for i in range(4):
            if i % 2 == 0:
                t = A[i] * 2
            else:
                total += t
        return total

    check(program, (np.arange(4.0) + 1,), callbacks=0)


def test_null_test_changes_in_loop():
    def program(A, B, n):
        present = A is None
        r = 0
        for i in range(n):
            if present:
                r += 1
            present = B is not None
        return r

    check(program, (np.arange(4.0), np.arange(4.0), 3), callbacks=0)


def test_size_changes_in_loop():
    def program(A, B, m):
        n = len(A)
        r = 0
        for i in range(m):
            r += n
            if i == 1:
                n = len(A) + 1
                continue
            n = len(B)
        return r

    check(program, (np.arange(4.0), np.arange(6.0), 4), (np.arange(4.0), np.arange(6.0), 0), callbacks=0)


# Parameters with a constant value, which is only valid until the first assignment

GLOBAL = 3


def test_default_value_assigned_in_branch():
    def program(a, n=3):
        if a > 0:
            n = 5
        return n + a

    check(program, (1,), (0,), (1, 4), (0, 4), callbacks=0)


def test_default_value_updated():
    def program(a, n=3):
        n += 1
        for i in range(2):
            n = n * 2
        return n + a

    check(program, (1,), (1, 4), callbacks=0)


def test_local_name_of_global_variable():
    def program(a):
        if a > 0:
            GLOBAL = 5
        else:
            GLOBAL = 6
        return GLOBAL + a

    check(program, (1,), (0,), callbacks=0)


def test_optional_size():
    def program(A, n=None):
        if n is None:
            n = A.shape[0]
        B = np.zeros(n)
        for i in range(n):
            B[i] = A[i] * 2
        return B[0] + B[n - 1]

    check(program, (np.arange(4.0),), (np.arange(4.0), 2), callbacks=0)


def test_optional_factor_is_python_number():
    def program(A, factor):
        if factor is None:
            factor = 0.5
        return A * factor

    dace_result = dace.program(program)(np.arange(4, dtype=np.float32), None)
    assert dace_result.dtype == np.float32
    check(program, (np.arange(4, dtype=np.float32), None), callbacks=0)


def test_optional_assigned_in_unknown_branch():
    def program(A, x):
        if A[0] > 0:
            x = 4.0
        r = 1.0
        if x is None:
            r = 2.0
        return r

    check(program, (np.arange(4.0), None), (np.arange(4.0) + 1, None))


def test_optional_assigned_in_loop():
    def program(A, x):
        r = 0.0
        for i in range(3):
            if x is None:
                r += 10
            else:
                r += 1
            x = A[i]
        return r

    check(program, (np.arange(4.0), None))


def test_optional_parameter_of_called_function():
    def scale(A, factor=None):
        if factor is None:
            factor = 3.0
        return A * factor

    def program(A):
        return scale(A) + scale(A, 2.0)

    check(program, (np.arange(4.0),), callbacks=0)


# Tests for None whose result is only known while the program runs


def _lookup(key):
    return {"number": 2.5, "array": np.array([0.5, 1.5, 2.5, 3.5]), "integer": 3}.get(key)


def test_null_test_of_python_object():
    def program(c):
        v = _lookup("number" if c > 0 else "missing")
        r = 0
        if v is None:
            r = 1
        missing = v is None
        if v is not None and not missing:
            r += 2
        return r

    check(program, (1,), (0,))


def test_default_for_python_object():
    def program(c):
        v = _lookup("number" if c > 0 else "missing")
        if v is None:
            v = 7.0
        return v * 2

    check(program, (1,), (0,))


@pytest.mark.parametrize("is_null", [False, True])
def test_null_test_in_expression(is_null):
    """An optional array can be null in a program that was compiled for an array."""

    @dace.program
    def program(A: Optional[dace.float64[4]]):  # noqa: UP045
        r = np.zeros(2)
        r[0] = A is None
        return r[0]

    compiled = program.to_sdfg(np.ones(4)).compile()
    assert compiled(A=None if is_null else np.ones(4)) == is_null


# Annotations


def test_python_annotation_is_not_a_cast():
    def program(a):
        x: int = 0
        y: int = a * 0.5
        x = a * 0.25
        return x + y

    with pytest.warns(UserWarning, match='The type hint of "y" is ignored'):
        check(program, (3.0,), callbacks=0)


def test_dace_annotation_is_a_declaration():
    @dace.program
    def program(a: dace.float64):
        x: dace.int64 = 0
        x = a * 0.5
        return x

    assert program(3.0) == 1


@pytest.mark.parametrize("annotation", ["dace.float64", "float"])
def test_annotation_and_later_callback_result(annotation):
    """A type of DaCe declares the result, so that the loop is compiled. A Python hint does not (WP5)."""

    def program(A):
        x: dace.float64 = 0
        for i in range(3):
            x = _lookup("number")
            A[i] = x
        return x

    def hinted(A):
        x: float = 0
        for i in range(3):
            x = _lookup("number")
            A[i] = x
        return x

    check(program if annotation == "dace.float64" else hinted, (np.arange(4.0),), callbacks=1)


# Results of callbacks


def test_callback_result_changes_type():
    def program(n):
        x = n
        x = _lookup("number")
        return x * 2

    check(program, (3,))


def test_callback_result_changes_shape():
    def program(n):
        x = np.arange(3)
        x = _lookup("array")
        return x[3] + x[0]

    check(program, (3,))


def test_callback_reads_previous_value():
    def scale(x, y):
        return x * y

    def program(A, n):
        x = n
        x = _call(scale, x, 0.5)
        A = _call(scale, A, x)
        return A[1]

    check(program, (np.arange(4.0), 3))


def _call(function, *arguments):
    return function(*arguments)


def test_callback_keeps_type_of_numbers():
    """The container of a number does not change if all values in the interpreter statement have the same type."""

    def program(A, n):
        k = 0
        x = 0.5
        for i in range(3):
            try:
                k += int(A[i])
                x = x * 2 if k > 1 else x + 1.5
            except ValueError:
                k = -1
        return A[k] * x

    check(program, (np.arange(5.0), 3), callbacks=1)


def test_callback_reads_null_test_that_it_assigns():
    def program(A, c):
        present = A is None
        try:
            present = not present and c > 0
        except ValueError:
            pass
        r = 0
        if present:
            r = 1
        return r

    check(program, (np.arange(5.0), 3), (np.arange(5.0), 0))


# Functions with the name of a replacement


def test_functions_with_names_of_replacements():
    from cmath import sqrt
    from math import log

    def program(x):
        return abs(sqrt(x)) + log(-x)

    check(program, (-4.0,))


# Sequences that contain the previous value of their name


def test_sequence_of_previous_value():
    def program(n):
        x = n + 1
        x = [x, x * 2]
        x = (x[1], x[0])
        return x[0] - x[1]

    check(program, (3,))


if __name__ == "__main__":
    pytest.main([__file__])
