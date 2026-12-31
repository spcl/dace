# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests that lists and tuples in programs behave as in Python: they keep the values they were created with, and all names
of a list refer to one object. Every program is compared with the same function in Python.
"""

import ast
import copy
import warnings

import numpy as np
import pytest

import dace
from dace.frontend.python.nextgen.semantics.list_ownership import OwnershipAnalysis, RebindingAnalysis, SequenceAnalysis
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _plain(value):
    if isinstance(value, np.ndarray) and value.shape == (1,):
        value = value[0]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(each) for each in value]
    if isinstance(value, dict):
        return {key: _plain(each) for key, each in value.items()}
    return value


def _callbacks(function, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = dace.program(function).to_schedule_tree(*args)
    return [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


def _check(function, *args, native=False):
    """Compares the result and the arguments after the call. ``native`` requires a program without callbacks."""
    expected_args, actual_args = copy.deepcopy(args), copy.deepcopy(args)
    expected = function(*expected_args)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = dace.program(function)(*actual_args)
    assert _plain(actual) == _plain(expected)
    assert _plain(actual_args) == _plain(expected_args)
    if native:
        assert not _callbacks(function, *args)


def _array():
    return np.arange(1.0, 7.0)


# Values of elements


def test_tuple_in_loop_keeps_values():
    def program(A):
        x = 1.0
        t = (x, A[0])
        s = 0.0
        for i in range(3):
            x = x + A[i]
            s += t[0] * 10 + x
        return s + t[1]

    _check(program, _array(), native=True)


def test_tuple_of_loop_variable_after_loop():
    def program(A):
        t = (0, 0)
        for i in range(4):
            if A[i] < 3:
                t = (i, i + 1)
        return t[0] + 10 * t[1]

    _check(program, _array())


def test_tuple_of_arrays_after_rebinding():
    def program(A, B):
        t = (A, B)
        A = np.zeros(6)
        A[2] = 5.0
        t[1][0] = 7.0
        return t[0][2] + t[1][0] + A[2]

    _check(program, _array(), _array() * 2, native=True)


def test_tuple_sees_changes_of_array():
    def program(A):
        t = (A, 1)
        A[1] = 9.0
        A += 1
        return t[0][1]

    _check(program, _array(), native=True)


def test_nested_tuple_keeps_values():
    def program(A):
        x = A[1]
        t = ((x, 2.0), x)
        u = t
        x = x * 100
        return t[0][0] + u[1] + x

    _check(program, _array(), native=True)


def test_swapped_values_in_tuple():
    def program(A):
        a = A[0]
        b = A[1]
        t = (a, b)
        a = t[1]
        b = t[0]
        return a * 10 + b

    _check(program, _array(), native=True)


def test_loop_body_changes_element():
    def program(A):
        x = A[0]
        y = A[1]
        s = 0.0
        for v in [x, y]:
            y = 100.0
            s += v
        return s + y

    _check(program, _array(), native=True)


def test_index_tuple_stays_symbolic():
    def program(A):
        for i in range(2):
            for j in range(3):
                index = (i, j)
                A[index] = i * 10 + j
        for i in range(2):
            index2 = (i, 0)
            A[index2] += 1

    _check(program, np.zeros((2, 3)), native=True)


def test_repeated_self_reference():
    def program(n):
        x = n
        x = [x, x]
        x = [x, 3]
        return x[0][1] + x[1]

    _check(program, 4)


def test_element_is_same_array():
    def program(A, B):
        t = (A, B)
        first = t[0]
        first[1] = 50.0
        t[1][2:4] = first[1:3]

    _check(program, _array(), _array(), native=True)


def test_tuple_with_value_of_branch():
    def program(A):
        t = (A[1], 3.0)
        x = A[0]
        if x > 0:
            t = (x, 1.0)
        x = 50.0
        return t[0] * 10 + t[1]

    _check(program, _array(), native=True)
    _check(program, -_array(), native=True)


def test_comparisons_of_sequences():
    def program(n):
        xs = [1, n]
        return n in xs, 7 in xs, 7 in (1, 7), xs == [1, n], (1, 2) == (1, 2), [1, 2] < [1, 3], min(xs)

    _check(program, 4)


def test_loop_over_sequence_of_changing_values():
    def program(A):
        x = A[0]
        s = 0.0
        for i, (a, b) in enumerate([(x, 1.0), (A[1], 2.0), (x, 3.0)]):
            x = 9.0
            s += a * b * i
        return s + x

    _check(program, _array(), native=True)


# Lists that change


def test_list_modified_in_branch():
    def program(A):
        xs = [1.0]
        if A[0] > 0:
            xs.append(A[1])
        else:
            xs = [5.0, 6.0, 7.0]
        return len(xs), xs[-1]

    _check(program, _array())
    _check(program, -_array())


def test_list_modified_by_function():
    def poke(values):
        values[0] = 42

    def program(a):
        values = [1, 2, 3]
        poke(values)
        return values[0] + a

    _check(program, 3.0)


def test_list_read_by_function_stays_native():
    @dace.program
    def total(shape):
        return shape[0] + shape[1]

    def program(a):
        shape = [1, 2]
        return total(shape) + a

    _check(program, 3.0, native=True)


def test_list_modified_by_nested_program():
    @dace.program
    def extend(values, n):
        values.append(n)
        return n + 1

    def program(n):
        values = [1, 2]
        k = extend(values, n)
        return values, k

    _check(program, 5)


def test_list_returned_by_nested_program():
    @dace.program
    def create(n):
        return [n, 2]

    def program(n):
        values = create(n)
        values.append(7)
        return values

    # Compiled programs return tuples, but nested programs behave like Python functions
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _plain(dace.program(program)(5)) == [5, 2, 7]


def test_augmented_assignment_changes_alias():
    def program(n):
        xs = [1, 2]
        ys = xs
        xs += [n]
        return len(ys), ys[-1]

    _check(program, 5)


def test_augmented_assignment_in_loop():
    def program(A):
        xs = []
        for i in range(4):
            xs += [A[i]]
        return xs

    _check(program, _array())


def test_concatenation_is_new_list():
    def program(n):
        xs = [1, 2]
        ys = xs
        xs = xs + [n]
        ys.append(9)
        return xs, ys

    _check(program, 5)


def test_list_in_tuple_and_dictionary():
    def program(n):
        xs = [1]
        t = (xs, n)
        d = {"xs": xs}
        t[0].append(2)
        d["xs"].append(3)
        return xs, t[1]

    _check(program, 5)


def test_list_captured_by_closure():
    def program(n):
        xs = [1]

        def add(value):
            xs.append(value)

        add(n)
        add(n + 1)
        return xs

    _check(program, 5)


def test_list_captured_by_lambda():
    def program(n):
        xs = [1]
        get = lambda: xs
        get().append(n)
        return xs

    _check(program, 5)


def test_loop_over_lists_modifies_them():
    def program(n):
        a = [1]
        b = [2]
        for each in [a, b]:
            each.append(n)
        return a, b

    _check(program, 5)


def test_loop_over_arrays_stays_native():
    def program(A, B):
        for each in [A, B]:
            each[0] = 7.0
            each[1:3] = [1.0, 2.0]

    _check(program, _array(), _array(), native=True)


def test_method_with_list_argument_stays_native():
    def program(A):
        B = A.reshape([2, 3])
        C = np.zeros([2, 3])
        C[0, :] = [1.0, 2.0, 3.0]
        return B + C

    _check(program, _array(), native=True)


def test_modified_comprehension():
    def program(A):
        xs = [A[i] * 2 for i in range(4)]
        xs.append(1.0)
        ys = [A[i] for i in range(2)]
        zs = ys * 2
        ws = ys + ys
        vs = ys[:]
        vs.append(8.0)
        return len(xs), len(zs), len(ws), len(ys), len(vs)

    _check(program, _array())


def test_comprehension_times_array():
    def program(A):
        weights = [A[i] for i in range(6)]
        return weights * A

    _check(program, _array())


def test_while_nonempty():
    def program(n):
        stack = [n]
        s = 0
        while stack:
            top = stack.pop()
            s += top
            if top > 1:
                stack.append(top - 1)
        return s

    _check(program, 5)


def test_delete_and_slice_assignment():
    def program(n):
        xs = [1, 2, 3, 4]
        del xs[0]
        xs[0:2] = [n, n, n]
        return xs

    _check(program, 5)


def test_copy_is_independent():
    def program(n):
        xs = [1, 2]
        ys = list(xs)
        zs = xs.copy()
        ys.append(n)
        zs.append(n)
        return len(xs), len(ys), len(zs)

    _check(program, 5)


def test_list_created_in_loop():
    def program(A):
        s = 0.0
        for i in range(3):
            xs = [A[i]]
            xs.append(1.0)
            s += sum(xs)
        return s

    _check(program, _array())


def test_list_identity():
    def program(n):
        a = [1]
        b = [1]
        c = a
        return a is b, a is c, a is not b

    _check(program, 5)


def test_list_modified_in_try():
    def program(A):
        out = []
        try:
            out.append(A[0])
            raise ValueError
        except ValueError:
            out.append(-1.0)
        out.append(A[1])
        return out

    _check(program, _array())


def test_list_unknown_to_analysis(monkeypatch):
    """Lists that the analysis misses are created when a callback modifies them."""
    monkeypatch.setattr(SequenceAnalysis, "is_owned", lambda self, name: False)

    def program(n):
        xs = [1, 2]
        ys = xs
        ys.append(n)
        return len(xs), xs[2]

    _check(program, 5)


def test_list_in_named_region():
    def program(n):
        with dace.named("region"):
            xs = [1]
            ys = xs
            ys.append(n)
        return xs

    expected = [1, 5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _plain(dace.program(program)(5)) == expected


def test_list_literal_as_argument():
    @dace.program
    def extend(values, n):
        values.append(n)
        return len(values) + n

    def total(values):
        values.append(1)
        return sum(values)

    def program(n):
        s = 0
        for i in range(3):
            s += total([i, n])
            s += extend([n], i)
        return s

    _check(program, 5)


# Arguments


def test_list_argument():
    def program(values, n):
        values.append(n)
        values[0] = 9
        return len(values)

    _check(program, [1, 2, 3], 5)


def test_list_argument_modified_through_alias():
    def program(values, n):
        other = values
        for i in range(n):
            other.append(i)

    _check(program, [1, 2, 3], 5)


def test_list_argument_read_only_is_array():
    def program(values):
        return values[0] + values[2]

    _check(program, [1, 2, 3], native=True)


def test_calls_in_index_run_once():
    def program(A):
        calls = [0]

        def index():
            calls[0] += 1
            return calls[0]

        A[index()] += 10
        A[index()] *= 2
        return calls[0]

    _check(program, _array())


# Analyses


def _owned(code, **names):
    return OwnershipAnalysis().analyze(ast.parse(code).body, names.get).owned


@pytest.mark.parametrize(
    "code",
    [
        "xs = []\nxs.append(1)",
        "xs = [1]\nxs[0] = 2",
        "xs = [1]\ndel xs[0]",
        "xs = [1]\nys = xs\nys.append(1)",
        "xs = [1]\nt = (xs, 2)\nt[0].append(1)",
        "xs = [1]\nf(xs)",
        "xs = [1]\ndef g(): return xs",
        "xs = [1]\nys = [2]\nprint(xs is ys)",
        "xs = [1]\nadd = xs.append",
        "xs = [1]\nobject.values = xs",
        "xs = [1]\nwith f(xs): pass",
        "xs = [1]\n[y.append(1) for y in [xs]]",
    ],
)
def test_owned(code):
    assert "xs" in _owned(code)


@pytest.mark.parametrize(
    "code",
    [
        "xs = [1]\nfor x in xs: print(x)",
        "xs = [1]\ny = len(xs) + sum(xs)",
        "xs = [1]\nys = xs + [2]\nys.append(1)",
        "xs = [1]\nys = xs",
        "xs = [1]\nxs += [2]",
        "xs = [1]\ny = xs.index(1)",
        "xs = [1]\nys = sorted(xs)\nys.append(1)",
    ],
)
def test_not_owned(code):
    assert "xs" not in _owned(code, len=len, sum=sum, sorted=sorted, print=print)


def test_rebinding_analysis():
    body = ast.parse("""
x = 1
y = 2
t = (x, y)
x = 3
use(t)
y = 4
""").body
    assert RebindingAnalysis(body).names_rebound_during("t") == {"x"}


if __name__ == "__main__":
    pytest.main([__file__])
