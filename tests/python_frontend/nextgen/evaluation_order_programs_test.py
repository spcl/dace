# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Compiled programs evaluate expressions in the order of Python, and exactly once (see also
``evaluation_order_test.py``, which tests canonicalization alone).
"""

import copy

import numpy as np
import pytest

import dace

N = dace.symbol("N")
LOG = []


@dace.program
def add_to_first(values):
    """Is inlined, and changes its argument."""
    values[0] += 10
    return 2.0


def log(value: float) -> float:
    LOG.append(value)
    return value


def index(value: int) -> int:
    LOG.append(value)
    return value


def bump(A) -> float:
    LOG.append("bump")
    A[0] += 10
    return 1.0


def _check(function, *arguments):
    """Compares a compiled program with Python: results, arguments after the call, exceptions, and logged calls."""

    def run(f):
        copies = copy.deepcopy(arguments)
        LOG.clear()
        try:
            result = f(*copies)
        except Exception as error:
            result = type(error)
        return result, copies, list(LOG)

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(globals(), "add_to_first", add_to_first.f)  # Programs return scalars as arrays to Python
        expected = run(function)
    computed = run(dace.program(function))
    assert computed[2] == expected[2]
    assert isinstance(expected[0], type) == isinstance(computed[0], type), computed[0]
    if isinstance(expected[0], type):
        assert computed[0] is expected[0]
    else:
        np.testing.assert_equal(computed[0], expected[0])
        np.testing.assert_equal(computed[1], expected[1])


def operands(A: dace.float64[4]):
    x = A[0] + bump(A)
    y = A[0:2] * log(3.0) + A[1]
    y[0] += x
    return y


def nested_program_operand(A: dace.float64[4]):
    return A[0] + add_to_first(A)


def nested_program_update(A: dace.float64[4]):
    A[0] += add_to_first(A)


def nested_program_view_update(A: dace.float64[4]):
    A[0:2] += add_to_first(A)


def nested_program_scatter(A: dace.float64[4], indices: dace.int64[2]):
    A[indices] += add_to_first(A)


def update_indices(A: dace.float64[4, 4], b: dace.int64[4]):
    A[index(1), index(2)] += log(3.0)
    A[b[0], index(1) : index(3)] += log(2.0)


def lambda_arguments(A: dace.float64[4]):
    square = lambda v: v * v
    first = lambda a, b: a
    return square(log(3.0)) + first(log(1.0), log(2.0)) + square(A[1] + 1)


def lambda_free_variable(n: dace.int64):
    i = 100
    add = lambda x: x + i
    return sum(add(1) for i in range(n))


def lambda_in_map(A: dace.float64[8]):
    square = lambda v: v * v
    B = np.zeros(8)
    for i in dace.map[0:8]:
        B[i] = square(A[i] + 1.0)
    return B


def lambda_loop_variable(A: dace.float64[8]):
    scale = lambda v: v * i
    for i in range(5):
        A[i] = scale(2.0)
    A[7] = scale(3.0)


def chained(A: dace.int64[4], B: dace.float64[4]):
    A[0] = x = 2.7
    A[index(1)] = B[index(2)] = y = log(3.5)
    C = D = np.zeros(4)
    C[1] = 1
    return x + y + D


def unpack_array(A: dace.float64[3]):
    a, b, c = A
    return a * 100 + b * 10 + c


def unpack_rows(A: dace.float64[2, 3]):
    a, b = A
    a[0] = b[1]
    return a + b


def unpack_into_itself(A: dace.float64[3]):
    A[2], A[0], A[1] = A


def unpack_symbolic(A: dace.float64[N]):
    a, b = A
    return a - b


def unpack_wrong_size(A: dace.float64[3]):
    a, b = A
    return a + b


def unpack_too_few(A: dace.float64[2]):
    a, b, c = A
    return a + b + c


def unpack_shape(A: dace.float64[4, 5]):
    m, n = A.shape
    B = np.zeros((n, m))
    B[:] = m * 10 + n
    return B


def unpack_expression(A: dace.float64[2], B: dace.float64[2]):
    a, b = A + B
    return a - b


def unpack_exchanged(x: dace.float64):
    a, b = x, x + 1
    t = (b, a)
    a, b = t
    return a * 10 + b


def shadowed_builtins(A: dace.float64[4]):
    range = lambda n: [3, 1]
    s = 0.0
    for i in range(4):
        s += float(i)
    return s


def constant_value(A) -> float:
    return -1.0


def shadowed_functions(A: dace.float64[4]):
    sum = max = constant_value
    floor = constant_value
    return sum(A) + max(A) * 2 + floor(A) * 4


def unpack_exchanged_tuple(A: dace.float64[4]):
    (a, b), c = (A[:2], A[3])
    a, (b, c) = b, (c, a)
    return a + b * 10 + c * 100


def chain_in_generator(A: dace.float64[4]):
    return sum(1 for i in range(4) if 0 < A[i] < 3)


def region_exits(A: dace.float64[6]):
    for i in range(6):
        with dace.named("search"):
            if A[i] > 3:
                break
    else:
        return -1
    return i


def guard(x: dace.int64):
    y = z = -1
    match x, x + 1:
        case 3, y if y > 5:
            return 1000
        case z, 4:
            z = z + 1
    return y * 100 + z


def tasklet_uses_loop_variable(A: dace.float64[6], B: dace.float64[6]):
    for i in range(3):
        A[i] = i
    with dace.tasklet:
        a << A[i]
        b >> B[0]
        b = a + 1


VECTOR = np.arange(4.0) + 1
PROGRAMS = [
    (operands, (VECTOR,)),
    (nested_program_operand, (VECTOR,)),
    (nested_program_update, (VECTOR,)),
    (nested_program_view_update, (VECTOR,)),
    (nested_program_scatter, (VECTOR, np.array([0, 2]))),
    (update_indices, (np.zeros((4, 4)), np.array([3, 0, 0, 0]))),
    (lambda_arguments, (VECTOR,)),
    (lambda_free_variable, (3,)),
    (lambda_in_map, (np.arange(8.0),)),
    (lambda_loop_variable, (np.zeros(8),)),
    (chained, (np.zeros(4, np.int64), np.zeros(4))),
    (unpack_array, (np.arange(3.0),)),
    (unpack_rows, (np.arange(6.0).reshape(2, 3),)),
    (unpack_into_itself, (np.arange(3.0),)),
    (unpack_symbolic, (np.arange(2.0),)),
    (unpack_symbolic, (np.arange(3.0),)),
    (unpack_wrong_size, (np.arange(3.0),)),
    (unpack_too_few, (np.arange(2.0),)),
    (unpack_shape, (np.zeros((4, 5)),)),
    (unpack_expression, (np.arange(2.0), np.arange(2.0))),
    (unpack_exchanged, (3.0,)),
    (shadowed_builtins, (VECTOR,)),
    (shadowed_functions, (VECTOR,)),
    (unpack_exchanged_tuple, (VECTOR,)),
    (chain_in_generator, (VECTOR,)),
    (region_exits, (np.arange(6.0),)),
    (region_exits, (np.zeros(6),)),
    (guard, (3,)),
    (guard, (6,)),
]


@pytest.mark.parametrize("function, arguments", PROGRAMS, ids=lambda each: getattr(each, "__name__", None))
def test_program(function, arguments):
    """The programs run in the strict Python mode, which checks sizes that are only known when a program runs."""
    with dace.config.set_temporary("frontend", "strict_python", value=True):
        _check(function, *arguments)


def test_loop_variable_in_tasklet():
    A, B = np.zeros(6), np.zeros(6)
    dace.program(tasklet_uses_loop_variable)(A, B)
    assert B[0] == 3


def test_update_of_list_element():
    """The list in a dictionary changes in place, and is read before the call that changes the dictionary."""

    def replace(d):
        d["k"] = [100]
        return [2]

    def f(d, alias):
        d["k"] += replace(d)
        return 0

    results = []
    for function in (f, dace.program(f)):
        original = [1]
        d = {"k": original}
        function(d, original)
        results.append((d["k"] is original, original))
    assert results[0] == results[1] == (True, [1, 2])


def _store(x, y):
    y[:] = x + 1


def _pair(x):
    return x + 1, x * 2


def _pair_into(x, d, e):
    d[:] = x + 1
    e[:] = x * 2


@pytest.mark.parametrize("simplify", [False, True])
@pytest.mark.parametrize("representation", ["regions", "nested SDFGs", "not inlined"])
@pytest.mark.parametrize("unpack", [False, True])
def test_update_of_one_of_several_results(unpack, representation, simplify):
    """
    An update of one result that depends on another one runs after the call that computes both of them. Unpacking binds
    names to the results of the call without copying them.
    """
    inline = representation != "not inlined"
    store, pair, pair_into = (dace.program(inline=inline)(f) for f in (_store, _pair, _pair_into))

    def unpacked(a):
        d, e = pair(a)
        store(d[1:3], e[2:4])
        return d * e

    def arguments(a):
        d = np.zeros_like(a)
        e = np.zeros_like(a)
        pair_into(a, d, e)
        e[2:4] = d[1:3] + 1
        return d * e

    a = np.arange(6.0)
    with (
        dace.config.set_temporary("frontend", "function_call_regions", value=representation == "regions"),
        dace.config.set_temporary("optimizer", "automatic_simplification", value=simplify),
    ):
        result = dace.program(unpacked if unpack else arguments)(a)
    assert np.array_equal(result, [0, 4, 9, 16, 40, 60])


def test_updates_in_map_resolve_conflicts():
    """A call in the updated value must not hide the accumulation from conflict resolution."""

    @dace.program
    def square(x: dace.float64):
        return x * x

    @dace.program
    def histogram(A: dace.float64[64], bins: dace.int64[64], result: dace.float64[4]):
        for i in dace.map[0:64]:
            result[bins[i]] += square(A[i])

    A, bins, result = np.arange(64.0), np.arange(64) % 4, np.zeros(4)
    histogram(A, bins, result)
    assert np.array_equal(result, [np.sum(A[k::4] ** 2) for k in range(4)])
    memlets = [
        edge.data for edge, _ in histogram.to_sdfg(simplify=False).all_edges_recursive() if hasattr(edge.data, "wcr")
    ]
    assert any(memlet.wcr is not None for memlet in memlets)


if __name__ == "__main__":
    pytest.main([__file__])
