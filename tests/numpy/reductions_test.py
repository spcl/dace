# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
from common import compare_numpy_output

import dace


@compare_numpy_output()
def test_sum(A: dace.float64[10, 5, 3]):
    return np.sum(A)


@compare_numpy_output()
def test_sum_1(A: dace.float64[10, 5, 3]):
    return np.sum(A, axis=1)


@compare_numpy_output()
def test_min(A: dace.float64[10, 5, 3]):
    return np.min(A)


@compare_numpy_output()
def test_max(A: dace.float64[10, 5, 3]):
    return np.max(A)


@compare_numpy_output()
def test_min_1(A: dace.float64[10, 5, 3]):
    return np.min(A, axis=1)


@compare_numpy_output()
def test_min_int32(A: dace.int32[10, 5, 3]):
    return np.min(A, axis=1)


@compare_numpy_output()
def test_min_int64(A: dace.int64[10, 5, 3]):
    return np.min(A, axis=1)


@compare_numpy_output()
def test_max_int32(A: dace.int32[10, 5, 3]):
    return np.max(A, axis=1)


@compare_numpy_output()
def test_max_int64(A: dace.int64[10, 5, 3]):
    return np.max(A, axis=1)


@compare_numpy_output()
def test_max_1(A: dace.float64[10, 5, 3]):
    return np.max(A, axis=1)


@compare_numpy_output()
def test_argmax_1(A: dace.float64[10, 5, 3]):
    return np.argmax(A, axis=1)


@compare_numpy_output()
def test_argmin_1(A: dace.float64[10, 5, 3]):
    return np.argmin(A, axis=1)


@compare_numpy_output()
def test_argmin_1_int32(A: dace.int32[10, 5, 3]):
    return np.argmin(A, axis=1)


@compare_numpy_output()
def test_argmin_1_int64(A: dace.int64[10, 5, 3]):
    return np.argmin(A, axis=1)


@compare_numpy_output()
def test_argmax_1_int32(A: dace.int32[10, 5, 3]):
    return np.argmax(A, axis=1)


@compare_numpy_output()
def test_argmax_1_int64(A: dace.int64[10, 5, 3]):
    return np.argmax(A, axis=1)


def test_return_both():
    from dace.frontend.python.newast import ProgramVisitor
    from dace.frontend.python.replacements.reduction import _argminmax

    sdfg = dace.SDFG("test_return_both")
    state = sdfg.add_state()

    sdfg.add_array("IN", [10, 5, 3], dace.float64)

    pv = ProgramVisitor("test_return_both", "<unknown>", 0, 0, {}, {}, {}, {}, {}, {}, {}, {})
    pv.sdfg = sdfg
    _, (outval, outidx) = _argminmax(pv, sdfg, state, "IN", 1, "min", return_both=True)

    IN = np.random.rand(10, 5, 3)
    OUT_IDX = np.zeros((10, 3), dtype=np.int64)
    OUT_VAL = np.zeros((10, 3), dtype=np.float64)

    sdfg.arrays[outval].transient = False
    sdfg.arrays[outidx].transient = False

    sdfg(**{"IN": IN.copy(), outval: OUT_VAL, outidx: OUT_IDX})

    assert np.array_equal(OUT_IDX, np.argmin(IN.copy(), axis=1))
    assert np.allclose(OUT_VAL, np.min(IN.copy(), axis=1))


def test_argmin_result_type():

    @dace.program
    def test_argmin_result(A: dace.float64[10, 5, 3]):
        return np.argmin(A, axis=1, result_type=dace.int32)

    res = test_argmin_result(np.random.rand(10, 5, 3))
    assert res.dtype == np.int32

    @dace.program
    def test_argmin_result(A: dace.float64[10, 5, 3]):
        return np.argmin(A, axis=1)

    res = test_argmin_result(np.random.rand(10, 5, 3))
    assert res.dtype == np.int64


@compare_numpy_output()
def test_sum_negative_axis(A: dace.float64[10, 5, 3]):
    return np.sum(A, axis=-1)


@compare_numpy_output()
def test_sum_multiple_axes(A: dace.float64[10, 5, 3]):
    return np.mean(A, axis=(-1, 0))


@compare_numpy_output()
def test_mean(A: dace.float64[10, 5, 3]):
    return np.mean(A, axis=2)


@compare_numpy_output()
def test_mean_negative(A: dace.float64[10, 5, 3]):
    return np.mean(A, axis=-2)


@compare_numpy_output()
def test_mean_multiple_axes(A: dace.float64[10, 5, 3]):
    return np.mean(A, axis=(-2, 0))


def test_mean_reduce_symbolic_shape():
    N = dace.symbol("N")

    @dace.program
    def mean_reduce_symbolic_shape(A: dace.float64[10, N, 3]):
        return np.mean(A, axis=(-2, 0))

    X = np.random.normal(scale=10, size=(10, 12, 3)).astype(np.float64)

    dace_result = mean_reduce_symbolic_shape(A=X)
    numpy_result = np.mean(X, axis=(-2, 0))

    assert np.allclose(dace_result, numpy_result)


@compare_numpy_output()
def test_reduce_all_axes(A: dace.float64[10, 5, 3]):
    return np.mean(A, axis=(0, -2, 2))


# test accessing a global variable
my_none = None


@compare_numpy_output()
def test_reduce_global_None(A: dace.float64[10, 5, 3]):
    return np.mean(A, axis=my_none)


def test_reduction_into_its_own_operand():
    """A reduction whose result is written back into the array it reduces.

    The result has to be computed against the operand as it stood: reducing
    straight into ``tmp[i]`` destroys that element's contribution (the
    accumulator is initialized to the identity first) and races the map's own
    reads against its accumulation, which is silently wrong rather than
    detectably so.
    """

    @dace.program
    def running_sum(A: dace.float64[20]):
        tmp = np.copy(A)
        for i in range(20):
            tmp[i] = np.sum(tmp)
        return tmp

    A = np.ones((20,))
    expected = np.copy(A)
    for i in range(20):
        expected[i] = expected.sum()

    assert np.allclose(running_sum(np.copy(A)), expected)


def test_scalar_reduction():

    gamma = 1.4

    @dace.program
    def eigenvalues(u: dace.float64[3]):
        rho = u[0]
        rhov = u[1]
        E = u[2]
        v = rhov / rho
        p = (E - 0.5 * rhov * v) * (gamma - 1)
        c = np.sqrt(gamma * p / rho)
        ret = np.empty_like(u)
        ret[0] = v - c
        ret[1] = v
        ret[2] = v + c
        return ret

    @dace.program
    def flux_min1(ul: dace.float64[3], ur: dace.float64[3]):
        fl = np.array([0.0442802, 0.13597403, 0.12488015])
        fr = np.array([0.0, 0.1, 0.0])
        eigvalsl = eigenvalues(ul)
        eigvalsr = eigenvalues(ur)
        sl = np.min(eigvalsl)
        sr = np.max(eigvalsr)
        if sl >= 0:
            return fl
        elif sr <= 0:
            return fr
        else:
            return (sl * sr * (ur - ul) + fl * sr - fr * sl) / (sr - sl)

    ul = np.array([0.15532005, 0.0442802, 0.31468739])
    ur = np.array([0.125, 0.0, 0.25])
    assert np.allclose(flux_min1(ul, ur), flux_min1.f(ul, ur))


@compare_numpy_output()
def test_degenerate_reduction_explicit(A: dace.float64[20]):
    return np.sum(A, axis=())


@compare_numpy_output()
def test_degenerate_reduction_implicit(A: dace.float64[1, 20]):
    return np.sum(A, axis=0)


@compare_numpy_output()
def test_any(A: dace.float64[20]):
    return np.any(A > 0.8, axis=0)


@compare_numpy_output()
def test_all(A: dace.float64[20]):
    return np.all(A > 0.8, axis=0)


@compare_numpy_output()
def test_all_true(A: dace.float64[20]):
    return np.all(A == A, axis=0)


@compare_numpy_output()
def test_all_true_per_column(A: dace.float64[3, 4]):
    return np.all(A == A, axis=0)


@compare_numpy_output()
def test_all_true_no_axis(A: dace.float64[3, 4]):
    return np.all(A == A)


if __name__ == "__main__":
    # generated with cat tests/numpy/reductions_test.py | grep -oP '(?<=^def ).*(?=\()' | awk '{print $0 "()"}'
    test_sum()
    test_sum_1()
    test_min()
    test_max()
    test_min_1()
    test_min_int32()
    test_min_int64()
    test_max_int32()
    test_max_int64()
    test_max_1()
    test_argmax_1()
    test_argmin_1()
    test_argmin_1_int32()
    test_argmin_1_int64()
    test_argmax_1_int32()
    test_argmax_1_int64()
    test_return_both()
    test_argmin_result_type()

    # Test supported reduction with OpenMP library node implementation
    from dace.libraries.standard import Reduce

    Reduce.default_implementation = "OpenMP"
    test_sum()
    test_sum_1()
    test_max()
    test_max_1()
    test_min()
    test_min_1()

    test_sum_negative_axis()
    test_sum_multiple_axes()

    test_mean()
    test_mean_negative()
    test_mean_multiple_axes()

    test_mean_reduce_symbolic_shape()

    test_reduction_into_its_own_operand()
    test_scalar_reduction()
    test_degenerate_reduction_explicit()
    test_degenerate_reduction_implicit()

    test_any()
    test_all()
    test_all_true()
    test_all_true_per_column()
    test_all_true_no_axis()
