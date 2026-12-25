# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from common import compare_numpy_output

import dace

### Left, match first pos ######################################################


@compare_numpy_output()
def test_subl1(A: dace.float64[5, 3], B: dace.float64[3]):
    return A - B


@compare_numpy_output()
def test_ltl1(A: dace.int64[5, 3], B: dace.int64[3]):
    return A < B


### Right, match first pos #####################################################


@compare_numpy_output()
def test_subr1(A: dace.float64[5], B: dace.float64[3, 5]):
    return A - B


@compare_numpy_output()
def test_ltr1(A: dace.int64[5], B: dace.int64[3, 5]):
    return A < B


### Left, first pos 1, match second pos ########################################


@compare_numpy_output()
def test_subl2(A: dace.float64[5, 3], B: dace.float64[5, 1]):
    return A - B


@compare_numpy_output()
def test_ltl2(A: dace.int64[5, 3], B: dace.int64[5, 1]):
    return A < B


### Right, first pos 1, match second ###########################################


@compare_numpy_output()
def test_subr2(A: dace.float64[3, 1], B: dace.float64[3, 5]):
    return A - B


@compare_numpy_output()
def test_ltr2(A: dace.int64[3, 1], B: dace.int64[3, 5]):
    return A < B


### Left, first pos 1, match second pos, None last pos ########################


@compare_numpy_output()
def test_subl3(A: dace.float64[5, 3], B: dace.float64[2, 5, 1]):
    return A - B


@compare_numpy_output()
def test_ltl3(A: dace.int64[5, 3], B: dace.int64[2, 5, 1]):
    return A < B


### Right, first pos 1, match second pos, None last pos #######################


@compare_numpy_output()
def test_subr3(A: dace.float64[4, 3, 1], B: dace.float64[3, 5]):
    return A - B


@compare_numpy_output()
def test_ltr3(A: dace.int64[4, 3, 1], B: dace.int64[3, 5]):
    return A < B


### Pseudoscalars #############################################################


@compare_numpy_output()
def test_pseudoscalar_left(A: dace.int64[5, 5], B: dace.int64[1]):
    return A - B


@compare_numpy_output()
def test_pseudoscalar_right(A: dace.int64[1], B: dace.int64[5, 5]):
    return A - B


### Broadcast Errors ##########################################################


@compare_numpy_output()
def test_subl4(A: dace.float64[5, 3], B: dace.float64[2]):
    return A - B


@compare_numpy_output()
def test_multr4(A: dace.int64[4], B: dace.int64[3, 5]):
    return A * B


@compare_numpy_output()
def test_regression_result_none(A: dace.int32[1, 3], B: dace.int32[3]):
    return A + B


@compare_numpy_output()
def test_both_match(A: dace.float64[5, 1], B: dace.float64[1, 3]):
    return A + B


def test_symbolic_bcast_same():
    N = dace.symbol("N")
    I = dace.symbol("I")

    @dace.program
    def symbolic_bcast(A: dace.float64[N, 4], B: dace.float64[N * (I + 1) - N * I, 1]):
        return A + B

    A = np.arange(40).astype(np.float64).reshape(10, 4)
    B = np.arange(10).astype(np.float64).reshape(10, 1)

    result = symbolic_bcast(A.copy(), B.copy(), I=42, N=10)
    expected = A + B
    np.testing.assert_allclose(result, expected)


if __name__ == "__main__":
    pytest.main([__file__])
