# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from common import compare_numpy_output

import dace


@compare_numpy_output(check_dtype=True)
def test_ufunc_nested_call(Z: dace.complex64[10]):
    return np.less(np.absolute(Z), 2.0)


@compare_numpy_output(check_dtype=True)
def test_ufunc_reduce_nested_call(Z: dace.complex64[10]):
    return np.add.reduce(np.absolute(Z))


@compare_numpy_output(check_dtype=True)
def test_ufunc_accumulate_nested_call(Z: dace.complex64[10, 10]):
    return np.add.accumulate(np.absolute(Z))


@compare_numpy_output(check_dtype=True)
def test_ufunc_outer_nested_call(A: dace.float32[10, 10]):
    return np.add.outer(np.divmod(A))


# Reproducer (never remove): the nested SDFG of ``accumulate`` declared an int64 extent as int (max_filter)
def test_accumulate_declares_the_extent_with_the_type_of_the_program():
    cols = dace.symbol("ACC_COLS", dtype=dace.int64)

    @dace.program
    def largest_so_far(x: dace.float64[4, cols], out: dace.float64[4, cols]):
        turned = x[:, np.arange(cols - 1, -1, -1)]
        out[:] = np.maximum.accumulate(turned, axis=-1)

    x, out = np.random.default_rng(0).random((4, 9)), np.zeros((4, 9))
    largest_so_far(x, out)
    assert np.array_equal(out, np.maximum.accumulate(x[:, ::-1], axis=-1))


if __name__ == "__main__":
    test_accumulate_declares_the_extent_with_the_type_of_the_program()
    test_ufunc_nested_call()
    test_ufunc_reduce_nested_call()
    test_ufunc_accumulate_nested_call()
    test_ufunc_outer_nested_call()
