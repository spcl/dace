# Copyright 2019-2023 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest
from common import compare_numpy_output

import dace

M, N = 24, 24


@dace.program
def transpose_test(A: dace.float32[M, N], B: dace.float32[M, N]):
    B[:] = np.transpose(A)


@compare_numpy_output()
def test_transpose_axes0(A: dace.float32[10, 5, 3, 2]):
    return np.transpose(A, axes=[3, 1, 2, 0])


@compare_numpy_output()
def test_transpose_axes1(A: dace.float32[10, 5, 3, 2]):
    return np.transpose(A, axes=[3, 1, 0, 2])


@compare_numpy_output()
def test_transpose_axes2(A: dace.float32[10, 5, 3, 2]):
    return np.transpose(A, axes=[3, 0, 2])


@compare_numpy_output()
def test_transpose_none(A: dace.float32[10, 5, 3, 2]):
    return np.transpose(A)


@compare_numpy_output()
def test_transpose_no(A: dace.float32[10, 5, 3, 2]):
    return np.transpose(A, axes=[0, 1, 2, 3])


def test_transpose():
    A = np.random.rand(M, N).astype(np.float32)
    B = np.zeros([M, N], dtype=np.float32)
    transpose_test(A, B)

    realB = np.transpose(A)
    rel_error = np.linalg.norm(B - realB) / np.linalg.norm(realB)
    print("Relative_error:", rel_error)
    assert rel_error <= 1e-5


# TODO: Enable after fixing HPTT in CI
# @pytest.mark.hptt
@pytest.mark.skip("HPTT is not supported in CI")
def test_hptt():
    with dace.config.set_temporary("library", "ttranspose", "default_implementation", value="HPTT"):
        test_transpose_axes0()
        test_transpose_axes1()
        test_transpose_axes2()
        test_transpose_none()


def test_copy_uses_library_node():
    """Copies of entire transposed arrays use the library node, which has implementations for each device."""

    @dace.program
    def transposed_copies(A: dace.float64[4, 3], B: dace.float64[3, 4]):
        B[:] = A.T
        return np.transpose(A)

    sdfg = transposed_copies.to_sdfg()
    assert sum(type(node).__name__ == "Transpose" for node, _ in sdfg.all_nodes_recursive()) == 2
    A, B = np.random.rand(4, 3), np.zeros((3, 4))
    assert np.array_equal(sdfg(A=A, B=B), A.T)
    assert np.array_equal(B, A.T)


if __name__ == "__main__":
    test_copy_uses_library_node()
    test_transpose_axes0()
    test_transpose_axes1()
    test_transpose_axes2()
    test_transpose()
    test_transpose_none()
    test_transpose_no()
    test_hptt()
