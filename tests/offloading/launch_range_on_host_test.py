# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A kernel range read from an array the kernels also read: the host reads its copy, compiled and run by DaCe."""

import numpy as np
import pytest

import dace
from tests.codegen.cpf.test_launcher_dynamic_range import (
    condition_and_body_read,
    range_and_body_read,
    range_written_by_a_kernel,
)


def run_offloaded(program: dace.frontend.python.parser.DaceProgram, n: np.ndarray, a: np.ndarray) -> np.ndarray:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    out = np.zeros_like(a)
    sdfg(n=n, a=a, out=out, N=a.shape[0], M=a.shape[1])
    return out


@pytest.mark.gpu
def test_a_range_and_body_read_of_one_array_computes_what_numpy_computes():
    a = np.random.default_rng(7).random((20, 7))
    expected = np.zeros_like(a)
    expected[:13] = 3 * a[:13]
    assert np.allclose(run_offloaded(range_and_body_read, np.array([13, 3], dtype=np.int64), a), expected)


@pytest.mark.gpu
def test_a_range_a_kernel_writes_first_is_copied_back_before_the_launch():
    a = np.random.default_rng(7).random((20, 7))
    n = np.array([1, 17], dtype=np.int64)
    expected = np.zeros_like(a)
    expected[:15] = 17 * a[:15]
    assert np.allclose(run_offloaded(range_written_by_a_kernel, n, a), expected)
    assert n.tolist() == [15, 17]


@pytest.mark.gpu
def test_a_condition_and_body_read_of_one_array_computes_what_numpy_computes():
    a = np.random.default_rng(7).random((20, 7))
    assert np.allclose(run_offloaded(condition_and_body_read, np.array([5, 2], dtype=np.int64), a), 2 * a)
    assert np.allclose(run_offloaded(condition_and_body_read, np.array([1, 2], dtype=np.int64), a), 0)


if __name__ == "__main__":
    test_a_range_and_body_read_of_one_array_computes_what_numpy_computes()
    test_a_range_a_kernel_writes_first_is_copied_back_before_the_launch()
    test_a_condition_and_body_read_of_one_array_computes_what_numpy_computes()
