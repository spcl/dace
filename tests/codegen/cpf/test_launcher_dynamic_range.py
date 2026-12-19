# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A kernel whose map range is read from data: the host reads its own copy of the data, the kernels the device one."""

import ctypes
import pathlib
import tempfile

import numpy as np
import pytest

import dace
from tests.codegen.cpf.conftest import assert_matches, entry_argtypes, render_gpu, require_gpu_backend
from tests.codegen.cpf.test_emission_cuda import nvcc_library

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def data_range_kernel(out: dace.float64[8, N], n: dace.int64[2]):
    for i, j in dace.map[0 : n[0], 0:N]:
        out[i, j] = i + j


@dace.program
def range_and_body_read(n: dace.int64[2], a: dace.float64[N, M], out: dace.float64[N, M]):
    for i, j in dace.map[0 : n[0], 0:M]:
        out[i, j] = n[1] * a[i, j]


@dace.program
def range_written_by_a_kernel(n: dace.int64[2], a: dace.float64[N, M], out: dace.float64[N, M]):
    for k in dace.map[0:1]:
        n[0] = n[1] - 2
    for i, j in dace.map[0 : n[0], 0:M]:
        out[i, j] = n[1] * a[i, j]


@dace.program
def condition_and_body_read(n: dace.int64[2], a: dace.float64[N, M], out: dace.float64[N, M]):
    if n[0] > 3:
        for i, j in dace.map[0:N, 0:M]:
            out[i, j] = n[1] * a[i, j]


def run_cuda(
    program: dace.frontend.python.parser.DaceProgram, name: str, arrays: dict[str, np.ndarray], **symbols: int
) -> dict[str, np.ndarray]:
    """The CUDA rendering of ``program`` built by nvcc and run on device copies of ``arrays``; the arrays after it."""
    require_gpu_backend("cuda")
    import cupy  # Deferred: the optional GPU dependency, needed only where a GPU runs this test.

    rendering = render_gpu(program, name, language="cuda")
    sdfg = rendering.sdfg
    with tempfile.TemporaryDirectory() as directory:
        entry = ctypes.CDLL(str(nvcc_library(rendering, pathlib.Path(directory), name)))[name]
    entry.argtypes = entry_argtypes(sdfg)
    device = {arg: cupy.asarray(values) for arg, values in arrays.items()}
    entry(*[ctypes.c_void_p(device[arg].data.ptr) if arg in device else symbols[arg] for arg in sdfg.arglist()])
    return {arg: cupy.asnumpy(values) for arg, values in device.items()}


def test_the_launcher_reads_the_range_from_the_host_copy_not_the_device_pointer():
    rendering = render_gpu(data_range_kernel, "cpf_cuda_data_range", language="cuda")
    launcher = rendering.device_code[rendering.device_code.index("void __cpf_runkernel_") :]
    assert "n[" not in launcher
    # The entry reads the range on the host, from the host copy it fills from the device pointer
    assert "n_host[0]" in rendering.code
    assert "n[0]" not in rendering.code


@pytest.mark.gpu
def test_a_data_range_kernel_builds_with_nvcc():
    name = "cpf_cuda_data_range_build"
    rendering = render_gpu(data_range_kernel, name, language="cuda")
    with tempfile.TemporaryDirectory() as directory:
        assert nvcc_library(rendering, pathlib.Path(directory), name).exists()


@pytest.mark.gpu
def test_a_range_and_body_read_of_one_array_computes_what_numpy_computes():
    a = np.random.default_rng(7).random((20, 7))
    n = np.array([13, 3], dtype=np.int64)
    expected = np.zeros_like(a)
    expected[:13] = 3 * a[:13]
    got = run_cuda(range_and_body_read, "cpf_cuda_range_and_body", {"n": n, "a": a, "out": np.zeros_like(a)}, N=20, M=7)
    assert_matches({"n": n, "a": a, "out": expected}, got)


@pytest.mark.gpu
def test_a_range_a_kernel_writes_first_is_copied_back_before_the_launch():
    a = np.random.default_rng(7).random((20, 7))
    n = np.array([1, 17], dtype=np.int64)
    expected = np.zeros_like(a)
    expected[:15] = 17 * a[:15]
    arrays = {"n": n, "a": a, "out": np.zeros_like(a)}
    got = run_cuda(range_written_by_a_kernel, "cpf_cuda_range_written", arrays, N=20, M=7)
    assert_matches({"n": np.array([15, 17], dtype=np.int64), "a": a, "out": expected}, got)


@pytest.mark.gpu
def test_a_condition_and_body_read_of_one_array_computes_what_numpy_computes():
    a = np.random.default_rng(7).random((20, 7))
    for first, expected in ((5, 2 * a), (1, np.zeros_like(a))):
        n = np.array([first, 2], dtype=np.int64)
        arrays = {"n": n, "a": a, "out": np.zeros_like(a)}
        got = run_cuda(condition_and_body_read, f"cpf_cuda_condition_{first}", arrays, N=20, M=7)
        assert_matches({"n": n, "a": a, "out": expected}, got)


if __name__ == "__main__":
    test_the_launcher_reads_the_range_from_the_host_copy_not_the_device_pointer()
    test_a_data_range_kernel_builds_with_nvcc()
    test_a_range_and_body_read_of_one_array_computes_what_numpy_computes()
    test_a_range_a_kernel_writes_first_is_copied_back_before_the_launch()
    test_a_condition_and_body_read_of_one_array_computes_what_numpy_computes()
