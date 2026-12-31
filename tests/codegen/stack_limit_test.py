# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Arrays larger than a default stack, on the stack of the main thread and of the OpenMP threads."""

import ctypes
import os
import resource
import shutil
import subprocess
import sys

import numpy as np
import pytest

import dace
from dace.dtypes import StorageType

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="reads and sets Linux stack limits")

MB = 1 << 20
#: Doubles that need 16 MB, twice the usual stack.
LARGE = 2 * MB
STACK_VARIABLES = ("OMP_STACKSIZE", "KMP_STACKSIZE", "GOMP_STACKSIZE")

N = dace.symbol("N", dtype=dace.int64)
ROWS = dace.symbol("ROWS", dtype=dace.int64)


@dace.program
def one_buffer(A: dace.float64[ROWS, N], out: dace.float64[ROWS, N]):
    tmp = np.empty((N,), dtype=np.float64)
    for j in dace.map[0:N]:
        tmp[j] = A[0, j] + 1.0
    for j in dace.map[0:N]:
        out[0, j] = tmp[N - 1 - j]


@dace.program
def a_buffer_per_row(A: dace.float64[ROWS, N], out: dace.float64[ROWS, N]):
    for i in dace.map[0:ROWS]:
        tmp = np.empty((N,), dtype=np.float64)
        for j in dace.map[0:N]:
            tmp[j] = A[i, j] + 1.0
        for j in dace.map[0:N]:
            out[i, j] = tmp[N - 1 - j]


@dace.program
def a_team(x: dace.float64[N]):
    for i in dace.map[0:N]:
        x[i] = x[i] + 1.0


def compiled(program):
    sdfg = program.to_sdfg(simplify=False)
    for nested, name, desc in sdfg.arrays_recursive():
        if name == "tmp":
            desc.storage = StorageType.Register(force=True)
    return sdfg.compile()


def run(program, rows: int):
    A = np.random.default_rng(20261224).random((rows, LARGE))
    out = np.zeros_like(A)
    compiled(program)(A=A, out=out, ROWS=rows, N=LARGE)
    np.testing.assert_array_equal(out, A[:, ::-1] + 1.0)


def thread_stack_size() -> int:
    """The stack a thread of this process starts with unless its creator asks for another size."""
    libc, attributes, size = ctypes.CDLL(None), ctypes.create_string_buffer(256), ctypes.c_size_t()
    assert libc.pthread_getattr_default_np(attributes) == 0
    assert libc.pthread_attr_getstacksize(attributes, ctypes.byref(size)) == 0
    return size.value


def main_thread():
    run(one_buffer, 1)


def openmp_threads():
    run(a_buffer_per_row, 4)


def openmp_threads_of_an_earlier_team():
    compiled(a_team)(x=np.zeros(LARGE), N=LARGE)
    run(a_buffer_per_row, 4)


def size_is_64_mb():
    run(a_buffer_per_row, 4)
    assert thread_stack_size() == 64 * MB


def soft_limit_is_4_mb():
    A = np.ones((1, 8))
    compiled(one_buffer)(A=A, out=A.copy(), ROWS=1, N=8)
    assert resource.getrlimit(resource.RLIMIT_STACK)[0] == 4 * MB


def threads_start_in_little_address_space():
    x = np.zeros((64, 8))
    compiled(a_buffer_per_row)(A=x, out=x.copy(), ROWS=64, N=8)


def in_new_process(case, soft: int = 8 * MB, space: int | None = None, **variables: str) -> subprocess.CompletedProcess:
    """Runs ``case`` in a process that starts with a stack limit of ``soft`` bytes: the sizes hold for the process."""
    hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
    if hard != resource.RLIM_INFINITY and hard < 64 * MB:
        pytest.skip("the hard stack limit leaves no room to raise the soft one")

    def limit():
        resource.setrlimit(resource.RLIMIT_STACK, (soft, hard))

    env = {name: value for name, value in os.environ.items() if name not in STACK_VARIABLES}
    env |= {"OMP_NUM_THREADS": "4"} | variables
    if space is not None:
        env["TEST_ADDRESS_SPACE"] = str(space)
    command = [sys.executable, os.path.abspath(__file__), case.__name__]
    return subprocess.run(command, env=env, preexec_fn=limit, capture_output=True, text=True, timeout=250)


# Reproducer: convt2d_maxpool_htanh_mean_tanh, two copies of 335 MB per map iteration on the stack at size L (signal 11)
@pytest.mark.parametrize("case", [main_thread, openmp_threads, openmp_threads_of_an_earlier_team])
def test_an_array_larger_than_a_default_stack_fits(case):
    ended = in_new_process(case)
    assert ended.returncode == 0, ended.stderr


@pytest.mark.skipif(shutil.which("clang++") is None, reason="needs clang++")
@pytest.mark.parametrize("case", [main_thread, openmp_threads])
def test_an_array_larger_than_a_default_stack_fits_with_the_openmp_runtime_of_llvm(case):
    ended = in_new_process(case, DACE_compiler_cpu_executable="clang++")
    assert ended.returncode == 0, ended.stderr


def test_a_thread_stack_size_of_the_user_stays():
    ended = in_new_process(size_is_64_mb, OMP_STACKSIZE="64M")
    assert ended.returncode == 0, ended.stderr


def test_a_stack_limit_below_the_usual_one_stays():
    ended = in_new_process(soft_limit_is_4_mb, soft=4 * MB)
    assert ended.returncode == 0, ended.stderr


def test_many_threads_start_in_a_limited_address_space():
    ended = in_new_process(threads_start_in_little_address_space, space=8 << 30, OMP_NUM_THREADS="64")
    assert ended.returncode == 0, ended.stderr


if __name__ == "__main__":
    if "TEST_ADDRESS_SPACE" in os.environ:
        limit = int(os.environ["TEST_ADDRESS_SPACE"])
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    globals()[sys.argv[1]]()
