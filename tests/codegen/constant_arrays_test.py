# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import contextlib
import sys
from collections.abc import Iterator

import numpy as np
import pytest

import dace
from dace.codegen import common


def test_nsdfg_input():
    """Tests constexpr array passed as input argument to a NestedSDFG."""

    @dace.program
    def constexpr_nsdfg():
        a = np.array([1.0, 2.0, 3.0])
        b = np.max(a)

    with dace.config.set_temporary("compiler", "inline_sdfgs", value=False):
        constexpr_nsdfg()


def test_tasklet_input_cpu():
    """Tests constexpr array passed as input argument to a Tasklet (CPU)."""

    @dace.program
    def constexpr_tasklet_cpu():
        a = np.array([1.0, 2.0, 3.0])
        b = np.max(a)

    with dace.config.set_temporary("optimizer", "autooptimize", value=True):
        constexpr_tasklet_cpu()


def test_a_column_major_constant_is_read_by_index():
    """A constant is written in its descriptor's memory order: written in index order, a column-major table was read
    as its transpose."""
    table = np.arange(6, dtype=np.float64).reshape(2, 3)
    sdfg = dace.SDFG("column_major_constant")
    sdfg.add_array("T", [2, 3], dace.float64, strides=[1, 2], transient=True)
    sdfg.add_constant("T", table, sdfg.arrays["T"])
    sdfg.add_array("out", [2, 3], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "read",
        {"i": "0:2", "j": "0:3"},
        {"t": dace.Memlet("T[i, j]")},
        "o = t",
        {"o": dace.Memlet("out[i, j]")},
        external_edges=True,
    )
    out = np.zeros((2, 3))

    sdfg(out=out)

    np.testing.assert_array_equal(out, table)


# Reproducer (never remove): a bool constant printed as Python ``True`` and an infinity as ``inf`` (#2827)
def test_constant_array_elements_are_cpp_literals():
    sdfg = dace.SDFG("const_literals")
    sdfg.add_constant("flags", np.array([True, False]))
    sdfg.add_constant("limits", np.array([np.inf, -0.0]))
    sdfg.add_array("out", [2], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "read",
        {"i": "0:2"},
        {},
        "o = limits[i] if flags[i] else 2 * limits[i]",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )
    out = np.ones(2)
    sdfg(out=out)
    assert out.tobytes() == np.array([np.inf, -0.0]).tobytes(), out


@contextlib.contextmanager
def cuda_backend() -> Iterator[None]:
    """Selects the CUDA backend. Clears the cached backend before and after."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        common.get_gpu_backend.cache_clear()
        try:
            yield
        finally:
            common.get_gpu_backend.cache_clear()


def kernel_reading_constants(name: str) -> dace.SDFG:
    """``A[i] = A[i] * factor + table[i % 3]`` in a kernel; ``table`` also has an access node inside the map."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("factor", dace.float64, transient=True)
    sdfg.add_transient("table", [3], dace.float64)
    sdfg.add_constant("factor", 1.5, dace.data.Scalar(dace.float64))
    sdfg.add_constant("table", np.array([1.0, 2.0, 3.0]), sdfg.arrays["table"])
    # Declared by the GPU code although unused: its smallest element has no C++ literal
    sdfg.add_constant("lowest", np.array([np.iinfo(np.int64).min]))
    state = sdfg.add_state()
    entry, exit_ = state.add_map("scale", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("scale", {"a", "f", "t"}, {"b"}, "b = a * f + t")
    table = state.add_access("table")
    state.add_nedge(entry, table, dace.Memlet())
    state.add_edge(table, None, tasklet, "t", dace.Memlet("table[i % 3]"))
    for constant_or_array, connector, memlet in (("A", "a", "A[i]"), ("factor", "f", "factor[0]")):
        state.add_memlet_path(
            state.add_read(constant_or_array), entry, tasklet, dst_conn=connector, memlet=dace.Memlet(memlet)
        )
    state.add_memlet_path(tasklet, exit_, state.add_write("A"), src_conn="b", memlet=dace.Memlet("A[i]"))
    return sdfg


# Reproducer (never remove): a constant was a kernel argument and a local ``constexpr``, which nvcc refused to redeclare
def test_constants_are_no_kernel_arguments():
    with cuda_backend():
        code = "\n".join(obj.clean_code for obj in kernel_reading_constants("constant_arguments").generate_code())
    kernel = code[code.index("__global__") :]
    signature = kernel[: kernel.index("{")]
    assert "factor" not in signature and "table" not in signature, signature


@pytest.mark.gpu
def test_a_kernel_reads_constants():
    import cupy

    A = cupy.arange(8, dtype=np.float64)
    kernel_reading_constants("constant_arguments_run")(A=A)
    assert np.array_equal(A.get(), np.arange(8.0) * 1.5 + 1 + np.arange(8) % 3)


if __name__ == "__main__":
    test_nsdfg_input()
    test_tasklet_input_cpu()
    test_a_column_major_constant_is_read_by_index()
    test_constant_array_elements_are_cpp_literals()
    test_constants_are_no_kernel_arguments()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        test_a_kernel_reads_constants()
