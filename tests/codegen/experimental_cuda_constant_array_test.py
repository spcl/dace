# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A constant array read inside a kernel is declared in the kernel: device code cannot read a host ``constexpr``."""

import numpy as np
import pytest

import dace
from dace import dtypes

TABLE = np.array([1.0, 2.0, 0.5, -3.0])


def table_kernel_sdfg() -> dace.SDFG:
    """``B[i] = A[i] * table[i % 4]`` in a GPU_Device map, ``table`` an SDFG constant."""
    sdfg = dace.SDFG("experimental_cuda_constant_array")
    sdfg.add_constant("table", TABLE, dace.data.Array(dace.float64, [4]))
    for name in "AB":
        sdfg.add_array(name, [16], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "scale",
        {"i": "0:16"},
        {"a": dace.Memlet("A[i]")},
        "b = a * table[i % 4]",
        {"b": dace.Memlet("B[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    return sdfg


@pytest.mark.gpu
def test_a_kernel_reads_a_constant_array():
    import cupy

    sdfg = table_kernel_sdfg()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        device = next(
            code for code in sdfg.generate_code() if code.target.target_name in ("cuda", "experimental_cuda")
        ).clean_code
        a = cupy.arange(16, dtype=cupy.float64)
        b = cupy.zeros(16, dtype=cupy.float64)
        sdfg(A=a, B=b)

    kernel = device[device.index("__global__") :]
    assert "constexpr double table[4]" in kernel
    np.testing.assert_allclose(b.get(), np.arange(16) * np.tile(TABLE, 4))


def nest_receiving_constant() -> dace.SDFG:
    """A kernel whose nest reads ``idx``, a constant of the nest that a connector also passes in (qe_vexx_k's
    ``np.arange(NAT)`` once ``NAT`` is a compile-time constant)."""
    nest = dace.SDFG("nest")
    nest.add_array("idx", [2], dace.int64, storage=dtypes.StorageType.GPU_Global)
    nest.add_array("y", [4], dace.float64, storage=dtypes.StorageType.GPU_Global)
    nest.add_symbol("j", dace.int64)
    nest.add_constant("idx", np.arange(2, dtype=np.int64), nest.arrays["idx"])
    inner = nest.add_state()
    tasklet = inner.add_tasklet("t", {"i"}, {"o"}, "o = i + 1")
    inner.add_edge(inner.add_read("idx"), None, tasklet, "i", dace.Memlet("idx[j % 2]"))
    inner.add_edge(tasklet, "o", inner.add_write("y"), None, dace.Memlet("y[j]"))
    sdfg = dace.SDFG("nest_receiving_constant")
    sdfg.add_array("outer", [2], dace.int64, transient=True, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_constant("outer", np.arange(2, dtype=np.int64), sdfg.arrays["outer"])
    sdfg.add_array("y", [4], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"j": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    call = state.add_nested_sdfg(nest, {"idx"}, {"y"}, {"j": "j"})
    state.add_memlet_path(state.add_read("outer"), entry, call, dst_conn="idx", memlet=dace.Memlet("outer[0:2]"))
    state.add_memlet_path(call, exit_node, state.add_write("y"), src_conn="y", memlet=dace.Memlet("y[j]"))
    return sdfg


def test_a_nest_does_not_redeclare_a_constant_its_parameter_passes():
    """The device function takes ``idx`` as a parameter; declaring ``constexpr idx`` in its body again is a
    redefinition the compiler refuses."""
    sdfg = nest_receiving_constant()
    sdfg.validate()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    function = code[code.index("void nest_") :]
    function = function[: function.index("\n}")]
    assert "const int64_t* __restrict__ idx" in function
    assert "constexpr int64_t idx" not in function, function


if __name__ == "__main__":
    test_a_kernel_reads_a_constant_array()
    test_a_nest_does_not_redeclare_a_constant_its_parameter_passes()
