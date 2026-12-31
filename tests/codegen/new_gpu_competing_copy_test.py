# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A device copy and a kernel write one array, possibly in the same region. The copy must not run on the host.
Needs no GPU.
"""

from unittest import mock

import pytest

import dace
from dace import dtypes
from dace.codegen import common
from dace.codegen.exceptions import CodegenError
from dace.transformation.passes import insert_explicit_copies


def kernel_and_copy_into_one_array_sdfg() -> dace.SDFG:
    """A kernel writes ``C[0:Min(K, N)]`` and a device copy from ``B`` writes ``C[Max(K, 0):N]``."""
    GPU = dtypes.StorageType.GPU_Global
    sdfg = dace.SDFG("kernel_and_copy_into_one_array")
    for name in "ABC":
        sdfg.add_array(name, ["N"], dace.float64, storage=GPU)
    sdfg.add_symbol("K", dace.int64)

    state = sdfg.add_state("main")
    c = state.add_write("C")
    entry, exit_node = state.add_map("k", dict(i="0:Min(K, N)"), schedule=dtypes.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("double", {"a"}, {"o"}, "o = a * 2.0")
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, exit_node, c, src_conn="o", memlet=dace.Memlet("C[i]"))
    state.add_nedge(state.add_read("B"), c, dace.Memlet("B[Max(K, 0):N] -> [Max(K, 0):N]"))
    sdfg.validate()
    return sdfg


def one_source_copied_into_two_arrays_sdfg() -> dace.SDFG:
    """Two copies of ``S`` write ``D`` and ``E``, which kernels write too. The copies need no order."""
    GPU = dtypes.StorageType.GPU_Global
    sdfg = dace.SDFG("one_source_copied_into_two_arrays")
    for name in "ASDE":
        sdfg.add_array(name, ["N"], dace.float64, storage=GPU)
    sdfg.add_symbol("K", dace.int64)

    state = sdfg.add_state("main")
    source = state.add_read("S")
    for name in "DE":
        dst = state.add_write(name)
        entry, exit_node = state.add_map(f"k_{name}", dict(i="0:Min(K, N)"), schedule=dtypes.ScheduleType.GPU_Device)
        tasklet = state.add_tasklet(f"double_{name}", {"a"}, {"o"}, "o = a * 2.0")
        state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
        state.add_memlet_path(tasklet, exit_node, dst, src_conn="o", memlet=dace.Memlet(f"{name}[i]"))
        state.add_nedge(source, dst, dace.Memlet("S[Max(K, 0):N] -> [Max(K, 0):N]"))
    sdfg.validate()
    return sdfg


def generate_code_helper(sdfg: dace.SDFG):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        return sdfg.generate_code()


@pytest.mark.parametrize(
    "build, copies", ((kernel_and_copy_into_one_array_sdfg, 1), (one_source_copied_into_two_arrays_sdfg, 2))
)
def test_a_device_copy_with_an_undecidable_competing_write_is_not_emitted_on_the_host(build, copies):
    (frame,) = (code.clean_code for code in generate_code_helper(build()) if code.title == "Frame")
    assert "CopyND" not in frame, "a device-to-device copy was emitted as a host copy"
    assert frame.count(f"{common.get_gpu_backend()}MemcpyAsync") == copies


def test_a_device_copy_left_implicit_is_an_error_rather_than_a_host_copy():
    """A device copy that stays a plain edge has no correct code on the host."""
    with mock.patch.object(
        insert_explicit_copies.InsertExplicitCopies, "_replace_direct_copies", autospec=True, return_value=0
    ):
        with pytest.raises(CodegenError, match="involves GPU memory"):
            generate_code_helper(kernel_and_copy_into_one_array_sdfg())


if __name__ == "__main__":
    test_a_device_copy_with_an_undecidable_competing_write_is_not_emitted_on_the_host(
        kernel_and_copy_into_one_array_sdfg, 1
    )
    test_a_device_copy_with_an_undecidable_competing_write_is_not_emitted_on_the_host(
        one_source_copied_into_two_arrays_sdfg, 2
    )
    test_a_device_copy_left_implicit_is_an_error_rather_than_a_host_copy()
