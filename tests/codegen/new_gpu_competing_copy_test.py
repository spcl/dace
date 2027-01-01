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
from tests.utils import generated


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


def test_a_device_copy_with_an_undecidable_competing_write_is_not_emitted_on_the_host():
    frame, _ = generated(kernel_and_copy_into_one_array_sdfg(), "new")
    assert "CopyND" not in frame, "a device-to-device copy was emitted as a host copy"
    assert frame.count(f"{common.get_gpu_backend()}MemcpyAsync") == 1


def test_a_device_copy_left_implicit_is_an_error_rather_than_a_host_copy():
    """A device copy that stays a plain edge has no correct code on the host."""
    with mock.patch.object(
        insert_explicit_copies.InsertExplicitCopies, "_replace_direct_copies", autospec=True, return_value=0
    ):
        with pytest.raises(CodegenError, match="involves GPU memory"):
            generated(kernel_and_copy_into_one_array_sdfg(), "new")


if __name__ == "__main__":
    test_a_device_copy_with_an_undecidable_competing_write_is_not_emitted_on_the_host()
    test_a_device_copy_left_implicit_is_an_error_rather_than_a_host_copy()
