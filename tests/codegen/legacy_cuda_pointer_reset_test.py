# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The legacy CUDA generator nulls a pointer after freeing it, so a skipped allocation cannot free it again."""

import re

import dace


def test_a_freed_legacy_gpu_pointer_is_nulled():
    sdfg = dace.SDFG("legacy_gpu_free_null")
    sdfg.add_array("A", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("tmp", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:20"},
        {"a": dace.Memlet("A[i]")},
        "t = a + 1",
        {"t": dace.Memlet("tmp[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    tmp = next(n for n in state.data_nodes() if n.data == "tmp")
    state.add_nedge(tmp, state.add_write("A"), dace.Memlet("A[0:20]"))

    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"),
        dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"),
    ):
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert re.search(r"DACE_GPU_CHECK\(cudaFree\(tmp\)\);\s*\n\s*tmp = nullptr;", code), code


if __name__ == "__main__":
    test_a_freed_legacy_gpu_pointer_is_nulled()
