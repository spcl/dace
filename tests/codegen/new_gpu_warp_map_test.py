# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU_Warp maps in the new GPU code generator, for both backends. Codegen only."""

import re

import pytest

import dace
from dace import dtypes
from dace.codegen import common


def warp_code(name: str, warps: str, backend: str) -> str:
    """The device code of a kernel whose block of 256 threads runs a warp map over ``warps``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", [64], dace.int32, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    scopes = [
        state.add_map(label, {label: size}, schedule=schedule)
        for label, size, schedule in (
            ("b", "0:4", dtypes.ScheduleType.GPU_Device),
            ("t", "0:256", dtypes.ScheduleType.GPU_ThreadBlock),
            ("w", warps, dtypes.ScheduleType.GPU_Warp),
        )
    ]
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = w")
    entries, exits = [entry for entry, _ in scopes], [leave for _, leave in reversed(scopes)]
    for outer, inner in zip(entries, [*entries[1:], tasklet]):
        state.add_nedge(outer, inner, dace.Memlet())
    state.add_memlet_path(tasklet, *exits, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[w]"))
    with dace.config.temporary_config():
        dace.Config.set("compiler", "cuda", "implementation", value="new")
        dace.Config.set("compiler", "cuda", "backend", value=backend)
        common.get_gpu_backend.cache_clear()
        try:
            return next(code for code in sdfg.generate_code() if code.title == "CUDA").clean_code
        finally:
            common.get_gpu_backend.cache_clear()


@pytest.mark.parametrize("backend, lanes", (("cuda", 32), ("hip", 64)))
def test_a_warp_map_counts_the_warps_of_the_backend(backend, lanes):
    code = warp_code(f"warps_{backend}", "0:2", backend)
    assert re.search(rf"ThreadId_w\w* = \(threadIdx\.x\) / {lanes};", code), code
    assert re.search(r"if \(ThreadId_w\w* < 2\)", code), code


# Reproducer (never remove): only a wrong number of warps ran the map, or a comparison crashed (second #2259 review, 1)
@pytest.mark.parametrize("warps", ("0:N", "0:N + 1", "0:16"))
@pytest.mark.parametrize("backend", ("cuda", "hip"))
def test_a_warp_map_that_may_not_fit_the_block_is_refused(backend, warps):
    with pytest.raises(ValueError, match="needs .* warps"):
        warp_code(f"unfit_{backend}_{warps.count('N')}{len(warps)}", warps, backend)


if __name__ == "__main__":
    test_a_warp_map_counts_the_warps_of_the_backend("cuda", 32)
    test_a_warp_map_counts_the_warps_of_the_backend("hip", 64)
    for gpu in ("cuda", "hip"):
        for size in ("0:N", "0:N + 1", "0:16"):
            test_a_warp_map_that_may_not_fit_the_block_is_refused(gpu, size)
