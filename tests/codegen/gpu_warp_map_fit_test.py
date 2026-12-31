# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A ``GPU_Warp`` map must be known to fit its thread block when the code is generated."""

import re

import pytest

import dace
from dace import dtypes


def warp_code(name: str, warps: str) -> str:
    """The CUDA code of a kernel whose block of 256 threads runs a warp map over ``warps``."""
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
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
            return next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")


def test_a_warp_map_that_fits_runs_in_its_warps():
    assert re.search(r"if \(ThreadId_w\w* < 2\)", warp_code("fitting_warps", "0:2"))


# Reproducer (never remove): a symbolic number of warps guarded the body with ``warps * 32 > threads``, so a map that fit
# its block ran nothing, and a compound size crashed the generator (port of spcl/dace #2259, check_warp_map)
@pytest.mark.parametrize("warps", ("0:N", "0:N + 1", "0:16"))
def test_a_warp_map_that_may_not_fit_the_block_is_refused(warps):
    with pytest.raises(ValueError, match="GPU_Warp map w needs .* warps"):
        warp_code(f"unfit_warps_{warps.count('N')}{len(warps)}", warps)


if __name__ == "__main__":
    test_a_warp_map_that_fits_runs_in_its_warps()
    for size in ("0:N", "0:N + 1", "0:16"):
        test_a_warp_map_that_may_not_fit_the_block_is_refused(size)
