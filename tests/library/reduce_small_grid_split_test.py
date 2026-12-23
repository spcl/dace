# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ExpandReduceGPUAuto splits the contiguous reduced axis across blocks when the output grid is SMALL."""

import dace
from dace.libraries.standard.nodes.reduce import ExpandReduceGPUAuto
from dace.sdfg.state import SymbolResolver
from dace.transformation.passes.finalize.finalize import finalize_for_target


def test_small_grid_contiguous_reduction_splits_across_blocks():
    """Reducing (nblks, nlev, nproma) over axes (1, 2) with SMALL nblks must not launch nblks x 32 threads."""
    nblks = dace.symbol("nblks", dtype=dace.int64, positive=True)
    nlev = dace.symbol("nlev", dtype=dace.int64, positive=True)
    nproma = dace.symbol("nproma", dtype=dace.int64, positive=True)

    sdfg = dace.SDFG("small_grid_reduce")
    sdfg.add_symbol("nblks", dace.int64)
    sdfg.add_symbol("nlev", dace.int64)
    sdfg.add_symbol("nproma", dace.int64)
    sdfg.set_symbol_scale("nblks", dace.symbolic.Scale.SMALL)
    sdfg.add_array("inp", [nblks, nlev, nproma], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [nblks], dace.float64, storage=dace.StorageType.GPU_Global)

    state = sdfg.add_state()
    red = state.add_reduce("lambda a, b: max(a, b)", axes=[1, 2], identity=-1e308)
    red.schedule = dace.ScheduleType.GPU_Device
    state.add_edge(state.add_read("inp"), None, red, "_in", dace.Memlet("inp[0:nblks, 0:nlev, 0:nproma]"))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet("out[0:nblks]"))

    reason, _, _, schedule = ExpandReduceGPUAuto.plan(red, state, sdfg)
    assert reason is None
    assert len(schedule.additional_grid) == 1

    finalize_for_target(sdfg, "gpu")
    sdfg.validate()
    cu = "\n".join(c.clean_code for c in sdfg.generate_code() if c.title == "CUDA")
    assert "dim3(nblks, 1, 1), dim3(32, 1, 1)" not in cu
    assert "Min(2048, int_ceil(" in cu


if __name__ == "__main__":
    test_small_grid_contiguous_reduction_splits_across_blocks()
