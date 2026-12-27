# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A guarded accumulation the masked-write normalization passes over still compiles."""

import numpy as np

import dace
from dace.memlet import Memlet
from dace.transformation.passes.vectorization.normalize_masked_write_tasklets import NormalizeMaskedWriteTasklets


def test_a_guarded_accumulation_compiles_and_counts_the_taken_iterations():
    sdfg = dace.SDFG("guarded_count")
    sdfg.add_array("a", [16], dace.float64)
    sdfg.add_array("count", [1], dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("elements", {"i": "0:16"})
    tasklet = state.add_tasklet("count_positive", {"__a"}, {"__out"}, "if __a > 0:\n    __out = 1")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__a", memlet=Memlet("a[i]"))
    state.add_memlet_path(
        tasklet,
        exit_,
        state.add_write("count"),
        src_conn="__out",
        memlet=Memlet("count[0]", wcr="lambda x, y: x + y", dynamic=True),
    )

    NormalizeMaskedWriteTasklets().apply_pass(sdfg, {})

    a = np.where(np.arange(16) % 3 == 0, 1.0, -1.0)
    count = np.zeros(1, np.int64)
    sdfg(a=a, count=count)
    assert count[0] == 6


if __name__ == "__main__":
    test_a_guarded_accumulation_compiles_and_counts_the_taken_iterations()
