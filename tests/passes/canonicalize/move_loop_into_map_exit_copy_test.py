# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A loop whose body holds a map around the lane maps (jagged_softmax's ragged row map) does not move into the lane
maps when a copy leaves that map through its exit: each lane would copy the whole lane axis, reading the elements
the other lanes have not written yet."""

import contextlib
import os

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.move_loop_into_map import analyze_lanes
from dace.transformation.passes.canonicalize.expand_fill_copy import expand_transfer_nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize

batch = dace.symbol("batch")
features = dace.symbol("features")


@dace.program
def jagged_softmax(
    values: dace.float64[batch * 4, features], offsets: dace.int64[batch + 1], out: dace.float64[batch * 4, features]
):
    peak = np.empty((features,), dtype=values.dtype)
    total = np.empty((features,), dtype=values.dtype)
    for b in range(batch):
        peak[:] = values[offsets[b], :]
        for r in range(offsets[b] + 1, offsets[b + 1]):
            peak[:] = np.maximum(peak, values[r, :])
        total[:] = 0.0
        for r in range(offsets[b], offsets[b + 1]):
            out[r, :] = np.exp(values[r, :] - peak)
            total[:] = total[:] + out[r, :]
        for r in range(offsets[b], offsets[b + 1]):
            out[r, :] = out[r, :] / total


def test_a_copy_leaving_a_transparent_map_refuses_the_lane_interchange():
    sdfg = jagged_softmax.to_sdfg()
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        canonicalize(sdfg, target="gpu")
        expand_transfer_nodes(sdfg)  # as offload_to_gpu does first
    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    batch_loop = next(loop for loop in loops if loop.loop_variable == "b")
    refusal = analyze_lanes(batch_loop, batch_loop.sdfg, True, True).refusal
    assert refusal is not None and "through its exit" in refusal


if __name__ == "__main__":
    test_a_copy_leaving_a_transparent_map_refuses_the_lane_interchange()
