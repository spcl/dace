# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests that the GPUAuto reduction writes its result in the layout of the output, not of the input."""

import numpy as np
import pytest

import dace

LOWEST = -1.7976931348623157e308


def max_pool(window: bool) -> dace.SDFG:
    """A 2x2 max pool of a ``(2, 3, 6, 2, 6, 2)`` view over its two window axes, into ``(2, 3, 6, 6)`` or with
    ``window`` into the middle of a ``(2, 3, 8, 8)`` array."""
    sdfg = dace.SDFG("max_pool_window" if window else "max_pool")
    sdfg.add_array("x", [2, 3, 6, 2, 6, 2], dace.float64, storage=dace.StorageType.GPU_Global)
    side = 8 if window else 6
    sdfg.add_array("out", [2, 3, side, side], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    reduce = state.add_reduce("lambda a, b: max(a, b)", (3, 5), LOWEST)
    reduce.implementation = "GPUAuto"
    reduce.add_in_connector("_in")
    reduce.add_out_connector("_out")
    state.add_edge(state.add_read("x"), None, reduce, "_in", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    region = "out[0:2, 0:3, 1:7, 1:7]" if window else "out[0:2, 0:3, 0:6, 0:6]"
    state.add_edge(reduce, "_out", state.add_write("out"), None, dace.Memlet(region))
    return sdfg


def test_every_output_axis_of_the_folded_result_has_a_stride():
    """The planner folds ``(2, 3, 6, 6)`` into ``(36, 6)``: the last axis walks single elements."""
    sdfg = max_pool(False)
    sdfg.expand_library_nodes()
    (nested,) = (n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    assert tuple(nested.sdfg.arrays["_out"].strides) == (6, 1)


@pytest.mark.gpu
@pytest.mark.parametrize("window", [False, True])
def test_max_pool_values(window):
    import cupy as cp

    x = np.random.default_rng(0).random((2, 3, 6, 2, 6, 2))
    side = 8 if window else 6
    out = cp.zeros((2, 3, side, side))
    max_pool(window)(x=cp.asarray(x), out=out)
    expected = np.zeros(out.shape)
    expected[:, :, int(window) : int(window) + 6, int(window) : int(window) + 6] = x.max(axis=(3, 5))
    np.testing.assert_array_equal(out.get(), expected)
