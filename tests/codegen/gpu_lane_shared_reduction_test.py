# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests that lanes reducing into one device element keep the update atomic."""

import numpy as np
import pytest

import dace
from dace.codegen.targets import cpp


def lanes_into_a_device_element() -> tuple[dace.SDFG, dace.SDFGState]:
    """Row sums where the 32 lanes of each block stride the columns and add into ``acc[i]``, read by the next state."""
    sdfg = dace.SDFG("lanes_into_a_device_element")
    sdfg.add_array("A", ["M", "N"], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("y", ["M"], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("acc", ["M"], dace.float64, transient=True, storage=dace.StorageType.GPU_Global)
    zero = sdfg.add_state("zero", is_start_block=True)
    zero.add_mapped_tasklet(
        "zero", dict(k="0:M"), {}, "out = 0.0", {"out": dace.Memlet("acc[k]")},
        schedule=dace.ScheduleType.GPU_Device, external_edges=True,
    )
    state = sdfg.add_state_after(zero, "sum")
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    lanes, lanes_exit = state.add_map("lanes", dict(t="0:32"), schedule=dace.ScheduleType.GPU_ThreadBlock)
    cols, cols_exit = state.add_map("cols", dict(j="t:N:32"), schedule=dace.ScheduleType.Sequential)
    take = state.add_tasklet("take", {"a"}, {"out"}, "out = a")
    state.add_memlet_path(state.add_read("A"), rows, lanes, cols, take, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    held = state.add_access("acc")
    state.add_memlet_path(take, cols_exit, held, src_conn="out", memlet=dace.Memlet("acc[i]", wcr="lambda a, b: a + b"))
    state.add_nedge(held, lanes_exit, dace.Memlet())
    state.add_nedge(lanes_exit, rows_exit, dace.Memlet())
    last = sdfg.add_state_after(state, "store")
    last.add_mapped_tasklet(
        "store", dict(k="0:M"), {"a": dace.Memlet("acc[k]")}, "out = a", {"out": dace.Memlet("y[k]")},
        schedule=dace.ScheduleType.GPU_Device, external_edges=True,
    )
    sdfg.validate()
    return sdfg, state


def test_the_write_of_each_lane_is_conflicted():
    sdfg, state = lanes_into_a_device_element()
    (write,) = [e for e in state.edges() if e.data.wcr is not None and isinstance(e.dst, dace.nodes.MapExit)]
    assert cpp.is_write_conflicted(state, write)


@pytest.mark.gpu
def test_every_lane_adds_its_share():
    import cupy as cp

    sdfg, _ = lanes_into_a_device_element()
    A = np.random.default_rng(0).random((37, 300))
    y = cp.zeros(37)
    sdfg(A=cp.asarray(A), y=y, M=37, N=300)
    np.testing.assert_allclose(y.get(), A.sum(axis=1), rtol=1e-12)
