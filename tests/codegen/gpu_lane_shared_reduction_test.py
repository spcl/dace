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
        "zero",
        dict(k="0:M"),
        {},
        "out = 0.0",
        {"out": dace.Memlet("acc[k]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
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
        "store",
        dict(k="0:M"),
        {"a": dace.Memlet("acc[k]")},
        "out = a",
        {"out": dace.Memlet("y[k]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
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


def lane_write(index: str, cols: str = "t:64:32", lanes: str = "0:32", nested: bool = False) -> bool:
    """Whether the write of ``acc[index]`` in a map over ``j = cols`` in the lanes ``t = lanes`` is conflicted. With
    ``nested`` a nested SDFG around the map writes it, under its own name ``k`` for the lane."""
    sdfg = dace.SDFG("lane_write")
    sdfg.add_array("acc", [64], dace.float64, transient=True, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    lane_map, lane_exit = state.add_map("lanes", dict(t=lanes), schedule=dace.ScheduleType.GPU_ThreadBlock)
    body, inner_state = sdfg, state
    if nested:
        body = dace.SDFG("body")
        body.add_array("acc", [64], dace.float64, storage=dace.StorageType.GPU_Global)
        body.add_symbol("k", dace.int32)
        inner_state = body.add_state()
        index, cols = index.replace("t", "k"), cols.replace("t", "k")
    cols_map, cols_exit = inner_state.add_map("cols", dict(j=cols), schedule=dace.ScheduleType.Sequential)
    one = inner_state.add_tasklet("one", {}, {"out"}, "out = 1.0")
    held = inner_state.add_access("acc")
    inner_state.add_nedge(cols_map, one, dace.Memlet())
    memlet = dace.Memlet(f"acc[{index}]", wcr="lambda a, b: a + b")
    inner_state.add_memlet_path(one, cols_exit, held, src_conn="out", memlet=memlet)
    (write,) = inner_state.in_edges(cols_exit)
    if nested:
        node = state.add_nested_sdfg(body, {}, {"acc"}, symbol_mapping={"k": "t"})
        state.add_nedge(lane_map, node, dace.Memlet())
        held = state.add_access("acc")
        state.add_edge(node, "acc", held, None, dace.Memlet("acc[0:64]"))
    else:
        state.add_nedge(lane_map, cols_map, dace.Memlet())
    state.add_nedge(held, lane_exit, dace.Memlet())
    return cpp.is_write_conflicted(inner_state, write)


@pytest.mark.parametrize(
    "index, cols, lanes, shared",
    [
        ("t", "0:4", "0:32", False),
        ("j", "t:64:32", "0:32", False),
        ("j", "t:64", "0:32", True),
        ("int_floor(t, 2)", "0:4", "0:32", True),
        ("Mod(t, 4)", "0:4", "0:32", True),
        ("0", "0:4", "0:32", True),
        ("0", "0:4", "0:1", False),
        # Tiled lanes: each one runs the tile that starts at it
        ("j", "t:t + 4", "0:32:4", False),
        ("j + 1", "t:Min(31, t + 3) + 1", "0:32:4", False),
        ("j", "t:t + 5", "0:32:4", True),
        ("2*j - t", "t:t + 4", "0:32:4", True),
        ("t + j", "0:4", "0:32", True),
        # Strided lanes: a stride separates them only if it passes the whole range of the lanes
        ("j", "t:64:64", "0:64:16", False),
        ("j", "t:64:4", "0:64:16", True),
        # A map walking down from its lane reaches into the lanes below
        ("j", "t:t - 7:-1", "8:40:4", True),
    ],
)
def test_lanes_share_an_element_only_where_their_writes_can_meet(index, cols, lanes, shared):
    assert lane_write(index, cols, lanes) == shared


@pytest.mark.parametrize("index, shared", [("t", False), ("0", True)])
def test_a_nested_write_is_judged_in_the_names_of_the_lanes(index, shared):
    assert lane_write(index, "0:4", nested=True) == shared
