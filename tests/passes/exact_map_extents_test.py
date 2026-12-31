# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A transformation or code generator that flattens, strides, fissions or launches a map counts the iterations up to the exact end of its range, not the
approximation beside it (the ``32`` of a tile that ends at ``Min(N, 32)``)."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS, stride_over_lanes
from dace.subsets import Range
from dace.transformation.dataflow import MapFission
from dace.transformation.passes.megakernel.grid_stride import to_grid_stride

SIZE, EXACT = 40, 5


def clamped_map(dims: int, name: str) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.MapEntry]:
    """``out[i, ...] += 1`` over ``0:Min(N, 32)`` in every dimension."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("out", [SIZE] * dims, dace.float64)
    state = sdfg.add_state(is_start_block=True)
    params = ["i", "j"][:dims]
    end = symbolic.SymExpr(symbolic.pystr_to_symbolic("Min(N, 32) - 1"), 31)
    entry, leave = state.add_map("clamped", dict.fromkeys(params, "0:32"))
    entry.map.range = Range([(0, end, 1)] * dims)
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_nedge(entry, tasklet, dace.Memlet())
    index = ", ".join(params)
    state.add_memlet_path(
        tasklet,
        leave,
        state.add_write("out"),
        src_conn="o",
        memlet=dace.Memlet(f"out[{index}]", wcr="lambda a, b: a + b"),
    )
    return sdfg, state, entry


def run(sdfg: dace.SDFG, dims: int) -> None:
    out = np.zeros([SIZE] * dims)
    sdfg(out=out, N=EXACT)
    expected = np.zeros_like(out)
    expected[(slice(0, EXACT),) * dims] = 1
    np.testing.assert_array_equal(out, expected)


# Reproducer (never remove): the loop of a grid stride ran to the approximate end of a tile
def test_a_grid_stride_stops_at_the_exact_end() -> None:
    sdfg, state, entry = clamped_map(1, "exact_grid_stride")
    to_grid_stride(state, entry, "0", "1")
    run(sdfg, 1)


# Reproducer (never remove): the lanes of a block split a flat index by the approximate extents
def test_lanes_stop_at_the_exact_end() -> None:
    sdfg, state, entry = clamped_map(2, "exact_lanes")
    stride_over_lanes(state, entry, "lane")
    lanes, lanes_exit = state.add_map("lanes", {"lane": f"0:{BLOCK_COLLECTIVE_THREADS}"})
    (out_edge,) = state.out_edges(state.exit_node(entry))
    state.add_nedge(lanes, entry, dace.Memlet())
    state.add_memlet_path(
        state.exit_node(entry), lanes_exit, out_edge.dst, memlet=out_edge.data, src_conn=out_edge.src_conn
    )
    state.remove_edge(out_edge)
    sdfg.validate()
    run(sdfg, 2)


if __name__ == "__main__":
    test_a_grid_stride_stops_at_the_exact_end()
    test_lanes_stop_at_the_exact_end()


# Reproducer (never remove): a copy lifted out of the fissioned maps spanned the approximate end of the map on its
# transient side and the exact end on the other
def test_a_copy_lifted_by_map_fission_stops_at_the_exact_end() -> None:
    body = dace.SDFG("body")
    body.add_symbol("i", dace.int64)
    body.add_array("y", [SIZE], dace.float64)
    body.add_array("x", [SIZE], dace.float64)
    body.add_scalar("t", dace.float64, transient=True)
    block = body.add_state(is_start_block=True)
    copy, tasklet = block.add_access("t"), block.add_tasklet("twice", {"a"}, {"b"}, "b = 2 * a")
    block.add_edge(block.add_read("y"), None, copy, None, dace.Memlet("y[i]", other_subset="0"))
    block.add_edge(copy, None, tasklet, "a", dace.Memlet("t[0]"))
    block.add_edge(tasklet, "b", block.add_write("x"), None, dace.Memlet("x[i]"))

    sdfg = dace.SDFG("exact_fission")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("y", [SIZE], dace.float64)
    sdfg.add_array("x", [SIZE], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, leave = state.add_map("clamped", {"i": "0:32"})
    entry.map.range = Range([(0, symbolic.SymExpr(symbolic.pystr_to_symbolic("Min(N, 32) - 1"), 31), 1)])
    nested = state.add_nested_sdfg(body, {"y"}, {"x"}, {"i": "i"})
    state.add_memlet_path(state.add_read("y"), entry, nested, dst_conn="y", memlet=dace.Memlet(f"y[0:{SIZE}]"))
    state.add_memlet_path(nested, leave, state.add_write("x"), src_conn="x", memlet=dace.Memlet(f"x[0:{SIZE}]"))

    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()
    y, x = np.arange(SIZE, dtype=np.float64), np.zeros(SIZE)
    sdfg(y=y, x=x, N=EXACT)
    np.testing.assert_array_equal(x, np.where(np.arange(SIZE) < EXACT, 2 * y, 0))


# Reproducer (never remove): a kernel with a thread-block map ran the whole over-approximated grid, past the exact end
@pytest.mark.gpu
def test_a_kernel_masks_the_blocks_past_the_exact_end() -> None:
    import cupy

    # Four dimensions, so the third grid dimension is split again, over one clipped dimension and by another
    shape = [SIZE, 3, 3, SIZE, 4]
    sdfg = dace.SDFG("exact_kernel")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("out", shape, dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state(is_start_block=True)
    end = symbolic.SymExpr(symbolic.pystr_to_symbolic("Min(N, 32) - 1"), 31)
    entry, leave = state.add_map("clamped", dict.fromkeys("abcd", "0:3"), schedule=dace.ScheduleType.GPU_Device)
    entry.map.range = Range([(0, end, 1), (0, 2, 1), (0, 2, 1), (0, end, 1)])
    threads, threads_exit = state.add_map("threads", {"z": "0:4"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_nedge(entry, threads, dace.Memlet())
    state.add_nedge(threads, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet,
        threads_exit,
        leave,
        state.add_write("out"),
        src_conn="o",
        memlet=dace.Memlet("out[a, b, c, d, z]", wcr="lambda x, y: x + y"),
    )

    out = cupy.zeros(shape)
    sdfg(out=out, N=EXACT)
    expected = np.zeros(shape)
    expected[:EXACT, :, :, :EXACT] = 1
    np.testing.assert_array_equal(cupy.asnumpy(out), expected)
