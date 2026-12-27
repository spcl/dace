# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""TileKernelsCoalesced: an explicit thread block whose lanes walk the coalesced axis, each thread several points of
an outer axis. The structural checks need no GPU; the numeric one runs on the device at sizes nothing divides."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.tile_kernels_coalesced import TileKernelsCoalesced

M, N = (dace.symbol(s) for s in "MN")


@dace.program
def scaled_rows(w: dace.float64[N], A: dace.float64[M, N], B: dace.float64[M, N]):
    for i, j in dace.map[0:M, 0:N]:
        B[i, j] = w[j] * A[i, j]


@dace.program
def scaled_columns_transposed(w: dace.float64[M], A: dace.float64[N, M], B: dace.float64[N, M]):
    for i, j in dace.map[0:M, 0:N]:
        B[j, i] = w[i] * A[j, i]


@dace.program
def scaled(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        B[i] = 2.0 * A[i]


#: The block shapes below are the AMD ones (a 64-lane wavefront): the structural tests pin that backend instead of
#: following the GPU of the machine they run on.
on_hip = pytest.mark.usefixtures("hip_backend")


@pytest.fixture
def hip_backend():
    with dace.config.set_temporary("compiler", "cuda", "backend", value="hip"):
        yield


def offloaded(program, name: str) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    return sdfg


def schedules(sdfg: dace.SDFG) -> dict:
    entries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    return {entry.map.schedule: entry for entry in entries}


@on_hip
@pytest.mark.parametrize(
    "program, coalesced, outer",
    [(scaled_rows, "j", "i"), (scaled_columns_transposed, "i", "j")],
)
def test_the_coalesced_axis_is_the_lanes_and_the_outer_axis_the_thread_loop(program, coalesced, outer):
    """The parameter indexing the unit-stride dimension becomes threadIdx.x, whatever its position in the map."""
    sdfg = offloaded(program, f"tile_coalesced_{program.name}")
    (label, result), *_ = TileKernelsCoalesced(factor=4).apply_pass(sdfg, {}).items()
    assert result == (coalesced, outer, 4), result
    maps = schedules(sdfg)
    grid, block, thread = (
        maps[dtypes.ScheduleType.GPU_Device],
        maps[dtypes.ScheduleType.GPU_ThreadBlock],
        maps[dtypes.ScheduleType.Sequential],
    )
    # The domain-matched block the offload chose for a 2-D map: 256 threads, half a 64-lane wavefront on the coalesced
    # axis (the floor is half a warp, ce0afd4a4).
    assert list(grid.map.gpu_block_size) == [32, 8, 1]
    assert block.map.params[-1].endswith(coalesced) and block.map.params[-2].endswith(outer), block.map.params
    assert thread.map.params == [outer, coalesced] and str(thread.map.range.size()[0]) != "1"
    sdfg.validate()


def test_a_one_dimensional_kernel_keeps_its_selected_block():
    """Re-blocking after the selection would conflict with what was sized from it (a tree reduction's
    block-reduce, a warp tile promoted later)."""
    sdfg = offloaded(scaled, "tile_coalesced_1d")
    (kernel,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    block = list(kernel.map.gpu_block_size)
    assert TileKernelsCoalesced(factor=4).apply_pass(sdfg, {}) is None
    assert list(kernel.map.gpu_block_size) == block


@dace.program
def last_row_zeroed(B: dace.float64[N + 1, M, M]):
    for i, j, k in dace.map[N : N + 1, 0:M, 0:M]:
        B[i, j, k] = 0.0


@on_hip
def test_an_axis_narrower_than_its_tile_is_tiled_by_its_extent():
    """One row tiled by rows of block rows reaches past the array in the memlets around the grid (cp2k trs4's sink)."""
    # Not canonicalized, which would drop the one-iteration axis: a pass after it narrows a map to one row
    sdfg = last_row_zeroed.to_sdfg(simplify=True)
    sdfg.name = "tile_coalesced_one_row"
    offload_to_gpu(sdfg)
    TileKernelsCoalesced(factor=4).apply_pass(sdfg, {})
    sdfg.validate()
    # One row: no grid axis over it, and the block dimension it maps to (CUDA order: the thread-block map's last
    # parameter is x) is one thread wide.
    maps = schedules(sdfg)
    grid, block = maps[dtypes.ScheduleType.GPU_Device], maps[dtypes.ScheduleType.GPU_ThreadBlock]
    assert not any(param.endswith("i") for param in grid.map.params), grid.map.params
    row = [param.endswith("i") for param in reversed(block.map.params)].index(True)
    assert list(grid.map.gpu_block_size)[row] == 1, (block.map.params, list(grid.map.gpu_block_size))


@dace.program
def small_block_zeroed(B: dace.float64[8, 4]):
    for i, j in dace.map[0:8, 0:4]:
        B[i, j] = 0.0


def test_a_kernel_that_is_one_tile_is_left_alone():
    """An 8 x 4 kernel fits one tile of 4 lanes by 8 rows: no axis splits, so there is no grid to tile (lulesh)."""
    sdfg = small_block_zeroed.to_sdfg(simplify=True)
    sdfg.name = "tile_coalesced_one_tile"
    offload_to_gpu(sdfg)
    kernel = schedules(sdfg)[dtypes.ScheduleType.GPU_Device]
    kernel.map.gpu_block_size = [4, 8, 1]
    assert TileKernelsCoalesced(factor=4).apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert dtypes.ScheduleType.GPU_ThreadBlock not in schedules(sdfg)


@dace.program
def corner_products(A: dace.float64[N, 4], B: dace.float64[N, 8], C: dace.float64[N, 4, 8]):
    for e, m, c in dace.map[0:N, 0:4, 0:8]:
        C[e, m, c] = A[e, m] * B[e, c]


def test_a_three_dimensional_kernel_keeps_the_threads_its_block_gave_each_axis():
    """The selected block is in CUDA order, so the outer axis of a 3-D map is its z: read as y, the outer axis got one
    thread and the block 32 (lulesh's hourglass kernel, ``numElem x 4 x 8``)."""
    sdfg = corner_products.to_sdfg(simplify=True)
    sdfg.name = "tile_coalesced_3d"
    offload_to_gpu(sdfg)
    kernel = schedules(sdfg)[dtypes.ScheduleType.GPU_Device]
    selected = dict(zip(kernel.map.params[::-1], kernel.map.gpu_block_size))
    (unused_label, (coalesced, outer, factor)), *unused_rest = (
        TileKernelsCoalesced(factor=4).apply_pass(sdfg, {}).items()
    )
    assert (coalesced, outer) == ("c", "e")
    grid = schedules(sdfg)[dtypes.ScheduleType.GPU_Device]
    bx, by, _ = grid.map.gpu_block_size
    assert (bx, by) == (selected["c"], selected["e"]), (grid.map.gpu_block_size, selected)
    sdfg.validate()


@dace.program
def batched_3d_scale(A: dace.float64[M, N, N, N], B: dace.float64[M, N, N, N]):
    for b, i, j, k in dace.map[0:M, 0:N, 0:N, 0:N]:
        B[b, i, j, k] = 2.0 * A[b, i, j, k]


def test_a_four_dimensional_kernel_tiles_its_three_innermost_block_axes():
    """A 4-D kernel carries a 3-D domain-matched block over its three innermost axes; TileKernelsCoalesced coarsens
    the one next to the coalesced axis (``j``) while leaving the batch axis (``b``) on the grid."""
    sdfg = batched_3d_scale.to_sdfg(simplify=True)
    sdfg.name = "tile_coalesced_4d"
    offload_to_gpu(sdfg)
    kernel = schedules(sdfg)[dtypes.ScheduleType.GPU_Device]
    selected = dict(zip(kernel.map.params[::-1], kernel.map.gpu_block_size))
    assert set(selected) == {"k", "j", "i"}
    (unused_label, (coalesced, outer, factor)), *unused_rest = (
        TileKernelsCoalesced(factor=4).apply_pass(sdfg, {}).items()
    )
    assert (coalesced, outer, factor) == ("k", "j", 4)
    grid = schedules(sdfg)[dtypes.ScheduleType.GPU_Device]
    assert list(grid.map.gpu_block_size) == [selected["k"], selected["j"], selected["i"]]
    sdfg.validate()


@dace.program
def block_level_cell(A: dace.float64[M, N, N], B: dace.float64[M, N, N]):
    for b, k, c in dace.map[0:M, 0:N, 0:N]:
        B[b, k, c] = 2.0 * A[b, k, c]


def test_the_other_axes_keep_their_order():
    # Reproducer (never remove): coarsening the outermost axis moved it next to the coalesced one, so a kernel in
    # memory order (b, k, c) ran as (k, b, c) (icon_zekinh_interpolation, 1.4x slower)
    sdfg = offloaded(block_level_cell, "tile_coalesced_memory_order")
    TileKernelsCoalesced(factor=4).apply_pass(sdfg, {})
    grid = schedules(sdfg)[dtypes.ScheduleType.GPU_Device]
    assert [p.removeprefix("g_") for p in grid.map.params] == ["b", "k", "c"], grid.map.params


@pytest.mark.gpu
@pytest.mark.parametrize("program", [scaled_rows, scaled_columns_transposed])
def test_tiled_kernels_compute_what_numpy_does(program):
    import cupy

    sdfg = offloaded(program, f"tile_coalesced_run_{program.name}")
    TileKernelsCoalesced(factor=3).apply_pass(sdfg, {})
    finalize_for_target(sdfg, "gpu")
    m, n = 37, 101
    rows = program is scaled_rows
    w = np.random.rand(n if rows else m)
    A = np.random.rand(m, n) if rows else np.random.rand(n, m)
    # The offload moved the arguments to the device.
    B = cupy.zeros(A.shape)
    sdfg(w=cupy.asarray(w), A=cupy.asarray(A), B=B, M=m, N=n)
    assert np.allclose(B.get(), w[None, :] * A)


@dace.program
def few_blocks(w: dace.float64[N], A: dace.float64[6, M, N], B: dace.float64[6, M, N]):
    for b, i, j in dace.map[0:6, 0:M, 0:N]:
        B[b, i, j] = w[j] * A[b, i, j]


@on_hip
def test_the_block_rows_take_an_axis_that_fills_them():
    """Rows over an outermost axis of six left most threads of every block idle (ICON's block loop)."""
    sdfg = offloaded(few_blocks, "tile_coalesced_few_blocks")
    (_, result), *_ = TileKernelsCoalesced(factor=4).apply_pass(sdfg, {}).items()
    assert result == ("j", "i", 4), result
    sdfg.validate()


if __name__ == "__main__":
    test_the_block_rows_take_an_axis_that_fills_them()
    test_the_other_axes_keep_their_order()
    test_the_coalesced_axis_is_the_lanes_and_the_outer_axis_the_thread_loop(scaled_rows, "j", "i")
    test_the_coalesced_axis_is_the_lanes_and_the_outer_axis_the_thread_loop(scaled_columns_transposed, "i", "j")
    test_a_one_dimensional_kernel_keeps_its_selected_block()
    test_a_kernel_that_is_one_tile_is_left_alone()
    test_a_three_dimensional_kernel_keeps_the_threads_its_block_gave_each_axis()
    test_a_four_dimensional_kernel_tiles_its_three_innermost_block_axes()
    test_tiled_kernels_compute_what_numpy_does(scaled_rows)
    test_tiled_kernels_compute_what_numpy_does(scaled_columns_transposed)
