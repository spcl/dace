# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""StageThreadBlockData stages the tile a thread block reads, and on request writes, through shared memory.

The structural checks need no GPU; the numeric ones run on the device, at sizes that leave the last tile partial.
"""

import numpy as np
import pytest
import sympy

import dace
from dace import dtypes
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.transformation.dataflow.tiling import MapTiling
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.coarsen_kernel_threads import CoarsenKernelThreads
from dace.transformation.passes.gpu_specialization.stage_thread_block_data import StageThreadBlockData
from dace.transformation.passes.shared_memory_synchronization import DefaultSharedMemorySync, is_barrier

M, N = (dace.symbol(s) for s in "MN")


def weighted_columns(dtype: dace.typeclass = dace.float64):
    """The program in ``dtype``: every row of a tile reads the same weights and indices (a block reuses them), and
    gathers ``A``."""

    @dace.program
    def weighted_columns(w: dtype[3, N], idx: dace.int32[N], A: dtype[M, N], B: dtype[M, N]):
        for i, j in dace.map[0:M, 0:N]:
            B[i, j] = w[0, j] * A[i, j] + w[1, j] * A[i, idx[j]] + w[2, j]

    return weighted_columns


def give_thread_rows(sdfg: dace.SDFG, rows: int) -> None:
    """Tile the kernel into 16 x 16 thread blocks, each thread a sequential loop of ``rows`` rows."""
    ((kernel, state),) = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    tiling = {"divides_evenly": False, "tile_trivial": False, "tile_sizes": [16 * rows, 16], "prefix": "g"}
    MapTiling.apply_to(state.sdfg, options=tiling, map_entry=kernel)
    grid = state.entry_node(kernel)
    tiling |= {"tile_trivial": True, "tile_sizes": [rows, 1], "prefix": "t"}
    MapTiling.apply_to(state.sdfg, options=tiling, map_entry=kernel)
    grid.map.schedule, grid.map.gpu_block_size = dtypes.ScheduleType.GPU_Device, [16, 16, 1]
    state.entry_node(kernel).map.schedule = dtypes.ScheduleType.GPU_ThreadBlock
    kernel.map.schedule, kernel.map.gpu_block_size = dtypes.ScheduleType.Sequential, None


def canonical_gpu(name: str, dtype: dace.typeclass = dace.float64, factor: int = 1) -> dace.SDFG:
    """The finalized kernel; with ``factor`` 1 as the offload leaves it, above 1 with an explicit thread block and
    each thread ``factor`` rows."""
    sdfg = weighted_columns(dtype).to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    if factor > 1:
        give_thread_rows(sdfg, factor)
    finalize_for_target(sdfg, "gpu")
    return sdfg


def nodes_of(sdfg: dace.SDFG, kind) -> list:
    return [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, kind)]


def test_loads_are_staged_with_one_barrier():
    """The weights and indices a tile reads are copied to shared memory collectively, one barrier after all of
    them; ``A`` (gathered across the whole row) is not bounded by the tile and stays in global memory."""
    sdfg = canonical_gpu("stage_loads")
    staged = StageThreadBlockData(cache_resident_bytes=0).apply_pass(sdfg, {})
    assert staged and sorted(next(iter(staged.values()))) == ["load:idx", "load:w"]
    shared = {name for name, desc in sdfg.arrays.items() if desc.storage == dtypes.StorageType.GPU_Shared}
    assert shared == {"shm_idx", "shm_w"}
    copies = nodes_of(sdfg, CopyLibraryNode)
    assert len(copies) == 2 and all(not c.sync for c in copies)
    assert len([t for t in nodes_of(sdfg, dace.nodes.Tasklet) if is_barrier(t)]) == 1
    sdfg.validate()


def test_stores_are_staged_behind_a_barrier():
    """With ``stage_stores`` the output tile is written to shared memory and copied out after a barrier."""
    sdfg = canonical_gpu("stage_stores")
    staged = StageThreadBlockData(stage_stores=True, cache_resident_bytes=0).apply_pass(sdfg, {})
    assert "store:B" in next(iter(staged.values()))
    assert len([t for t in nodes_of(sdfg, dace.nodes.Tasklet) if is_barrier(t)]) == 2
    sdfg.validate()
    # Reproducer: the barrier ordered the copy out with a plain empty edge, which a serialized SDFG reads back as a
    # token pair
    saved = sdfg.to_json()
    assert dace.SDFG.from_json(saved).to_json() == saved


def test_the_default_sync_adds_no_second_barrier():
    """The code generator's shared-memory sync sees the stage's barrier and adds none of its own."""
    sdfg = canonical_gpu("stage_sync")
    StageThreadBlockData(stage_stores=True, cache_resident_bytes=0).apply_pass(sdfg, {})
    DefaultSharedMemorySync().apply_pass(sdfg, None)
    assert len([t for t in nodes_of(sdfg, dace.nodes.Tasklet) if is_barrier(t)]) == 2


def test_a_coarsened_kernel_is_staged_through_its_thread_block_map():
    """A kernel with a thread loop already has its thread-block map; its memlets carry the tile's
    over-approximated bounds (``SymExpr``), and the copies move the exact, clipped region."""
    sdfg = canonical_gpu("stage_coarsened", factor=4)
    staged = StageThreadBlockData(stage_stores=True, cache_resident_bytes=0).apply_pass(sdfg, {})
    assert sorted(next(iter(staged.values()))) == ["load:idx", "load:w", "store:B"]
    for copy_node in nodes_of(sdfg, CopyLibraryNode):
        state = next(s for n, s in sdfg.all_nodes_recursive() if n is copy_node)
        for edge in state.all_edges(copy_node):
            assert edge.data.is_empty() or not any(
                isinstance(b, dace.symbolic.SymExpr) for r in edge.data.subset.ranges for b in r
            ), edge
    sdfg.validate()


def test_a_tile_larger_than_the_budget_is_not_staged():
    sdfg = canonical_gpu("stage_budget")
    assert StageThreadBlockData(shared_memory_bytes=16, cache_resident_bytes=0).apply_pass(sdfg, {}) is None


def test_tables_the_cache_holds_are_not_staged():
    # Reproducer: StageThreadBlockData staged z_ekinh's 1 KiB weight and index tables per block; on an A100 the DRAM
    # bytes stayed the same and the kernel ran 1.6-1.9x slower, the stage barrier its top stall.
    sdfg = canonical_gpu("stage_cached")
    staged = StageThreadBlockData().apply_pass(sdfg, {})
    assert staged and sorted(next(iter(staged.values()))) == ["cached:idx", "cached:w"]
    assert not any(desc.storage == dtypes.StorageType.GPU_Shared for desc in sdfg.arrays.values())
    assert not nodes_of(sdfg, CopyLibraryNode)
    assert not any(is_barrier(node) for node in nodes_of(sdfg, dace.nodes.Tasklet))


def test_a_coarsened_thread_takes_one_chunk_of_a_symbolic_axis():
    # Reproducer: after CoarsenKernelThreads (9 levels per thread) a later pass coarsened the axis again by 4,
    # so a block of 16 thread rows spanned 576 levels; at NLEV 144 rows 4-15 had no work (warps active 56.6% -> 30.9%).
    nlev, nproma = dace.symbol("NLEV", dace.int64), dace.symbol("NPROMA", dace.int64)

    @dace.program
    def zekin_klon(
        e_bln: dace.float64[3, nproma],
        edge_idx: dace.int32[3, nproma],
        kin: dace.float64[nlev, nproma],
        out: dace.float64[nlev, nproma],
    ):
        for jk, jc in dace.map[0:nlev, 0:nproma]:
            out[jk, jc] = (
                e_bln[0, jc] * kin[jk, edge_idx[0, jc]]
                + e_bln[1, jc] * kin[jk, edge_idx[1, jc]]
                + e_bln[2, jc] * kin[jk, edge_idx[2, jc]]
            )

    sdfg = zekin_klon.to_sdfg(simplify=True)
    sdfg.name = "coarse_chunk"
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    CoarsenKernelThreads(factors={"jk": 9}).apply_pass(sdfg, {})
    finalize_for_target(sdfg, "gpu")
    StageThreadBlockData().apply_pass(sdfg, {})  # the z_ekinh experiment's order; it gives the kernel its block map
    blocks = [n for n in nodes_of(sdfg, dace.nodes.MapEntry) if n.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock]
    assert len(blocks) == 1
    steps = {p: int(r[2]) for p, r in zip(blocks[0].map.params, blocks[0].map.range) if "jk" in p}
    assert list(steps.values()) == [9], blocks[0].map.range


#: Rows and columns of the 2-D coarsened case: a 6 x 2 tile per thread that divides neither the block nor the array.
ROWS, COLS = 96, 300


def coarsened_2d(name: str, dtype: dace.typeclass) -> dace.SDFG:
    """``B = 2 A`` with every thread a 6 x 2 tile (CoarsenKernelThreads), finalized and staged both ways as far as
    the shared-memory budget allows (the store only at fp16)."""

    @dace.program
    def doubled(A: dtype[ROWS, COLS], B: dtype[ROWS, COLS]):
        for i, j in dace.map[0:ROWS, 0:COLS]:
            B[i, j] = A[i, j] * dtype(2)

    sdfg = doubled.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    CoarsenKernelThreads(factors={"i": 6, "j": 2}).apply_pass(sdfg, {})
    finalize_for_target(sdfg, "gpu")
    StageThreadBlockData(stage_stores=True, cache_resident_bytes=0).apply_pass(sdfg, {})
    return sdfg


def test_a_staged_store_of_a_2d_coarsened_kernel_copies_back_only_its_blocks_cells():
    # Reproducer: propagation through the strided tile loop over-approximated the block's rows (24 owned, 29 in the
    # region), so the unstage copy wrote 5 rows of uninitialized shared memory over the next block's output: NaN
    # at fp16 with 6 x 2 coarsening (zekin staging, ault job 938236)
    sdfg = coarsened_2d("stage_2d_region", dace.float16)
    (kernel,) = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    grid_step = kernel.map.range.ranges[0][2]
    # At fp16 the store fits the shared-memory budget beside the load, so it is staged
    unstage = next(n for n in nodes_of(sdfg, CopyLibraryNode) if n.label == "unstage_B")
    state = next(s for n, s in sdfg.all_nodes_recursive() if n is unstage)
    (out,) = state.out_edges(unstage)
    for block in range(0, ROWS, grid_step):
        begin, end, _ = out.data.subset.ranges[0]
        values = dict.fromkeys(sympy.sympify(begin).free_symbols, block)
        rows = int(sympy.sympify(end).subs(values)) - int(sympy.sympify(begin).subs(values)) + 1
        assert rows <= grid_step, (block, rows, out.data)
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [dace.float16, dace.float32, dace.float64])
def test_a_staged_2d_coarsened_kernel_computes_what_numpy_does(dtype):
    import cupy as cp

    sdfg = coarsened_2d(f"stage_2d_numeric_{dtype.to_string()}", dtype)
    a = np.random.default_rng(0).random((ROWS, COLS)).astype(dtype.as_numpy_dtype())
    b = cp.full((ROWS, COLS), np.nan, dtype=a.dtype)
    sdfg(A=cp.asarray(a), B=b)
    np.testing.assert_allclose(cp.asnumpy(b), a * 2, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("factor", [1, 4])
@pytest.mark.parametrize("stores", [False, True])
@pytest.mark.parametrize("dtype", [dace.float64, dace.float32])
def test_staged_kernels_compute_what_numpy_does(stores, dtype, factor):
    import cupy as cp

    m, n = 37, 1013
    sdfg = canonical_gpu(f"stage_numeric_{int(stores)}_{dtype.to_string()}_f{factor}", dtype, factor)
    StageThreadBlockData(stage_stores=stores, cache_resident_bytes=0).apply_pass(sdfg, {})
    rng = np.random.default_rng(0)
    npt = dtype.as_numpy_dtype()
    w, a = rng.random((3, n)).astype(npt), rng.random((m, n)).astype(npt)
    idx = rng.integers(0, n, n).astype(np.int32)
    b = cp.zeros((m, n), dtype=npt)
    sdfg(w=cp.asarray(w), idx=cp.asarray(idx), A=cp.asarray(a), B=b, M=m, N=n)
    np.testing.assert_allclose(cp.asnumpy(b), w[0] * a + w[1] * a[:, idx] + w[2], rtol=1e-5)


if __name__ == "__main__":
    test_loads_are_staged_with_one_barrier()
    test_stores_are_staged_behind_a_barrier()
    test_the_default_sync_adds_no_second_barrier()
    test_a_coarsened_kernel_is_staged_through_its_thread_block_map()
    test_a_tile_larger_than_the_budget_is_not_staged()
    test_tables_the_cache_holds_are_not_staged()
    test_a_coarsened_thread_takes_one_chunk_of_a_symbolic_axis()
    test_a_staged_store_of_a_2d_coarsened_kernel_copies_back_only_its_blocks_cells()
    test_a_staged_2d_coarsened_kernel_computes_what_numpy_does(dace.float16)
    test_a_staged_2d_coarsened_kernel_computes_what_numpy_does(dace.float32)
    test_a_staged_2d_coarsened_kernel_computes_what_numpy_does(dace.float64)
