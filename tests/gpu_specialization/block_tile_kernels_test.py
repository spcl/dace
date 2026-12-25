# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Canonicalize on the GPU runs a kernel one block per outer iteration and its inner work across the lanes.

An inner reduction folds with ``gpucub::BlockReduce``, an in-kernel ``Dot`` / ``Gemm`` / ``Reduce`` takes its
block collective, and a host map that only launched device work becomes the kernel. The structural checks
need no GPU; the numeric ones run on the device, at sizes that leave the last block partial.
"""

import numpy as np
import pytest
from ordered_set import OrderedSet

import dace
from dace import dtypes
from dace import graphlib as nx
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_block_size_selection import TREE_REDUCTION_BLOCK_SIZE
from dace.transformation.passes.gpu_specialization.block_tile_kernels import (
    BlockTileKernels,
    strided_maps,
    updates_shared,
)

M, N, K, NB, NNZ = (dace.symbol(s) for s in ("M", "N", "K", "NB", "NNZ"))
SIZES = [(1, 1, 1, 1), (37, 300, 5, 3), (257, 513, 129, 2)]


@dace.program
def matvec(A: dace.float64[M, N], x: dace.float64[N], y: dace.float64[M]):
    for i in range(M):
        y[i] = 0.0
        for j in range(N):
            y[i] += A[i, j] * x[j]


@dace.program
def matvec_plus(A: dace.float64[M, N], x: dace.float64[N], b: dace.float64[M], y: dace.float64[M]):
    for i in range(M):
        y[i] = b[i]
        for j in range(N):
            y[i] += A[i, j] * x[j]


@dace.program
def gemm_loops(A: dace.float64[M, K], B: dace.float64[K, N], C: dace.float64[M, N]):
    for i in range(M):
        for j in range(N):
            C[i, j] = 0.0
            for k in range(K):
                C[i, j] += A[i, k] * B[k, j]


@dace.program
def matvec_abs(A: dace.float64[M, N], x: dace.float64[N], y: dace.float64[M]):
    """matvec over ``|A|``: no BLAS call computes it, so the zero fill and the reduction stay one kernel."""
    for i in range(M):
        y[i] = 0.0
        for j in range(N):
            y[i] += abs(A[i, j]) * x[j]


@dace.program
def gemm_abs(A: dace.float64[M, K], B: dace.float64[K, N], C: dace.float64[M, N]):
    """GEMM over ``|A|``: no BLAS call computes it, so the zero fill and the reduction stay one kernel."""
    for i in range(M):
        for j in range(N):
            C[i, j] = 0.0
            for k in range(K):
                C[i, j] += abs(A[i, k]) * B[k, j]


@dace.program
def rowsum(A: dace.float64[M, N], out: dace.float64[M]):
    for i in range(M):
        s = 0.0
        for j in range(N):
            s += A[i, j]
        out[i] = s


@dace.program
def batched_dot(X: dace.float64[NB, N], Y: dace.float64[NB, N], out: dace.float64[NB]):
    for b in dace.map[0:NB]:
        out[b] = np.dot(X[b], Y[b])


@dace.program
def batched_gemm(A: dace.float64[NB, M, K], B: dace.float64[NB, K, N], C: dace.float64[NB, M, N]):
    for b in dace.map[0:NB]:
        C[b] = A[b] @ B[b]


@dace.program
def gathered_gemm(
    A: dace.float64[NB, 8, K], B: dace.float64[NB, K, 16], idx: dace.int64[NB], C: dace.float64[NB, 8, 16]
):
    """A product no wider than its map, so the map is the kernel: the host would issue an ``M x N`` one."""
    for b in dace.map[0:NB]:
        C[b] = A[idx[b]] @ B[b]


@dace.program
def subtract_rowsum(A: dace.float64[M, N], b: dace.float64[M]):
    for i in dace.map[0:M]:
        s = 0.0
        for j in dace.map[0:N]:
            s += A[i, j]
        b[i] -= s


@dace.program
def accumulate_outside(A: dace.float64[M, N], total: dace.float64[1]):
    for i in dace.map[0:M]:
        s = 0.0
        for j in dace.map[0:N]:
            s += A[i, j]
        total[0] += s


@dace.program
def spmv(
    A_data: dace.float64[NNZ],
    A_indices: dace.uint32[NNZ],
    A_indptr: dace.uint32[M + 1],
    x: dace.float64[N],
    y: dace.float64[M],
):
    for i in range(M):
        start = dace.define_local_scalar(dace.uint32)
        stop = dace.define_local_scalar(dace.uint32)
        start = A_indptr[i]
        stop = A_indptr[i + 1]
        cols = A_indices[start:stop]
        vals = A_data[start:stop]
        y[i] = vals @ x[cols]


@dace.program
def csr_rows(
    row_ptr: dace.int64[M + 1], col: dace.int64[NNZ], val: dace.float64[NNZ], x: dace.float64[N], y: dace.float64[M]
):
    for i in range(M):
        s = 0.0
        for k in range(row_ptr[i], row_ptr[i + 1]):
            s = s + val[k] * x[col[k]]
        y[i] = s


@dace.program
def csr_times_csr(
    a_ptr: dace.int64[M + 1],
    a_col: dace.int64[NNZ],
    a_val: dace.float64[NNZ],
    b_ptr: dace.int64[K + 1],
    b_col: dace.int64[NB],
    b_val: dace.float64[NB],
    C: dace.float64[M, N],
):
    for i in range(M):
        for p in range(a_ptr[i], a_ptr[i + 1]):
            j = a_col[p]
            for q in range(b_ptr[j], b_ptr[j + 1]):
                C[i, b_col[q]] += a_val[p] * b_val[q]


def row_through_kernel_scratch() -> dace.SDFG:
    """``B[k, :] = 2 * A[k, :]`` per kernel thread, through a scratch row the kernel allocates per thread."""
    sdfg = dace.SDFG("row_through_kernel_scratch")
    sdfg.add_array("A", [K, M], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [K, M], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_transient("row", [M], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    a, b, row = state.add_read("A"), state.add_write("B"), state.add_access("row")
    kernel, kernel_exit = state.add_map("rows", {"k": "0:K"}, schedule=dtypes.ScheduleType.GPU_Device)
    inner, inner_exit = state.add_map("cols", {"j": "0:M"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("twice", {"x"}, {"y"}, "y = 2 * x")
    state.add_memlet_path(a, kernel, inner, tasklet, dst_conn="x", memlet=dace.Memlet("A[k, j]"))
    state.add_memlet_path(tasklet, inner_exit, row, src_conn="y", memlet=dace.Memlet("row[j]"))
    kernel_exit.add_in_connector("IN_B")
    kernel_exit.add_out_connector("OUT_B")
    state.add_edge(row, None, kernel_exit, "IN_B", dace.Memlet(data="B", subset="k, 0:M", other_subset="0:M"))
    state.add_edge(kernel_exit, "OUT_B", b, None, dace.Memlet("B[0:K, 0:M]"))
    return sdfg


def row_staged_into_kernel_scratch() -> dace.SDFG:
    """``row = A[k, :]; B[k, j] = 2 * row[j]`` per kernel thread: icon_scatter's staging copy, filled outside the inner
    map and only read inside it."""
    sdfg = dace.SDFG("row_staged_into_kernel_scratch")
    sdfg.add_array("A", [K, M], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [K, M], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_transient("row", [M], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    a, b, row = state.add_read("A"), state.add_write("B"), state.add_access("row")
    kernel, kernel_exit = state.add_map("rows", {"k": "0:K"}, schedule=dtypes.ScheduleType.GPU_Device)
    inner, inner_exit = state.add_map("cols", {"j": "0:M"}, schedule=dtypes.ScheduleType.Sequential)
    state.add_memlet_path(a, kernel, row, memlet=dace.Memlet(data="A", subset="k, 0:M", other_subset="0:M"))
    tasklet = state.add_tasklet("twice", {"x"}, {"y"}, "y = 2 * x")
    state.add_memlet_path(row, inner, tasklet, dst_conn="x", memlet=dace.Memlet("row[j]"))
    state.add_memlet_path(tasklet, inner_exit, kernel_exit, b, src_conn="y", memlet=dace.Memlet("B[k, j]"))
    sdfg.validate()
    return sdfg


@dace.program
def blocked_columns(A: dace.float64[NB, M, N], B: dace.float64[NB, M, N]):
    for jb, jk, jc in dace.map[0:NB, 0:M, 0:N]:
        B[jb, jk, jc] = 2.0 * A[jb, jk, jc]


@dace.program
def clip_levels(
    w: dace.float64[K, N], d: dace.float64[K, N], clip: dace.int32[K, N], lev: dace.int32[K], vmax: dace.float64[1]
):
    """ICON velocity_tendencies' CFL clipping: a level loop that counts the clipped columns, then flags the level,
    folds the largest CFL number into ``vmax`` and clips ``w``."""
    for k in range(K):
        count = 0
        for j in range(N):
            clip[k, j] = abs(w[k, j]) > 0.5 * d[k, j]
            if clip[k, j] != 0:
                count = count + 1
        if count > 0:
            for j in range(N):
                if clip[k, j] != 0:
                    lev[k] = 1
                    v = w[k, j] / d[k, j]
                    vmax[0] = max(vmax[0], abs(v))
                    if v > 0.85:
                        w[k, j] = 0.85 * d[k, j]


@dace.program
def any_over_blocks(m: dace.int32[NB, K], out: dace.int32[K], first: dace.int64, last: dace.int64):
    """ICON's ``levelmask(jk) = ANY(levmask(i_startblk:i_endblk, jk))``: per level, a run along the ``nblks`` axis."""
    for k in dace.map[0:K]:
        out[k] = np.max(m[first:last, k])


@dace.program
def seeded_near_sums(x: dace.float64[M, K, N], w: dace.float64[NB], out: dace.float64[M, K, N]):
    """A star stencil: each point starts from its own value and adds ``NB`` neighbours."""
    total = w[0] * x
    near = np.empty_like(total)
    for r in range(NB):
        for i in range(M):
            for j in range(K):
                for k in range(N):
                    near[i, j, k] = w[r] * x[max(i - r, 0), j, k]
        total[:] = total + near
    out[:] = total * x


def canonical_gpu(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    return sdfg


def maps_by_schedule(sdfg: dace.SDFG | ControlFlowRegion, schedule: dtypes.ScheduleType) -> list:
    return [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == schedule
    ]


def by_owners(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    """The run-time choices between a block and a thread per iteration of a kernel."""
    return [
        block
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, ConditionalBlock) and block.label.endswith("_by_owners")
    ]


def block_version(sdfg: dace.SDFG) -> ControlFlowRegion:
    """The version of the one such choice that gives each iteration a block."""
    [versions] = by_owners(sdfg)
    [blocks] = [region for condition, region in versions.branches if condition is not None]
    return blocks


def gpucub_folds(region: ControlFlowRegion) -> int:
    """The folds of the lanes' partials ``WarpTiling`` puts behind a lane map."""
    return sum(
        isinstance(node, dace.nodes.Tasklet) and "BlockReduce" in node.code.as_string
        for node, parent in region.all_nodes_recursive()
    )


def library_nodes(sdfg: dace.SDFG) -> dict:
    return {
        type(node).__name__: node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.LibraryNode)
    }


def test_a_zero_filled_matvec_and_gemm_lift_to_blas():
    """Distribution splits the zero fill from the accumulation; the fill folds into the call's ``beta``. The other
    kernels' tile operations (AutoSpecializeKernels' vector words) are not BLAS calls."""
    for program, call in ((matvec, "Gemv"), (gemm_loops, "Gemm")):
        nodes = library_nodes(canonical_gpu(program))
        assert [name for name, node in nodes.items() if type(node).__module__.startswith("dace.libraries.blas")] == [
            call
        ]


def test_an_inner_reduction_runs_across_the_lanes_of_one_block():
    sdfg = canonical_gpu(matvec_abs)
    blocks = block_version(sdfg)
    kernels = maps_by_schedule(blocks, dtypes.ScheduleType.GPU_Device)
    lanes = maps_by_schedule(blocks, dtypes.ScheduleType.GPU_ThreadBlock)
    assert len(kernels) == 1 and kernels[0].map.gpu_block_size is None
    assert len(lanes) == 1 and lanes[0].map.range.size() == [256]
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "gpucub::BlockReduce" in code, "the lane partials must fold with the block collective"


def test_an_inner_reduction_the_kernel_threads_coalesce_is_each_threads_loop():
    """GEMM's ``k`` reads ``B[k, j]`` a row apart, while the kernel's threads over ``j`` read ``B`` and ``C``
    adjacently: the block's threads tile the output, each walks ``k`` itself, and no lanes fold partials."""
    sdfg = canonical_gpu(gemm_abs)
    kernels = maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_Device)
    tiles = maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    assert len(kernels) == 1 and len(tiles) == 1
    assert len(tiles[0].map.params) == len(kernels[0].map.params) == 2
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "gpucub::BlockReduce" not in code


def test_a_host_map_that_only_launches_device_work_is_the_kernel():
    sdfg = canonical_gpu(rowsum)
    assert len(maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_Device)) == 1
    assert library_nodes(sdfg)["Reduce"].implementation == "CUDA (block strided)"


@pytest.mark.parametrize(
    "program, node, implementation",
    [(batched_dot, "Dot", "CUDA (block strided)"), (gathered_gemm, "Gemm", "CUDA (block strided)")],
)
def test_a_library_node_inside_a_kernel_takes_its_block_collective(program, node, implementation):
    sdfg = canonical_gpu(program)
    assert len(maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_Device)) == 1
    assert library_nodes(sdfg)[node].implementation == implementation


def test_a_top_level_batched_gemm_is_one_vendor_batched_call():
    """``C[b] = A[b] @ B[b]`` over strided batches is a top-level BatchedMatMul: the vendor's strided-batched GEMM,
    no kernel of per-block products around it."""
    sdfg = canonical_gpu(batched_gemm)
    assert not maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_Device)
    assert library_nodes(sdfg)["BatchedMatMul"].implementation in ("cuBLAS", "hipBLAS")


def test_a_dot_over_a_gathered_row_fuses_into_one_warp_reduction():
    """spmv's ``vals @ x[cols]``: the gather has a per-row extent no kernel may allocate, so the dot expands and
    fuses with it, and the row loop is the kernel; the row's range is read from memory, so a warp runs it."""
    sdfg = canonical_gpu(spmv)
    assert len(maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_Device)) == 1
    lanes = maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    assert len(lanes) == 1 and lanes[0].map.range.size() == [32]
    assert not library_nodes(sdfg)
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "gpucub::BlockReduce<double, 32>" in code and "dace::warpReduce" not in code
    # Lanes start at ``__tid``; a ``stop - start - __tid`` bound underflows with unsigned row pointers.
    assert "- __tid" not in code


# Reproducer: BlockTileKernels: run in-place updates on lane 0; fix the extended CI failures (93e3d95ac0)
def test_an_in_place_update_outside_the_inner_map_runs_on_lane_zero_between_barriers():
    """``b[i] -= s`` read-modify-writes shared memory: once per lane would subtract ``s`` 256 times."""
    sdfg = canonical_gpu(subtract_rowsum)
    blocks = block_version(sdfg)
    assert len(maps_by_schedule(blocks, dtypes.ScheduleType.GPU_ThreadBlock)) == 1
    guards = [
        b
        for node, parent in blocks.all_nodes_recursive()
        if isinstance(node, dace.nodes.NestedSDFG)
        for b in node.sdfg.all_control_flow_blocks()
        if isinstance(b, ConditionalBlock)
    ]
    assert [c.as_string for g in guards for c, body in g.branches] == ["(__tid == 0)"]
    barriers = [
        n
        for n, parent in blocks.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet) and n.label == "lane_barrier"
    ]
    assert len(barriers) == 2
    # A side effect: fusion keeps the states fencing the guard apart
    assert all(n.side_effects for n in barriers)
    # Reproducer: the fences ordered the guard with empty edges, which a serialized SDFG must read back unchanged
    assert dace.SDFG.from_json(sdfg.to_json()).to_json() == sdfg.to_json()
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert code.count("__syncthreads();") >= 2


def test_a_tasklet_writing_a_plane_a_kernel_before_it_wrote_reads_nothing_it_updates():
    sdfg = dace.SDFG("plane_after_plane")
    sdfg.add_array("A", [4, 2], dtypes.float64)
    state = sdfg.add_state()
    _, _, first_exit = state.add_mapped_tasklet(
        "lo", {"i": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet("A[i, 0]")}, external_edges=True
    )
    second = state.add_tasklet("hi", {}, {"o": None}, "o = 2.0")
    entry, exit_ = state.add_map("kernel", {"i": "0:4"})
    state.add_nedge(entry, second, dace.Memlet())
    written = state.out_edges(first_exit)[0].dst
    state.add_nedge(written, entry, dace.Memlet())
    state.add_memlet_path(second, exit_, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i, 1]"))
    assert not updates_shared(second, state, OrderedSet())


def test_a_body_that_accumulates_outside_the_inner_map_keeps_one_thread_per_iteration():
    """Every lane runs what lies outside the strided maps; ``total += s`` there would add ``s`` once per lane."""
    sdfg = canonical_gpu(accumulate_outside)
    assert not maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)


# Reproducer: VT's cfl_clipping level kernel walked every column of its level in one thread
def test_a_maximum_folded_outside_the_inner_maps_gives_each_level_a_block():
    """The offload splits the level kernel into one kernel over (levels, columns) per column loop. Each folds a value
    per level (the count, the level's maximum) and stores every iteration, so a block takes one level with the columns
    across its threads, and reduces their partials before its one atomic. A block over several levels would add to
    the level's element once per thread."""
    sdfg = canonical_gpu(clip_levels)
    level_column_kernels = [
        entry for entry in maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_Device) if len(entry.map.params) == 2
    ]
    assert len(level_column_kernels) == 2
    assert [entry.map.gpu_block_size for entry in level_column_kernels] == [TREE_REDUCTION_BLOCK_SIZE] * 2
    assert not maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    assert not maps_by_schedule(sdfg, dtypes.ScheduleType.Sequential)  # no thread walks the columns alone
    code = "\n".join(unit.clean_code for unit in sdfg.generate_code())
    # The count and the maximum of a level, and the maximum over the levels
    assert code.count("typedef gpucub::BlockReduce<") == 3


@pytest.mark.gpu
def test_a_maximum_folded_outside_the_inner_maps_matches_numpy():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(7)
    k, n = 37, 600
    w, d = rng.uniform(-1.0, 1.0, (k, n)), rng.uniform(0.5, 2.0, (k, n))
    w[3] = 0.0
    clip = np.abs(w) > 0.5 * d
    v = w / d
    expected_w = np.where(clip & (v > 0.85), 0.85 * d, w)
    clip_d, lev, vmax, w_d = cupy.zeros((k, n), np.int32), cupy.zeros(k, np.int32), cupy.zeros(1), cupy.asarray(w)

    canonical_gpu(clip_levels)(w=w_d, d=cupy.asarray(d), clip=clip_d, lev=lev, vmax=vmax, K=k, N=n)

    np.testing.assert_array_equal(cupy.asnumpy(clip_d), clip.astype(np.int32))
    np.testing.assert_array_equal(cupy.asnumpy(lev), clip.any(axis=1).astype(np.int32))
    np.testing.assert_allclose(cupy.asnumpy(vmax)[0], np.abs(v[clip]).max())
    np.testing.assert_allclose(cupy.asnumpy(w_d), expected_w)


# Reproducer: vector_stencil_4d_vc's sum over R neighbours gave each grid point a block (RTX: 382 ms, 8.6 ms in 1.1.10)
def test_a_block_serves_one_sum_only_if_the_sums_are_few_and_long():
    """Only the run knows both counts, so the kernel has a version for each answer."""
    sdfg = canonical_gpu(seeded_near_sums)
    [versions] = by_owners(sdfg)
    [(condition, blocks), (otherwise, threads)] = versions.branches
    assert otherwise is None and gpucub_folds(blocks) == 1 and gpucub_folds(threads) == 0
    test = dace.symbolic.pystr_to_symbolic(condition.as_string)

    def block_per_sum(**sizes: int) -> bool:
        return bool(test.subs({symbol: sizes[str(symbol)] for symbol in test.free_symbols}))

    assert block_per_sum(M=8, K=8, N=8, NB=4096)
    assert not block_per_sum(M=8, K=8, N=8, NB=6)
    assert not block_per_sum(M=512, K=512, N=512, NB=4096)


@pytest.mark.parametrize("bound, folds", [({"high": 8}, 0), ({"low": 256}, 1)])
def test_a_stated_sum_length_decides_the_block_without_a_second_version_where_it_can(bound: dict[str, int], folds: int):
    """A short sum never fills a block. A long one still depends on how many sums there are."""
    sdfg = seeded_near_sums.to_sdfg(simplify=True)
    sdfg.add_premise("NB", dace.PremiseKind.BOUNDED(**bound))
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    versions = by_owners(sdfg)
    assert len(versions) == folds and gpucub_folds(sdfg) == folds
    assert all("NB" not in condition.as_string for b in versions for condition, _ in b.branches if condition)


@pytest.mark.gpu
@pytest.mark.parametrize("terms", [3, 300])
def test_both_versions_of_a_seeded_sum_match_numpy(terms: int):
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(5)
    x, w = rng.random((6, 5, 7)), rng.random(terms)
    out = cupy.zeros((6, 5, 7))
    canonical_gpu(seeded_near_sums)(x=cupy.asarray(x), w=cupy.asarray(w), out=out, M=6, K=5, N=7, NB=terms)
    rows = np.maximum(np.arange(6)[:, None] - np.arange(terms)[None, :], 0)
    np.testing.assert_allclose(cupy.asnumpy(out), (w[0] * x + np.einsum("r,irjk->ijk", w, x[rows])) * x)


def small_block_reduction() -> dace.SDFG:
    sdfg = any_over_blocks.to_sdfg(simplify=True)
    sdfg.set_symbol_scale("NB", dace.symbolic.Scale.SMALL)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    return sdfg


# Reproducer: VT's levelmask kernel ran a 256-lane block reduction per level over its two blocks
def test_a_reduction_along_a_small_axis_is_each_threads_loop():
    """The run lies along ``NB``: a block of lanes would idle over a handful of elements, so a thread per level folds
    them itself."""
    sdfg = small_block_reduction()
    assert [node.implementation for node in library_nodes(sdfg).values()] == ["pure"]
    assert not maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)


@pytest.mark.gpu
def test_a_reduction_along_a_small_axis_matches_numpy():
    cupy = pytest.importorskip("cupy")
    m = np.random.default_rng(3).integers(0, 2, (2, 90)).astype(np.int32)
    out = cupy.zeros(90, np.int32)
    small_block_reduction()(m=cupy.asarray(m), out=out, first=0, last=2, K=90, NB=2)
    np.testing.assert_array_equal(cupy.asnumpy(out), m.max(axis=0))


def test_a_per_thread_scratch_read_after_the_inner_map_keeps_one_thread_per_iteration():
    """Each lane would fill its share of its own copy of ``row`` and then copy all of it out."""
    sdfg = row_through_kernel_scratch()
    BlockTileKernels().apply_pass(sdfg, {})
    assert not maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_a_per_thread_buffer_filled_outside_the_inner_map_keeps_one_thread_per_iteration():
    """Every lane would allocate and fill the whole row: 256 copies per block, which the device codegen hoists out of
    the kernel sized for every thread (icon_scatter's staging copies, ~54 GB at preset M)."""
    sdfg = row_staged_into_kernel_scratch()
    BlockTileKernels().apply_pass(sdfg, {})
    assert not maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)


def test_a_per_thread_buffer_only_the_inner_map_writes_is_strided_across_the_lanes():
    """``row[j]`` beside ``B[k, j] = 2 * A[k, j]``, written by the inner map alone: each lane writes its share. The
    access node after the inner map's exit is not code outside it (ICON velocity_tendencies' per-block z_w_con_c)."""
    sdfg = dace.SDFG("row_written_by_the_inner_map")
    sdfg.add_array("A", [K, M], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [K, M], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_transient("row", [M], dace.float64)
    state = sdfg.add_state()
    kernel, kernel_exit = state.add_map("rows", {"k": "0:K"}, schedule=dtypes.ScheduleType.GPU_Device)
    inner, inner_exit = state.add_map("cols", {"j": "0:M"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("twice", {"x"}, {"y", "z"}, "y = 2 * x; z = y")
    state.add_memlet_path(state.add_read("A"), kernel, inner, tasklet, dst_conn="x", memlet=dace.Memlet("A[k, j]"))
    state.add_memlet_path(tasklet, inner_exit, state.add_access("row"), src_conn="z", memlet=dace.Memlet("row[j]"))
    state.add_memlet_path(
        tasklet, inner_exit, kernel_exit, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[k, j]")
    )
    sdfg.validate()
    BlockTileKernels().apply_pass(sdfg, {})
    assert len(maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)) == 1


@dace.program
def shuffled_rows(A: dace.float64[K, 512], P: dace.int64[512], B: dace.float64[K, 512]):
    for k in dace.map[0:K]:
        row = np.empty(512, dace.float64)
        for j in dace.map[0:512]:
            row[j] = 2 * A[k, j]
        for j in range(1, 512):
            row[j] = row[j] + row[P[j]]
        for j in dace.map[0:512]:
            B[k, j] = row[j]


def test_a_row_the_lanes_fill_and_a_sequential_loop_updates_is_the_blocks_and_the_loop_runs_on_lane_zero():
    """One CTA per row: the lanes fill one copy of ``row``, lane 0 walks the data-dependent loop over it."""
    sdfg = canonical_gpu(shuffled_rows)

    assert len(maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)) == 1
    rows = [desc for nested in sdfg.all_sdfgs_recursive() for name, desc in nested.arrays.items() if name == "row"]
    assert rows and all(len(desc.shape) == 2 and desc.storage == dtypes.StorageType.GPU_Global for desc in rows)
    guards = [
        block
        for nested in sdfg.all_sdfgs_recursive()
        for block in nested.all_control_flow_blocks()
        if isinstance(block, dace.sdfg.state.ConditionalBlock) and block.label.endswith("_lane_zero")
    ]
    assert any(isinstance(guard.branches[0][1].start_block, dace.sdfg.state.LoopRegion) for guard in guards)


@pytest.mark.gpu
def test_a_row_the_lanes_fill_and_lane_zero_updates_matches_numpy():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(11)
    A, P = rng.random((40, 512)), rng.integers(0, 512, 512)
    expected = np.empty_like(A)
    for k in range(40):
        row = 2 * A[k]
        for j in range(1, 512):
            row[j] = row[j] + row[P[j]]
        expected[k] = row
    sdfg = canonical_gpu(shuffled_rows)
    B = cupy.zeros((40, 512))

    sdfg(A=cupy.asarray(A), P=cupy.asarray(P), B=B, K=40)

    np.testing.assert_allclose(cupy.asnumpy(B), expected)


def test_a_small_block_axis_is_not_strided_across_the_lanes():
    """The offload keeps a SMALL ``nblks`` axis out of the grid as a sequential map inside the kernel. Striding it
    across 256 lanes would make every grid point a block of which only ``nblks`` lanes work."""
    sdfg = blocked_columns.to_sdfg(simplify=True)
    sdfg.set_symbol_scale("NB", dace.symbolic.Scale.SMALL)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    assert maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_Device)
    lanes = [p for e in maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock) for p in e.map.params]
    assert not [p for p in lanes if p.endswith("jb")], lanes


@pytest.mark.gpu
@pytest.mark.parametrize("m, n, k, nb", SIZES)
def test_the_block_lowerings_compute_what_numpy_does(m, n, k, nb):
    import cupy as cp

    rng = np.random.default_rng(m + n)
    A, x, b = rng.random((m, n)), rng.random(n), rng.random(m)

    y = cp.zeros(m)
    canonical_gpu(matvec)(A=cp.asarray(A), x=cp.asarray(x), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), A @ x, rtol=1e-12)

    y = cp.ones(m)
    canonical_gpu(matvec_abs)(A=cp.asarray(-A), x=cp.asarray(x), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), A @ x, rtol=1e-12)

    # A non-identity initial value is counted once, not once per lane.
    y = cp.zeros(m)
    canonical_gpu(matvec_plus)(A=cp.asarray(A), x=cp.asarray(x), b=cp.asarray(b), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), b + A @ x, rtol=1e-12)

    # The in-place update subtracts the row total once.
    y = cp.asarray(b)
    canonical_gpu(subtract_rowsum)(A=cp.asarray(A), b=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), b - A.sum(axis=1), rtol=1e-12)

    out = cp.zeros(m)
    canonical_gpu(rowsum)(A=cp.asarray(A), out=out, M=m, N=n)
    np.testing.assert_allclose(out.get(), A.sum(axis=1), rtol=1e-12)

    L, R = rng.random((m, k)), rng.random((k, n))
    C = cp.zeros((m, n))
    canonical_gpu(gemm_loops)(A=cp.asarray(L), B=cp.asarray(R), C=C, M=m, N=n, K=k)
    np.testing.assert_allclose(C.get(), L @ R, rtol=1e-12)

    C = cp.ones((m, n))
    canonical_gpu(gemm_abs)(A=cp.asarray(-L), B=cp.asarray(R), C=C, M=m, N=n, K=k)
    np.testing.assert_allclose(C.get(), L @ R, rtol=1e-12)

    X, Y = rng.random((nb, n)), rng.random((nb, n))
    dots = cp.zeros(nb)
    canonical_gpu(batched_dot)(X=cp.asarray(X), Y=cp.asarray(Y), out=dots, NB=nb, N=n)
    np.testing.assert_allclose(dots.get(), (X * Y).sum(axis=1), rtol=1e-12)

    BA, BB = rng.random((nb, m, k)), rng.random((nb, k, n))
    BC = cp.zeros((nb, m, n))
    canonical_gpu(batched_gemm)(A=cp.asarray(BA), B=cp.asarray(BB), C=BC, NB=nb, M=m, N=n, K=k)
    np.testing.assert_allclose(BC.get(), BA @ BB, rtol=1e-12)

    import scipy.sparse

    mat = scipy.sparse.random(m, n, density=0.3, format="csr", random_state=m)
    y = cp.zeros(m)
    canonical_gpu(spmv)(
        A_data=cp.asarray(mat.data),
        A_indices=cp.asarray(mat.indices.astype(np.uint32)),
        A_indptr=cp.asarray(mat.indptr.astype(np.uint32)),
        x=cp.asarray(x),
        y=y,
        M=m,
        N=n,
        NNZ=mat.nnz,
    )
    np.testing.assert_allclose(y.get(), mat @ x, rtol=1e-12)


# Reproducer: a CSR row (range read from row_ptr) took a 256-lane block, most lanes idle (GH200 spmv 4x slower than CPU)
def test_a_row_whose_range_is_read_from_memory_takes_one_warp():
    sdfg = canonical_gpu(csr_rows)
    assert len(maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_Device)) == 1
    tiles = maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    assert len(tiles) == 1 and tiles[0].map.range.size() == [32]
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "gpucub::BlockReduce<double, 32>" in code and "dace::warpReduce" not in code


# Reproducer: Gustavson spmm (a row of B per lane, scattered into C) lost 1.59x on GH200 at 128 lanes
def test_a_row_that_scatters_into_global_memory_keeps_the_full_block():
    sdfg = canonical_gpu(csr_times_csr)
    tiles = maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    assert tiles and all(tile.map.range.size() == [256] for tile in tiles)


@pytest.mark.gpu
def test_a_row_whose_range_is_read_from_memory_matches_numpy():
    """Empty rows, rows shorter than a warp and rows several warps long."""
    import cupy as cp
    import scipy.sparse

    rng = np.random.default_rng(7)
    m, n = 67, 300
    lengths = rng.choice([0, 1, 5, 31, 32, 33, 100, 300], size=m)
    rows = [rng.choice(n, size=length, replace=False) for length in lengths]
    indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    col = np.concatenate(rows).astype(np.int64)
    val, x = rng.random(col.size), rng.random(n)
    mat = scipy.sparse.csr_matrix((val, col, indptr), shape=(m, n))
    y = cp.zeros(m)
    canonical_gpu(csr_rows)(
        row_ptr=cp.asarray(indptr),
        col=cp.asarray(col),
        val=cp.asarray(val),
        x=cp.asarray(x),
        y=y,
        M=m,
        N=n,
        NNZ=col.size,
    )
    np.testing.assert_allclose(y.get(), mat @ x, rtol=1e-12)


@dace.program
def bitonic_merge_rows(key: dace.int64[M, 1024]):
    for r in dace.map[0:M]:
        stride = 512
        while stride > 0:
            for idx in range(512):
                pos = 2 * idx - (idx % stride)
                left = key[r, pos]
                right = key[r, pos + stride]
                if left > right:
                    key[r, pos] = right
                    key[r, pos + stride] = left
            stride = stride // 2


@pytest.mark.gpu
def test_a_lane_strided_map_in_a_loop_waits_for_every_lane_before_its_next_trip():
    """Each bitonic stage reads elements other lanes swapped in the stage before: a barrier ends every trip."""
    cupy = pytest.importorskip("cupy")
    sdfg = canonical_gpu(bitonic_merge_rows)
    assert maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    key = np.random.default_rng(0).integers(0, 1 << 20, size=(7, 1024))
    key[:, :512].sort(axis=1)
    key[:, 512:] = -np.sort(-key[:, 512:], axis=1)
    device = cupy.asarray(key)
    sdfg(key=device, M=7)
    np.testing.assert_array_equal(cupy.asnumpy(device), np.sort(key, axis=1))


R = dace.symbol("R")


@dace.program
def stencil_taps(inp: dace.float64[M, M], w: dace.float64[2 * R + 1, 2 * R + 1], out: dace.float64[M, M]):
    for i in range(R, M - R):
        for j in range(R, M - R):
            acc = 0.0
            for di in range(2 * R + 1):
                for dj in range(2 * R + 1):
                    acc = acc + w[di, dj] * inp[i + di - R, j + dj - R]
            out[i, j] = acc


# Reproducer: conv_2d ran a 256-lane block reduction per tap row for each of its output points
def test_a_reduction_inside_a_loop_of_the_kernel_is_each_threads_own():
    """The taps' sum sits in a loop over the tap rows: lanes would pay one block reduction (and its barriers) per
    row for ``2 * R + 1`` taps, so each thread folds its point's taps itself."""
    sdfg = canonical_gpu(stencil_taps)
    assert not [m for m in maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock) if "__tid" in m.map.params]


A, G, K2 = (dace.symbol(s) for s in ("A", "G", "K2"))


@dace.program
def staged_then_reduced(x: dace.float64[A, G], w: dace.float64[G], nk: dace.int64[A], out: dace.float64[A, K2]):
    for a in range(A):
        if nk[a] > 0:
            tmp = np.empty([G], dtype=np.float64)
            for g in range(G):
                tmp[g] = x[a, g] * w[g]
            for k in range(nk[a]):
                acc = 0.0
                for g in range(G):
                    acc = acc + tmp[g] * (k + 1)
                out[a, k] += acc


# Reproducer: newdxx_g's atom kernel stayed one thread per atom, the whole G-long staging and reduction serial
def test_a_staged_row_the_next_map_reads_whole_is_the_blocks_not_a_lanes():
    """``tmp`` is written by one lane-strided map and read whole by the next, a barrier apart: the lanes share one copy
    per block and the kernel tiles, in place of staying one thread per iteration."""
    sdfg = canonical_gpu(staged_then_reduced)
    assert [m for m in maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock) if "__tid" in m.map.params]


@pytest.mark.gpu
def test_a_staged_row_the_next_map_reads_whole_matches_numpy():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(5)
    x, w = rng.random((3, 700)), rng.random(700)
    out = cupy.ones((3, 5))
    nk = cupy.asarray(np.array([5, 0, 3]))
    canonical_gpu(staged_then_reduced)(x=cupy.asarray(x), w=cupy.asarray(w), nk=nk, out=out, A=3, G=700, K2=5)
    expected = 1.0 + (x * w).sum(axis=1)[:, None] * np.arange(1, 6) * (np.arange(5) < np.array([5, 0, 3])[:, None])
    np.testing.assert_allclose(cupy.asnumpy(out), expected, rtol=1e-12)


def kernel_summing_columns(transposed: bool) -> tuple[dace.SDFGState, dace.nodes.MapEntry, dace.nodes.MapEntry]:
    """A kernel over ``j`` whose inner map sums ``A[i, j]`` over ``i`` (``A[j, i]`` when ``transposed``)."""
    sdfg = dace.SDFG("column_sum_kernel" + ("_transposed" if transposed else ""))
    sdfg.add_array("A", [512, 512], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [512], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    kernel, kernel_exit = state.add_map("kernel", {"j": "0:512"}, schedule=dtypes.ScheduleType.GPU_Device)
    rows, rows_exit = state.add_map("rows", {"i": "0:512"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("acc", {"a"}, {"s"}, "s = a")
    read = dace.Memlet("A[j, i]" if transposed else "A[i, j]")
    state.add_memlet_path(state.add_read("A"), kernel, rows, tasklet, dst_conn="a", memlet=read)
    write = dace.Memlet("out[j]", wcr="lambda x, y: x + y")
    state.add_memlet_path(tasklet, rows_exit, kernel_exit, state.add_write("out"), src_conn="s", memlet=write)
    return state, kernel, rows


def test_an_inner_map_the_kernel_threads_already_coalesce_is_not_strided_across_the_lanes():
    """``A[i, j]`` under a kernel over ``j``: adjacent threads read adjacent elements, while lanes over ``i`` would
    each read a row 512 elements apart. Transposed, the inner map is the contiguous one and takes the lanes."""
    state, kernel, rows = kernel_summing_columns(transposed=False)
    assert strided_maps(state, kernel) == []
    assert BlockTileKernels().apply_pass(state.sdfg, {}) is None, "one thread per column walks the rows"
    assert [n.map.schedule for n in state.nodes() if isinstance(n, dace.nodes.MapEntry)] == [
        dtypes.ScheduleType.GPU_Device,
        dtypes.ScheduleType.Sequential,
    ]
    state, kernel, rows = kernel_summing_columns(transposed=True)
    assert strided_maps(state, kernel) == [(state, rows)]


T = dace.symbol("T", dtype=dace.int64)
TILE = 64


def tile_maps(sdfg: dace.SDFG) -> list:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and n.map.label == "tile"]


def gpu_finalized(sdfg: dace.SDFG) -> dace.SDFG:
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    return sdfg


M2 = dace.symbol("M2", dtype=dace.int64)


def stepped_two_level(tile=128):
    """Two thread-block maps re-entered by a sequential loop inside the kernel, each reading what the other wrote on
    another thread -- the shape that needs barriers."""
    inner = dace.SDFG("stepped_body")
    inner.add_array("b", [T, tile], dace.float64)
    inner.add_array("c", [T, tile], dace.float64)
    inner.add_symbol("ti", dace.int64)
    loop = dace.sdfg.state.LoopRegion("step", "step < M2", "step", "step = 0", "step = step + 1")
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    c_mid = body.add_access("c")
    for label, src, dst, read, code, src_node, dst_node in (
        ("tile", "b", "c", f"b[ti, {tile - 1} - tj]", "__out = __in * 2.0", body.add_read("b"), c_mid),
        ("tile2", "c", "b", "c[ti, tj]", "__out = __in + 1.0", c_mid, body.add_write("b")),
    ):
        entry, exit_ = body.add_map(label, {"tj": f"0:{tile}"})
        tasklet = body.add_tasklet(label, {"__in"}, {"__out"}, code)
        body.add_memlet_path(src_node, entry, tasklet, dst_conn="__in", memlet=dace.Memlet(read))
        body.add_memlet_path(tasklet, exit_, dst_node, src_conn="__out", memlet=dace.Memlet(f"{dst}[ti, tj]"))

    sdfg = dace.SDFG("stepped")
    sdfg.add_array("a", [T, tile], dace.float64)
    sdfg.add_array("t", [T, tile], dace.float64)
    sdfg.add_symbol("M2", dace.int64)
    state = sdfg.add_state("s", is_start_block=True)
    dev_e, dev_x = state.add_map("outer", {"ti": "0:T"})
    nested = state.add_nested_sdfg(
        inner, {"b": None, "c": None}, {"b": None, "c": None}, symbol_mapping={"T": "T", "M2": "M2", "ti": "ti"}
    )
    for outer, conn in (("a", "b"), ("t", "c")):
        whole = f"{outer}[0:T, 0:{tile}]"
        state.add_memlet_path(state.add_read(outer), dev_e, nested, dst_conn=conn, memlet=dace.Memlet(whole))
        state.add_memlet_path(nested, dev_x, state.add_write(outer), src_conn=conn, memlet=dace.Memlet(whole))
    sdfg.validate()
    return sdfg


# Reproducer: the wavefront's 64-wide tile stayed Sequential in its kernel, one thread walking the whole tile
def test_a_map_narrower_than_a_block_is_spread_over_its_own_width():
    """CTA first: a map in a kernel takes the lanes of the block unless it is smaller than
    ``compiler.cuda.min_block_map_extent``. A 64-wide map gets 64 lanes, not a 256-lane block."""
    sdfg = gpu_finalized(stepped_two_level(tile=TILE))
    lanes = maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    assert lanes, "the tile map stayed sequential in each thread"
    assert all(e.map.range.num_elements() <= TILE for e in lanes), [str(e.map.range) for e in lanes]


def test_a_small_constant_map_stays_sequential_and_unrolled():
    """Below ``min_block_map_extent`` a map runs in each thread, unrolled; the threshold is tunable."""
    sdfg = gpu_finalized(stepped_two_level(tile=4))
    assert not maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    small = tile_maps(sdfg)
    assert small and all(e.map.unroll for e in small), "a small constant map is unrolled"
    with dace.config.set_temporary("compiler", "cuda", "min_block_map_extent", value=2):
        sdfg = gpu_finalized(stepped_two_level(tile=4))
    assert maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock), "the threshold is not read"


def test_a_map_a_loop_in_the_kernel_reenters_ends_each_trip_at_a_barrier():
    """Each map reads what another lane wrote in the trip before: a barrier must reach the emitted kernel."""
    sdfg = gpu_finalized(stepped_two_level())
    assert maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    with dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1):
        with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
            code = "\n".join(c.clean_code for c in sdfg.generate_code() if c.title == "CUDA")
    assert "__syncthreads();" in code, "the barrier never reached the generated kernel"


@pytest.mark.gpu
def test_a_map_narrower_than_a_block_matches_numpy():
    cupy = pytest.importorskip("cupy")
    sdfg = gpu_finalized(stepped_two_level(tile=TILE))
    rng = np.random.default_rng(7)
    a, t = rng.random((40, TILE)), rng.random((40, TILE))
    b, c = a.copy(), t.copy()
    for _ in range(3):
        c = b[:, ::-1] * 2.0
        b = c + 1.0
    da, dt = cupy.asarray(a), cupy.asarray(t)
    sdfg(a=da, t=dt, T=40, M2=3)
    np.testing.assert_allclose(cupy.asnumpy(da), b)
    np.testing.assert_allclose(cupy.asnumpy(dt), c)


if __name__ == "__main__":
    test_a_zero_filled_matvec_and_gemm_lift_to_blas()
    test_an_inner_reduction_runs_across_the_lanes_of_one_block()
    test_an_inner_reduction_the_kernel_threads_coalesce_is_each_threads_loop()
    test_a_host_map_that_only_launches_device_work_is_the_kernel()
    test_a_library_node_inside_a_kernel_takes_its_block_collective(batched_dot, "Dot", "CUDA (block strided)")
    test_a_library_node_inside_a_kernel_takes_its_block_collective(gathered_gemm, "Gemm", "CUDA (block strided)")
    test_a_top_level_batched_gemm_is_one_vendor_batched_call()
    test_a_tasklet_writing_a_plane_a_kernel_before_it_wrote_reads_nothing_it_updates()
    test_a_dot_over_a_gathered_row_fuses_into_one_warp_reduction()
    test_an_in_place_update_outside_the_inner_map_runs_on_lane_zero_between_barriers()
    test_a_body_that_accumulates_outside_the_inner_map_keeps_one_thread_per_iteration()
    test_a_maximum_folded_outside_the_inner_maps_gives_each_level_a_block()
    test_a_maximum_folded_outside_the_inner_maps_matches_numpy()
    test_a_block_serves_one_sum_only_if_the_sums_are_few_and_long()
    test_a_stated_sum_length_decides_the_block_without_a_second_version_where_it_can({"high": 8}, 0)
    test_a_stated_sum_length_decides_the_block_without_a_second_version_where_it_can({"low": 256}, 1)
    for terms in (3, 300):
        test_both_versions_of_a_seeded_sum_match_numpy(terms)
    test_a_reduction_along_a_small_axis_is_each_threads_loop()
    test_a_reduction_along_a_small_axis_matches_numpy()
    test_a_per_thread_scratch_read_after_the_inner_map_keeps_one_thread_per_iteration()
    test_a_per_thread_buffer_filled_outside_the_inner_map_keeps_one_thread_per_iteration()
    test_a_per_thread_buffer_only_the_inner_map_writes_is_strided_across_the_lanes()
    for sizes in SIZES:
        test_the_block_lowerings_compute_what_numpy_does(*sizes)
    test_a_row_whose_range_is_read_from_memory_takes_one_warp()
    test_a_row_that_scatters_into_global_memory_keeps_the_full_block()
    test_a_row_whose_range_is_read_from_memory_matches_numpy()
    test_a_lane_strided_map_in_a_loop_waits_for_every_lane_before_its_next_trip()
    test_a_reduction_inside_a_loop_of_the_kernel_is_each_threads_own()
    test_a_staged_row_the_next_map_reads_whole_is_the_blocks_not_a_lanes()
    test_an_inner_map_the_kernel_threads_already_coalesce_is_not_strided_across_the_lanes()
    test_a_map_narrower_than_a_block_is_spread_over_its_own_width()
    test_a_small_constant_map_stays_sequential_and_unrolled()
    test_a_map_a_loop_in_the_kernel_reenters_ends_each_trip_at_a_barrier()
    test_a_map_narrower_than_a_block_matches_numpy()


@dace.program
def pulls(x: dace.float64[N, 2], m: dace.float64[N, 1], acc: dace.float64[N, 2]):
    dx = x[:, 0:1].T - x[:, 0:1]
    dy = x[:, 1:2].T - x[:, 1:2]
    inv = 1.0 / (dx * dx + dy * dy + 1.0)
    acc[:] = np.hstack(((dx * inv) @ m, (dy * inv) @ m))


# Reproducer: nbody lost forces, a lane zeroed ``acc`` after another had added its term
def test_every_lane_is_past_a_zero_fill_before_one_adds_to_it():
    sdfg = canonical_gpu(pulls)
    assert maps_by_schedule(sdfg, dtypes.ScheduleType.GPU_ThreadBlock)
    fills = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and node.label.endswith("_init")
    ]
    assert fills
    for fill, state in fills:
        lane_maps = [
            node
            for node in state.nodes()
            if isinstance(node, dace.nodes.MapEntry) and "__tid" in {str(s) for s in node.map.range.free_symbols}
        ]
        assert lane_maps
        barriers = {
            node
            for node in nx.descendants(state.nx, fill)
            if isinstance(node, dace.nodes.Tasklet) and node.label == "lane_barrier"
        }
        assert all(barriers & nx.ancestors(state.nx, lanes) for lanes in lane_maps)
        # What runs after the lanes added their sums finds all of them
        adds = [node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet) and node.label == "lane_combine"]
        assert adds
        for add in adds:
            assert any(getattr(n, "label", None) == "lane_barrier" for n in nx.descendants(state.nx, add))


def test_the_sums_after_a_zero_fill_match_numpy():
    cupy = pytest.importorskip("cupy")
    sdfg = canonical_gpu(pulls)
    n = 3000
    x, m = np.random.default_rng(0).random((n, 2)), np.ones((n, 1))
    acc = cupy.zeros((n, 2))
    sdfg(x=cupy.asarray(x), m=cupy.asarray(m), acc=acc, N=n)
    difference = x[None, :, :] - x[:, None, :]
    inverse = 1.0 / ((difference**2).sum(axis=2, keepdims=True) + 1.0)
    np.testing.assert_allclose(cupy.asnumpy(acc), (difference * inverse).sum(axis=1), rtol=1e-9)
