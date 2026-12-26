# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``compiler.cuda.tile_backend: cuda_tile`` writes a GPU map over BLOCK tile nodes as a CUDA Tile C++
``__tile_global__`` kernel, one tile block per map iteration; the build takes ``--enable-tile`` only when it holds
one."""

import contextlib
import pathlib
from collections.abc import Iterator

import numpy as np
import pytest

import dace
from dace.codegen.exceptions import CodegenError
from dace.libraries.tileops.dispatch import TileGroup
from dace.libraries.tileops.nodes import MaskedCopyLibraryNode, TileReduce
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim

pytestmark = [pytest.mark.gpu, pytest.mark.tile]

M, N, K, L = (dace.symbol(name) for name in "MNKL")


@contextlib.contextmanager
def cuda_tile_backend() -> Iterator[None]:
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"),
        dace.config.set_temporary("compiler", "cuda", "tile_backend", value="cuda_tile"),
    ):
        yield


def device_source(sdfg: dace.SDFG) -> str:
    return next(pathlib.Path(sdfg.build_folder, "src", "experimental_cuda").glob("*.cu")).read_text()


def builds_with_tile_flags(sdfg: dace.SDFG) -> bool:
    return "CudaTileCppFlags" in pathlib.Path(sdfg.build_folder, "dace_environments.csv").read_text()


@dace.program
def scale_add(x: dace.float32[N], y: dace.float32[N], z: dace.float32[N]):
    for i in dace.map[0:N]:
        z[i] = x[i] * 2.0 + y[i]


@pytest.mark.cuda_tile
def test_a_vectorized_map_with_a_ragged_tail_is_one_tile_kernel():
    import cupy

    sdfg = scale_add.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,))).apply_pass(sdfg, {})
    sdfg.name = "cuda_tile_scale_add"
    x, y, z = cupy.arange(1000, dtype=np.float32), cupy.ones(1000, np.float32), cupy.zeros(1000, np.float32)

    with cuda_tile_backend():
        sdfg(x=x, y=y, z=z, N=1000)

    assert np.array_equal(z.get(), 2 * np.arange(1000, dtype=np.float32) + 1)
    source = device_source(sdfg)
    assert "__tile_global__ void" in source and "dim3(int_ceil(N, 512), 1, 1), gpu_launch_dim3(1, 1, 1)" in source
    assert "ct::load_masked(" in source and builds_with_tile_flags(sdfg)


@dace.program
def blocked_gemm(A: dace.float32[M, K], B: dace.float32[K, N], C: dace.float32[M, N]):
    for i, j in dace.map[0:M:16, 0:N:16]:
        acc = dace.define_local([16, 16], dace.float32, storage=dace.StorageType.Register)
        dace.tile.fill(acc, 0.0)
        for k in range(0, K, 16):
            dace.tile.mma(A[i : i + 16, k : k + 16], B[k : k + 16, j : j + 16], acc)
        dace.tile.store(C[i : i + 16, j : j + 16], acc)


@pytest.mark.cuda_tile
def test_a_blocked_gemm_accumulates_tile_products():
    sdfg = blocked_gemm.to_sdfg()
    sdfg.name = "cuda_tile_gemm"
    sdfg.apply_gpu_transformations()
    rng = np.random.default_rng(0)
    a, b, c = rng.random((64, 48), np.float32), rng.random((48, 32), np.float32), np.zeros((64, 32), np.float32)

    with cuda_tile_backend():
        sdfg(A=a, B=b, C=c, M=64, N=32, K=48)

    np.testing.assert_allclose(c, a @ b, rtol=1e-3, atol=1e-3)
    assert "ct::matmul(A_tile, B_tile)" in device_source(sdfg)


@dace.program
def fused_rows(A: dace.float64[L, 64], B: dace.float64[L, 64], D: dace.float64[L, 64], S: dace.float64[L]):
    for r in dace.map[0:L]:
        row = dace.tile.fma(A[r, :], B[r, :], dace.tile.exp(A[r, :]))
        dace.tile.store(D[r, :], row)
        S[r : r + 1] = dace.tile.sum(row)


@pytest.mark.cuda_tile
def test_a_row_sum_lands_as_a_one_lane_tile_store():
    sdfg = fused_rows.to_sdfg()
    sdfg.name = "cuda_tile_rows"
    sdfg.apply_gpu_transformations()
    rng = np.random.default_rng(1)
    a, b, d, s = rng.random((4, 64)), rng.random((4, 64)), np.zeros((4, 64)), np.zeros(4)

    with cuda_tile_backend():
        sdfg(A=a, B=b, D=d, S=s, L=4)

    expected = a * b + np.exp(a)
    np.testing.assert_allclose(d, expected, rtol=1e-12)
    np.testing.assert_allclose(s, expected.sum(axis=1), rtol=1e-12)
    assert "ct::broadcast<ct::shape<1>>(sum)" in device_source(sdfg)


@dace.program
def total(A: dace.float64[L], S: dace.float64[1]):
    for i in dace.map[0:L:64]:
        S[0:1] += dace.tile.sum(A[i : i + 64])


@pytest.mark.cuda_tile
def test_a_sum_every_block_accumulates_adds_atomically():
    sdfg = total.to_sdfg()
    sdfg.name = "cuda_tile_total"
    sdfg.apply_gpu_transformations()
    a, s = np.random.default_rng(3).random(64 * 6), np.zeros(1)

    with cuda_tile_backend():
        sdfg(A=a, S=s, L=a.size)

    np.testing.assert_allclose(s, [a.sum()], rtol=1e-12)
    assert "ct::atomic_add<ct::memory_order::relaxed>(" in device_source(sdfg)


@dace.program
def plain_scale(x: dace.float64[N]):
    for i in dace.map[0:N]:
        x[i] = 2 * x[i]


# The GPU stream wiring warns about any plain offloaded kernel, on the default tile backend too; not tile code's warning
@pytest.mark.filterwarnings('ignore:WARNING. Use of uninitialized transient "gpu_streams":UserWarning')
def test_a_build_without_tile_kernels_takes_no_tile_flags():
    sdfg = plain_scale.to_sdfg()
    sdfg.name = "cuda_tile_plain"
    offload_to_gpu(sdfg)
    import cupy

    x = cupy.arange(8.0)

    with cuda_tile_backend():
        sdfg(x=x, N=8)

    assert np.array_equal(x.get(), 2 * np.arange(8.0))
    assert "__tile_global__" not in device_source(sdfg) and not builds_with_tile_flags(sdfg)


# Reproducer: Fix three Python and tile backend bugs and add two CuPy expansions (1aee258e3f)
def test_a_cpp_tasklet_in_a_tile_kernel_is_refused():
    sdfg = scale_add.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,))).apply_pass(sdfg, {})
    entry, state = next(
        (n, s)
        for n, s in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device
    )
    tasklet = state.add_tasklet("cpp_lanes", {}, {}, "constexpr int lanes = 4;", language=dace.Language.CPP)
    state.add_nedge(entry, tasklet, dace.Memlet())
    state.add_nedge(tasklet, state.exit_node(entry), dace.Memlet())

    with cuda_tile_backend(), pytest.raises(CodegenError, match="tasklet 'cpp_lanes' is CPP"):
        sdfg.generate_code()


@dace.program
def gather_doubled(x: dace.float64[N], idx: dace.int64[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        y[i] = x[idx[i]] * 2.0


@dace.program
def scatter_incremented(x: dace.float64[N], idx: dace.int64[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        y[idx[i]] = x[i] + 1.0


def vectorized_gpu_sdfg(program, name: str, tile_programs: bool = False) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=tile_programs)).apply_pass(sdfg, {})
    sdfg.name = name
    return sdfg


def two_dim_tile_sdfg(program, name: str) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4, 4), tile_programs=True)).apply_pass(sdfg, {})
    sdfg.name = name
    return sdfg


def test_a_thread_only_gpu_map_is_not_selected_as_a_cuda_tile_kernel():
    from dace.codegen.tile_kernels import is_tile_kernel

    sdfg = vectorized_gpu_sdfg(scale_add, "cuda_tile_thread_only", tile_programs=True)
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, TileOp):
            node.group = TileGroup.THREAD
    entries = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule is dace.ScheduleType.GPU_Device
    ]

    assert entries
    with cuda_tile_backend():
        assert not any(is_tile_kernel(state, entry) for entry, state in entries)


@dace.program
def modular_gather_both_dims(x: dace.float64[8, 8], y: dace.float64[8, 8]):
    for i, j in dace.map[0:8, 0:8]:
        y[i, j] = x[i % 3, j % 3]


@pytest.mark.cuda_tile
def test_a_two_dim_expression_gather_becomes_two_broadcast_tile_iotas():
    import cupy

    from dace.libraries import tileops

    sdfg = two_dim_tile_sdfg(modular_gather_both_dims, "cuda_tile_modular_gather")
    iotas = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, tileops.TileIota)]
    x = np.random.default_rng(17).random((8, 8))
    y = cupy.zeros((8, 8))

    with cuda_tile_backend():
        sdfg(x=cupy.asarray(x), y=y)

    indices = np.arange(8) % 3
    np.testing.assert_array_equal(y.get(), x[indices[:, None], indices[None, :]])
    assert len(iotas) == 2 and all(node.group is TileGroup.BLOCK for node in iotas)
    source = device_source(sdfg)
    assert "dace_tile::py_mod(" in source and "ct::broadcast<ct::shape<4, 8>>" in source


@pytest.mark.cuda_tile
def test_a_load_through_an_index_tile_is_a_load_of_a_pointer_tile():
    import cupy

    permutation = np.random.default_rng(3).permutation(1000)
    sdfg = vectorized_gpu_sdfg(gather_doubled, "cuda_tile_gather")
    x, y = cupy.arange(1000, dtype=np.float64), cupy.zeros(1000)

    with cuda_tile_backend():
        sdfg(x=x, idx=cupy.asarray(permutation), y=y, N=1000)

    assert np.array_equal(y.get(), 2.0 * permutation)
    assert "ct::load_masked((x + ((0 + _idx_x_0_load0) * 1))" in device_source(sdfg)


@pytest.mark.cuda_tile
def test_a_store_through_an_index_tile_is_a_store_to_a_pointer_tile():
    import cupy

    permutation = np.random.default_rng(4).permutation(1000)
    sdfg = vectorized_gpu_sdfg(scatter_incremented, "cuda_tile_scatter")
    x, y = cupy.arange(1000, dtype=np.float64), cupy.zeros(1000)
    expected = np.zeros(1000)
    expected[permutation] = np.arange(1000) + 1.0

    with cuda_tile_backend():
        sdfg(x=x, idx=cupy.asarray(permutation), y=y, N=1000)

    assert np.array_equal(y.get(), expected)
    assert "ct::store_masked((y + ((0 + _idx_scatter_y_0_load0) * 1)), y_scatter_out" in device_source(sdfg)


@dace.program
def snapshot_and_stencil(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in range(N - 1):
        a[i] = b[i] + c[i] * c[i] + b[i] * b[i] + c[i]
        d[i] = a[i] + a[i + 1]


@pytest.mark.cuda_tile
def test_two_kernels_of_one_file_share_one_prelude_and_floor_their_tile_starts():
    import cupy

    sdfg = snapshot_and_stencil.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate_all=False)
    offload_to_gpu(sdfg)
    config = VectorizeConfig(widths=(4,), tile_programs=True, remainder_strategy=RemainderStrategy.MASKED_TAIL)
    VectorizeGPUMultiDim(config).apply_pass(sdfg, {})
    sdfg.name = "cuda_tile_snapshot_and_stencil"
    rng = np.random.default_rng(5)
    initial_a, b, c = rng.random(1000), rng.random(1000), rng.random(1000)
    a, d = cupy.asarray(initial_a), cupy.zeros(1000)
    expected_a = initial_a.copy()
    expected_a[:-1] = b[:-1] + c[:-1] * c[:-1] + b[:-1] * b[:-1] + c[:-1]

    with cuda_tile_backend():
        sdfg(a=a, b=cupy.asarray(b), c=cupy.asarray(c), d=d, N=1000)

    assert np.allclose(a.get(), expected_a)
    # Iteration ``i`` reads ``a[i + 1]`` before iteration ``i + 1`` writes it
    assert np.allclose(d.get()[:-1], expected_a[:-1] + initial_a[1:])
    source = device_source(sdfg)
    assert source.count("__tile_global__ void") == 4 and source.count("#define DACE_TILE_PRELUDE") == 4
    assert "* dace_tile::py_floor(" in source


@dace.program
def row_guarded(cond: dace.float64[N], src: dace.float64[N, N], a: dace.float64[N, N]):
    for i in range(N):
        if cond[i] > 0.0:
            for j in range(N):
                a[i, j] = src[i, j] * 2.0


@pytest.mark.cuda_tile
def test_a_two_dim_tile_kernel_masks_a_non_divisible_extent():
    import cupy

    sdfg = two_dim_tile_sdfg(row_guarded, "cuda_tile_row_remainder")
    rng = np.random.default_rng(21)
    cond, src = rng.random(601) - 0.5, rng.random((601, 601))
    a = cupy.zeros((601, 601))

    with cuda_tile_backend():
        sdfg(cond=cupy.asarray(cond), src=cupy.asarray(src), a=a, N=601)

    np.testing.assert_array_equal(a.get(), np.where(cond[:, None] > 0.0, src * 2.0, 0.0))
    source = device_source(sdfg)
    assert "ct::load_masked(" in source and "ct::store_masked(" in source


@dace.program
def shifted_rows(A: dace.float64[M, N]):
    for r in range(M):
        for j in dace.map[r + 1 : N]:
            A[r, j] = A[r, j] + 1.0


@pytest.mark.cuda_tile
def test_a_map_inside_a_tile_kernel_loops_over_block_tiles():
    import cupy

    a = cupy.zeros((5, 700))
    sdfg = vectorized_gpu_sdfg(shifted_rows, "cuda_tile_shifted_rows", tile_programs=True)

    with cuda_tile_backend():
        sdfg(A=a, M=5, N=700)

    assert np.array_equal(a.get(), np.triu(np.ones((5, 700)), 1))
    assert "__tile_global__ void" in device_source(sdfg)


def running_sum_sdfg() -> dace.SDFG:
    """Per row, a register seeded with a literal, then bound to a loaded element and to a tile's sum of its double."""
    sdfg = dace.SDFG("cuda_tile_running_sum")
    sdfg.add_array("x", [4, 8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("y", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:4"}, schedule=dace.ScheduleType.GPU_Device)
    body = dace.SDFG("body")
    body.add_array("x", [4, 8], dace.float64, storage=dace.StorageType.GPU_Global)
    body.add_array("total", [1], dace.float64, storage=dace.StorageType.Register)
    body.add_transient("row", [8], dace.float64, storage=dace.StorageType.Register)
    body.add_symbol("i", dace.int64)
    seed = body.add_state("seed", is_start_block=True)
    seed.add_edge(
        seed.add_tasklet("zero", {}, {"o"}, "o = 0"), "o", seed.add_write("total"), None, dace.Memlet("total[0]")
    )
    load = body.add_state_after(seed, "load")
    copy_in = MaskedCopyLibraryNode("copy_in", widths=(8,), has_mask=False)
    reduce = TileReduce("sum", op="+", widths=(8,))
    for node in (copy_in, reduce):
        node.group = TileGroup.BLOCK
        load.add_node(node)
    row = load.add_access("row")
    load.add_edge(
        load.add_read("x"), None, copy_in, MaskedCopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[i, 0:8]")
    )
    load.add_edge(copy_in, MaskedCopyLibraryNode.OUTPUT_CONNECTOR_NAME, row, None, dace.Memlet("row[0:8]"))
    load.add_edge(row, None, reduce, "_src", dace.Memlet("row[0:8]"))
    load.add_edge(reduce, "_dst", load.add_write("total"), None, dace.Memlet("total[0]"))
    last = body.add_state_after(load, "last")
    add = last.add_tasklet("add", {"t", "e"}, {"o"}, "o = t + e")
    last.add_edge(last.add_read("total"), None, add, "t", dace.Memlet("total[0]"))
    last.add_edge(last.add_read("x"), None, add, "e", dace.Memlet("x[i, 0]"))
    last.add_edge(add, "o", last.add_write("total"), None, dace.Memlet("total[0]"))
    nested = state.add_nested_sdfg(body, {"x"}, {"total"}, {"i": "i"})
    state.add_memlet_path(state.add_read("x"), entry, nested, dst_conn="x", memlet=dace.Memlet("x[0:4, 0:8]"))
    sdfg.add_transient("held", [1], dace.float64, storage=dace.StorageType.Register)
    held = state.add_access("held")
    state.add_edge(nested, "total", held, None, dace.Memlet("held[0]"))
    state.add_memlet_path(held, exit_node, state.add_write("y"), memlet=dace.Memlet("y[i]"))
    return sdfg


# Reproducer: ``auto`` typed the register by its seed, a C++ scalar no tile converts to
@pytest.mark.cuda_tile
def test_a_register_bound_to_a_literal_a_sum_and_a_loaded_element_is_one_tile():
    import cupy

    x, y = np.random.default_rng(9).random((4, 8)), cupy.zeros(4)
    sdfg = running_sum_sdfg()

    with cuda_tile_backend():
        sdfg(x=cupy.asarray(x), y=y)

    np.testing.assert_allclose(y.get(), x.sum(axis=1) + x[:, 0], rtol=1e-12)


@dace.program
def total_of_squares(x: dace.float64[N], s: dace.float64[1]):
    for i in dace.map[0:N]:
        s[0] += x[i] * x[i]


@pytest.mark.cuda_tile
def test_a_kernel_reduction_adds_one_block_total_per_tile_atomically():
    import cupy

    x, s = np.random.default_rng(8).random(3000), cupy.zeros(1)
    sdfg = vectorized_gpu_sdfg(total_of_squares, "cuda_tile_total_of_squares", tile_programs=True)

    with cuda_tile_backend():
        sdfg(x=cupy.asarray(x), s=s, N=3000)

    assert np.isclose(s.get()[0], np.dot(x, x))
    assert "ct::atomic_add" in device_source(sdfg)
