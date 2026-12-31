# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The group of a tile node: ``dace.tile`` calls make ``BLOCK`` nodes, which a CPU runs as ``THREAD`` nodes and a GPU
kernel spreads over the threads of a block, with the tiles in shared memory. Tile nodes are supported by the new code
generators, ``experimental_readable`` on the CPU and ``experimental`` on the GPU."""

import contextlib
import copy
from collections.abc import Iterator

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.copy.common import INPUT_CONNECTOR_NAME, OUTPUT_CONNECTOR_NAME
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.tileops.dispatch import TileGroup
from dace.libraries.tileops.lanes import LaneDistribution, TileLowering, nested_loops
from dace.libraries.tileops.nodes.tile_op import TileOp

M, N, K = (dace.symbol(name) for name in "MNK")
BM, BN, BK = 16, 16, 8


@dace.program
def blocked_gemm(A: dace.float64[M, K], B: dace.float64[K, N], C: dace.float64[M, N]):
    for i, j in dace.map[0:M:BM, 0:N:BN]:
        acc = dace.define_local([BM, BN], dace.float64, storage=dace.StorageType.Register)
        dace.tile.fill(acc, 0.0)
        for k in range(0, K, BK):
            dace.tile.mma(A[i : i + BM, k : k + BK], B[k : k + BK, j : j + BN], acc)
        dace.tile.store(C[i : i + BM, j : j + BN], acc)


@contextlib.contextmanager
def new_code_generators() -> Iterator[None]:
    with (
        dace.config.set_temporary("compiler", "cpu", "implementation", value="experimental_readable"),
        dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"),
    ):
        yield


def tile_nodes(sdfg: dace.SDFG) -> list[TileOp]:
    return [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, TileOp)]


def gemm_operands() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {"A": rng.random((64, 48)), "B": rng.random((48, 32)), "C": np.zeros((64, 32))}


def test_tile_calls_make_block_nodes():
    sdfg = blocked_gemm.to_sdfg()
    assert {node.group for node in tile_nodes(sdfg)} == {TileGroup.BLOCK}


# Reproducer: pytest tests/library/tileops/test_tile_groups.py -k on_a_cpu (a MaskedCopyLibraryNode got a CopyLibraryNode implementation)
def test_a_block_node_lowers_as_a_thread_node_on_a_cpu():
    block = blocked_gemm.to_sdfg()
    block.name = "blocked_gemm_block_group"
    thread = copy.deepcopy(block)
    for node in tile_nodes(thread):
        node.group = TileGroup.THREAD
    code_of = lambda sdfg: next(obj.clean_code for obj in sdfg.generate_code() if obj.name == sdfg.name)
    with new_code_generators():
        assert code_of(block) == code_of(thread).replace(thread.name, block.name)


# Reproducer: pytest tests/library/tileops/test_tile_groups.py -k on_a_cpu (a MaskedCopyLibraryNode got a CopyLibraryNode implementation)
def test_blocked_gemm_with_mma_on_a_cpu():
    sdfg = blocked_gemm.to_sdfg()
    sdfg.name = "blocked_gemm_cpu"
    operands = gemm_operands()
    with new_code_generators():
        sdfg(**operands, M=64, N=32, K=48)
    np.testing.assert_allclose(operands["C"], operands["A"] @ operands["B"], rtol=1e-12)


def test_distributed_lanes_are_one_thread_strided_loop():
    body = "_c[(__l0 * 8) + __l1] = 1;"
    assert "for (std::size_t __l0" in nested_loops([4, 8], body)
    distribution = LaneDistribution("__tile_t", 16)
    code = nested_loops([4, 8], body, lowering=TileLowering(distribution=distribution))
    assert distribution.loops == 1
    assert code.startswith("for (std::size_t __e = __tile_t; __e < 32; __e += 16) {")
    assert "const std::size_t __l0 = (__e / 8) % 4;" in code and "const std::size_t __l1 = (__e / 1) % 8;" in code


@pytest.mark.gpu
def test_blocked_gemm_with_mma_on_a_gpu():
    sdfg = blocked_gemm.to_sdfg()
    sdfg.name = "blocked_gemm_gpu"
    sdfg.apply_gpu_transformations()
    operands = gemm_operands()
    with new_code_generators():
        sdfg(**operands, M=64, N=32, K=48)
        kernel = next(
            obj.clean_code for obj in sdfg.generate_code() if obj.target.target_name in ("cuda", "experimental_cuda")
        )
    np.testing.assert_allclose(operands["C"], operands["A"] @ operands["B"], rtol=1e-12)
    # The tiles every thread of a block reads live in shared memory
    for tile in ("acc[256]", "A_tile[128]", "B_tile[128]"):
        assert f"__shared__ __align__(128) double {tile}" in kernel


L = dace.symbol("L")


@dace.program
def fused_rows(A: dace.float64[L, 64], B: dace.float64[L, 64], D: dace.float64[L, 64], S: dace.float64[L]):
    for r in dace.map[0:L]:
        row = dace.tile.fma(A[r, :], B[r, :], dace.tile.exp(A[r, :]))
        dace.tile.store(D[r, :], row)
        S[r : r + 1] = dace.tile.sum(row)


@pytest.mark.gpu
def test_elementwise_and_sum_on_a_gpu():
    sdfg = fused_rows.to_sdfg()
    sdfg.name = "fused_rows_gpu"
    sdfg.apply_gpu_transformations()
    rng = np.random.default_rng(1)
    a, b = rng.random((4, 64)), rng.random((4, 64))
    d, s = np.zeros((4, 64)), np.zeros(4)
    with new_code_generators():
        sdfg(A=a, B=b, D=d, S=s, L=4)
    expected = a * b + np.exp(a)
    np.testing.assert_allclose(d, expected, rtol=1e-12)
    np.testing.assert_allclose(s, expected.sum(axis=1), rtol=1e-12)


W = 256


@dace.program
def row_reductions(A: dace.float64[L, W], R: dace.float64[L, 4], C: dace.float64[L, W], X: dace.float64[L, W]):
    for r in dace.map[0:L]:
        R[r, 0:1] = dace.tile.sum(A[r, :])
        R[r, 1:2] = dace.tile.prod(A[r, :])
        R[r, 2:3] = dace.tile.max(A[r, :])
        R[r, 3:4] = dace.tile.min(A[r, :])
        dace.tile.store(C[r, :], dace.tile.cumsum(A[r, :]))
        dace.tile.store(X[r, :], dace.tile.cummax(A[r, :]))


def reduction_operands() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2)
    return {
        "A": 0.5 + rng.random((4, W)),
        "R": np.zeros((4, 4)),
        "C": np.zeros((4, W)),
        "X": np.zeros((4, W)),
    }


def check_reductions(operands: dict[str, np.ndarray], a: np.ndarray) -> None:
    np.testing.assert_allclose(operands["R"][:, 0], a.sum(axis=1), rtol=1e-12)
    np.testing.assert_allclose(operands["R"][:, 1], a.prod(axis=1), rtol=1e-12)
    np.testing.assert_array_equal(operands["R"][:, 2], a.max(axis=1))
    np.testing.assert_array_equal(operands["R"][:, 3], a.min(axis=1))
    np.testing.assert_allclose(operands["C"], np.cumsum(a, axis=1), rtol=1e-12)
    np.testing.assert_array_equal(operands["X"], np.maximum.accumulate(a, axis=1))


# Reproducer: pytest tests/library/tileops/test_tile_groups.py -k on_a_cpu (a MaskedCopyLibraryNode got a CopyLibraryNode implementation)
def test_reductions_and_scans_on_a_cpu():
    sdfg = row_reductions.to_sdfg()
    sdfg.name = "row_reductions_cpu"
    operands = reduction_operands()
    a = operands["A"].copy()
    with new_code_generators():
        sdfg(**operands, L=4)
    check_reductions(operands, a)


def check_opposite_infinities(sdfg: dace.SDFG, name: str):
    sdfg.name = name
    operands = reduction_operands()
    with new_code_generators():
        for value, reduced_axis in ((-np.inf, 2), (np.inf, 3)):
            operands["A"].fill(value)
            sdfg(**operands, L=4)
            np.testing.assert_array_equal(operands["R"][:, reduced_axis], np.full(4, value))
            if reduced_axis == 2:
                np.testing.assert_array_equal(operands["X"], np.full((4, W), -np.inf))


# Reproducer: pytest tests/library/tileops/test_tile_groups.py -k on_a_cpu (a MaskedCopyLibraryNode got a CopyLibraryNode implementation)
def test_opposite_infinities_survive_reductions_and_scans_on_a_cpu():
    check_opposite_infinities(row_reductions.to_sdfg(), "row_opposite_infinities_cpu")


def test_a_warp_reduction_is_not_supported_yet():
    sdfg = row_reductions.to_sdfg()
    state, node = next(
        (state, node)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.libraries.tileops.TileReduce)
    )
    node.group = TileGroup.WARP
    with pytest.raises(NotImplementedError, match="WARP"):
        node.block_collective(state, state.sdfg)


@pytest.mark.gpu
def test_block_reductions_and_scans_use_cub_on_a_gpu():
    sdfg = row_reductions.to_sdfg()
    sdfg.name = "row_reductions_gpu"
    sdfg.apply_gpu_transformations()
    operands = reduction_operands()
    a = operands["A"].copy()
    with new_code_generators():
        sdfg(**operands, L=4)
        kernel = next(
            obj.clean_code for obj in sdfg.generate_code() if obj.target.target_name in ("cuda", "experimental_cuda")
        )
    check_reductions(operands, a)
    assert "dace::tileops::BlockReduce<double, 128>" in kernel and "dace::tileops::BlockScan<double, 128>" in kernel


@pytest.mark.gpu
def test_opposite_infinities_survive_block_reductions_and_scans_on_a_gpu():
    sdfg = row_reductions.to_sdfg()
    sdfg.apply_gpu_transformations()
    check_opposite_infinities(sdfg, "row_opposite_infinities_gpu")


@dace.program
def accumulated(A: dace.float64[L], S: dace.float64[1], H: dace.float64[64]):
    for i in dace.map[0:L:64]:
        S[0:1] += dace.tile.sum(A[i : i + 64])
        H[0:64] += dace.tile.exp(A[i : i + 64])


@pytest.mark.gpu
def test_a_write_conflict_from_a_tile_lands_once_per_block_on_a_gpu():
    sdfg = accumulated.to_sdfg()
    sdfg.name = "accumulated_gpu"
    sdfg.apply_gpu_transformations()
    rng = np.random.default_rng(3)
    a = rng.random(64 * 6)
    s, h = np.zeros(1), np.zeros(64)
    with new_code_generators():
        sdfg(A=a, S=s, H=h, L=a.size)
    np.testing.assert_allclose(s, [a.sum()], rtol=1e-12)
    np.testing.assert_allclose(h, np.exp(a).reshape(6, 64).sum(axis=0), rtol=1e-12)


@dace.program
def added_then_read(A: dace.float64[L, 64], O: dace.float64[L, 64]):
    for r in dace.map[0:L]:
        acc = dace.define_local([64], dace.float64, storage=dace.StorageType.Register)
        dace.tile.fill(acc, 1.0)
        acc[0:64] += dace.tile.exp(A[r, :])
        dace.tile.store(O[r, :], dace.tile.sqrt(acc))


def added_then_read_kernel(name: str, storage: dace.StorageType, copied: bool) -> dace.SDFG:
    """``acc += exp(A[r, :])`` into a tile of ``storage``, then ``O[r, :] = sqrt(acc)`` in the same kernel; ``copied``
    reads ``acc`` through a block-wide copy."""
    sdfg = added_then_read.to_sdfg()
    sdfg.name = f"{name}_{storage.name.lower()}_{copied}"
    body = next(nested for nested in sdfg.all_sdfgs_recursive() if "acc" in nested.arrays)
    body.arrays["acc"].storage = storage
    if copied:
        state, read = next(
            (state, edge)
            for state in body.states()
            for edge in state.edges()
            if edge.data.data == "acc" and edge.dst.label == "sqrt"
        )
        body.add_transient("acc_copy", [64], dace.float64, storage=dace.StorageType.GPU_Shared)
        copy, held = CopyLibraryNode("copy_acc"), state.add_access("acc_copy")
        state.add_node(copy)
        state.add_edge(read.src, None, copy, INPUT_CONNECTOR_NAME, dace.Memlet("acc[0:64]"))
        state.add_edge(copy, OUTPUT_CONNECTOR_NAME, held, None, dace.Memlet("acc_copy[0:64]"))
        state.add_edge(held, None, read.dst, read.dst_conn, dace.Memlet("acc_copy[0:64]"))
        state.remove_edge(read)
    sdfg.apply_gpu_transformations()
    return sdfg


#: A register tile of a block moves to shared memory, so a write conflict into it is one between threads too
TARGETS = pytest.mark.parametrize(
    "storage, copied",
    [
        (dace.StorageType.GPU_Shared, False),
        (dace.StorageType.GPU_Shared, True),
        (dace.StorageType.Register, False),
    ],
)


# Reproducer: 'SharedMemoryCollective ... declares thread-block sizes [(1, 1, 1), (128, 1, 1)]' with ``copied``, and
# every thread adding to one shared tile without an atomic with ``Register``
@TARGETS
def test_one_thread_adds_to_a_tile_and_a_barrier_settles_it_before_it_is_read(storage: dace.StorageType, copied: bool):
    """One thread adds, every thread of the block reads: the barrier must not depend on how the addition is emitted."""
    with new_code_generators():
        code = "\n".join(
            obj.clean_code for obj in added_then_read_kernel("added_then_read", storage, copied).generate_code()
        )
    # A store every thread runs whole would read lanes of the root that other threads still compute
    assert "tile_threads_copy_O" in code and "tile_threads_copy_A_tile" in code
    added = code.index("reduce_atomic(acc ")
    read = code.index("acc_copy" if copied else "acc[0]", added)
    assert "for (int __wcr_first = __wcr_t; __wcr_first < 1;" in code[:added]
    assert "// tile_sync" in code[added:read] and "__syncthreads();" in code[added:read]


@pytest.mark.gpu
@TARGETS
def test_every_thread_reads_what_one_thread_added_on_a_gpu(storage: dace.StorageType, copied: bool):
    a = np.random.default_rng(3).random((300, 64))
    o = np.zeros_like(a)
    with new_code_generators():
        added_then_read_kernel("added_then_read_gpu", storage, copied)(A=a, O=o, L=len(a))
    np.testing.assert_allclose(o, np.sqrt(1.0 + np.exp(a)), rtol=1e-12)


@dace.program
def row_sums_per_slice(A: dace.float64[L, 4, 64], S: dace.float64[L, 4]):
    for r in dace.map[0:L]:
        for k in dace.map[0:4]:
            S[r, k : k + 1] = dace.tile.sum(dace.tile.exp(A[r, k, :]))


@pytest.mark.gpu
def test_a_block_reduction_under_a_sequential_map_on_a_gpu():
    """The inner map runs sequentially in every thread of the block; tiling the kernel again over rows hung it."""
    sdfg = row_sums_per_slice.to_sdfg()
    sdfg.name = "row_sums_per_slice_gpu"
    sdfg.apply_gpu_transformations()
    a, s = np.random.default_rng(3).random((3, 4, 64)), np.zeros((3, 4))
    with new_code_generators():
        sdfg(A=a, S=s, L=3)
    np.testing.assert_allclose(s, np.exp(a).sum(axis=2), rtol=1e-12)


if __name__ == "__main__":
    test_tile_calls_make_block_nodes()
    test_a_block_node_lowers_as_a_thread_node_on_a_cpu()
    test_blocked_gemm_with_mma_on_a_cpu()
    test_distributed_lanes_are_one_thread_strided_loop()
    test_blocked_gemm_with_mma_on_a_gpu()
    test_elementwise_and_sum_on_a_gpu()
    test_reductions_and_scans_on_a_cpu()
    test_opposite_infinities_survive_reductions_and_scans_on_a_cpu()
    test_a_warp_reduction_is_not_supported_yet()
    test_block_reductions_and_scans_use_cub_on_a_gpu()
    test_opposite_infinities_survive_block_reductions_and_scans_on_a_gpu()
    test_a_write_conflict_from_a_tile_lands_once_per_block_on_a_gpu()
    for target, through_copy in (
        (dace.StorageType.GPU_Shared, False),
        (dace.StorageType.GPU_Shared, True),
        (dace.StorageType.Register, False),
    ):
        test_one_thread_adds_to_a_tile_and_a_barrier_settles_it_before_it_is_read(target, through_copy)
        test_every_thread_reads_what_one_thread_added_on_a_gpu(target, through_copy)
    test_a_block_reduction_under_a_sequential_map_on_a_gpu()
