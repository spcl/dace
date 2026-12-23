# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A GPU map over BLOCK tile nodes runs as a kernel of a tile DSL: one program per map iteration, one DSL call per
tile node. Every program runs in every dialect; the text each test asserts is the dialect's spelling of the node."""

import contextlib
import re
from collections.abc import Iterator
from unittest import mock

import numpy as np
import pytest

import dace
from dace.codegen.exceptions import CodegenError
from dace.libraries import tileops
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.tileops.dispatch import TileGroup
from dace.libraries.tileops.kinds import TILE
from dace.libraries.tileops.nodes import TileBinop
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.sdfg.state import LoopRegion
from dace.sdfg.validation import InvalidSDFGNodeError
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization import widen_accesses
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import RemainderStrategy
from dace.transformation.passes.vectorization.utils.tasklets import LANE_ID_MATERIALISER_PREFIX
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim
from tests.helpers.premises import nonnegative

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.tile,
    # Triton's own code generator builds an ast.AnnAssign Python 3.14 deprecates; not this backend's code
    pytest.mark.filterwarnings("ignore:AnnAssign.__init__ missing:DeprecationWarning"),
    # TileLang's own script builder calls typing._eval_type the way Python 3.14 deprecates
    pytest.mark.filterwarnings("ignore:Failing to pass a value to the 'type_params':DeprecationWarning"),
]

DIALECTS = [
    pytest.param("triton", marks=pytest.mark.triton),
    pytest.param("cutile", marks=pytest.mark.cutile),
    pytest.param("tilelang", marks=pytest.mark.tilelang),
]

#: Per test, the text of each dialect's kernel that shows the node lowered as the test names.
SPELLINGS = {
    "masked": {
        "triton": ["tl.program_id(0) * 512", "mask=_tile_iter_mask", "(int_ceil(N, 512),)"],
        "cutile": ["ct.bid(0) * 512", "mask=_tile_iter_mask", "(int_ceil(N, 512),)"],
        "tilelang": ["bx * 512", "_tile_iter_mask[lane0]", "T.Kernel(T.ceildiv(N, 512)"],
    },
    "gemm": {
        "triton": ["tl.full([16, 16], (0.0), tl.float32)", 'tl.dot(A_tile, B_tile, input_precision="ieee")'],
        "cutile": ["ct.full((16, 16), (0.0), ct.float32)", "ct.matmul(A_tile, B_tile)"],
        "tilelang": ["A_tile = T.alloc_shared((16, 16,)", "T.gemm(A_tile, B_tile, acc)"],
    },
    "element": {
        "triton": ["tl.store(S_gpu + r * 1, sum)"],
        "cutile": ["ct.scatter(S_gpu, (r,), sum)"],
        "tilelang": ["S_gpu[r * 1] = sum"],
    },
    "gather": {
        "triton": ["tl.load(x + (0 + _idx_x_0_load0) * 1, mask="],
        "cutile": ["ct.gather(x, (0 + _idx_x_0_load0,), mask="],
        "tilelang": ["x[(0 + _idx_x_0_load0[lane0]) * 1]"],
    },
    "scatter": {
        "triton": ["tl.store(y + (0 + _idx_scatter_y_0_load0) * 1, y_scatter_out, mask="],
        "cutile": ["ct.scatter(y, (0 + _idx_scatter_y_0_load0,), y_scatter_out, mask="],
        "tilelang": ["y[(0 + _idx_scatter_y_0_load0[lane0]) * 1] = y_scatter_out[lane0]"],
    },
    "invariant": {
        "triton": [
            "tl.store(a + (0 + 0 * tl.arange(0, 1)) * 1, ",
            ", TritonPointer(c), TritonPointer(cupy.asarray(t)))",
        ],
        "cutile": ["ct.scatter(a, (0 + 0 * ct.arange(1, dtype=ct.int32),), ", ", c, t[0],)"],
        "tilelang": ["a[(0 + 0 * lane0) * 1] = "],
    },
    "scatter_add": {
        "triton": ["tl.atomic_add(bins + (0 + _idx_scatter_bins_0_load0) * 1, "],
        "cutile": ["ct.atomic_add(bins, (0 + _idx_scatter_bins_0_load0,), "],
        "tilelang": ["T.atomic_add(bins[(0 + _idx_scatter_bins_0_load0[lane0]) * 1]"],
    },
    "atomic": {
        "triton": ["tl.atomic_add(S_gpu + "],
        "cutile": ["ct.atomic_add(S_gpu, "],
        "tilelang": ["T.atomic_add(S_gpu["],
    },
}

M, N, K, L = (dace.symbol(name) for name in "MNKL")


@contextlib.contextmanager
def tile_backend(dialect: str) -> Iterator[None]:
    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value=dialect),
    ):
        yield


def kernel_source(compiled) -> str:
    """The kernels and host function of a compiled program, without the prelude."""
    source = compiled.path.read_text()
    return source[source.index("\ndef kernel_") :]


def assert_spelled(compiled, test: str, dialect: str) -> None:
    source = kernel_source(compiled)
    for text in SPELLINGS[test][dialect]:
        assert text in source, f"{dialect} kernel lacks {text!r}"


@dace.program
def scale_add(x: dace.float32[N], y: dace.float32[N], z: dace.float32[N]):
    for i in dace.map[0:N]:
        z[i] = x[i] * 2.0 + y[i]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_vectorized_map_with_a_ragged_tail_runs_as_one_masked_kernel(dialect: str):
    import cupy

    sdfg = scale_add.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,))).apply_pass(sdfg, {})
    x, y, z = (cupy.arange(1000, dtype=np.float32), cupy.ones(1000, np.float32), cupy.zeros(1000, np.float32))

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(x=x, y=y, z=z, N=1000)

    assert np.array_equal(z.get(), 2 * np.arange(1000, dtype=np.float32) + 1)
    assert_spelled(compiled, "masked", dialect)


BM, BN, BK = 16, 16, 16


@dace.program
def blocked_gemm(A: dace.float32[M, K], B: dace.float32[K, N], C: dace.float32[M, N]):
    for i, j in dace.map[0:M:BM, 0:N:BN]:
        acc = dace.define_local([BM, BN], dace.float32, storage=dace.StorageType.Register)
        dace.tile.fill(acc, 0.0)
        for k in range(0, K, BK):
            dace.tile.mma(A[i : i + BM, k : k + BK], B[k : k + BK, j : j + BN], acc)
        dace.tile.store(C[i : i + BM, j : j + BN], acc)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_blocked_gemm_accumulates_a_tile_product_in_a_loop(dialect: str):
    sdfg = blocked_gemm.to_sdfg()
    sdfg.apply_gpu_transformations()
    rng = np.random.default_rng(0)
    a, b, c = rng.random((64, 48), np.float32), rng.random((48, 32), np.float32), np.zeros((64, 32), np.float32)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(A=a, B=b, C=c, M=64, N=32, K=48)

    np.testing.assert_allclose(c, a @ b, rtol=1e-3, atol=1e-3)
    assert_spelled(compiled, "gemm", dialect)


@dace.program
def fused_rows(A: dace.float64[L, 64], B: dace.float64[L, 64], D: dace.float64[L, 64], S: dace.float64[L]):
    for r in dace.map[0:L]:
        row = dace.tile.fma(A[r, :], B[r, :], dace.tile.exp(A[r, :]))
        dace.tile.store(D[r, :], row)
        S[r : r + 1] = dace.tile.sum(row)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_elementwise_tiles_and_a_row_sum_store_one_element(dialect: str):
    sdfg = fused_rows.to_sdfg()
    sdfg.apply_gpu_transformations()
    rng = np.random.default_rng(1)
    a, b, d, s = rng.random((4, 64)), rng.random((4, 64)), np.zeros((4, 64)), np.zeros(4)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(A=a, B=b, D=d, S=s, L=4)

    expected = a * b + np.exp(a)
    np.testing.assert_allclose(d, expected, rtol=1e-12)
    np.testing.assert_allclose(s, expected.sum(axis=1), rtol=1e-12)
    assert_spelled(compiled, "element", dialect)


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


@pytest.mark.parametrize(
    "dialect",
    [
        *DIALECTS[:2],
        pytest.param(
            "tilelang",
            marks=[
                pytest.mark.tilelang,
                pytest.mark.xfail(reason="TileLang has no product reduction", strict=True, raises=CodegenError),
            ],
        ),
    ],
)
def test_reductions_and_scans_match_numpy(dialect: str):
    sdfg = row_reductions.to_sdfg()
    sdfg.apply_gpu_transformations()
    a = 0.5 + np.random.default_rng(2).random((4, W))
    r, c, x = np.zeros((4, 4)), np.zeros((4, W)), np.zeros((4, W))

    with tile_backend(dialect):
        sdfg(A=a, R=r, C=c, X=x, L=4)

    np.testing.assert_allclose(r[:, 0], a.sum(axis=1), rtol=1e-12)
    np.testing.assert_allclose(r[:, 1], a.prod(axis=1), rtol=1e-12)
    np.testing.assert_array_equal(r[:, 2], a.max(axis=1))
    np.testing.assert_array_equal(r[:, 3], a.min(axis=1))
    np.testing.assert_allclose(c, np.cumsum(a, axis=1), rtol=1e-12)
    np.testing.assert_array_equal(x, np.maximum.accumulate(a, axis=1))


@dace.program
def total(A: dace.float64[L], S: dace.float64[1]):
    for i in dace.map[0:L:64]:
        S[0:1] += dace.tile.sum(A[i : i + 64])


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_sum_accumulated_by_every_program_adds_atomically(dialect: str):
    sdfg = total.to_sdfg()
    sdfg.apply_gpu_transformations()
    a, s = np.random.default_rng(3).random(64 * 6), np.zeros(1)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(A=a, S=s, L=a.size)

    np.testing.assert_allclose(s, [a.sum()], rtol=1e-12)
    assert_spelled(compiled, "atomic", dialect)


@dace.program
def two_row_kernels(A: dace.float64[L, 64], B: dace.float64[L, 64]):
    for r in dace.map[0:L]:
        dace.tile.store(A[r, :], dace.tile.exp(A[r, :]))
    for r in dace.map[0:L]:
        dace.tile.store(B[r, :], dace.tile.sqrt(B[r, :]))


@pytest.mark.parametrize("dialect", DIALECTS)
# Reproducer: Fix the code review findings in the Python, tile and Tile C++ backends (226a77aeb6)
def test_two_kernels_of_one_label_stay_two_kernels(dialect: str):
    sdfg = two_row_kernels.to_sdfg()
    sdfg.apply_gpu_transformations()
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.label = "rows"
    a, b = np.random.default_rng(4).random((2, 4, 64))

    with tile_backend(dialect):
        out_a, out_b = a.copy(), b.copy()
        sdfg(A=out_a, B=out_b, L=4)

    np.testing.assert_allclose(out_a, np.exp(a), rtol=1e-12)
    np.testing.assert_allclose(out_b, np.sqrt(b), rtol=1e-12)


@dace.program
def gather_doubled(x: dace.float64[N], idx: dace.int64[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        y[i] = x[idx[i]] * 2.0


@dace.program
def rows_gathered(x: dace.float64[8, 12], idx: dace.int64[8], y: dace.float64[8, 12]):
    for i, j in dace.map[0:8, 0:12]:
        y[i, j] = x[idx[i], j] * 2.0


@pytest.mark.parametrize("dialect", DIALECTS)
# Reproducer: Tile op backends: fix index tiles with a ONE dim, modulo spellings, nested bindings and Cu... (b0d5a9e595)
def test_a_row_gather_over_a_two_dim_tile_reads_every_indexed_row(dialect: str):
    """The index tile varies over the row dim only: its shape is ``(4, ONE)``, the marker one lane wide."""
    import cupy

    sdfg = rows_gathered.to_sdfg(simplify=True)
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4, 4), tile_programs=True)).apply_pass(sdfg, {})
    rng = np.random.default_rng(9)
    permutation, x, y = rng.permutation(8), rng.random((8, 12)), cupy.zeros((8, 12))

    with tile_backend(dialect):
        sdfg.compile()(x=cupy.asarray(x), idx=cupy.asarray(permutation), y=y)

    assert np.array_equal(y.get(), 2.0 * x[permutation])


@dace.program
def scatter_incremented(x: dace.float64[N], idx: dace.int64[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        y[idx[i]] = x[i] + 1.0


def vectorized_gpu_sdfg(program, tile_programs: bool = False) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=tile_programs)).apply_pass(sdfg, {})
    return sdfg


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_load_through_an_index_tile_reads_every_indexed_element(dialect: str):
    import cupy

    permutation = np.random.default_rng(3).permutation(1000)
    x, y = cupy.arange(1000, dtype=np.float64), cupy.zeros(1000)

    with tile_backend(dialect):
        compiled = vectorized_gpu_sdfg(gather_doubled).compile()
        compiled(x=x, idx=cupy.asarray(permutation), y=y, N=1000)

    assert np.array_equal(y.get(), 2.0 * permutation)
    assert_spelled(compiled, "gather", dialect)


# Reproducer: icon_scatter tile generation ran 40 minutes seeding 8192 per-lane index symbols per gather
def test_a_tile_program_gather_seeds_no_per_lane_index_symbols():
    """A tile program loads its gather indices as one index tile, so no block-wide per-lane symbol is seeded."""
    original = widen_accesses.emit_per_lane_symbol_fanout
    with mock.patch.object(
        widen_accesses, "emit_per_lane_symbol_fanout", autospec=True, side_effect=original
    ) as fanout:
        sdfg = vectorized_gpu_sdfg(gather_doubled, tile_programs=True)

    assert fanout.call_count == 0
    assert any(isinstance(node, TileOp) for node, owner in sdfg.all_nodes_recursive())


@dace.program
def lut_lookup(lut: dace.float64[256], pixels: dace.uint16[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        y[i] = lut[pixels[i]]


# Reproducer (histogram_equalization, Triton): "'_idx_0' dtype uint16_t not in (int, int64_t, ...)"
@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_gather_through_a_narrow_unsigned_index_tile_reads_every_indexed_element(dialect: str):
    import cupy

    pixels = np.random.default_rng(4).integers(0, 256, 1000).astype(np.uint16)
    lut, y = cupy.arange(256, dtype=np.float64) * 0.5, cupy.zeros(1000)

    with tile_backend(dialect):
        vectorized_gpu_sdfg(lut_lookup).compile()(lut=lut, pixels=cupy.asarray(pixels), y=y, N=1000)

    assert np.array_equal(y.get(), pixels * 0.5)


def binned_minimum_sdfg() -> dace.SDFG:
    """Each program puts its value into bin ``i % 8`` of ``out`` by an atomic min."""
    sdfg = dace.SDFG("binned_minimum")
    sdfg.add_array("vals", [16], dace.int64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.int64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "put",
        {"i": "0:16"},
        {"x": dace.Memlet("vals[i]")},
        "o = x",
        {"o": dace.Memlet("out[i % 8]", wcr="lambda a, b: min(a, b)")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    return sdfg


# Reproducer (histogram_equalization, Triton): "a tile kernel accumulates into global memory by sums only, not
# lambda a, b: min(a, b)"
def test_a_scalar_kernel_takes_the_minimum_into_global_memory_atomically():
    import cupy

    vals = np.random.default_rng(5).integers(-50, 50, 16)
    out = cupy.full(8, 1000, np.int64)

    with tile_backend("triton"):
        binned_minimum_sdfg().compile()(vals=cupy.asarray(vals), out=out)

    assert np.array_equal(out.get(), np.minimum(vals[:8], vals[8:]))


def row_copied_out_of_a_kernel_sdfg() -> dace.SDFG:
    """Each program copies its row of ``a`` into a row of its own, and that row into ``out[i]``."""
    sdfg = dace.SDFG("row_copied_out_of_a_kernel")
    sdfg.add_symbol("N", dace.int32)
    for name in ("a", "out"):
        sdfg.add_array(name, [4, "N"], dace.int64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("row", [1, "N"], dace.int64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"i": "0:4"}, schedule=dace.ScheduleType.GPU_Device)
    row = state.add_access("row")
    state.add_memlet_path(state.add_read("a"), entry, row, memlet=dace.Memlet("a[i, 0:N] -> [0, 0:N]"))
    state.add_memlet_path(row, exit_, state.add_write("out"), memlet=dace.Memlet("[0, 0:N] -> out[i, 0:N]"))
    return sdfg


# Reproducer (bdf_newton_krylov, Triton): "a tile kernel copies the global array '__map_fusion_res_u_0' into
# 'res_u_0'"; a row a program holds was copied out whole
def test_a_row_a_program_holds_is_copied_out_element_by_element():
    import cupy

    a = np.arange(32, dtype=np.int64).reshape(4, 8)
    out = cupy.zeros((4, 8), np.int64)

    with tile_backend("triton"):
        row_copied_out_of_a_kernel_sdfg().compile()(a=cupy.asarray(a), out=out, N=8)

    assert np.array_equal(out.get(), a)


def same_kernel_in_two_loops_sdfg() -> dace.SDFG:
    """``for k in 0:2: out[j] = k`` then ``for t in 0:2: out2[j] = a[j] + t``: two maps with one label, each the
    first node of the only state of its loop body."""
    sdfg = dace.SDFG("same_kernel_in_two_loops")
    for name in ("out", "out2", "a"):
        sdfg.add_array(name, [8], dace.int64, storage=dace.StorageType.GPU_Global)
    previous = sdfg.add_state("start", is_start_block=True)
    for var, inputs, code, target in (
        ("k", {}, "o = k", "out"),
        ("t", {"x": dace.Memlet("a[j]")}, "o = x + t", "out2"),
    ):
        loop = LoopRegion(f"loop_{var}", f"{var} < 2", var, f"{var} = 0", f"{var} = {var} + 1", sdfg=sdfg)
        sdfg.add_node(loop)
        sdfg.add_edge(previous, loop, dace.InterstateEdge())
        body = loop.add_state("body", is_start_block=True)
        body.add_mapped_tasklet(
            "put",
            {"j": "0:8"},
            inputs,
            code,
            {"o": dace.Memlet(f"{target}[j]")},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
        )
        previous = loop
    return sdfg


# Reproducer (mg_vcycle, Triton): "dynamic_func() missing 1 required positional argument: 'nlevels'"; two kernels
# of one name, the second definition replacing the first
def test_two_kernels_in_two_loop_bodies_take_two_names():
    import cupy

    out, out2 = cupy.zeros(8, np.int64), cupy.zeros(8, np.int64)

    with tile_backend("triton"):
        same_kernel_in_two_loops_sdfg().compile()(out=out, out2=out2, a=cupy.arange(8, dtype=np.int64))

    assert np.array_equal(out.get(), np.ones(8)) and np.array_equal(out2.get(), np.arange(8) + 1)


def kernel_in_a_host_map_sdfg() -> dace.SDFG:
    """``for o in map(0:2) (sequential): for j in GPU map(0:8): out[o, j] = o + j``."""
    sdfg = dace.SDFG("kernel_in_a_host_map")
    sdfg.add_array("out", [2, 8], dace.int64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("host", {"o": "0:2"}, schedule=dace.ScheduleType.Sequential)
    inner_entry, inner_exit = state.add_map("put", {"j": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("put", {}, {"r"}, "r = o + j")
    state.add_nedge(outer_entry, inner_entry, dace.Memlet())
    state.add_nedge(inner_entry, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_access("out"), src_conn="r", memlet=dace.Memlet("out[o, j]")
    )
    return sdfg


# Reproducer (mg_vcycle, Triton): "NameError('_loop_it_34 is not defined')"; the parameter of a host map around a
# kernel was not passed to it
def test_a_kernel_inside_a_host_map_takes_the_host_map_parameter():
    import cupy

    out = cupy.zeros((2, 8), np.int64)

    with tile_backend("triton"):
        kernel_in_a_host_map_sdfg().compile()(out=out)

    assert np.array_equal(out.get(), np.arange(2)[:, None] + np.arange(8)[None, :])


def register_row_sdfg() -> dace.SDFG:
    """Per program ``i``: ``for k in 0:3: d[k] = 2 * x[i, k]`` then ``for k in 0:3: y[i, k] = d[k] + 1``, with ``d`` a
    register of three elements both sequential maps index by ``k``."""
    sdfg = dace.SDFG("register_row")
    sdfg.add_array("x", [4, 3], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("y", [4, 3], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("d", [3], dace.float64, storage=dace.StorageType.Register, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"i": "0:4"}, schedule=dace.ScheduleType.GPU_Device)
    fill_entry, fill_exit = state.add_map("fill", {"k": "0:3"}, schedule=dace.ScheduleType.Sequential)
    use_entry, use_exit = state.add_map("use", {"k": "0:3"}, schedule=dace.ScheduleType.Sequential)
    double = state.add_tasklet("double", {"a"}, {"b"}, "b = 2 * a")
    bump = state.add_tasklet("bump", {"a"}, {"b"}, "b = a + 1")
    d = state.add_access("d")
    state.add_memlet_path(state.add_access("x"), entry, fill_entry, double, dst_conn="a", memlet=dace.Memlet("x[i, k]"))
    state.add_memlet_path(double, fill_exit, d, src_conn="b", memlet=dace.Memlet("d[k]"))
    state.add_memlet_path(d, use_entry, bump, dst_conn="a", memlet=dace.Memlet("d[k]"))
    state.add_memlet_path(bump, use_exit, exit_, state.add_access("y"), src_conn="b", memlet=dace.Memlet("y[i, k]"))
    return sdfg


# Reproducer (force_lj, Triton): "a kernel tasklet indexes the register tile '__map_fusion_dpos_0'"; a DSL tensor has
# no dynamic element index, so the sequential maps unroll and each element of the register is a scalar
def test_a_register_a_sequential_map_indexes_in_a_kernel_is_one_scalar_per_element():
    import cupy

    x = np.random.default_rng(6).random((4, 3))
    y = cupy.zeros((4, 3))

    with tile_backend("triton"):
        compiled = register_row_sdfg().compile()
        compiled(x=cupy.asarray(x), y=y)

    assert np.allclose(y.get(), 2 * x + 1)
    assert "d_e2" in kernel_source(compiled)


def shared_connector_sum_sdfg() -> dace.SDFG:
    """Per program ``i``: ``for k in 0:2: d[k] = 0.0``, then ``for j in 0:3: d[0] += x[i, j]``, then
    ``z[i, k] = d[k]``; every tasklet names its output ``o``, which the first binds to a literal before the loop."""
    sdfg = dace.SDFG("shared_connector_sum")
    sdfg.add_array("x", [4, 3], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("z", [4, 2], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("d", [2], dace.float64, storage=dace.StorageType.Register, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"i": "0:4"}, schedule=dace.ScheduleType.GPU_Device)
    fill_entry, fill_exit = state.add_map("fill", {"k": "0:2"}, schedule=dace.ScheduleType.Sequential)
    sum_entry, sum_exit = state.add_map("sum", {"j": "0:3"}, schedule=dace.ScheduleType.Sequential)
    use_entry, use_exit = state.add_map("use", {"k": "0:2"}, schedule=dace.ScheduleType.Sequential)
    init = state.add_tasklet("init", {}, {"o": None}, "o = 0.0")
    add = state.add_tasklet("add", {"a": None}, {"o": None}, "o = a")
    copy = state.add_tasklet("copy", {"c": None}, {"o": None}, "o = c")
    filled, summed = state.add_access("d"), state.add_access("d")
    state.add_nedge(entry, fill_entry, dace.Memlet())
    state.add_nedge(fill_entry, init, dace.Memlet())
    state.add_memlet_path(init, fill_exit, filled, src_conn="o", memlet=dace.Memlet("d[k]"))
    state.add_nedge(filled, sum_entry, dace.Memlet())
    state.add_memlet_path(state.add_access("x"), entry, sum_entry, add, dst_conn="a", memlet=dace.Memlet("x[i, j]"))
    state.add_memlet_path(add, sum_exit, summed, src_conn="o", memlet=dace.Memlet("d[0]", wcr="lambda a, b: a + b"))
    state.add_memlet_path(summed, use_entry, copy, dst_conn="c", memlet=dace.Memlet("d[k]"))
    state.add_memlet_path(copy, use_exit, exit_, state.add_access("z"), src_conn="o", memlet=dace.Memlet("z[i, k]"))
    return sdfg


# Reproducer (gromacs_nbnxm, Triton): "Loop-carried variable __out has initial type fp32 but is re-assigned to fp64
# in loop"; a tasklet before a loop bound the connector name to a literal and a tasklet in the loop rebound it
def test_tasklets_of_a_kernel_bind_connector_names_of_their_own():
    import cupy

    x = np.random.default_rng(7).random((4, 3))
    z = cupy.ones((4, 2))

    with tile_backend("triton"):
        compiled = shared_connector_sum_sdfg().compile()
        compiled(x=cupy.asarray(x), z=z)

    assert np.allclose(z.get(), np.stack([x.sum(axis=1), np.zeros(4)], axis=1))


def unread_connector_sdfg() -> dace.SDFG:
    """Per program ``i``: a nested SDFG computes ``y[i] = 2 * x[i]`` and takes ``m`` on a connector it never reads."""
    inner = dace.SDFG("inner")
    inner.add_symbol("i", dace.int64)
    inner.add_array("a", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    inner.add_array("b", [4, 3], dace.float64, storage=dace.StorageType.GPU_Global)
    inner.add_array("o", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    body = inner.add_state()
    twice = body.add_tasklet("twice", {"v": None}, {"w": None}, "w = 2 * v")
    body.add_edge(body.add_access("a"), None, twice, "v", dace.Memlet("a[i]"))
    body.add_edge(twice, "w", body.add_access("o"), None, dace.Memlet("o[i]"))
    sdfg = dace.SDFG("unread_connector")
    sdfg.add_array("x", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("m", [4, 3], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("y", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"i": "0:4"}, schedule=dace.ScheduleType.GPU_Device)
    node = state.add_nested_sdfg(inner, {"a": None, "b": None}, {"o": None}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_access("x"), entry, node, dst_conn="a", memlet=dace.Memlet("x[0:4]"))
    state.add_memlet_path(state.add_access("m"), entry, node, dst_conn="b", memlet=dace.Memlet("m[0:4, 0:3]"))
    state.add_memlet_path(node, exit_, state.add_access("y"), src_conn="o", memlet=dace.Memlet("y[0:4]"))
    return sdfg


# A nested connector the body never reads binds no container in the kernel, which then does not take it
def test_a_kernel_takes_no_array_only_an_unread_nested_connector_binds():
    import cupy

    x, y = np.arange(4.0), cupy.zeros(4)

    with tile_backend("triton"):
        compiled = unread_connector_sdfg().compile()
        compiled(x=cupy.asarray(x), m=cupy.ones((4, 3)), y=y)

    assert np.allclose(y.get(), 2 * x)
    assert "kernel_rows_0_0_0(x, y)" in kernel_source(compiled)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_store_through_an_index_tile_writes_every_indexed_element(dialect: str):
    import cupy

    permutation = np.random.default_rng(4).permutation(1000)
    x, y = cupy.arange(1000, dtype=np.float64), cupy.zeros(1000)
    expected = np.zeros(1000)
    expected[permutation] = np.arange(1000) + 1.0

    with tile_backend(dialect):
        compiled = vectorized_gpu_sdfg(scatter_incremented).compile()
        compiled(x=x, idx=cupy.asarray(permutation), y=y, N=1000)

    assert np.array_equal(y.get(), expected)
    assert_spelled(compiled, "scatter", dialect)


@dace.program
def row_recurrence(A: dace.float64[M, N]):
    for r in range(1, M):
        for j in dace.map[0:N]:
            A[r, j] = A[r - 1, j] + 1.0


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_kernel_inside_a_host_loop_reads_the_loop_iterator(dialect: str):
    import cupy

    a = cupy.zeros((5, 600))
    sdfg = vectorized_gpu_sdfg(row_recurrence)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(A=a, M=5, N=600)

    assert np.array_equal(a.get(), np.repeat(np.arange(5.0)[:, None], 600, axis=1))
    signature = next(line for line in kernel_source(compiled).splitlines() if line.startswith("def kernel_"))
    assert re.search(r"\br\b", signature)
    assert "_loop_it_" not in signature


@dace.program
def shrinking_rows(a: dace.float64[N], A: dace.float64[N, N]):
    for r in range(N):
        for j in range(r + 1, N):
            a[j] = a[j] + A[r, j]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_kernel_over_an_empty_map_launches_nothing(dialect: str):
    import cupy

    a, matrix = cupy.zeros(4), cupy.ones((4, 4))
    sdfg = vectorized_gpu_sdfg(shrinking_rows)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(a=a, A=matrix, N=4)

    assert np.array_equal(a.get(), np.arange(4.0))
    assert " > 0:" in kernel_source(compiled)


@dace.program
def shifted_rows(A: dace.float64[M, N]):
    for r in range(M):
        for j in dace.map[r + 1 : N]:
            A[r, j] = A[r, j] + 1.0


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_map_inside_a_kernel_keeps_block_tiles_when_a_program_runs_each_tile(dialect: str):
    import cupy

    a = cupy.zeros((5, 700))
    sdfg = vectorized_gpu_sdfg(shifted_rows, tile_programs=True)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(A=a, M=5, N=700)

    assert np.array_equal(a.get(), np.triu(np.ones((5, 700)), 1))
    assert all(n.group is TileGroup.BLOCK for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TileOp))


@dace.program
def total_of_squares(x: dace.float64[N], s: dace.float64[1]):
    for i in dace.map[0:N]:
        s[0] += x[i] * x[i]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_kernel_reduction_keeps_block_tiles_when_a_program_runs_each_tile(dialect: str):
    import cupy

    x, s = np.random.default_rng(8).random(3000), cupy.zeros(1)
    sdfg = vectorized_gpu_sdfg(total_of_squares, tile_programs=True)

    with tile_backend(dialect):
        sdfg.compile()(x=cupy.asarray(x), s=s, N=3000)

    assert np.isclose(s.get()[0], np.dot(x, x))
    assert all(n.group is TileGroup.BLOCK for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TileOp))


@dace.program
def indirect_reversed(b: dace.float64[N], c: dace.float64[N], ip: dace.int32[N], a: dace.float64[N]):
    for i in range(N):
        k = ip[i]
        a[i] = b[i] + c[N - k - 1]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_an_index_a_kernel_assigns_between_states_is_read_from_its_global_array(dialect: str):
    import cupy

    rng = np.random.default_rng(10)
    permutation, b, c = rng.permutation(1000).astype(np.int32), rng.random(1000), rng.random(1000)
    a = cupy.zeros(1000)

    with tile_backend(dialect):
        compiled = vectorized_gpu_sdfg(indirect_reversed).compile()
        compiled(b=cupy.asarray(b), c=cupy.asarray(c), ip=cupy.asarray(permutation), a=a, N=1000)

    assert np.array_equal(a.get(), b + c[999 - permutation])


@dace.program
def offset_gathered_sum(
    a: dace.float64[N],
    aa: dace.float64[N, N],
    ip: dace.int32[N],
    j: dace.int32,
    inc: dace.int32,
    out: dace.float64[1],
):
    s = 0.0
    for i in range(N - 1):
        s = s + a[inc + i] * aa[j - 1, ip[i]]
    out[0] = s


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_scalar_index_argument_reaches_a_tile_kernel_as_a_symbol(dialect: str):
    import cupy

    sdfg = offset_gathered_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    rng = np.random.default_rng(5)
    a, aa, permutation = rng.random(600), rng.random((600, 600)), rng.permutation(600).astype(np.int32)
    out = cupy.zeros(1)

    with tile_backend(dialect):
        sdfg.compile()(a=cupy.asarray(a), aa=cupy.asarray(aa), ip=cupy.asarray(permutation), j=4, inc=1, out=out, N=600)

    assert np.isclose(out.get()[0], np.dot(a[1:600], aa[3, permutation[:599]]))


@dace.program
def carried_product(b: dace.float64[N], c: dace.float64[N], a: dace.float64[N]):
    t = 0.0
    for i in range(N):
        s = b[i] * c[i]
        a[i] = s + t
        t = s


def canonical_tile_sdfg(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    return sdfg


def global_output_binop(sdfg: dace.SDFG) -> TileBinop:
    """The one binary tile node that writes a global array directly, not through a store."""
    found = [
        node
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, TileBinop)
        and any(state.sdfg.arrays[e.data.data].storage is dace.StorageType.GPU_Global for e in state.out_edges(node))
    ]
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_lane_invariant_tile_node_stores_the_one_global_element_it_writes(dialect: str):
    """The canonicalizer peels the first iteration of the carried loop into a size-one map, whose tile node adds
    two scalars into ``a[0]``; the carry ``t`` it reads is a host scalar, which the kernel takes by value."""
    import cupy

    sdfg = canonical_tile_sdfg(carried_product)
    global_output_binop(sdfg)
    b, c, a = cupy.arange(1.0, 1001.0), cupy.full(1000, 2.0), cupy.zeros(1000)
    products = 2.0 * np.arange(1.0, 1001.0)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(b=b, c=c, a=a, N=1000)

    assert np.array_equal(a.get(), products + np.concatenate(([0.0], products[:-1])))
    assert_spelled(compiled, "invariant", dialect)


def test_a_tile_node_writing_a_tile_into_one_global_element_is_refused():
    """The store above stores one value from every lane, which holds only for a node without a tile operand. The
    size-one map's tile is one lane wide, so the node is widened to make its tile more than the one element."""
    sdfg = canonical_tile_sdfg(carried_product)
    node = global_output_binop(sdfg)
    node.kind_a, node.widths = TILE, (4,)

    with tile_backend("triton"), pytest.raises(InvalidSDFGNodeError, match="output-kind rule violated"):
        sdfg.compile()


# Reproducer: ADI marked an existing register tile as a Scalar gather and splatted the whole tile again.
def test_a_scalar_gather_of_an_existing_register_tile_reuses_the_tile():
    import cupy

    from dace.libraries.tileops import TileGather, TileScatter

    sdfg = dace.SDFG("register_tile_broadcast")
    sdfg.add_array("y", [16], dace.float32, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("src", [4], dace.float32, storage=dace.StorageType.Register)
    sdfg.add_transient("dst", [4], dace.float32, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("blocks", {"i": "0:16:4"}, schedule=dace.ScheduleType.GPU_Device)
    src, dst = state.add_access("src"), state.add_access("dst")
    fill = TileGather("fill", widths=(4,), src_kind="Symbol", src_expr="3.0")
    reuse = TileGather("reuse", widths=(4,), src_kind="Scalar")
    store = TileScatter("store", widths=(4,))
    for node in (fill, reuse, store):
        node.group = TileGroup.BLOCK
        state.add_node(node)
    state.add_edge(fill, "_dst", src, None, dace.Memlet("src[0:4]"))
    state.add_edge(src, None, reuse, "_src", dace.Memlet("src[0:4]"))
    state.add_edge(reuse, "_dst", dst, None, dace.Memlet("dst[0:4]"))
    state.add_edge(dst, None, store, "_src", dace.Memlet("dst[0:4]"))
    state.add_edge(entry, None, fill, None, dace.Memlet())
    state.add_memlet_path(store, exit_, state.add_access("y"), src_conn="_dst", memlet=dace.Memlet("y[i:i+4]"))

    y = cupy.zeros(16, dtype=cupy.float32)
    with tile_backend("triton"):
        compiled = sdfg.compile()
        compiled(y=y)

    np.testing.assert_array_equal(y.get(), np.full(16, 3, dtype=np.float32))
    source = kernel_source(compiled)
    assert "dst = tl.cast(src, tl.float32)" in source
    assert "tl.full([4], src" not in source


def test_a_nested_warp_tile_is_refused_before_python_tile_kernel_selection():
    sdfg = canonical_tile_sdfg(scale_add)
    node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TileOp))
    node.group = TileGroup.WARP

    with tile_backend("triton"), pytest.raises(CodegenError, match="WARP.*use BLOCK or native THREAD"):
        sdfg.generate_code()


@dace.program
def column_sweep(A: dace.float64[N, M], B: dace.float64[N, M]):
    for i in dace.map[0:M]:
        for j in range(1, N):
            A[j, i] = A[j - 1, i] + B[j, i]


@dace.program
def triangular_rows(A: dace.float64[N, M], out: dace.float64[M]):
    for i in dace.map[0:M]:
        for j in range(i):
            out[i] = out[i] + A[j, i]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_lane_uniform_loop_runs_inside_the_tile_kernel(dialect: str):
    """Every lane runs the sweep along ``j`` in step, carrying its own column through ``A[j - 1, i]``."""
    import cupy

    rng = np.random.default_rng(8)
    a, b = rng.random((7, 1000)), rng.random((7, 1000))
    device = cupy.asarray(a)

    with tile_backend(dialect):
        compiled = vectorized_gpu_sdfg(column_sweep, tile_programs=True).compile()
        compiled(A=device, B=cupy.asarray(b), N=7, M=1000)

    expected = a.copy()
    for j in range(1, 7):
        expected[j] = expected[j - 1] + b[j]
    assert np.allclose(device.get(), expected)
    assert "in range(1, N):" in kernel_source(compiled)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_gpu_map_without_tile_ops_runs_one_program_per_iteration(dialect: str):
    import cupy

    sdfg = dace.SDFG("gpu_map")
    sdfg.add_array("A", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:8"},
        {},
        "o = 2.0 * i",
        {"o": dace.Memlet("A[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    out = cupy.zeros(8)

    with tile_backend(dialect):
        sdfg.compile()(A=out)

    assert np.array_equal(out.get(), 2.0 * np.arange(8))


def scalar_gpu_map(code: str, dynamic_out: bool = False) -> dace.SDFG:
    """``out[i] = <code>(a[i])`` as a GPU map the vectorizer never saw, so no tile node is in its body."""
    sdfg = dace.SDFG("scalar_gpu_map")
    sdfg.add_array("a", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "scalar",
        {"i": "0:8"},
        {"x": dace.Memlet("a[i]")},
        code,
        {"o": dace.Memlet("out[i]", dynamic=dynamic_out)},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_scalar_kernel_spells_a_dace_dtype_call_as_the_dialect_cast(dialect: str):
    import cupy

    x = cupy.arange(8, dtype=np.float64) + 0.75
    out = cupy.zeros(8)

    with tile_backend(dialect):
        scalar_gpu_map("o = dace.int64(x * 2.0)").compile()(a=x, out=out)

    assert np.array_equal(out.get(), np.floor((np.arange(8) + 0.75) * 2.0))


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_masked_write_in_a_scalar_kernel_leaves_the_other_elements(dialect: str):
    import cupy

    x = cupy.arange(8, dtype=np.float64)
    out = cupy.full(8, -1.0)

    with tile_backend(dialect):
        scalar_gpu_map("o = IT(x > 3.0, x)", dynamic_out=True).compile()(a=x, out=out)

    assert np.array_equal(out.get(), np.where(np.arange(8) > 3, np.arange(8), -1.0))


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_scalar_kernel_tasklet_indexes_a_window_of_a_global_array(dialect: str):
    """An indirection tasklet reads ``tbl[0:16, j]`` as one connector and indexes it, so each program loads one."""
    import cupy

    sdfg = dace.SDFG("window_gather")
    sdfg.add_array("tbl", [16, 2], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("ind", [8], dace.int64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "gather",
        {"i": "0:8"},
        {"t": dace.Memlet("tbl[0:16, 1]"), "k": dace.Memlet("ind[i]")},
        "o = t[k]",
        {"o": dace.Memlet("out[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    tbl = np.random.default_rng(11).random((16, 2))
    ind = np.array([3, 0, 15, 7, 7, 1, 9, 12])
    out = cupy.zeros(8)

    with tile_backend(dialect):
        sdfg.compile()(tbl=cupy.asarray(tbl), ind=cupy.asarray(ind), out=out)

    assert np.array_equal(out.get(), tbl[ind, 1])


def scalar_kernel(name: str, code: str) -> dace.SDFG:
    """A GPU map of one tasklet ``code`` from ``x[i]`` to ``o[i]``, which keeps no tile node."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", [16], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("y", [16], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "body",
        {"i": "0:16"},
        {"v": dace.Memlet("x[i]")},
        code,
        {"o": dace.Memlet("y[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize(
    "code, reference",
    [
        ("o = abs(v)", np.abs),
        ("o = v ** 2", np.square),
        ("o = abs(v) ** 0.5", lambda v: np.abs(v) ** 0.5),
        ("o = v + float64(1)", lambda v: v + 1),
        ("o = max(v, 0.5, -0.5)", lambda v: np.maximum(v, 0.5)),
    ],
    ids=["abs", "square", "sqrt_power", "bare_dtype_cast", "max_of_three"],
)
@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(dialect: str, code: str, reference):
    """A tensor has no ``abs``, ``**`` or bare dtype call, and a DSL extremum takes two operands (amg_setup,
    rk45_ensemble, azimint_hist, needleman_wunsch)."""
    import cupy

    values = np.linspace(-2.0, 2.0, 16)
    x, y = cupy.asarray(values), cupy.zeros(16)

    with tile_backend(dialect):
        scalar_kernel("builtins", code).compile()(x=x, y=y)

    assert np.allclose(y.get(), reference(values), rtol=1e-12, atol=0)


# Reproducer (crc16, Triton): "Ternary expression with dynamic condition has inconsistent types uint64 and int32"
@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_literal_side_of_a_ternary_takes_the_element_type_of_the_other_side(dialect: str):
    """``w[i] if c else 0`` over a uint64 window: a DSL ternary needs one type, so the literal is cast."""
    import cupy

    sdfg = dace.SDFG("literal_ternary")
    sdfg.add_array("x", [16], dace.uint64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("y", [16], dace.uint64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "body",
        {"i": "0:16"},
        {"w": dace.Memlet("x[0:16]")},
        "o = (w[i] if w[i] > 8 else 1) if w[i] > 2 else 0",
        {"o": dace.Memlet("y[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    values = np.arange(16, dtype=np.uint64)
    x, y = cupy.asarray(values), cupy.zeros(16, np.uint64)

    with tile_backend(dialect):
        sdfg.compile()(x=x, y=y)

    assert np.array_equal(y.get(), np.where(values > 8, values, np.where(values > 2, 1, 0)))


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_map_bounded_by_the_minimum_of_three_symbols_runs_every_iteration(dialect: str):
    """A tile DSL takes two operands in ``minimum``, so ``Min(N, M, K)`` is nested."""
    import cupy

    sdfg = dace.SDFG("min3_bound")
    sdfg.add_array("a", [16], dace.float64, storage=dace.StorageType.GPU_Global)
    for symbol in "NMK":
        sdfg.add_symbol(symbol, dace.int64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:Min(N, M, K)"},
        {},
        "o = 1.0",
        {"o": dace.Memlet("a[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    out = cupy.zeros(16)

    with tile_backend(dialect):
        sdfg.compile()(a=out, N=9, M=12, K=7)

    assert np.array_equal(out.get(), np.arange(16) < 7)


@dace.program
def doubling_until_large(a: dace.float64[N], out: dace.float64[N]):
    for i in dace.map[0:N]:
        x = a[i]
        while x < 100.0:
            x = x * 2.0
        out[i] = x


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_while_loop_in_a_kernel_is_a_while_with_its_test(dialect: str):
    """A tile DSL has no ``break``, so the test of a loop without a jump is the test of the ``while``."""
    import cupy

    a = np.array([1.0, 3.0, 99.0, 150.0, 0.5, 7.0, 64.0, 2.0])
    out = cupy.zeros(8)
    sdfg = vectorized_gpu_sdfg(doubling_until_large, tile_programs=True)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(a=cupy.asarray(a), out=out, N=8)

    expected = a.copy()
    while (expected < 100.0).any():
        expected = np.where(expected < 100.0, expected * 2.0, expected)
    assert np.array_equal(out.get(), expected)
    assert "while True" not in kernel_source(compiled)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_kernel_takes_a_scalar_an_earlier_state_computed_by_value(dialect: str):
    """The scalar is read from an access node inside the kernel scope that nothing in the kernel writes."""
    import cupy

    sdfg = dace.SDFG("host_scalar_in_kernel")
    sdfg.add_array("a", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("alpha", dace.float64, transient=True, storage=dace.StorageType.Register)
    first = sdfg.add_state()
    produce = first.add_tasklet("produce", {}, {"o"}, "o = 3.0")
    first.add_edge(produce, "o", first.add_access("alpha"), None, dace.Memlet("alpha[0]"))
    state = sdfg.add_state_after(first)
    entry, exit_node = state.add_map("scale", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("scale", {"x", "s"}, {"o"}, "o = x * s")
    state.add_memlet_path(state.add_access("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    alpha = state.add_access("alpha")
    state.add_nedge(entry, alpha, dace.Memlet())
    state.add_edge(alpha, None, tasklet, "s", dace.Memlet("alpha[0]"))
    state.add_memlet_path(tasklet, exit_node, state.add_access("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    a = np.arange(8.0)
    out = cupy.zeros(8)

    with tile_backend(dialect):
        sdfg.compile()(a=cupy.asarray(a), out=out)

    assert np.array_equal(out.get(), 3.0 * a)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_loop_bounded_by_the_tiled_param_runs_one_program_per_iteration(dialect: str):
    """``j < i`` gives each lane its own trip count, so the map keeps no tile node and each program runs one row."""
    import cupy

    sdfg = vectorized_gpu_sdfg(triangular_rows, tile_programs=True)
    assert not any(isinstance(node, TileOp) for node, parent in sdfg.all_nodes_recursive())

    a = np.random.default_rng(10).random((12, 12))
    device_out = cupy.zeros(12)
    with tile_backend(dialect):
        sdfg.compile()(A=cupy.asarray(a), out=device_out, N=12, M=12)

    assert np.allclose(device_out.get(), np.tril(a.T, -1).sum(axis=1))


@dace.program
def histogram(src: dace.float64[N], ip: dace.int64[N], bins: dace.float64[M]):
    for i in dace.map[0:N]:
        bins[ip[i]] += src[i]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_scatter_add_adds_every_lane_atomically(dialect: str):
    """Lanes and programs whose indices repeat add into one bin, so the scatter adds atomically."""
    import cupy

    rng = np.random.default_rng(9)
    src, ip, bins = rng.random(1000), rng.integers(0, 17, 1000), cupy.zeros(17)
    expected = np.zeros(17)
    np.add.at(expected, ip, src)

    with tile_backend(dialect):
        compiled = vectorized_gpu_sdfg(histogram, tile_programs=True).compile()
        compiled(src=cupy.asarray(src), ip=cupy.asarray(ip), bins=bins, N=1000, M=17)

    assert np.allclose(bins.get(), expected)
    assert_spelled(compiled, "scatter_add", dialect)


def test_a_scatter_combined_by_a_max_leaves_the_map_untiled():
    """Only a sum has an atomic tile store; a scatter by any other reduction stays scalar."""
    sdfg = histogram.to_sdfg(simplify=True)
    for edge, _ in sdfg.all_edges_recursive():
        if isinstance(edge.data, dace.Memlet) and edge.data.wcr is not None:
            edge.data.wcr = "lambda x, y: max(x, y)"
    offload_to_gpu(sdfg)
    with pytest.warns(UserWarning, match=r"leaving map.*loose WCR.*max|tiled nothing") as record:
        VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})

    assert any("leaving map" in str(w.message) and "loose WCR" in str(w.message) for w in record)
    assert any("tiled nothing" in str(w.message) for w in record)
    assert len(record) == 2

    assert not any(isinstance(node, TileOp) for node, parent in sdfg.all_nodes_recursive())


@dace.program
def compact_positive(src: dace.float64[N], weight: dace.float64[N], packed: dace.float64[N], count: dace.int64[1]):
    n = 0
    for i in range(N):
        if src[i] > 0.0:
            packed[n] = src[i] * weight[i]
            n = n + 1
    count[0] = n


@dace.program
def guarded_gather(a: dace.float64[N], idx: dace.int64[N], out: dace.float64[N]):
    for i in dace.map[0:N]:
        if idx[i] >= 0:
            out[i] = a[idx[i]]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_compaction_stores_only_the_lanes_its_guard_keeps(dialect: str):
    """The guard keeps ``packed[rank[i]]`` in range, so it stays on the store: a rejected lane, whose rank is the next
    kept lane's slot, writes nothing, and the slots past the count stay untouched. GPU offload chunks the compaction
    (one thread per block), so the guard is a branch in the write kernel; its block offsets are a ``Scan``, never a
    C++ tasklet the Python backend refuses."""
    import cupy

    rng = np.random.default_rng(10)
    src, weight = rng.random(1000) - 0.5, rng.random(1000)
    packed, count = cupy.zeros(1000), cupy.zeros(1, np.int64)
    kept = src > 0.0

    with tile_backend(dialect):
        compiled = canonical_tile_sdfg(compact_positive).compile()
        compiled(src=cupy.asarray(src), weight=cupy.asarray(weight), packed=packed, count=count, N=1000)

    assert count.get()[0] == kept.sum()
    assert np.array_equal(packed.get()[: kept.sum()], (src * weight)[kept])
    assert not packed.get()[kept.sum() :].any()


# Reproducer: the guard survived branch lowering and was refused after tiling began ("lane-varying guard over an interstate
# assignment"); the gate leaves its map scalar
def test_a_guard_a_read_needs_leaves_the_map_untiled():
    """``a[idx[i]]`` is in range only where ``idx[i] >= 0``: a mask on the store would not keep the read in range."""
    with pytest.warns(UserWarning, match=r"leaving map.*lane-varying guard|tiled nothing") as record:
        sdfg = vectorized_gpu_sdfg(guarded_gather, tile_programs=True)

    assert any("leaving map" in str(w.message) and "lane-varying guard" in str(w.message) for w in record)
    assert any("tiled nothing" in str(w.message) for w in record)
    assert len(record) == 2

    assert not any(isinstance(node, TileOp) for node, parent in sdfg.all_nodes_recursive())


@dace.program
def float32_scaled(x: dace.float32[N], factor: dace.float32, y: dace.float32[N]):
    for i in dace.map[0:N]:
        y[i] = factor * x[i]


def test_a_triton_launch_converts_a_numpy_float32_scalar_to_a_python_number():
    import cupy

    sdfg = canonical_tile_sdfg(float32_scaled)
    x = np.random.default_rng(18).random(1000, dtype=np.float32)
    y = cupy.zeros(1000, dtype=np.float32)
    with tile_backend("triton"):
        compiled = sdfg.compile()
        compiled(x=cupy.asarray(x), factor=np.float32(2.5), y=y, N=1000)

    np.testing.assert_array_equal(y.get(), np.float32(2.5) * x)
    assert "triton_scalar(factor[0])" in kernel_source(compiled)


@dace.program
def shifted_by_a_cast_constant(x: dace.int8[N], y: dace.int8[N]):
    for i in dace.map[0:N]:
        y[i] = x[i] >> dace.int8(1)


# Reproducer: Comet's widened right-shift tasklet stayed scalar and left its GPU map un-tiled.
def test_a_right_shift_by_a_typed_constant_runs_as_a_triton_tile():
    import cupy

    sdfg = canonical_tile_sdfg(shifted_by_a_cast_constant)
    x = np.arange(-500, 500, dtype=np.int16).astype(np.int8)
    y = cupy.zeros(1000, dtype=cupy.int8)
    with tile_backend("triton"):
        compiled = sdfg.compile()
        compiled(x=cupy.asarray(x), y=y, N=1000)

    np.testing.assert_array_equal(y.get(), np.right_shift(x, np.int8(1)))
    assert "x_tile >> (1)" in kernel_source(compiled)
    assert any(isinstance(node, TileBinop) and node.op == ">>" for node, parent in sdfg.all_nodes_recursive())


def test_symbol_casts_use_each_dialect_type_spelling():
    from dace.codegen.python.dialects import cutile, tilelang, triton
    from dace.codegen.python.kernel import scalar
    from dace.codegen.targets.cuda_tile import CudaTileCpp

    backends = (
        (triton.Triton(), "tl.cast(2.0, tl.float32)", "tl.cast(1, tl.float64)", "tl.cast(0, tl.int64)"),
        (cutile.CuTile(), "ct.astype(2.0, ct.float32)", "ct.astype(1, ct.float64)", "ct.astype(0, ct.int64)"),
        (tilelang.TileLang(), "T.cast(2.0, 'float32')", "T.cast(1, 'float64')", "T.cast(0, 'int64')"),
        (
            CudaTileCpp(),
            "dace_tile.cast[float](2.0)",
            "dace_tile.cast[double](1)",
            "dace_tile.cast[std.int64_t](0)",
        ),
    )
    for dialect, float32_cast, float64_cast, int64_cast in backends:
        value = scalar("dace.float32(2.0) * (x + dace.float64(1))", dialect)
        integer = scalar("int64_t(0)", dialect)

        assert "dace.float32" not in value and "dace.float64" not in value
        assert float32_cast in value and float64_cast in value
        assert integer == int64_cast


# Reproducer: BOUT's surviving Python tasklets referenced the dace module inside Triton kernels.
def test_a_python_tasklet_inside_a_tile_kernel_uses_triton_casts():
    import cupy

    from dace.libraries.tileops import TileGather, TileScatter

    sdfg = dace.SDFG("tasklet_dtype_casts")
    sdfg.add_array("y", [16], dace.float32, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("scale", [1], dace.float32, storage=dace.StorageType.Register)
    sdfg.add_transient("tile", [4], dace.float32, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("blocks", {"i": "0:16:4"}, schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet(
        "casts", {}, {"_out"}, "_out = dace.float32(2.0) * dace.float32(3.0)", language=dace.Language.Python
    )
    scale, tile = state.add_access("scale"), state.add_access("tile")
    state.add_edge(entry, None, tasklet, None, dace.Memlet())
    state.add_edge(tasklet, "_out", scale, None, dace.Memlet("scale[0]"))
    gather = TileGather("splat", widths=(4,), src_kind="Scalar")
    scatter = TileScatter("store", widths=(4,))
    for node in (gather, scatter):
        node.group = TileGroup.BLOCK
        state.add_node(node)
    state.add_edge(scale, None, gather, "_src", dace.Memlet("scale[0]"))
    state.add_edge(gather, "_dst", tile, None, dace.Memlet("tile[0:4]"))
    state.add_edge(tile, None, scatter, "_src", dace.Memlet("tile[0:4]"))
    state.add_memlet_path(scatter, exit_, state.add_access("y"), src_conn="_dst", memlet=dace.Memlet("y[i:i+4]"))

    y = cupy.zeros(16, dtype=cupy.float32)
    with tile_backend("triton"):
        compiled = sdfg.compile()
        compiled(y=y)

    np.testing.assert_array_equal(y.get(), np.full(16, 6, dtype=np.float32))
    source = kernel_source(compiled)
    assert "tl.cast(2.0, tl.float32) * tl.cast(3.0, tl.float32)" in source
    assert "dace.float32" not in source
    assert any(isinstance(node, dace.nodes.Tasklet) for node, parent in compiled.sdfg.all_nodes_recursive())


def test_a_cpp_cast_of_a_literal_in_a_tile_node_is_no_python_name():
    from dace.codegen.python.dialects import triton
    from dace.codegen.python.kernel import scalar

    # The C++ spelling becomes the dialect cast of the same type, not a call of an undefined name
    assert scalar("int64_t(0)", triton.Triton()) == "tl.cast(0, tl.int64)"
    assert scalar("dace::int64(0)", triton.Triton()) == "tl.cast(0, tl.int64)"
    # Every C int and float spelling is a cast of its type
    assert scalar("int(N)", triton.Triton()) == "tl.cast(N, tl.int32)"
    assert scalar("long(N)", triton.Triton()) == "tl.cast(N, tl.int64)"
    assert scalar("unsigned(N)", triton.Triton()) == "tl.cast(N, tl.uint32)"
    assert scalar("double(N)", triton.Triton()) == "tl.cast(N, tl.float64)"
    assert scalar("dace::float32(N)", triton.Triton()) == "tl.cast(N, tl.float32)"


@dace.program
def scalar_guarded(x: dace.float64[1], a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        if a[i] > b[i]:
            c[i] = a[i] * 2.0
        else:
            if x[0] > 0.0:
                c[i] = a[i] + 1.0
            else:
                c[i] = c[i] + b[i]


@dace.program
def row_guarded(cond: dace.float64[N], src: dace.float64[N, N], a: dace.float64[N, N]):
    for i in range(N):
        if cond[i] > 0.0:
            for j in range(N):
                a[i, j] = src[i, j] * 2.0


def two_dim_tile_sdfg(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4, 4), tile_programs=True)).apply_pass(sdfg, {})
    return sdfg


@dace.program
def modular_gather_both_dims(x: dace.float64[8, 8], y: dace.float64[8, 8]):
    for i, j in dace.map[0:8, 0:8]:
        y[i, j] = x[i % 3, j % 3]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_two_dim_expression_gather_reaches_every_dialect_as_tile_iotas(dialect: str):
    import cupy

    sdfg = two_dim_tile_sdfg(modular_gather_both_dims)
    iotas = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, tileops.TileIota)]

    assert len(iotas) == 2
    assert all(n.group is TileGroup.BLOCK for n in iotas)
    assert not any(
        isinstance(n, dace.nodes.Tasklet)
        and n.language is dace.Language.CPP
        and n.label.startswith(LANE_ID_MATERIALISER_PREFIX)
        for n, _ in sdfg.all_nodes_recursive()
    )

    x = np.random.default_rng(17).random((8, 8))
    y = cupy.zeros((8, 8))
    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(x=cupy.asarray(x), y=y)

    indices = np.arange(8) % 3
    np.testing.assert_array_equal(y.get(), x[indices[:, None], indices[None, :]])
    assert "tile_py_mod(" in kernel_source(compiled)


@dace.program
def signed_index_gather(x: dace.float64[8, 8], y: dace.float64[8, 8]):
    for i, j in dace.map[0:8, 0:8]:
        y[i, j] = x[(i - 4) % 3, (j - 4) // 3 + 2]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_floored_index_helpers_round_negative_operands_down(dialect: str):
    """Reproducer for the integer helpers written once for every dialect: ``(i - 4) % 3`` and ``(j - 4) // 3`` take
    negative left operands, which a truncating ``%`` or ``//`` gets wrong."""
    import cupy

    sdfg = two_dim_tile_sdfg(signed_index_gather)
    x = np.random.default_rng(19).random((8, 8))
    y = cupy.zeros((8, 8))
    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(x=cupy.asarray(x), y=y)

    rows = (np.arange(8) - 4) % 3
    cols = (np.arange(8) - 4) // 3 + 2
    np.testing.assert_array_equal(y.get(), x[rows[:, None], cols[None, :]])


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_scalar_condition_reaches_every_lane_through_a_tile_node(dialect: str):
    """``x[0] > 0`` holds for every lane; a tile node splats it, which every dialect writes, not a C++ lane loop."""
    import cupy

    sdfg = canonical_tile_sdfg(scalar_guarded)
    rng = np.random.default_rng(11)
    a, b, c = rng.random(1000), rng.random(1000), rng.random(1000)
    device = cupy.asarray(c)

    with tile_backend(dialect):
        sdfg.compile()(x=cupy.asarray([1.0]), a=cupy.asarray(a), b=cupy.asarray(b), c=device, N=1000)

    assert not any(
        isinstance(n, dace.nodes.Tasklet) and n.language is dace.Language.CPP for n, _ in sdfg.all_nodes_recursive()
    )
    assert np.array_equal(device.get(), np.where(a > b, a * 2.0, a + 1.0))


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_row_value_reaches_every_column_of_a_two_dim_tile(dialect: str):
    """``cond[i]`` steps along the rows of a 4 x 512 tile and repeats along its columns."""
    import cupy

    rng = np.random.default_rng(12)
    cond, src = rng.random(600) - 0.5, rng.random((600, 600))
    a = cupy.zeros((600, 600))

    with tile_backend(dialect):
        two_dim_tile_sdfg(row_guarded).compile()(cond=cupy.asarray(cond), src=cupy.asarray(src), a=a, N=600)

    assert np.array_equal(a.get(), np.where(cond[:, None] > 0.0, src * 2.0, 0.0))


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_two_dim_tile_kernel_masks_an_extent_its_tiles_do_not_divide(dialect: str):
    """A 4-wide tile program peels a masked row remainder instead of assuming that N is divisible by four."""
    import cupy

    sdfg = two_dim_tile_sdfg(row_guarded)
    a = cupy.zeros((601, 601))
    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(cond=cupy.ones(601), src=cupy.ones((601, 601)), a=a, N=601)

    np.testing.assert_array_equal(a.get(), 2 * np.ones((601, 601)))


@pytest.mark.parametrize(
    ("assume_even", "remainder"),
    [
        (True, RemainderStrategy.MASKED_TAIL),
        (False, RemainderStrategy.SCALAR_POSTAMBLE),
    ],
    ids=["explicit_even", "scalar_postamble"],
)
def test_a_two_dim_tile_without_masked_remainder_still_rejects_a_non_divisible_extent(
    assume_even: bool, remainder: RemainderStrategy
):
    """An even request or unsupported scalar postamble keeps the host guard, not an unlowerable scalar kernel."""
    import cupy

    sdfg = row_guarded.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    config = VectorizeConfig(widths=(4, 4), tile_programs=True, assume_even=assume_even, remainder_strategy=remainder)
    VectorizeGPUMultiDim(config).apply_pass(sdfg, {})
    a = cupy.zeros((601, 601))
    with tile_backend("triton"):
        compiled = sdfg.compile()
        with pytest.raises(RuntimeError, match="an assumption of the program does not hold"):
            compiled(cond=cupy.ones(601), src=cupy.ones((601, 601)), a=a, N=601)


S, E = dace.symbol("S"), dace.symbol("E")


@dace.program
def segment_sums(row_ptr: dace.int64[S + 1], val: dace.float64[E], w: dace.float64[E], out: dace.float64[S]):
    for s in range(S):
        acc = 0.0
        for e in range(row_ptr[s], row_ptr[s + 1]):
            acc = acc + val[e] * w[e]
        out[s] = acc


def segment_sums_sdfg(tile_programs: bool) -> dace.SDFG:
    sdfg = segment_sums.to_sdfg(simplify=True)
    canonicalize(nonnegative(sdfg, ["S", "E"]), target="gpu")
    offload_to_gpu(sdfg, tile_programs=tile_programs)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=tile_programs)).apply_pass(sdfg, {})
    return sdfg


@pytest.mark.parametrize(
    "dialect",
    [
        DIALECTS[0],
        pytest.param(
            "cutile",
            marks=[
                pytest.mark.cutile,
                # A loaded bound is int64 and a literal one int32; cuTile's ``for`` takes one type for all three
                pytest.mark.xfail(reason="cuTile loop bounds of two integer types", strict=True),
            ],
        ),
        DIALECTS[2],
    ],
)
def test_a_reduction_nested_in_a_kernel_folds_its_tiles_into_the_accumulator(dialect: str):
    """Each program sums a segment of its own extent: every tile adds its ``sum`` into the carried ``acc``."""
    import cupy

    row_ptr = np.array([0, 3, 3, 1203, 2000])
    val, w = np.random.default_rng(13).random((2, 2000))
    out = cupy.zeros(4)

    with tile_backend(dialect):
        compiled = segment_sums_sdfg(tile_programs=True).compile()
        compiled(row_ptr=cupy.asarray(row_ptr), val=cupy.asarray(val), w=cupy.asarray(w), out=out, S=4, E=2000)

    assert np.allclose(out.get(), [(val * w)[b:e].sum() for b, e in zip(row_ptr[:-1], row_ptr[1:])])
    assert not any(isinstance(n, Reduce) for n, _ in compiled.sdfg.all_nodes_recursive())


def test_a_thread_lowered_kernel_keeps_the_nested_reduction_a_reduce_node():
    """Without tile programs the nested reduction is still lifted to a buffer and a ``Reduce``."""
    sdfg = segment_sums_sdfg(tile_programs=False)

    assert any(isinstance(n, Reduce) for n, _ in sdfg.all_nodes_recursive())


def mixed_serial_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("mixed_serial")
    for name, shape in (("A", [16]), ("B", [16]), ("x", [16]), ("S", [1])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet(
        "body",
        {"a": None, "v": None},
        {"o1": None, "o2": None, "o3": None},
        "o1 = a + 1.0\no2 = a * 2.0\no3 = v",
    )
    entry, exit_node = state.add_map("body_map", {"i": "0:16"}, schedule=dace.ScheduleType.GPU_Device)
    a_read, x_read = state.add_read("A"), state.add_read("x")
    a_write, b_write, s_write = state.add_write("A"), state.add_write("B"), state.add_write("S")
    state.add_memlet_path(a_read, entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(x_read, entry, tasklet, dst_conn="v", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(tasklet, exit_node, a_write, src_conn="o1", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, exit_node, b_write, src_conn="o2", memlet=dace.Memlet("B[i]"))
    state.add_memlet_path(
        tasklet, exit_node, s_write, src_conn="o3", memlet=dace.Memlet("S[0]", wcr="lambda a, b: a + b")
    )
    return sdfg


def register_broadcast_check_sdfg() -> dace.SDFG:
    from dace.libraries.tileops import TileGather, TileScatter  # Avoid import loop

    sdfg = dace.SDFG("register_tile_broadcast_check")
    sdfg.add_array("y", [16], dace.float32, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("src", [4], dace.float32, storage=dace.StorageType.Register)
    sdfg.add_transient("dst", [4], dace.float32, storage=dace.StorageType.Register)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("blocks", {"i": "0:16:4"}, schedule=dace.ScheduleType.GPU_Device)
    src, dst = state.add_access("src"), state.add_access("dst")
    fill = TileGather("fill", widths=(4,), src_kind="Symbol", src_expr="3.0")
    reuse = TileGather("reuse", widths=(4,), src_kind="Scalar")
    store = TileScatter("store", widths=(4,))
    for node in (fill, reuse, store):
        node.group = TileGroup.BLOCK
        state.add_node(node)
    state.add_edge(fill, "_dst", src, None, dace.Memlet("src[0:4]"))
    state.add_edge(src, None, reuse, "_src", dace.Memlet("src[0:4]"))
    state.add_edge(reuse, "_dst", dst, None, dace.Memlet("dst[0:4]"))
    state.add_edge(dst, None, store, "_src", dace.Memlet("dst[0:4]"))
    state.add_edge(entry, None, fill, None, dace.Memlet())
    state.add_memlet_path(store, exit_node, state.add_access("y"), src_conn="_dst", memlet=dace.Memlet("y[i:i+4]"))
    return sdfg


def test_a_rewritten_kernel_in_other_dialects_ignores_serial_without_a_barrier():
    from dace.codegen.python.dialects import cutile, tilelang  # Avoid import loop

    plain = cutile.CuTile().launch("k", ["g"], ["a"], ["s"], serial=False)
    assert cutile.CuTile().launch("k", ["g"], ["a"], ["s"], serial=True) == plain
    assert tilelang.TileLang().launch("k", ["g"], ["a"], ["s"], serial=True) == tilelang.TileLang().launch(
        "k", ["g"], ["a"], ["s"], serial=False
    )
    assert cutile.CuTile().stored_array("    tl.store(A + x)") is None
    assert tilelang.TileLang().stored_array("    tl.store(A + x)") is None
    assert cutile.CuTile().barrier == "" and tilelang.TileLang().barrier == ""
    for dialect in ("cutile", "tilelang"):
        with tile_backend(dialect):
            source = mixed_serial_sdfg().generate_code()[0].clean_code
        assert "num_warps" not in source and "debug_barrier" not in source


def test_scalar_stores_use_one_lane_while_tile_stores_keep_wider_lanes():
    with tile_backend("tilelang"):
        scalar_source = mixed_serial_sdfg().generate_code()[0].clean_code
        tile_source = register_broadcast_check_sdfg().generate_code()[0].clean_code
    assert scalar_source.count("for lane in T.Parallel(1):") == 3
    scalar_lines = [line.strip() for line in scalar_source.splitlines()]
    for store in ("B[i * 1] =", "A[(i) * 1] =", "T.atomic_add(S["):
        index = next(i for i, line in enumerate(scalar_lines) if store in line)
        assert scalar_lines[index - 1] == "for lane in T.Parallel(1):"
    assert "for lane0 in T.Parallel(4):" in tile_source
    assert "for lane in T.Parallel(1):" not in tile_source
    assert "y[(i + 1 * lane0) * 1] = dst[lane0]" in tile_source


if __name__ == "__main__":
    for tile_dialect in ("triton", "cutile", "tilelang"):
        test_floored_index_helpers_round_negative_operands_down(tile_dialect)
    test_a_scalar_kernel_takes_the_minimum_into_global_memory_atomically()
    test_a_row_a_program_holds_is_copied_out_element_by_element()
    test_two_kernels_in_two_loop_bodies_take_two_names()
    test_a_kernel_inside_a_host_map_takes_the_host_map_parameter()
    test_a_register_a_sequential_map_indexes_in_a_kernel_is_one_scalar_per_element()
    test_tasklets_of_a_kernel_bind_connector_names_of_their_own()
    test_a_kernel_takes_no_array_only_an_unread_nested_connector_binds()
    # TileLang product reduction stays pytest-only (strict xfail: no product reduction)
    for dialect in ("triton", "cutile"):
        test_a_vectorized_map_with_a_ragged_tail_runs_as_one_masked_kernel(dialect)
        test_a_blocked_gemm_accumulates_a_tile_product_in_a_loop(dialect)
        test_elementwise_tiles_and_a_row_sum_store_one_element(dialect)
        test_reductions_and_scans_match_numpy(dialect)
        test_a_sum_accumulated_by_every_program_adds_atomically(dialect)
        test_two_kernels_of_one_label_stay_two_kernels(dialect)
        test_a_row_gather_over_a_two_dim_tile_reads_every_indexed_row(dialect)
        test_a_load_through_an_index_tile_reads_every_indexed_element(dialect)
        test_a_store_through_an_index_tile_writes_every_indexed_element(dialect)
        test_a_kernel_inside_a_host_loop_reads_the_loop_iterator(dialect)
        test_a_kernel_over_an_empty_map_launches_nothing(dialect)
        test_a_map_inside_a_kernel_keeps_block_tiles_when_a_program_runs_each_tile(dialect)
        test_a_kernel_reduction_keeps_block_tiles_when_a_program_runs_each_tile(dialect)
        test_an_index_a_kernel_assigns_between_states_is_read_from_its_global_array(dialect)
        test_a_scalar_index_argument_reaches_a_tile_kernel_as_a_symbol(dialect)
        test_a_lane_invariant_tile_node_stores_the_one_global_element_it_writes(dialect)
        test_a_lane_uniform_loop_runs_inside_the_tile_kernel(dialect)
        test_a_scatter_add_adds_every_lane_atomically(dialect)
        test_a_compaction_stores_only_the_lanes_its_guard_keeps(dialect)
        test_a_scalar_condition_reaches_every_lane_through_a_tile_node(dialect)
        test_a_row_value_reaches_every_column_of_a_two_dim_tile(dialect)
        test_a_two_dim_expression_gather_reaches_every_dialect_as_tile_iotas(dialect)
        test_a_two_dim_tile_kernel_masks_an_extent_its_tiles_do_not_divide(dialect)
        test_a_gpu_map_without_tile_ops_runs_one_program_per_iteration(dialect)
        test_a_kernel_takes_a_scalar_an_earlier_state_computed_by_value(dialect)
        test_a_while_loop_in_a_kernel_is_a_while_with_its_test(dialect)
        test_a_map_bounded_by_the_minimum_of_three_symbols_runs_every_iteration(dialect)
        test_a_gather_through_a_narrow_unsigned_index_tile_reads_every_indexed_element(dialect)
        test_a_literal_side_of_a_ternary_takes_the_element_type_of_the_other_side(dialect)
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(dialect, "o = abs(v)", np.abs)
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(dialect, "o = v ** 2", np.square)
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(
            dialect, "o = abs(v) ** 0.5", lambda v: np.abs(v) ** 0.5
        )
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(
            dialect, "o = v + float64(1)", lambda v: v + 1
        )
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(
            dialect, "o = max(v, 0.5, -0.5)", lambda v: np.maximum(v, 0.5)
        )
        test_a_scalar_kernel_tasklet_indexes_a_window_of_a_global_array(dialect)
        test_a_scalar_kernel_spells_a_dace_dtype_call_as_the_dialect_cast(dialect)
        test_a_masked_write_in_a_scalar_kernel_leaves_the_other_elements(dialect)
        test_a_loop_bounded_by_the_tiled_param_runs_one_program_per_iteration(dialect)
    # Ordinary TileLang direct cases: every shared-loop test except the product-reduction xfail above
    for dialect in ("tilelang",):
        test_a_vectorized_map_with_a_ragged_tail_runs_as_one_masked_kernel(dialect)
        test_a_blocked_gemm_accumulates_a_tile_product_in_a_loop(dialect)
        test_elementwise_tiles_and_a_row_sum_store_one_element(dialect)
        test_a_sum_accumulated_by_every_program_adds_atomically(dialect)
        test_two_kernels_of_one_label_stay_two_kernels(dialect)
        test_a_row_gather_over_a_two_dim_tile_reads_every_indexed_row(dialect)
        test_a_load_through_an_index_tile_reads_every_indexed_element(dialect)
        test_a_store_through_an_index_tile_writes_every_indexed_element(dialect)
        test_a_kernel_inside_a_host_loop_reads_the_loop_iterator(dialect)
        test_a_kernel_over_an_empty_map_launches_nothing(dialect)
        test_a_map_inside_a_kernel_keeps_block_tiles_when_a_program_runs_each_tile(dialect)
        test_a_kernel_reduction_keeps_block_tiles_when_a_program_runs_each_tile(dialect)
        test_an_index_a_kernel_assigns_between_states_is_read_from_its_global_array(dialect)
        test_a_scalar_index_argument_reaches_a_tile_kernel_as_a_symbol(dialect)
        test_a_lane_invariant_tile_node_stores_the_one_global_element_it_writes(dialect)
        test_a_lane_uniform_loop_runs_inside_the_tile_kernel(dialect)
        test_a_scatter_add_adds_every_lane_atomically(dialect)
        test_a_compaction_stores_only_the_lanes_its_guard_keeps(dialect)
        test_a_scalar_condition_reaches_every_lane_through_a_tile_node(dialect)
        test_a_row_value_reaches_every_column_of_a_two_dim_tile(dialect)
        test_a_two_dim_expression_gather_reaches_every_dialect_as_tile_iotas(dialect)
        test_a_two_dim_tile_kernel_masks_an_extent_its_tiles_do_not_divide(dialect)
        test_a_gpu_map_without_tile_ops_runs_one_program_per_iteration(dialect)
        test_a_kernel_takes_a_scalar_an_earlier_state_computed_by_value(dialect)
        test_a_while_loop_in_a_kernel_is_a_while_with_its_test(dialect)
        test_a_map_bounded_by_the_minimum_of_three_symbols_runs_every_iteration(dialect)
        test_a_gather_through_a_narrow_unsigned_index_tile_reads_every_indexed_element(dialect)
        test_a_literal_side_of_a_ternary_takes_the_element_type_of_the_other_side(dialect)
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(dialect, "o = abs(v)", np.abs)
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(dialect, "o = v ** 2", np.square)
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(
            dialect, "o = abs(v) ** 0.5", lambda v: np.abs(v) ** 0.5
        )
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(
            dialect, "o = v + float64(1)", lambda v: v + 1
        )
        test_a_scalar_kernel_tasklet_spells_python_builtins_as_dialect_calls(
            dialect, "o = max(v, 0.5, -0.5)", lambda v: np.maximum(v, 0.5)
        )
        test_a_scalar_kernel_tasklet_indexes_a_window_of_a_global_array(dialect)
        test_a_scalar_kernel_spells_a_dace_dtype_call_as_the_dialect_cast(dialect)
        test_a_masked_write_in_a_scalar_kernel_leaves_the_other_elements(dialect)
        test_a_loop_bounded_by_the_tiled_param_runs_one_program_per_iteration(dialect)
    test_a_triton_launch_converts_a_numpy_float32_scalar_to_a_python_number()
    test_a_right_shift_by_a_typed_constant_runs_as_a_triton_tile()
    test_symbol_casts_use_each_dialect_type_spelling()
    test_a_cpp_cast_of_a_literal_in_a_tile_node_is_no_python_name()
    test_a_python_tasklet_inside_a_tile_kernel_uses_triton_casts()
    test_a_scalar_gather_of_an_existing_register_tile_reuses_the_tile()
    test_a_tile_node_writing_a_tile_into_one_global_element_is_refused()
    test_a_nested_warp_tile_is_refused_before_python_tile_kernel_selection()
    test_a_scatter_combined_by_a_max_leaves_the_map_untiled()
    test_a_guard_a_read_needs_leaves_the_map_untiled()
    test_a_tile_program_gather_seeds_no_per_lane_index_symbols()
    test_a_two_dim_tile_without_masked_remainder_still_rejects_a_non_divisible_extent(
        True, RemainderStrategy.MASKED_TAIL
    )
    test_a_two_dim_tile_without_masked_remainder_still_rejects_a_non_divisible_extent(
        False, RemainderStrategy.SCALAR_POSTAMBLE
    )
    test_a_reduction_nested_in_a_kernel_folds_its_tiles_into_the_accumulator("triton")
    test_a_reduction_nested_in_a_kernel_folds_its_tiles_into_the_accumulator("tilelang")
    # cuTile loop bounds of two integer types stays pytest-only (strict xfail)
    test_a_thread_lowered_kernel_keeps_the_nested_reduction_a_reduce_node()
    test_a_rewritten_kernel_in_other_dialects_ignores_serial_without_a_barrier()
    test_scalar_stores_use_one_lane_while_tile_stores_keep_wider_lanes()
