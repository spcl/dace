# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducers for Triton backend failures of the SC A100 Triton tournament: each program was refused or miscompiled
by the tile pipeline, and runs as NumPy does."""

import contextlib
import types
from collections.abc import Iterator

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace import graphlib as nx
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.tile,
    pytest.mark.triton,
    # Triton's own code generator builds an ast.AnnAssign Python 3.14 deprecates; not this backend's code
    pytest.mark.filterwarnings("ignore:AnnAssign.__init__ missing:DeprecationWarning"),
]

B, H, N, NNZ, NPT, R, W = (dace.symbol(name) for name in ["B", "H", "N", "NNZ", "NPT", "R", "W"])


@contextlib.contextmanager
def triton_backend() -> Iterator[None]:
    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="triton"),
    ):
        yield


def tile_program_sdfg(program, positive: tuple[str, ...] = ()) -> dace.SDFG:
    """``program`` as the tournament builds it: canonical, on the GPU, vectorized into tile programs."""
    sdfg = program.to_sdfg(simplify=True)
    for name in positive:
        sdfg.add_premise(name, P.POSITIVE)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    return sdfg


@dace.program
def index_where_positive(a: dace.float64[N], out: dace.int32[N]):
    for i in dace.map[0:N]:
        if a[i] > 0.0:
            out[i] = i
        else:
            out[i] = -1


def test_a_lane_index_stored_into_a_narrower_result_is_cast_by_its_tile():
    import cupy

    a = np.random.default_rng(1).standard_normal(1000)
    out = cupy.zeros(1000, np.int32)

    with triton_backend():
        tile_program_sdfg(index_where_positive).compile()(a=cupy.asarray(a), out=out, N=1000)

    assert np.array_equal(out.get(), np.where(a > 0.0, np.arange(1000), -1))


@dace.program
def binned_means(data: dace.float64[N], radius: dace.float64[N], res: dace.float64[NPT]):
    rmax = radius.max()
    scaled = np.floor(radius * NPT / rmax).astype(np.int64)
    bin_id = np.clip(scaled, -1, NPT)
    valid = (bin_id >= 0) & (bin_id < NPT)
    slot = np.where(valid, bin_id, 0)
    values = np.where(valid, data, 0.0)
    hits = np.where(valid, 1.0, 0.0)
    sums = np.zeros(NPT, dtype=data.dtype)
    counts = np.zeros(NPT, dtype=data.dtype)
    for i in range(slot.shape[0]):
        sums[slot[i]] = sums[slot[i]] + values[i]
    for i in range(slot.shape[0]):
        counts[slot[i]] = counts[slot[i]] + hits[i]
    res[:] = sums / counts


def test_a_map_whose_nested_body_stops_being_tileable_keeps_no_tile_main_mark():
    """A binning loop writes ``sums[slot]`` through a symbol of its nested body: the split admits the map, and nesting
    the body makes the shared gate refuse it, so the stride pass meets a ``__tile_main`` map it will not stride."""
    sdfg = tile_program_sdfg(binned_means)

    assert not [
        node.map.label
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry)
        and node.map.label.endswith("__tile_main")
        and node.map.range[-1][2] == 1
    ]


@dace.program
def edge_padded_conv(
    in_grid: dace.float64[N, N], out_grid: dace.float64[N, N], w_box: dace.float64[2 * R + 1, 2 * R + 1]
):
    padded = np.empty((N + 2 * R, N + 2 * R), dtype=in_grid.dtype)
    padded[R : R + N, R : R + N] = in_grid
    for k in range(R):
        padded[R : R + N, k] = in_grid[:, 0]
        padded[R : R + N, R + N + k] = in_grid[:, N - 1]
    for k in range(R):
        padded[k, :] = padded[R, :]
        padded[R + N + k, :] = padded[R + N - 1, :]
    for i in range(N):
        for j in range(N):
            acc = 0.0
            for di in range(2 * R + 1):
                for dj in range(2 * R + 1):
                    acc = acc + w_box[di, dj] * padded[i + di, j + dj]
            out_grid[i, j] = acc


def border_row_copy() -> dace.SDFG:
    """``padded[0, i] = padded[R, i]`` as a kernel whose body is the access node of ``padded`` alone. The offload moves
    the loop over the border rows of ``edge_padded_conv`` into that kernel, so the program no longer ends with it."""
    sdfg = dace.SDFG("border_row_copy_of_padded")
    for name in ("N", "R"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("padded", [N + 2 * R, N], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("border", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    row = state.add_access("padded")
    state.add_memlet_path(state.add_read("padded"), entry, row, memlet=dace.Memlet("padded[R, i] -> [0, i]"))
    state.add_memlet_path(row, exit_node, state.add_write("padded"), memlet=dace.Memlet("padded[0, i]"))
    sdfg.validate()
    return sdfg


def test_a_map_body_of_one_pass_through_array_is_not_nested():
    """The border rows of the padded array are copied by a map whose body is the access node of ``padded`` alone;
    nesting it left an isolated access node, which staging refuses."""
    from dace.transformation.passes.analysis.map_scope import map_body_nodes

    sdfg = border_row_copy()
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    bare = []
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, dace.nodes.MapEntry):
            continue
        body = [b for b in map_body_nodes(state, node) if not isinstance(b, (dace.nodes.MapEntry, dace.nodes.MapExit))]
        if len(body) == 1 and isinstance(body[0], dace.nodes.AccessNode) and body[0].data == "padded":
            bare.append(node.map.label)
    assert bare, "border-row copy map left as bare `padded` access node"


def test_a_map_copying_a_column_per_iteration_stays_scalar():
    """``padded[R:R+N, k] = in_grid[:, 0]`` in a map over ``k`` copies a column each iteration: widened as one element
    a lane, its target grew to a box the source column does not fill, and the kernel moved all of ``in_grid`` into
    one register tile."""
    import cupy

    n, r = 40, 2
    rng = np.random.default_rng(3)
    in_grid, w_box = rng.standard_normal((n, n)), rng.standard_normal((2 * r + 1, 2 * r + 1))
    out_grid = cupy.zeros((n, n))

    with triton_backend():
        sdfg = tile_program_sdfg(edge_padded_conv, positive=("N", "R"))
        sdfg.compile()(in_grid=cupy.asarray(in_grid), out_grid=out_grid, w_box=cupy.asarray(w_box), N=n, R=r)

    padded = np.pad(in_grid, r, mode="edge")
    expected = np.zeros((n, n))
    for di in range(2 * r + 1):
        for dj in range(2 * r + 1):
            expected += w_box[di, dj] * padded[di : di + n, dj : dj + n]
    assert np.allclose(out_grid.get(), expected)


@dace.program
def bisect_rows(grid: dace.float64[NPT], x: dace.float64[N], out: dace.int64[N]):
    for i in dace.map[0:N]:
        lo = 0
        hi = NPT - 1
        for t in range(20):
            mid = (lo + hi) // 2
            if grid[mid] > x[i]:
                hi = mid
            else:
                lo = mid
        out[i] = lo


def test_a_floored_midpoint_index_calls_the_dialect_floor():
    """xsbench's bisection loads ``grid[(lo + hi) // 2]``: the untiled kernel spelled the index with DaCe's printed
    ``__int_floor``, which no kernel defines."""
    import cupy

    grid = np.sort(np.random.default_rng(0).random(64))
    x = np.random.default_rng(1).random(100)
    out = cupy.zeros(100, np.int64)
    sdfg = bisect_rows.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)

    with triton_backend():
        sdfg.compile()(grid=cupy.asarray(grid), x=cupy.asarray(x), out=out, N=100, NPT=64)

    assert np.array_equal(out.get(), np.clip(np.searchsorted(grid, x, side="right") - 1, 0, 62))


# Reproducer: ``hi = (lo + hi) // 2`` reached the Triton kernel as ``PyFloor(lo + hi, 2)`` ("PyFloor is not defined")
def test_a_floor_division_in_a_tasklet_is_spelled_by_the_dialect():
    sdfg = bisect_rows.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)

    with triton_backend():
        source = sdfg.generate_code()[0].clean_code

    assert "PyFloor" not in source and "tile_py_floor(lo + hi, 2)" in source


@dace.program
def fill_infinite(a: dace.float64[N], out: dace.float64[N]):
    for i in range(N):
        out[i] = np.inf
    for i in range(N):
        if a[i] > 0.0:
            out[i] = a[i]


@pytest.mark.parametrize("tiled", [False, True])
def test_an_infinite_store_spells_infinity_as_a_literal(tiled: bool):
    """distribution_search stores ``inf`` into its error arrays: the kernel named the prelude's global ``inf``, which
    a Triton kernel cannot read."""
    import cupy

    a = np.random.default_rng(4).standard_normal(300)
    out = cupy.zeros(300)
    sdfg = fill_infinite.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    if tiled:
        VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})

    with triton_backend():
        sdfg.compile()(a=cupy.asarray(a), out=out, N=300)

    assert np.array_equal(out.get(), np.where(a > 0.0, a, np.inf))


@dace.program
def floor_and_ceil(a: dace.float64[N], out: dace.float64[N]):
    for i in range(N):
        out[i] = np.floor(a[i]) + np.ceil(a[i])


@pytest.mark.parametrize("tiled", [False, True])
def test_a_floor_of_a_value_calls_the_dialect_floor(tiled: bool):
    """cp2k_grid_integrate floors a grid coordinate: the kernel called the prelude's ``floor``, which a Triton
    kernel cannot read."""
    import cupy

    a = np.random.default_rng(5).standard_normal(300) * 10.0
    out = cupy.zeros(300)
    sdfg = floor_and_ceil.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    if tiled:
        VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})

    with triton_backend():
        sdfg.compile()(a=cupy.asarray(a), out=out, N=300)

    assert np.array_equal(out.get(), np.floor(a) + np.ceil(a))


@dace.program
def repeated_sums(r: dace.float64[R], a: dace.float64[N], out: dace.float64[R, N]):
    for t in range(R):
        span = int(r[t])
        for i in dace.map[0:N]:
            acc = 0.0
            for j in range(2 * span + 1):
                acc = acc + a[i]
            out[t, i] = acc


def test_a_loop_bound_from_a_host_scalar_loads_it_in_the_kernel():
    """cp2k_grid_integrate bounds a kernel loop by ``2 * span1``, a host scalar the kernel reaches as a one-element
    array: the bound multiplied the pointer."""
    import cupy

    r = np.array([1.5, 3.2, 0.1])
    a = np.random.default_rng(6).random(10)
    out = cupy.zeros((3, 10))
    sdfg = repeated_sums.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)

    with triton_backend():
        sdfg.compile()(r=cupy.asarray(r), a=cupy.asarray(a), out=out, N=10, R=3)

    assert np.allclose(out.get(), np.outer(2 * r.astype(np.int64) + 1, a))


@dace.program
def weighted_and_repeated(r: dace.float64[1], a: dace.float64[N], out: dace.float64[N], w: dace.int64[1, 2]):
    w[:] = np.arange(2)[None, :] * 2
    span = int(r[0])
    for i in dace.map[0:N]:
        acc = 0.0
        for j in range(2 * span + 1):
            acc = acc + a[i]
        out[i] = acc


def test_a_kernel_binds_no_array_constant_of_its_parent():
    """qe_vexx_k has the array constant ``np.arange(2)[None, :]`` on the host: every kernel body with a nested SDFG
    bound it by ``np.asarray``, which Triton refuses ("Unsupported function referenced")."""
    import cupy

    a = np.random.default_rng(7).random(10)
    out, w = cupy.zeros(10), cupy.zeros((1, 2), np.int64)
    sdfg = weighted_and_repeated.to_sdfg(simplify=True)
    # The array the parse lifted out of ``np.arange(2)[None, :]`` is a constant, as the bench folds it
    for name, (_, _, evaluate, _) in weighted_and_repeated.resolver.closure_arrays.items():
        sdfg.arrays[name].transient = True
        sdfg.add_constant(name, evaluate(), sdfg.arrays[name])
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)

    with triton_backend():
        sdfg.compile()(r=cupy.asarray([1.5]), a=cupy.asarray(a), out=out, w=w, N=10)

    assert np.allclose(out.get(), 3 * a)
    assert np.array_equal(w.get(), [[0, 2]])


@dace.program
def rowsweeps(alpha: dace.float64, imgIn: dace.float64[W, H], imgOut: dace.float64[W, H]):
    """The row sweeps of Deriche's recursive filter: a forward and a backward one over every row."""
    k = (1.0 - np.exp(-alpha)) * (1.0 - np.exp(-alpha)) / (1.0 + 2.0 * alpha * np.exp(-alpha) - np.exp(2.0 * alpha))
    a1 = k
    a2 = k * np.exp(-alpha) * (alpha - 1.0)
    a3 = k * np.exp(-alpha) * (alpha + 1.0)
    a4 = -k * np.exp(-2.0 * alpha)
    b1 = 2.0 ** (-alpha)
    b2 = -np.exp(-2.0 * alpha)
    y1 = np.empty_like(imgIn)
    y1[:, 0] = a1 * imgIn[:, 0]
    y1[:, 1] = a1 * imgIn[:, 1] + a2 * imgIn[:, 0] + b1 * y1[:, 0]
    for j in range(2, H):
        y1[:, j] = a1 * imgIn[:, j] + a2 * imgIn[:, j - 1] + b1 * y1[:, j - 1] + b2 * y1[:, j - 2]
    y2 = np.empty_like(imgIn)
    y2[:, -1] = 0.0
    y2[:, -2] = a3 * imgIn[:, -1]
    for j in range(H - 3, -1, -1):
        y2[:, j] = a3 * imgIn[:, j + 1] + a4 * imgIn[:, j + 2] + b1 * y2[:, j + 1] + b2 * y2[:, j + 2]
    imgOut[:] = 1 * (y1 + y2)


def test_a_constant_stored_from_a_staged_register_is_not_broadcast_twice():
    """A register a constant broadcast widened to a tile is stored as it is; a second broadcast of a tile is no Triton program."""
    import cupy

    img = np.random.default_rng(7).random((64, 40))
    expected = np.zeros_like(img)
    # NumPy runs the program text with the symbols bound to their sizes
    types.FunctionType(rowsweeps.f.__code__, {**rowsweeps.f.__globals__, "H": 40, "W": 64})(0.7, img, expected)
    out = cupy.zeros_like(cupy.asarray(img))

    with triton_backend():
        tile_program_sdfg(rowsweeps, positive=("W", "H")).compile()(
            alpha=0.7, imgIn=cupy.asarray(img), imgOut=out, W=64, H=40
        )

    assert np.allclose(out.get(), expected)


@dace.program
def stencil_3d(in_grid: dace.float64[N, N, N], out_grid: dace.float64[N, N, N], w_dist: dace.float64[R + 1]):
    padded = np.empty((N + R + R, N + R + R, N + R + R), in_grid.dtype)
    for i1 in range(N + R + R):
        s1 = min(max(i1 - R, 0), N - 1)
        for i2 in range(N + R + R):
            s2 = min(max(i2 - R, 0), N - 1)
            for i3 in range(N + R + R):
                s3 = min(max(i3 - R, 0), N - 1)
                padded[i1, i2, i3] = in_grid[s1, s2, s3]
    comp = w_dist[-1] * padded[R : R + N, R : R + N, R : R + N]
    for r in range(1, R + 1):
        w = w_dist[r - 1]
        comp[:] = comp + w * padded[R - r : R + N - r, R : R + N, R : R + N]
        comp[:] = comp + w * padded[R + r : R + N + r, R : R + N, R : R + N]
        comp[:] = comp + w * padded[R : R + N, R - r : R + N - r, R : R + N]
        comp[:] = comp + w * padded[R : R + N, R + r : R + N + r, R : R + N]
        comp[:] = comp + w * padded[R : R + N, R : R + N, R - r : R + N - r]
        comp[:] = comp + w * padded[R : R + N, R : R + N, R + r : R + N + r]
    out_grid[:] = comp * in_grid


# Reproducer: the fused remainder body did not declare the ``R > 0`` its reused bodies assume ("tile_main_body assumes
# 0 < R, which is not provable"), found when the vectorizer validated its result
def test_a_fused_remainder_keeps_the_positive_extents_its_bodies_assume():
    sdfg = tile_program_sdfg(stencil_3d, positive=("N", "R"))

    sdfg.validate()
    assert any(
        isinstance(node, dace.nodes.NestedSDFG) and "fused_remainder" in node.label
        for node, _ in sdfg.all_nodes_recursive()
    )


def test_a_buffer_only_a_kernel_uses_is_allocated_by_the_host():
    """``comp`` and ``padded`` are global transients that kernels fill and read; no kernel can allocate them."""
    import cupy

    in_grid = np.random.default_rng(8).random((12, 12, 12))
    w_dist = np.array([0.5, 0.25, 2.0])
    expected = np.zeros_like(in_grid)
    # NumPy runs the program text with the symbols bound to their sizes
    types.FunctionType(stencil_3d.f.__code__, {**stencil_3d.f.__globals__, "N": 12, "R": 2})(in_grid, expected, w_dist)
    out = cupy.zeros_like(cupy.asarray(in_grid))

    with triton_backend():
        sdfg = tile_program_sdfg(stencil_3d, positive=("N", "R"))
        sdfg.compile()(in_grid=cupy.asarray(in_grid), out_grid=out, w_dist=cupy.asarray(w_dist), N=12, R=2)

    assert np.allclose(out.get(), expected)


@dace.program
def shifted_square_copies(a: dace.float64[N, N], out: dace.float64[N, N]):
    for lvl in range(3):
        s = N >> lvl
        out[:s, :s] = a[:s, :s] * 2.0


def test_a_symbolic_shift_in_a_kernel_is_the_shift_operator():
    """SymPy prints ``N >> lvl`` as ``right_shift(N, lvl)``, which is no Triton function."""
    import cupy

    a = np.random.default_rng(9).random((64, 64))
    expected = np.zeros_like(a)
    for lvl in range(3):
        s = 64 >> lvl
        expected[:s, :s] = a[:s, :s] * 2.0
    out = cupy.zeros_like(cupy.asarray(a))

    with triton_backend():
        tile_program_sdfg(shifted_square_copies, positive=("N",)).compile()(a=cupy.asarray(a), out=out, N=64)

    assert np.allclose(out.get(), expected)


@dace.program
def doubled_4d(a: dace.float64[N, N, N, N], b: dace.float64[N, N, N, N]):
    b[:] = 2.0 * a + 1.0


def test_a_four_dim_map_launches_a_grid_of_three_axes():
    """A kernel launch has three axes, so the outer dims of a four-dim map share the last one."""
    import cupy

    a = np.random.default_rng(11).random((5, 5, 5, 5))
    b = cupy.zeros_like(cupy.asarray(a))

    with triton_backend():
        tile_program_sdfg(doubled_4d, positive=("N",)).compile()(a=cupy.asarray(a), b=b, N=5)

    assert np.allclose(b.get(), 2.0 * a + 1.0)


@dace.program
def scaled(x: dace.float64[N], alpha: dace.float64, out: dace.float64[N]):
    out[:] = alpha * x


def test_a_double_scalar_reaches_a_kernel_in_double_precision():
    """Triton types a Python float argument as single precision, so the kernel takes a double by a one-element array."""
    import cupy

    x = np.random.default_rng(12).random(1000)
    alpha = 0.1 + 1e-12
    out = cupy.zeros(1000)

    with triton_backend():
        tile_program_sdfg(scaled).compile()(x=cupy.asarray(x), alpha=alpha, out=out, N=1000)

    assert np.allclose(out.get(), alpha * x, rtol=1e-14, atol=0.0)


@dace.program
def affine(x: dace.float64[N], alpha: dace.float64, beta: dace.float64, out: dace.float64[N]):
    out[:] = alpha * x + beta


def test_two_double_scalars_reach_a_kernel_as_two_arrays():
    """The device copies of the scalars must stay alive until the launch, or one takes the memory of the other."""
    import cupy

    x = np.random.default_rng(13).random(1000)
    alpha, beta = 0.1 + 1e-12, 7.0 + 1e-9
    out = cupy.zeros(1000)

    with triton_backend():
        tile_program_sdfg(affine).compile()(x=cupy.asarray(x), alpha=alpha, beta=beta, out=out, N=1000)

    assert np.allclose(out.get(), alpha * x + beta, rtol=1e-14, atol=0.0)


@dace.program
def reflected(a: dace.float64[N], norm: dace.float64[1], out: dace.float64[N]):
    for k in range(N):
        if a[k] >= 0.0:
            sign = 1.0 + 1e-12
        else:
            sign = -1.0
        out[k] = a[k] + sign * norm[0]


def test_a_double_the_host_selects_reaches_a_kernel_register_in_double_precision():
    """The host sets each branch's sign; the kernel copies it into a register and selects between them."""
    import cupy

    a = np.random.default_rng(14).standard_normal(16)
    out = cupy.zeros(16)

    with triton_backend():
        tile_program_sdfg(reflected, positive=("N",)).compile()(
            a=cupy.asarray(a), norm=cupy.asarray(np.array([3.0])), out=out, N=16
        )

    sign = np.where(a >= 0.0, 1.0 + 1e-12, -1.0)
    assert np.allclose(out.get(), a + sign * 3.0, rtol=1e-13, atol=0.0)


@dace.program
def rows_through_buffer(a: dace.float64[R, N], out: dace.float64[R]):
    for r in dace.map[0:R]:
        buffer = np.empty(N, dace.float64)
        for i in dace.map[0:N]:
            buffer[i] = a[r, i] * 2.0
        total = 0.0
        for j in range(R):
            for i in range(N):
                total += buffer[i] * a[j, i]
        out[r] = total


def test_a_fold_a_scalar_loop_does_beside_a_buffer_fused_away_is_summed():
    """Map fusion recomputes the buffer per element and the row sum stays a scalar loop in the kernel. The partial of
    that loop had no start value: the kernel read an undefined name, and C++ added garbage."""
    import cupy

    a, out = np.random.default_rng(9).random((3, 37)), cupy.zeros(3)

    with triton_backend():
        tile_program_sdfg(rows_through_buffer).compile()(a=cupy.asarray(a), out=out, R=3, N=37)

    assert np.allclose(out.get(), 2 * a @ a.sum(0), rtol=1e-13, atol=0.0)


@dace.program
def rows_through_swept_buffer(a: dace.float64[R, N], out: dace.float64[R]):
    for r in dace.map[0:R]:
        buffer = np.empty(N, dace.float64)
        for i in dace.map[0:N]:
            buffer[i] = a[r, i] * 2.0
        for sweep in range(3):
            total = 0.0
            for i in range(N):
                total += buffer[i] * a[r, i]
            for i in dace.map[0:N]:
                buffer[i] = buffer[i] * total
        out[r] = total


def test_a_runtime_sized_buffer_of_a_tile_kernel_is_moved_out_of_it():
    """A program's buffer of ``N`` elements is no Triton register: the tile kernel takes it from outside, one slice
    per program, as QE ``newdxx_g`` does its ``aux2``. Held as a register, the kernel read an undefined name. Each
    sweep needs the whole buffer of the last, so no fusion recomputes it per element."""
    import cupy

    a, out = np.random.default_rng(9).random((3, 37)), cupy.zeros(3)

    with triton_backend():
        sdfg = tile_program_sdfg(rows_through_swept_buffer)
        assert any(isinstance(node, TileOp) for node, parent in sdfg.all_nodes_recursive())
        code = next(obj.code for obj in sdfg.generate_code() if obj.language == "py")
        assert "tl.load(buffer + (r)" in code
        sdfg.compile()(a=cupy.asarray(a), out=out, R=3, N=37)

    buffer = 2 * a
    for sweep in range(3):
        total = (buffer * a).sum(1)
        buffer = buffer * total[:, None]
    assert np.allclose(out.get(), total, rtol=1e-12, atol=0.0)


@dace.program
def rows_reversed_through_buffer(a: dace.float64[R, N], out: dace.float64[R]):
    for r in dace.map[0:R]:
        buffer = np.empty(N, dace.float64)
        for i in dace.map[0:N]:
            buffer[i] = a[r, i] * 2.0
        for sweep in range(2):
            total = 0.0
            for i in range(N):
                total += buffer[i] * buffer[N - 1 - i]
            for i in dace.map[0:N]:
                buffer[i] = buffer[i] * total
        out[r] = total


def test_a_reversed_read_of_a_moved_buffer_steps_along_its_own_dim():
    """Moved out of the kernel, the buffer gains the program dim in front: the gather that reads it reversed must
    step its lanes along the buffer's dim, now the second, not the program dim it was named by before. The second
    sweep needs the whole buffer of the first, so no fusion recomputes it per element."""
    import cupy

    a, out = np.random.default_rng(12).random((3, 37)), cupy.zeros(3)

    with triton_backend():
        sdfg = tile_program_sdfg(rows_reversed_through_buffer)
        assert any(isinstance(node, TileOp) for node, parent in sdfg.all_nodes_recursive())
        sdfg.compile()(a=cupy.asarray(a), out=out, R=3, N=37)

    first = (4 * a * a[:, ::-1]).sum(1)
    assert np.allclose(out.get(), first**3, rtol=1e-12, atol=0.0)


@dace.program
def all_equal(a: dace.float64[N], b: dace.float64[N], same: dace.bool[1]):
    same[0] = np.all(a == b)


# Reproducer: ``np.all`` was tiled and refused after tiling began ("reduction tasklet 'reduce_accum' matches no tile-op
# reduction shape"); the gate leaves its map scalar
def test_a_logical_and_reduction_leaves_its_map_untiled():
    with pytest.warns(UserWarning, match="no tile-op fold"):
        sdfg = tile_program_sdfg(all_equal)

    assert not any(isinstance(node, TileOp) for node, _ in sdfg.all_nodes_recursive())


# Reproducer: bellman_ford's early exit, "a tile kernel combines into global memory by sums only, not
# ReductionType.Logical_And"
def test_a_logical_and_into_a_boolean_is_decided_by_any_false_lane():
    import cupy

    a = np.random.default_rng(2).standard_normal(1000)
    b = a.copy()
    b[617] += 1.0
    with triton_backend():
        program = tile_program_sdfg(all_equal).compile()
        for other, expected in ((a, True), (b, False)):
            same = cupy.zeros(1, np.bool_)
            program(a=cupy.asarray(a), b=cupy.asarray(other), same=same, N=1000)
            assert bool(same.get()[0]) is expected


@dace.program
def box_row_sums(counts: dace.int32[R], a: dace.float64[R, N, W], out: dace.float64[R, N]):
    for box in range(R):
        count = int(counts[box])
        sums = np.zeros(N, dace.float64)
        for i, j in dace.map[0:N, 0 : N * (count + 1)]:
            sums[i] += a[box, i, j] * 2.0
        out[box] = out[box] + sums


def test_a_row_reduction_into_a_global_row_sum_stores_its_one_value():
    """lavamd: the row sums over a box's count-sized neighbour extent go to a buffer of runtime size, which the backend
    moves out of the kernel into global memory, so the full tile reduction of each row stores its one value there
    (``tl.sum`` then ``tl.atomic_add``); it refused "writes the global array 'sum_term0' directly"."""
    import cupy

    counts = np.array([2, 0, 1], np.int32)
    a = np.random.default_rng(3).standard_normal((3, 8, 24))
    out = np.random.default_rng(4).standard_normal((3, 8))
    expected = out + 2.0 * np.stack([a[b, :, : 8 * (counts[b] + 1)].sum(axis=1) for b in range(3)])
    got = cupy.asarray(out)
    with triton_backend():
        program = tile_program_sdfg(box_row_sums, positive=("N",)).compile()
        program(counts=cupy.asarray(counts), a=cupy.asarray(a), out=got, R=3, N=8, W=24)
    assert np.allclose(got.get(), expected, rtol=1e-12, atol=1e-12)


@dace.program
def distinct_per_row(indptr: dace.int64[R + 1], cols: dace.int64[N], out: dace.int64[R]):
    for r in range(R):
        table = np.empty((64,), dtype=np.int64)
        for t in range(64):
            table[t] = -1
        distinct = 0
        for k in range(indptr[r], indptr[r + 1]):
            col = cols[k]
            slot = col * 7 % 64
            probing = 1
            while probing == 1:
                held = table[slot]
                if held == col:
                    probing = 0
                elif held == -1:
                    table[slot] = col
                    distinct = distinct + 1
                    probing = 0
                else:
                    slot = slot + 1
                    if slot == 64:
                        slot = 0
        out[r] = distinct


def test_a_buffer_indexed_by_a_run_time_slot_is_moved_out_of_its_tile_kernel():
    """spgemm_hash: each row's hash table has a constant size, so the backend kept it in registers, but its probe
    reaches it at a slot the loop computes, which no register tile can be indexed by; it refused "a kernel indexes the
    register tile 'table' by slot_0, not a constant". The table now gets one global slice per row."""
    import cupy

    rng = np.random.default_rng(5)
    indptr = np.array([0, 5, 5, 17, 40], np.int64)
    cols = rng.integers(0, 50, indptr[-1]).astype(np.int64)
    expected = np.array([len(np.unique(cols[indptr[r] : indptr[r + 1]])) for r in range(4)], np.int64)
    out = cupy.zeros(4, np.int64)
    with triton_backend():
        program = tile_program_sdfg(distinct_per_row).compile()
        program(indptr=cupy.asarray(indptr), cols=cupy.asarray(cols), out=out, R=4, N=int(indptr[-1]))
    assert np.array_equal(out.get(), expected)


def test_a_hash_probe_reads_what_its_own_program_stored():
    """spgemm_hash: every thread of a Triton program runs the scalar probe, one stores a table slot and another loads
    it, so without a barrier between them a thread missed an insert and counted a column twice, or saw one too early
    and missed it; a different 9 to 73 of 2048 row counts came out wrong per run."""
    import cupy

    rng = np.random.default_rng(7)
    lengths = rng.integers(0, 60, 2048)
    indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    cols = rng.integers(0, 120, indptr[-1]).astype(np.int64)
    expected = np.array([len(np.unique(cols[indptr[r] : indptr[r + 1]])) for r in range(2048)], np.int64)
    with triton_backend():
        program = tile_program_sdfg(distinct_per_row).compile()
        for run in range(3):
            out = cupy.zeros(2048, np.int64)
            program(indptr=cupy.asarray(indptr), cols=cupy.asarray(cols), out=out, R=2048, N=int(indptr[-1]))
            assert np.array_equal(out.get(), expected), f"run {run}"


@dace.program
def power_extent(a: dace.float64[R, 4096], out: dace.float64[R, 4096]):
    for r in range(R):
        for t in range(2**B):
            out[r, t] = a[r, t] * 2.0


def test_a_power_of_two_extent_in_a_kernel_is_a_shift():
    """spgemm_hash: a doubling table size has the closed form ``32 * 2 ** b``, which bounds loops and tile masks in the
    kernel. A tensor has no ``**`` and the dialect's floating-point power takes no literal base, so Triton refused
    ``range(0, 2 ** ...)`` and ``tile_pow(2.0, B)``; the integer power is now ``1 << B``."""
    import cupy

    a = np.random.default_rng(8).standard_normal((6, 4096))
    out = cupy.zeros((6, 4096), np.float64)
    with triton_backend():
        tile_program_sdfg(power_extent).compile()(a=cupy.asarray(a), out=out, R=6, B=9)
    assert np.allclose(out.get()[:, :512], 2.0 * a[:, :512], rtol=1e-12, atol=1e-12)
    assert np.all(out.get()[:, 512:] == 0.0)


@dace.program
def doubled_size(b: dace.int64):
    size = 32
    for k in range(b):
        size = size * 2
    return size


@dace.program
def sorted_distinct(
    indptr: dace.int64[R + 1],
    cols: dace.int64[N],
    bins: dace.int64[R],
    out_ptr: dace.int64[R + 1],
    result: dace.int64[N],
):
    for r in range(R):
        size = doubled_size(bins[r])
        table = np.empty((4096,), dtype=np.int64)
        for t in range(size):
            table[t] = 1 << 40
        for k in range(indptr[r], indptr[r + 1]):
            col = cols[k]
            slot = col * 107 % size
            probing = 1
            while probing == 1:
                held = table[slot]
                if held == col:
                    probing = 0
                elif held == 1 << 40:
                    table[slot] = col
                    probing = 0
                else:
                    slot = slot + 1
                    if slot == size:
                        slot = 0
        width = 2
        while width <= size:
            stride = width // 2
            while stride > 0:
                for idx in range(size // 2):
                    pos = 2 * idx - idx % stride
                    left = table[pos]
                    right = table[pos + stride]
                    if (left > right) == (idx // (width // 2) % 2 == 0):
                        table[pos] = right
                        table[pos + stride] = left
                stride = stride // 2
            width = width * 2
        base = out_ptr[r]
        for t in range(out_ptr[r + 1] - base):
            result[base + t] = table[t]


def test_a_table_sorted_by_scalar_code_is_copied_out_whole():
    """spgemm_hash: each program hashes its row into a table, bitonic-sorts it by scalar loads and stores, and copies it
    out by tiles. Every warp of a program runs the scalar code; with several warps, whole 32-element blocks of the copy
    read the table as it was before the fill, barriers between the stores and loads notwithstanding. A kernel that
    reads back what it stores now runs on one warp."""
    import cupy

    rng = np.random.default_rng(9)
    lengths = rng.integers(1, 120, 64)
    indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    cols = rng.integers(0, 3000, indptr[-1]).astype(np.int64)
    rows = [np.unique(cols[indptr[r] : indptr[r + 1]]) for r in range(64)]
    bins = np.array([max(0, int(np.ceil(np.log2(len(row) / 32)))) for row in rows], np.int64)
    out_ptr = np.concatenate([[0], np.cumsum([len(row) for row in rows])]).astype(np.int64)
    result = cupy.zeros(indptr[-1], np.int64)
    with triton_backend():
        program = tile_program_sdfg(sorted_distinct).compile()
        program(
            indptr=cupy.asarray(indptr),
            cols=cupy.asarray(cols),
            bins=cupy.asarray(bins),
            out_ptr=cupy.asarray(out_ptr),
            result=result,
            R=64,
            N=int(indptr[-1]),
        )
    assert np.array_equal(result.get()[: out_ptr[-1]], np.concatenate(rows))


@dace.program
def order_switch(a: dace.float64[N], out: dace.float64[N], hord: dace.int64):
    for i in dace.map[0:N]:
        h = hord
        if hord == 10:
            h = 8
        if abs(h) == 5:
            out[i] = a[i] * 3.0
        else:
            out[i] = a[i] * 2.0


def test_a_lane_invariant_condition_computed_from_a_tile_is_broadcast():
    """fv3_dycore: an order switch selects on a scalar, so ``abs(h) == 5`` is a tile of one value, and broadcasting it
    as a condition by ``tl.full`` refused "only accepts size-1 tensor"."""
    import cupy

    a = np.random.default_rng(12).standard_normal(1000)
    with triton_backend():
        program = tile_program_sdfg(order_switch).compile()
        for hord in (5, 10, -5, 3):
            out = cupy.zeros(1000)
            program(a=cupy.asarray(a), out=out, hord=hord, N=1000)
            factor = 3.0 if abs(8 if hord == 10 else hord) == 5 else 2.0
            assert np.allclose(out.get(), factor * a, rtol=1e-12, atol=1e-12), hord


@dace.program
def or_of_all(a: dace.int64[N], out: dace.int64[1]):
    for i in dace.map[0:N]:
        out[0] |= a[i]


@dace.program
def xor_of_rows(a: dace.int64[R, 64], out: dace.int64[R]):
    for i, j in dace.map[0:R, 0:64]:
        out[i] ^= a[i, j]


def test_a_bitwise_conflict_resolution_into_global_memory_is_a_bitwise_atomic():
    """A WCR ``|=`` or ``^=`` into a global element is ``tl.atomic_or`` or ``tl.atomic_xor``: the backend refused
    "combines into global memory by sums only". The untiled ``|=`` map also folded each program's value into its fresh
    private accumulator, which no line had assigned (NameError '_wcr_priv_...')."""
    import cupy

    rng = np.random.default_rng(6)
    a = rng.integers(0, 1 << 40, 1000).astype(np.int64)
    rows = rng.integers(0, 1 << 40, (100, 64)).astype(np.int64)
    out, row_out = cupy.zeros(1, np.int64), cupy.zeros(100, np.int64)
    with triton_backend():
        tile_program_sdfg(or_of_all).compile()(a=cupy.asarray(a), out=out, N=1000)
        tile_program_sdfg(xor_of_rows).compile()(a=cupy.asarray(rows), out=row_out, R=100)
    assert out.get()[0] == np.bitwise_or.reduce(a)
    assert np.array_equal(row_out.get(), np.bitwise_xor.reduce(rows, axis=1))


def read_through_access_node() -> dace.SDFG:
    sdfg = dace.SDFG("read_through_access_node")
    sdfg.add_array("x", [1], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("y", [1], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit = state.add_map("wrap", dict(k="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    inner = state.add_access("x")
    tasklet = state.add_tasklet("double", {"v"}, {"w"}, "w = 2 * v")
    state.add_memlet_path(state.add_read("x"), entry, inner, memlet=dace.Memlet("x[0]"))
    state.add_edge(inner, None, tasklet, "v", dace.Memlet("x[0]"))
    state.add_memlet_path(tasklet, exit, state.add_write("y"), src_conn="w", memlet=dace.Memlet("y[0]"))
    return sdfg


def test_a_kernel_copy_without_the_other_subset_spans_the_whole_array():
    """sgs_pcg: a one-iteration map reads ``x`` through an access node of ``x`` in the kernel, by a memlet that names
    only the source subset. The kernel copy took the missing destination subset as ``None`` and failed; the host copy
    already reads it as the whole array."""
    import cupy

    x, y = cupy.asarray([1.5]), cupy.zeros(1)
    with triton_backend():
        read_through_access_node().compile()(x=x, y=y)
    assert y.get()[0] == 3.0


@dace.program
def csr_diagonal(indptr: dace.int64[N + 1], indices: dace.int64[NNZ], data: dace.float64[NNZ], diag: dace.float64[N]):
    for i in range(N):
        diag[i] = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            if indices[k] == i:
                diag[i] = data[k]


def test_a_row_loop_bounded_by_a_row_pointer_keeps_its_map_scalar():
    """sgs_pcg: the loop over a CSR row runs from ``indptr[i]`` to ``indptr[i + 1]``, symbols the body assigns from the
    map param. Tiling read the bounds of the tile's first row for all of its rows; such a loop has a trip count per
    lane, as a bound naming the param directly does, and its map stays scalar."""
    import cupy

    rng = np.random.default_rng(5)
    n = 1000
    counts = rng.integers(1, 6, n)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    columns = [
        np.sort([*rng.choice(np.delete(np.arange(n), r), c - 1, replace=False), r]) for r, c in enumerate(counts)
    ]
    indices = np.concatenate(columns).astype(np.int64)
    data = rng.standard_normal(indptr[-1])
    expected = np.array([data[indptr[r] + np.argmax(indices[indptr[r] : indptr[r + 1]] == r)] for r in range(n)])
    diag = cupy.zeros(n)
    with triton_backend():
        tile_program_sdfg(csr_diagonal).compile()(
            indptr=cupy.asarray(indptr),
            indices=cupy.asarray(indices),
            data=cupy.asarray(data),
            diag=diag,
            N=n,
            NNZ=int(indptr[-1]),
        )
    assert np.array_equal(diag.get(), expected)


ORDER = dace.symbol("ORDER", dtype=dace.int64)


@dace.program
def ppm_limiter(al: dace.float64[R, N + 2, 70], q: dace.float64[R, N + 2, 70], out: dace.float64[R, N, 70]):
    bl = al[:, 1 : N + 1, :] - q[:, 1 : N + 1, :]
    br = al[:, 2 : N + 2, :] - q[:, 1 : N + 1, :]
    if abs(ORDER) == 5:
        smooth = bl * br < 0.0
    else:
        smooth = 3.0 * np.abs(bl + br) < np.abs(bl - br)
    out[:] = smooth.astype(np.float64)


def test_a_value_one_branch_computes_first_is_written_unguarded():
    """fv3_dycore: ``3 * |bl + br|`` exists only in the else branch; gating its write kept the value nothing wrote
    before where the guard fails, and as a register that value was a name the Triton kernel never defined."""
    import cupy

    rng = np.random.default_rng(13)
    al, q = rng.standard_normal((3, 11, 70)), rng.standard_normal((3, 11, 70))
    bl, br = al[:, 1:-1] - q[:, 1:-1], al[:, 2:] - q[:, 1:-1]
    with triton_backend():
        program = tile_program_sdfg(ppm_limiter).compile()
        for order in (5, 6):
            out = cupy.zeros((3, 9, 70))
            program(al=cupy.asarray(al), q=cupy.asarray(q), out=out, R=3, N=9, ORDER=order)
            smooth = bl * br < 0.0 if order == 5 else 3.0 * np.abs(bl + br) < np.abs(bl - br)
            assert np.array_equal(out.get(), smooth.astype(np.float64)), order


def test_both_arms_writing_one_array_through_two_connectors_stay_ordered():
    """fv3_dycore: canonicalization gives each arm of ``if abs(ORDER) == 5`` its own connector of ``smooth``. Branch
    lowering gated each as its own memory, so the two read-select-write chains on one element raced and the else
    chain could store back the value it read before the then chain wrote."""
    sdfg = tile_program_sdfg(ppm_limiter)
    for state in (state for nested in sdfg.all_sdfgs_recursive() for state in nested.states()):
        for name in dict.fromkeys(node.data for node in state.data_nodes()):
            accesses = [node for node in state.data_nodes() if node.data == name]
            for write in (node for node in accesses if state.in_degree(node) > 0):
                for other in accesses:
                    if other is write:
                        continue
                    ordered = nx.has_path(state.nx, write, other) or nx.has_path(state.nx, other, write)
                    assert ordered, f"{state.label}: {name} written and accessed unordered"


@dace.program
def row_argmin(d: dace.float64[N, 16], out: dace.int64[N]):
    for i in dace.map[0:N]:
        best = d[i, 0]
        out[i] = 0
        for j in range(1, 16):
            if d[i, j] < best:
                best = d[i, j]
                out[i] = j


def test_a_value_the_next_iteration_tests_keeps_its_guard():
    """kmeans: the arm of ``if d < best`` writes ``best``, which only the same ``if`` reads, on the next iteration.
    Branch lowering took it for an arm-local temporary and wrote it unguarded, so ``best`` was always the last
    element and the argmin never moved past the first."""
    import cupy

    d = np.random.default_rng(5).standard_normal((300, 16))
    out = cupy.zeros(300, np.int64)
    with triton_backend():
        tile_program_sdfg(row_argmin).compile()(d=cupy.asarray(d), out=out, N=300)
    assert np.array_equal(out.get(), np.argmin(d, axis=1))


@dace.program
def guarded_reciprocal(a: dace.float64[N], out: dace.float64[N]):
    for i in dace.map[0:N]:
        with dace.tasklet:
            x << a[i]
            y >> out[i]
            y = 1.0 / ((1e-12 if 1.0 + x >= 0.0 else -1e-12) if abs(1.0 + x) < 1e-12 else 1.0 + x)


def test_a_literal_ternary_against_a_computed_double_takes_its_type():
    """srad: the literals of ``(1e-12 if d >= 0 else -1e-12) if |d| < 1e-12 else d`` are DSL floats (fp32), the other
    arm a double, and a ternary with a dynamic condition takes one type. The literals take the double's type, exactly
    (a cast of the fp32 constexpr would turn 1e-12 into 9.99999996e-13)."""
    import cupy

    a = np.array([0.5, -1.0, -1.0 + 1e-13, -1.0 - 1e-13, 2.0])
    out = cupy.zeros(5)
    sdfg = guarded_reciprocal.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    with triton_backend():
        sdfg.compile()(a=cupy.asarray(a), out=out, N=5)
    d = 1.0 + a
    expected = 1.0 / np.where(np.abs(d) < 1e-12, np.where(d >= 0.0, 1e-12, -1e-12), d)
    assert np.array_equal(out.get(), expected)


def test_a_host_tasklet_casts_by_the_dace_type_name():
    """srad: vectorization types a literal ITE arm of a host scalar as ``float64(1e-12)``, a name the host module
    never bound."""
    sdfg = dace.SDFG("host_cast")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("cast", {"x"}, {"y"}, "y = ITE(x < 0.0, float64(1e-12), x)")
    state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet("a[0]"))
    state.add_edge(tasklet, "y", state.add_write("b"), None, dace.Memlet("b[0]"))
    a, b = np.array([-3.0]), np.zeros(1)
    with triton_backend():
        sdfg.compile()(a=a, b=b)
    assert b[0] == 1e-12


def offloaded_sdfg(program) -> dace.SDFG:
    """``program`` canonical and on the GPU, its kernels untiled."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    return sdfg


@dace.program
def copy_into_params(p: dace.float64[N], params: dace.float64[N]):
    for i in dace.map[0:N]:
        params[i] = p[i]


def test_a_kernel_array_named_params_reaches_the_kernel():
    """raman_fitting: ``triton.jit``'s argument binder binds ``params`` itself before it reads the arguments, so a
    kernel parameter of that name arrived as a dict: "failed to specialize argument of type: dict"."""
    import cupy

    p = np.random.default_rng(2).standard_normal(1000)
    params = cupy.zeros(1000)
    with triton_backend():
        tile_program_sdfg(copy_into_params).compile()(p=cupy.asarray(p), params=params, N=1000)
    assert np.array_equal(params.get(), p)


@dace.program
def centres(out: dace.float64[N]):
    for i in dace.map[0:N]:
        out[i] = 0.1 * i + 1200.0


def test_a_float_literal_times_an_iterator_is_a_double():
    """raman_fitting: ``200.0 * i + 1200.0`` is a double in DaCe, but Triton types a float literal against an integer
    as fp32, which then met a double in a ternary."""
    import cupy

    out = cupy.zeros(1000)
    with triton_backend():
        offloaded_sdfg(centres).compile()(out=out, N=1000)
    assert np.array_equal(out.get(), 0.1 * np.arange(1000) + 1200.0)


@dace.program
def floor_at_one(scale: dace.float64[N]):
    scale[scale <= 0.0] = 1.0


def test_a_literal_a_conditional_write_takes_is_of_its_element_type():
    """raman_fitting: a conditional write preloads its element into the output connector, and the literal the
    branch rebinds it to was an fp32 against that fp64: "the then block redefines it as fp32"."""
    import cupy

    scale = np.random.default_rng(4).standard_normal(1000)
    result = cupy.asarray(scale)
    with triton_backend():
        offloaded_sdfg(floor_at_one).compile()(scale=result, N=1000)
    assert np.array_equal(result.get(), np.where(scale <= 0.0, 1.0, scale))


# Reproducer (qe_vloc_psi_k_acc): a kernel copied a complex element's two parts from a global array into a register
# array: "outside tile nodes a tile kernel moves one global element at a time"
def test_a_kernel_copies_a_global_slice_into_a_register_array_element_by_element():
    import cupy

    sdfg = dace.SDFG("pair_copy")
    sdfg.add_array("psi", [8, 2], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("scratch", [2], dace.float64, transient=True, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("k", dict(i="0:8"), schedule=dace.ScheduleType.GPU_Device)
    scratch = state.add_access("scratch")
    tasklet = state.add_tasklet("total", {"a", "b"}, {"o"}, "o = a + b")
    state.add_memlet_path(state.add_read("psi"), entry, scratch, memlet=dace.Memlet("psi[i, 0:2]", other_subset="0:2"))
    state.add_edge(scratch, None, tasklet, "a", dace.Memlet("scratch[0]"))
    state.add_edge(scratch, None, tasklet, "b", dace.Memlet("scratch[1]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    psi = np.random.default_rng(4).random((8, 2))
    out = cupy.zeros(8)

    with triton_backend():
        sdfg.compile()(psi=cupy.asarray(psi), out=out)

    np.testing.assert_allclose(out.get(), psi.sum(axis=1), rtol=1e-12)


# Reproducer (max_filter, amg_setup): an access node of an array copied to another access node of the same array over
# one subset was read as a copy into the whole array: "copies the slice of 'idx' into one of another rank"
def test_a_kernel_copy_of_an_array_to_itself_over_one_subset_moves_nothing():
    import cupy

    sdfg = dace.SDFG("self_copy")
    sdfg.add_array("a", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("k", dict(i="0:8"), schedule=dace.ScheduleType.GPU_Device)
    first, second = state.add_access("a"), state.add_access("a")
    tasklet = state.add_tasklet("twice", {"x"}, {"o"}, "o = 2 * x")
    state.add_memlet_path(state.add_read("a"), entry, first, memlet=dace.Memlet("a[i]"))
    state.add_edge(first, None, second, None, dace.Memlet("a[i]"))
    state.add_edge(second, None, tasklet, "x", dace.Memlet("a[i]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    a = np.random.default_rng(6).random(8)
    out = cupy.zeros(8)

    with triton_backend():
        sdfg.compile()(a=cupy.asarray(a), out=out)

    np.testing.assert_allclose(out.get(), 2 * a, rtol=1e-12)


@dace.program
def doubled_rows_of_four(a: dace.float64[N, 4]):
    for i, j in dace.map[0:N, 0:4]:
        a[i, j] = 2 * a[i, j]


# Reproducer (cfd at M): a two-dim map of N x 4 launched N programs on the second axis, which CUDA limits to 65535:
# "Triton Error [CUDA]: invalid argument"
@pytest.mark.parametrize("tiled", [False, True])
def test_a_map_over_more_than_65535_rows_shares_the_first_launch_axis(tiled: bool):
    import cupy

    rows = 70000
    a = np.random.default_rng(8).random((rows, 4))
    device = cupy.asarray(a)

    sdfg = doubled_rows_of_four.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    if tiled:
        VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    with triton_backend():
        sdfg.compile()(a=device, N=rows)

    np.testing.assert_allclose(device.get(), 2 * a, rtol=1e-12)


def weighted_blocks() -> dace.SDFG:
    """``out[i, k, j] = blk[i, k, j] * w[k]`` with ``w = a[i, :]`` a register of three in a kernel over ``i``, read by
    the first parameter of a sequential ``0:3, 0:B`` map, as cp2k_density_matrix_trs4's canonical form holds it."""
    gpu, register = dace.StorageType.GPU_Global, dace.StorageType.Register
    sdfg = dace.SDFG("weighted_blocks")
    sdfg.add_array("a", [N, 3], dace.float64, storage=gpu)
    sdfg.add_array("blk", [N, 3, B], dace.float64, storage=gpu)
    sdfg.add_array("out", [N, 3, B], dace.float64, storage=gpu)
    sdfg.add_array("w", [3], dace.float64, storage=register, transient=True)
    state = sdfg.add_state(is_start_block=True)
    a, blk, out, w = (state.add_access(name) for name in ("a", "blk", "out", "w"))
    rows_entry, rows_exit = state.add_map("rows", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    cells_entry, cells_exit = state.add_map("cells", {"k": "0:3", "j": "0:B"}, schedule=dace.ScheduleType.Sequential)
    tasklet = state.add_tasklet("scale", {"x", "y"}, {"o"}, "o = x * y")
    state.add_memlet_path(a, rows_entry, w, memlet=dace.Memlet("a[i, 0:3]"))
    state.add_memlet_path(w, cells_entry, tasklet, dst_conn="x", memlet=dace.Memlet("w[k]"))
    state.add_memlet_path(blk, rows_entry, cells_entry, tasklet, dst_conn="y", memlet=dace.Memlet("blk[i, k, j]"))
    state.add_memlet_path(tasklet, cells_exit, rows_exit, out, src_conn="o", memlet=dace.Memlet("out[i, k, j]"))
    return sdfg


def test_a_map_indexing_a_register_by_one_parameter_loops_over_its_run_time_extent():
    """cp2k_density_matrix_trs4 reads a three-element register by the first parameter of a ``0:3, 0:block_size`` map
    in a kernel: the backend unrolled every parameter and refused the run-time ``block_size``."""
    import cupy

    rng = np.random.default_rng(7)
    a, blk = rng.random((5, 3)), rng.random((5, 3, 4))
    out = cupy.zeros((5, 3, 4))

    with triton_backend():
        weighted_blocks().compile()(a=cupy.asarray(a), blk=cupy.asarray(blk), out=out, N=5, B=4)

    assert np.allclose(out.get(), blk * a[:, :, None])


def zeroed_and_copied() -> dace.SDFG:
    """``scratch[i] = 0; out[i] = 2 * scratch[i] + a[i]`` in one kernel, ``scratch`` an argument the body writes and
    reads back through an access node of its own, as map fusion leaves cp2k_density_matrix_trs4's zeroing kernel."""
    gpu = dace.StorageType.GPU_Global
    sdfg = dace.SDFG("zeroed_and_copied")
    for name in ("a", "scratch", "out"):
        sdfg.add_array(name, [N], dace.float64, storage=gpu)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("rows", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    zero = state.add_tasklet("zero", {}, {"z"}, "z = 0.0")
    combine = state.add_tasklet("combine", {"s", "x"}, {"o"}, "o = 2.0 * s + x")
    scratch = state.add_access("scratch")
    state.add_nedge(entry, zero, dace.Memlet())
    state.add_edge(zero, "z", scratch, None, dace.Memlet("scratch[i]"))
    state.add_edge(scratch, None, combine, "s", dace.Memlet("scratch[i]"))
    state.add_memlet_path(state.add_access("a"), entry, combine, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(combine, exit_node, state.add_access("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    return sdfg


def test_an_argument_a_kernel_body_writes_and_reads_back_is_passed_as_an_array():
    """cp2k_density_matrix_trs4 zeroes ``scratch_blocks`` and reads it back inside one fused kernel: the launch passed
    the array as a scalar ("failed to specialize argument of type: ndarray")."""
    import cupy

    a = np.random.default_rng(8).random(6)
    scratch, out = cupy.ones(6), cupy.zeros(6)

    with triton_backend():
        zeroed_and_copied().compile()(a=cupy.asarray(a), scratch=scratch, out=out, N=6)

    assert np.allclose(out.get(), a) and not scratch.get().any()


def rewritten_with_unrelated_and_atomic_sdfg() -> dace.SDFG:
    gpu = dace.StorageType.GPU_Global
    sdfg = dace.SDFG("mixed_rewritten")
    for name, shape in (("A", [16]), ("B", [16]), ("x", [16]), ("S", [1])):
        sdfg.add_array(name, shape, dace.float64, storage=gpu)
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


def binder_collision_sdfg(name: str, kind: str) -> dace.SDFG:
    gpu = dace.StorageType.GPU_Global
    sdfg = dace.SDFG(f"binder_{name}_{kind}")
    if kind == "array":
        sdfg.add_array(name, [8], dace.float64, storage=gpu)
        sdfg.add_array("out", [8], dace.float64, storage=gpu)
        state = sdfg.add_state(is_start_block=True)
        state.add_mapped_tasklet(
            "m",
            {"i": "0:8"},
            {"x": dace.Memlet(f"{name}[i]")},
            "o = x",
            {"o": dace.Memlet("out[i]")},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
        )
    else:
        sdfg.add_array("a", [8], dace.float64, storage=gpu)
        sdfg.add_array("out", [8], dace.float64, storage=gpu)
        sdfg.add_symbol(name, dace.int64)
        state = sdfg.add_state(is_start_block=True)
        state.add_mapped_tasklet(
            "m",
            {"i": "0:8"},
            {"x": dace.Memlet("a[i]")},
            f"o = x + {name}",
            {"o": dace.Memlet("out[i]")},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
        )
    return sdfg


def test_a_rewritten_kernel_runs_on_one_warp_with_a_barrier_after_its_plain_store():
    with triton_backend():
        source = rewritten_with_unrelated_and_atomic_sdfg().generate_code()[0].clean_code
    assert "num_warps=1" in source
    lines = [line.strip() for line in source.splitlines()]
    rewritten = next(i for i, line in enumerate(lines) if line.startswith("tl.store(A +"))
    unrelated = next(i for i, line in enumerate(lines) if line.startswith("tl.store(B +"))
    atomic = next(i for i, line in enumerate(lines) if line.startswith("tl.atomic_add(S +"))
    barriers = [i for i, line in enumerate(lines) if line == "tl.debug_barrier()"]
    assert len(barriers) == 1 and barriers[0] == rewritten + 1
    assert lines[unrelated + 1] != "tl.debug_barrier()"
    assert lines[atomic + 1] != "tl.debug_barrier()"
    with triton_backend():
        plain = binder_collision_sdfg("plain_input", "array").generate_code()[0].clean_code
    assert "num_warps" not in plain and "tl.debug_barrier()" not in plain


@pytest.mark.parametrize("name", ["params", "specialization", "options", "backend", "specialize_impl"])
@pytest.mark.parametrize("kind", ["array", "symbol"])
def test_a_binder_local_collision_is_aliased_and_rebound(name: str, kind: str):
    from dace.codegen.python.dialects.triton import BINDER_LOCALS

    assert name in BINDER_LOCALS
    with triton_backend():
        source = binder_collision_sdfg(name, kind).generate_code()[0].clean_code
    alias = f"{name}_arg_1"
    definition = next(line for line in source.splitlines() if line.startswith("def kernel_"))
    parameters = [p.strip() for p in definition[definition.index("(") + 1 : definition.index(")")].split(",")]
    assert alias in parameters and name not in parameters
    assert f"    {name} = {alias}" in source
    rebind = source.index(f"    {name} = {alias}")
    assert source.index("def kernel_") < rebind < source.index("tl.program_id(0)")
    launch = next(line for line in source.splitlines() if "kernel_m_map" in line and "def " not in line)
    if kind == "array":
        assert f"TritonPointer({name})" in launch and alias not in launch
    else:
        assert f"triton_scalar({name})" in launch and alias not in launch


@pytest.mark.parametrize("adjacent", ["params_extra", "myparams", "backend2"])
def test_a_name_adjacent_to_a_binder_local_is_not_renamed(adjacent: str):
    with triton_backend():
        source = binder_collision_sdfg(adjacent, "array").generate_code()[0].clean_code
    definition = next(line for line in source.splitlines() if line.startswith("def kernel_"))
    assert adjacent in definition and "_arg_1" not in source
    assert f"    {adjacent} =" not in source


if __name__ == "__main__":
    test_a_lane_index_stored_into_a_narrower_result_is_cast_by_its_tile()
    test_a_map_whose_nested_body_stops_being_tileable_keeps_no_tile_main_mark()
    test_a_map_body_of_one_pass_through_array_is_not_nested()
    test_a_map_copying_a_column_per_iteration_stays_scalar()
    test_a_floored_midpoint_index_calls_the_dialect_floor()
    test_a_floor_division_in_a_tasklet_is_spelled_by_the_dialect()
    test_an_infinite_store_spells_infinity_as_a_literal(False)
    test_an_infinite_store_spells_infinity_as_a_literal(True)
    test_a_floor_of_a_value_calls_the_dialect_floor(False)
    test_a_floor_of_a_value_calls_the_dialect_floor(True)
    test_a_loop_bound_from_a_host_scalar_loads_it_in_the_kernel()
    test_a_kernel_binds_no_array_constant_of_its_parent()
    test_a_symbolic_shift_in_a_kernel_is_the_shift_operator()
    test_a_four_dim_map_launches_a_grid_of_three_axes()
    test_a_double_scalar_reaches_a_kernel_in_double_precision()
    test_two_double_scalars_reach_a_kernel_as_two_arrays()
    test_a_double_the_host_selects_reaches_a_kernel_register_in_double_precision()
    test_a_constant_stored_from_a_staged_register_is_not_broadcast_twice()
    test_a_fused_remainder_keeps_the_positive_extents_its_bodies_assume()
    test_a_buffer_only_a_kernel_uses_is_allocated_by_the_host()
    test_a_fold_a_scalar_loop_does_beside_a_buffer_fused_away_is_summed()
    test_a_runtime_sized_buffer_of_a_tile_kernel_is_moved_out_of_it()
    test_a_reversed_read_of_a_moved_buffer_steps_along_its_own_dim()
    test_a_logical_and_reduction_leaves_its_map_untiled()
    test_a_logical_and_into_a_boolean_is_decided_by_any_false_lane()
    test_a_row_reduction_into_a_global_row_sum_stores_its_one_value()
    test_a_buffer_indexed_by_a_run_time_slot_is_moved_out_of_its_tile_kernel()
    test_a_hash_probe_reads_what_its_own_program_stored()
    test_a_power_of_two_extent_in_a_kernel_is_a_shift()
    test_a_table_sorted_by_scalar_code_is_copied_out_whole()
    test_a_bitwise_conflict_resolution_into_global_memory_is_a_bitwise_atomic()
    test_a_lane_invariant_condition_computed_from_a_tile_is_broadcast()
    test_a_kernel_copy_without_the_other_subset_spans_the_whole_array()
    test_a_row_loop_bounded_by_a_row_pointer_keeps_its_map_scalar()
    test_a_value_one_branch_computes_first_is_written_unguarded()
    test_both_arms_writing_one_array_through_two_connectors_stay_ordered()
    test_a_value_the_next_iteration_tests_keeps_its_guard()
    test_a_literal_ternary_against_a_computed_double_takes_its_type()
    test_a_host_tasklet_casts_by_the_dace_type_name()
    test_a_kernel_array_named_params_reaches_the_kernel()
    test_a_float_literal_times_an_iterator_is_a_double()
    test_a_literal_a_conditional_write_takes_is_of_its_element_type()
    test_a_kernel_copies_a_global_slice_into_a_register_array_element_by_element()
    test_a_kernel_copy_of_an_array_to_itself_over_one_subset_moves_nothing()
    test_a_map_over_more_than_65535_rows_shares_the_first_launch_axis(False)
    test_a_map_over_more_than_65535_rows_shares_the_first_launch_axis(True)
    test_a_map_indexing_a_register_by_one_parameter_loops_over_its_run_time_extent()
    test_an_argument_a_kernel_body_writes_and_reads_back_is_passed_as_an_array()
    test_a_rewritten_kernel_runs_on_one_warp_with_a_barrier_after_its_plain_store()
    for binder_name in ("params", "specialization", "options", "backend", "specialize_impl"):
        for binder_kind in ("array", "symbol"):
            test_a_binder_local_collision_is_aliased_and_rebound(binder_name, binder_kind)
    for adjacent_name in ("params_extra", "myparams", "backend2"):
        test_a_name_adjacent_to_a_binder_local_is_not_renamed(adjacent_name)
