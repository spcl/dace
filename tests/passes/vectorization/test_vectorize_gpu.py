# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``VectorizeGPUMultiDim`` — CUDA half2 (FP16x2) vectorization entry.

The lowering-selection + header contract is covered by
``passes/test_cuda_tile_lowering.py``; here we drive the full pipeline on a few
fp16 kernels and assert (a) the ``assume_even`` structural result (a single
strided ``0:N:W`` GPU_Device map, no mask), (b) the emitted CUDA calls the
``dace::tileops::tile_*`` contract inside the device TU, and (c) the generated code compiles and the fp16 arithmetic lowers to the
backend's packed two-lane fp16 SIMD in the device assembly.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import dace
from dace.codegen import common
from dace.dtypes import ScheduleType
from dace.libraries.tileops import TileBinop, TileMaskGen
from dace.libraries.tileops.dispatch import TileGroup
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import TILE_NODE_TYPES, VectorizeGPUMultiDim

N = dace.symbol("N")
M = dace.symbol("M")
TSTEPS = dace.symbol("TSTEPS")


def _gpu_compiler_available() -> bool:
    """Whether the active GPU backend's compiler (nvcc or hipcc) is on the PATH."""
    return shutil.which("nvcc" if common.get_gpu_backend() == "cuda" else "hipcc") is not None


#: The backend's packed two-lane fp16 add / max instructions in device assembly (PTX for CUDA, AMDGPU for HIP).
PACKED_F16_ADD = {"cuda": "add.f16x2", "hip": "v_pk_add_f16"}
PACKED_F16_MAX = {"cuda": "max.f16x2", "hip": "v_pk_max_f16"}


def _device_assembly(tmp_path, body: str) -> str:
    """The device assembly the active GPU backend compiles ``body`` (a kernel using ``tile_ops/cuda.h``) to."""
    backend = common.get_gpu_backend()
    src = tmp_path / "probe.cu"
    out = tmp_path / "probe.s"
    src.write_text('#include "dace/dace.h"\n#include "dace/tile_ops/cuda.h"\n' + body)
    inc = str(Path(dace.__file__).parent / "runtime" / "include")
    if backend == "cuda":
        cmd = ["nvcc", "-std=c++20", "-I", inc, "-ptx", "-arch=sm_80", str(src), "-o", str(out)]
    else:
        arch = (dace.Config.get("compiler", "cuda", "hip_arch") or "gfx942").split(",")[0].strip()
        cmd = ["hipcc", "-I", inc, "-x", "hip", "-O3", "--cuda-device-only", "-S", f"--offload-arch={arch}"]
        cmd += [str(src), "-o", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out.read_text()


@dace.program
def _add16(A: dace.float16[N, N], B: dace.float16[N, N], C: dace.float16[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        C[i, j] = A[i, j] + B[i, j]


@dace.program
def _jacobi2d16(A: dace.float16[N, N], B: dace.float16[N, N]):
    for i, j in dace.map[1 : N - 1, 1 : N - 1]:
        B[i, j] = dace.float16(0.2) * (A[i, j] + A[i, j - 1] + A[i, j + 1] + A[i + 1, j] + A[i - 1, j])


@dace.program
def _scale_const16(A: dace.float16[N], C: dace.float16[N]):
    # The canonical constant shape the frontend emits: a scalar cast then a binop.
    for i in dace.map[0:N]:
        tmp = dace.float16(0.5)
        C[i] = A[i] * tmp


@dace.program
def _vsum16(A: dace.float16[N], out: dace.float16[1]):
    s = dace.float16(0.0)
    for i in dace.map[0:N]:
        s += A[i]
    out[0] = s


@dace.program
def _heat3d16(A: dace.float16[N, N, N], B: dace.float16[N, N, N]):
    for t in range(1, TSTEPS):
        for i, j, k in dace.map[1 : N - 1, 1 : N - 1, 1 : N - 1]:
            B[i, j, k] = (
                dace.float16(0.125) * (A[i + 1, j, k] - dace.float16(2.0) * A[i, j, k] + A[i - 1, j, k])
                + dace.float16(0.125) * (A[i, j + 1, k] - dace.float16(2.0) * A[i, j, k] + A[i, j - 1, k])
                + dace.float16(0.125) * (A[i, j, k + 1] - dace.float16(2.0) * A[i, j, k] + A[i, j, k - 1])
                + A[i, j, k]
            )
        for i, j, k in dace.map[1 : N - 1, 1 : N - 1, 1 : N - 1]:
            A[i, j, k] = (
                dace.float16(0.125) * (B[i + 1, j, k] - dace.float16(2.0) * B[i, j, k] + B[i - 1, j, k])
                + dace.float16(0.125) * (B[i, j + 1, k] - dace.float16(2.0) * B[i, j, k] + B[i, j - 1, k])
                + dace.float16(0.125) * (B[i, j, k + 1] - dace.float16(2.0) * B[i, j, k] + B[i, j, k - 1])
                + B[i, j, k]
            )


@dace.program
def where_bf16(x: dace.bfloat16[N], y: dace.bfloat16[N]):
    y[:] = np.where(x > 0, dace.bfloat16(0.0), x)


def _prep(prog):
    """@dace.program -> simplify + LoopToMap + simplify, THEN GPU-offload (the caller-side recipe).

    ``VectorizeGPUMultiDim`` assumes an already-offloaded SDFG -- it does NOT offload / schedule itself --
    so the test mirrors the production canonicalize-GPU path (``finalize_for_target(sdfg, 'gpu')``
    -> :func:`offload_to_gpu`) that moves the SDFG onto the device (``GPU_Device`` maps, ``GPU_Global``
    storage, block sizes) BEFORE the vectorizer runs.
    """
    sdfg = prog.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    offload_to_gpu(sdfg)
    return sdfg


def _inner_maps(sdfg):
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]


def test_assume_even_single_strided_gpu_map_no_mask():
    """``assume_even=True`` emits ONE ``0:N:256`` GPU_Device map per original map -- a block tile of two half2
    lanes for each of the 128 threads of four warps -- with no remainder split and no ``TileMaskGen`` (so no
    mismatched thread-block sizes on GPU). ``assume_even`` is opt-in: the GPU K=1 default is ``branched_masked_tail``."""
    sdfg = _prep(_add16)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,), assume_even=True)).apply_pass(sdfg, {})
    maps = _inner_maps(sdfg)
    assert len(maps) == 1, f"assume_even must not split the map; got {len(maps)} maps"
    m = maps[0]
    assert m.map.schedule == ScheduleType.GPU_Device
    # innermost dim strided by the block tile: the half2 width (2) per thread, 128 threads
    assert str(m.map.range.ranges[-1][2]) == "256"
    assert not any(isinstance(n, TileMaskGen) for n, _ in sdfg.all_nodes_recursive()), (
        "assume_even must generate no iteration mask"
    )


@pytest.mark.parametrize("assume_even, bounded", [(True, True), (False, False)], ids=["even_extent", "masked_tail"])
def test_a_block_tile_bounds_its_lanes_only_where_nothing_else_keeps_it_inside_its_map(
    assume_even: bool, bounded: bool
):
    """An even extent is a multiple of the caller's width, not of the widened block tile, so its last tile bounds its
    lanes. A masked tail needs no bounds: its full-tile branch is guarded and its remainder is masked."""
    sdfg = _prep(_add16)

    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,), assume_even=assume_even)).apply_pass(sdfg, {})

    tiles = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TILE_NODE_TYPES)]
    assert tiles and all(bool(n.lane_bounds) is bounded for n in tiles)


@pytest.mark.parametrize(
    "group,implementation,lanes", [(TileGroup.BLOCK, "CUDA (block)", 2), (TileGroup.THREAD, "cuda", 1)]
)
def test_deferred_tile_nodes_are_cuda_stamped(group: TileGroup, implementation: str, lanes: int):
    """By default the GPU pipeline does NOT expand the tile lib nodes: the SDFG
    returns with ``TileBinop`` / ``TileGather`` present, each stamped with the
    ``CUDA`` ISA, ready for a later ``expand_library_nodes()`` (or ``compile()``). A block tile lowers ``block``,
    each thread running the half2 call on its two lanes; a thread tile is one thread's ``cuda`` call."""
    sdfg = _prep(_add16)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,), tile_group=group)).apply_pass(sdfg, {})
    tiles = [n for n, node_state in sdfg.all_nodes_recursive() if isinstance(n, TILE_NODE_TYPES)]
    assert tiles, "expected tile lib nodes to remain (deferred expansion)"
    for n in tiles:
        assert n.target_isa is ISA.CUDA
        assert (n.group, n.implementation, n.lanes_per_thread) == (group, implementation, lanes)


@pytest.mark.gpu
def test_scalar_cast_constant_broadcasts():
    """The canonical constant-input shape ``tmp = float16(0.5); C = A * tmp`` -- a
    scalar cast feeding a binop -- vectorizes to one ``TileBinop`` per branch arm (the
    scalar is cast to the tile precision and broadcast into the tile), and compiles."""
    sdfg = _prep(_scale_const16)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,))).apply_pass(sdfg, {})
    binops = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TileBinop)]
    # ONE per branch arm: the K=1 remainder default is ``branched_masked_tail`` (640c9e8d9), whose
    # else-arm is a MASKED tile body rather than a scalar lane loop, so the multiply is a tile op in
    # both arms. The cast is still broadcast, not re-materialized -- that would show up as a third.
    assert len(binops) == 2, f"expected one TileBinop per branch arm for A*const; got {len(binops)}"
    sdfg.expand_library_nodes()
    # the constant stays at the input (fp16) precision -- no fp64 container leaked
    assert all(d.dtype != dace.float64 for d in sdfg.arrays.values())
    if _gpu_compiler_available():
        shutil.rmtree(os.path.join(".dacecache", sdfg.name), ignore_errors=True)
        sdfg.compile()


def test_a_narrow_float_outside_numpy_s_hierarchy_still_vectorizes():
    """``bfloat16`` is an ml_dtypes scalar, not an ``np.floating`` subtype, so the tile nodes'
    promotion check read it as neither integer nor float and refused every conversion off it --
    including the ``-> bool`` a comparison's result IS. ``np.where(x > 0, ...)`` on a bfloat16
    array therefore died in validation, on the same path fp16 takes without complaint."""
    sdfg = _prep(where_bf16)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,), remainder_strategy=RemainderStrategy.BRANCHED_TAIL)).apply_pass(
        sdfg, {}
    )
    assert [n for n, node_state in sdfg.all_nodes_recursive() if isinstance(n, TILE_NODE_TYPES)], (
        "the bfloat16 comparison did not reach the tile path at all"
    )
    sdfg.expand_library_nodes()
    cu = "\n".join(c.clean_code for c in sdfg.generate_code() if c.title == "CUDA")
    assert "dace::tileops::tile_load<dace::bfloat16, 2" in cu
    assert "dace::bfloat16" in cu and "dace::float16" not in cu, (
        "the bfloat16 tile must not be lowered through the float16 type"
    )


def test_gpu_half2_emits_tile_ops_in_device_tu():
    """The device (``.cu``) TU calls the ``dace::tileops::tile_*`` contract on
    ``dace::float16`` tiles of width 2, and pulls in the cuda.h header (the
    ``'cuda'`` env key), so the half2 intrinsics are in scope on device."""
    sdfg = _prep(_add16)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,))).apply_pass(sdfg, {})
    sdfg.expand_library_nodes()  # default defers expansion; lower for codegen
    cu = "\n".join(c.clean_code for c in sdfg.generate_code() if c.title == "CUDA")
    assert "dace/tile_ops/cuda.h" in cu, "cuda.h not included in the device TU"
    assert "dace::tileops::tile_binop<dace::float16, 2" in cu
    assert "dace::tileops::tile_load<dace::float16, 2" in cu


@pytest.mark.gpu
@pytest.mark.parametrize("name,prog", [("add16", _add16), ("jacobi2d16", _jacobi2d16), ("heat3d16", _heat3d16)])
def test_gpu_half2_compiles(name, prog):
    """The half2 GPU vectorization of an elementwise / stencil fp16 kernel
    compiles end-to-end with the backend's compiler (deferred expand -> compile)."""
    sdfg = _prep(prog)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,))).apply_pass(sdfg, {})
    sdfg.expand_library_nodes()
    shutil.rmtree(os.path.join(".dacecache", sdfg.name), ignore_errors=True)
    sdfg.compile()  # raises CompilationError on failure


def test_the_device_file_defines_each_index_helper_once():
    """An allocation inside a kernel is dispatched to the CPU codegen directly; it must still register its
    index helpers against the device file, or a later nest in the same kernel file defines them again
    (``function "s_idx" has already been defined``). Checked on the text, so no GPU compiler is needed."""
    import collections
    import re

    sdfg = _prep(_vsum16)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,), assume_even=True)).apply_pass(sdfg, {})
    sdfg.expand_library_nodes()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        device = [obj.clean_code for obj in sdfg.generate_code() if "cuda" in obj.target.target_name]
    assert device, "no device file was generated"
    helpers = collections.Counter(re.findall(r"constexpr int64_t (\w+_idx)\(", device[0]))
    assert helpers, "no index helper in the device file, so this asserts nothing"
    assert all(count == 1 for count in helpers.values()), helpers


@pytest.mark.gpu
def test_gpu_reduction_uses_gpu_expansion():
    """A top-level fp16 scalar reduction (``out = sum(A)``) is kept as a
    GPU-scheduled map-exit WCR (``... -[CR:+]-> MapExit -[CR:+]-> out``), NOT lifted
    to a buffer + ``Reduce`` node. Codegen lowers that boundary WCR directly as a GPU
    block-reduce + one atomic per block -- the pure-WCR boundary form (see
    ``VectorizeMultiDim`` reduction handling; the ``Reduce``-node lift is the opt-in
    buffer form, dropped here). The map staying ``GPU_Device`` is what keeps the
    reduction on the device rather than a CPU horizontal fold; it compiles with the backend's compiler."""
    from dace.sdfg.nodes import MapExit

    sdfg = _prep(_vsum16)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,), assume_even=True)).apply_pass(sdfg, {})
    # The reduction stays a map-exit WCR (an in-edge to a MapExit carrying a CR).
    wcr_exits = [
        (st, n)
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for n in st.nodes()
        if isinstance(n, MapExit) and any(e.data is not None and e.data.wcr is not None for e in st.in_edges(n))
    ]
    assert wcr_exits, "expected the scalar sum to remain a map-exit WCR reduction"
    for st, mx in wcr_exits:
        assert st.entry_node(mx).map.schedule == ScheduleType.GPU_Device, (
            "reduction map must be GPU-scheduled so codegen emits the GPU block-reduce, not a CPU fold"
        )
    if _gpu_compiler_available():
        sdfg.expand_library_nodes()
        shutil.rmtree(os.path.join(".dacecache", sdfg.name), ignore_errors=True)
        sdfg.compile()


@dace.program
def _histogram(src: dace.float64[N], ip: dace.int64[N], bins: dace.float64[M]):
    for i in dace.map[0:N]:
        bins[ip[i]] += src[i]


@pytest.mark.gpu
def test_a_scatter_add_tile_adds_its_lanes_atomically():
    """Lanes whose indices repeat add into one bin: the tile scatter of a CUDA kernel adds atomically."""
    import cupy

    from dace.libraries.tileops import TileScatter

    sdfg = _histogram.to_sdfg(simplify=True)
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,))).apply_pass(sdfg, {})
    rng = np.random.default_rng(9)
    src, ip, bins = rng.random(1000), rng.integers(0, 17, 1000), cupy.zeros(17)
    expected = np.zeros(17)
    np.add.at(expected, ip, src)

    sdfg(src=cupy.asarray(src), ip=cupy.asarray(ip), bins=bins, N=1000, M=17)

    assert [n.wcr for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TileScatter)]
    assert np.allclose(bins.get(), expected)


@pytest.mark.gpu
def test_gpu_half2_lowers_to_native_f16x2(tmp_path):
    """The fp16 add tile lowers to a native packed two-lane fp16 instruction, not the scalar float fallback."""
    asm = _device_assembly(
        tmp_path,
        "__global__ void k(dace::float16* o, const dace::float16* a, const dace::float16* b) {\n"
        "  dace::tileops::tile_binop<dace::float16, 2, '+', false, false, false>(o, a, b, nullptr);\n}\n",
    )
    assert PACKED_F16_ADD[common.get_gpu_backend()] in asm, "fp16 tile add did not lower to packed fp16 SIMD"


@pytest.mark.gpu
def test_gpu_half2_reduce_lowers_to_native_f16x2(tmp_path):
    """The in-map fp16 horizontal reduce (``TileReduce`` -> ``dace::tileops::tile_reduce``) folds via packed
    two-lane fp16 add / max and returns a single ``__half``: neither backend has a "reduce half2 -> half"
    intrinsic, so cuda.h composes one, and the fold must use the packed ops, not the scalar fallback."""
    asm = _device_assembly(
        tmp_path,
        "__global__ void k(dace::float16* o, const dace::float16* a) {\n"
        "  o[0] = dace::tileops::tile_reduce<dace::float16, 8, '+'>(a);\n"
        "  o[1] = dace::tileops::tile_reduce<dace::float16, 8, 'M'>(a);\n}\n",
    )
    backend = common.get_gpu_backend()
    assert PACKED_F16_ADD[backend] in asm, "fp16 tile_reduce(+) did not fold via packed fp16 add"
    assert PACKED_F16_MAX[backend] in asm, "fp16 tile_reduce(max) did not fold via packed fp16 max"


@pytest.mark.gpu
@pytest.mark.parametrize("width", [4, 8])
def test_gpu_vectorize_width_gt2_numeric(width):
    """Widths > 2 (4, 8) tile the GPU map by ``width`` and compute correctly, using the SAME
    half2 fast path as width 2 (two fp16 lanes per instruction, looping ``i += 2`` to emit
    ``width / 2`` consecutive half2 ops) -- still one strided ``0:N:width`` GPU_Device map
    (assume_even), numerically exact for a divisible extent."""
    import cupy
    import numpy as np

    sdfg = _prep(_add16)
    rng = np.random.default_rng(42)
    sdfg.name = f"add16_w{width}"
    VectorizeGPUMultiDim(VectorizeConfig(widths=(width,), assume_even=True)).apply_pass(sdfg, {})
    maps = _inner_maps(sdfg)
    assert len(maps) == 1, f"assume_even keeps one map; got {len(maps)}"
    n = 8 * width  # a multiple of the width (assume_even)
    A = rng.random(n).astype(np.float16)
    B = rng.random(n).astype(np.float16)
    dA, dB, dC = cupy.asarray(A), cupy.asarray(B), cupy.zeros(n, cupy.float16)
    sdfg(A=dA, B=dB, C=dC, N=n)
    assert np.allclose(dC.get().astype(np.float32), (A + B).astype(np.float32), rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("width", [4, 8])
def test_gpu_half2_wide_emits_width_over_2_f16x2(tmp_path, width):
    """A wide fp16 tile (width 4 / 8) uses the SAME half2 fast path as width 2: the per-tile binop lowers to
    exactly ``width / 2`` packed fp16 adds (the half2 branch loops ``i += 2``, ``#pragma unroll``), not a
    per-lane scalar fallback."""
    asm = _device_assembly(
        tmp_path,
        "__global__ void k(dace::float16* o, const dace::float16* a, const dace::float16* b) {\n"
        f"  dace::tileops::tile_binop<dace::float16, {width}, '+', false, false, false>(o, a, b, nullptr);\n}}\n",
    )
    n = asm.count(PACKED_F16_ADD[common.get_gpu_backend()])
    assert n == width // 2, f"width {width} fp16 add expected {width // 2} packed fp16 adds, got {n}"


@pytest.mark.gpu
def test_gpu_multidim_k2_runs():
    """A K=2 (2D) GPU tile -- ``widths=(2, 2)`` tiles BOTH innermost axes -- compiles and runs
    correctly on the device. K>=2 lowers each tile op to the portable ``pure`` per-lane body
    inside the ``GPU_Device`` kernel (the half2 SIMD intrinsic applies to the single innermost
    contiguous axis, K=1); still one strided map per axis (assume_even) and numerically exact."""
    import cupy
    import numpy as np

    rng = np.random.default_rng(42)
    sdfg = _prep(_add16)
    sdfg.name = "add16_k2"
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2, 2))).apply_pass(sdfg, {})
    n = 16  # a multiple of 2 on both tiled axes (assume_even)
    A = rng.random((n, n)).astype(np.float16)
    B = rng.random((n, n)).astype(np.float16)
    dA, dB, dC = cupy.asarray(A), cupy.asarray(B), cupy.zeros((n, n), cupy.float16)
    sdfg(A=dA, B=dB, C=dC, N=n)
    assert np.allclose(dC.get().astype(np.float32), (A + B).astype(np.float32), rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("group", [TileGroup.BLOCK, TileGroup.THREAD])
def test_gpu_vectorize_sum_numeric(group: TileGroup):
    """A vectorized fp16 sum adds each partial into the result once. A reduction keeps one thread's register tiles
    even when block tiles are asked for. The values are small integers, so every partial sum is exact in fp16."""
    import cupy

    sdfg = _prep(_vsum16)
    sdfg.name = f"vsum16_{group.name.lower()}"
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,), assume_even=True, tile_group=group)).apply_pass(sdfg, {})
    tiles = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, TILE_NODE_TYPES)]
    assert tiles and all(node.group is TileGroup.THREAD for node in tiles)
    n = 1000
    A = np.random.default_rng(42).integers(0, 2, n).astype(np.float16)
    out = cupy.zeros(1, cupy.float16)
    sdfg(A=cupy.asarray(A), out=out, N=n)
    assert float(out.get()[0]) == float(A.astype(np.float32).sum())


if __name__ == "__main__":
    import tempfile

    test_assume_even_single_strided_gpu_map_no_mask()
    test_a_block_tile_bounds_its_lanes_only_where_nothing_else_keeps_it_inside_its_map(True, True)
    test_a_block_tile_bounds_its_lanes_only_where_nothing_else_keeps_it_inside_its_map(False, False)
    test_deferred_tile_nodes_are_cuda_stamped(TileGroup.BLOCK, "CUDA (block)", 2)
    test_deferred_tile_nodes_are_cuda_stamped(TileGroup.THREAD, "cuda", 1)
    test_scalar_cast_constant_broadcasts()
    test_a_narrow_float_outside_numpy_s_hierarchy_still_vectorizes()
    test_gpu_half2_emits_tile_ops_in_device_tu()
    test_gpu_half2_compiles("add16", _add16)
    test_gpu_half2_compiles("jacobi2d16", _jacobi2d16)
    test_gpu_half2_compiles("heat3d16", _heat3d16)
    test_the_device_file_defines_each_index_helper_once()
    test_gpu_reduction_uses_gpu_expansion()
    test_a_scatter_add_tile_adds_its_lanes_atomically()
    test_gpu_half2_lowers_to_native_f16x2(Path(tempfile.mkdtemp()))
    test_gpu_half2_reduce_lowers_to_native_f16x2(Path(tempfile.mkdtemp()))
    test_gpu_vectorize_width_gt2_numeric(4)
    test_gpu_vectorize_width_gt2_numeric(8)
    test_gpu_half2_wide_emits_width_over_2_f16x2(Path(tempfile.mkdtemp()), 4)
    test_gpu_half2_wide_emits_width_over_2_f16x2(Path(tempfile.mkdtemp()), 8)
    test_gpu_multidim_k2_runs()
    test_gpu_vectorize_sum_numeric(TileGroup.BLOCK)
    test_gpu_vectorize_sum_numeric(TileGroup.THREAD)
