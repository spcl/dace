# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fused multiply-add: the ``a*b + c`` -> ``fma`` fusion pass, its ``TileFMA`` lowering, and the
native FMA it emits per backend (scalar ``std::fma`` / AVX ``_mm*_fmadd`` / CUDA ``__hfma2``).

The fusion is OPT-IN (``VectorizeConfig.fuse_multiply_add``): a fused single-rounding differs from
the separate ``*`` then ``+`` (and a NumPy reference) by up to one ULP, so results are compared
with a tolerance, never bit-exact.
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np
import pytest

import dace
from dace.codegen.common import get_gpu_backend
from dace.libraries.tileops import TileBinop, TileFMA
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.symbolic import fma, pystr_to_symbolic
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.fuse_multiply_add import FuseMultiplyAdd
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim, VectorizeGPUMultiDim
from tests.gpu_device_compile import PACKED_HALF_FMA, device_compile

N = dace.symbol("N")
M = dace.symbol("M")
#: The host's best runnable SIMD ISA; vectorization enforces arch-native, so a hardcoded AVX-512
#: would SIGILL-refuse on an AVX2-only or ARM host.
HOST_ISA = detect_host_isa()


def _axpy(dt):

    @dace.program
    def axpy(A: dt[M, N], B: dt[M, N], C: dt[M, N]):
        for i, j in dace.map[0:M, 0:N]:
            C[i, j] = A[i, j] * B[i, j] + A[i, j]

    return axpy


def _count(sdfg, node_type):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, node_type))


def test_fma_symbolic_function():
    """``fma`` is a SymPy function: it folds constants (``a*b + c``) and stays symbolic on symbols."""
    assert int(fma(2, 3, 4)) == 10
    e = pystr_to_symbolic("fma(a, b, c)")
    assert str(e) == "fma(a, b, c)"
    assert {str(s) for s in e.free_symbols} == {"a", "b", "c"}
    # 'fma' is a recognised built-in function name, not a per-lane symbol.
    from dace.symbolic import builtin_userfunctions

    assert "fma" in builtin_userfunctions()


def test_fuse_pass_rewrites_mul_add_to_fma():
    """``t = a*b ; d = t + c`` (single-use ``t``) -> one ``fma`` tasklet; no residual ``*`` / ``+``."""
    from dace.sdfg.nodes import Tasklet

    sdfg = _axpy(dace.float64).to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    assert FuseMultiplyAdd().apply_pass(sdfg, {}) == 1
    fmas = [t for t, _ in sdfg.all_nodes_recursive() if isinstance(t, Tasklet) and "fma(" in t.code.as_string]
    assert len(fmas) == 1
    resid = [
        t
        for t, _ in sdfg.all_nodes_recursive()
        if isinstance(t, Tasklet)
        and ("*" in t.code.as_string or (" + " in t.code.as_string and "fma" not in t.code.as_string))
    ]
    assert not resid, f"residual mul/add tasklets: {[t.code.as_string for t in resid]}"


def test_fuse_pass_refuses_reused_intermediate():
    """A product read TWICE (not a single-use intermediate) must NOT be fused into an FMA."""
    from dace.sdfg.nodes import Tasklet

    @dace.program
    def prog(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N], D: dace.float64[N]):
        for i in dace.map[0:N]:
            t = A[i] * B[i]
            C[i] = t + A[i]
            D[i] = t + B[i]

    sdfg = prog.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    applied = FuseMultiplyAdd().apply_pass(sdfg, {})
    assert applied is None, "a reused product must not fuse"
    assert not [t for t, _ in sdfg.all_nodes_recursive() if isinstance(t, Tasklet) and "fma(" in t.code.as_string]


def test_tile_fma_registered():
    """``TileFMA`` exposes the pure + all six ISA expansions."""
    node = TileFMA("fma", widths=[8], kind_a="Tile", kind_b="Tile", kind_c="Tile")
    impls = set(node.implementations)
    assert {"pure", "scalar", "avx512", "avx2", "neon", "sve", "cuda"} <= impls
    assert node.default_implementation == "pure"


def fma_lowers_and_runs(isa, dt):
    """``fuse_multiply_add`` -> the CPU vectorizer emits ``TileFMA`` (no ``TileBinop``) and runs
    within FMA rounding of ``a*b + c``."""
    sdfg = _axpy(dt).to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=isa, fuse_multiply_add=True)).apply_pass(sdfg, {})
    assert _count(sdfg, TileFMA) >= 1
    assert _count(sdfg, TileBinop) == 0
    sdfg.expand_library_nodes()
    sdfg.name = f"fma_cpu_{isa.name}_{dt.to_string()}"
    rng = np.random.default_rng(0)
    A = rng.random((16, 64)).astype(dt.type)
    B = rng.random((16, 64)).astype(dt.type)
    C = np.zeros((16, 64), dt.type)
    sdfg(A=A, B=B, C=C, M=16, N=64)
    assert np.allclose(C.astype(np.float64), (A * B + A).astype(np.float64), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("dt", [dace.float32, dace.float64])
def test_cpu_fma_lowers_and_runs(dt):
    """The portable contract, pinned to the SCALAR backend so the assertions do not depend on
    which SIMD unit this host happens to have."""
    fma_lowers_and_runs(ISA.SCALAR, dt)


@pytest.mark.host_isa
@pytest.mark.parametrize("dt", [dace.float32, dace.float64])
# Reproducer: Make the vectorization tests fail when the vectorizer does nothing (336e09f74c)
def test_cpu_fma_lowers_and_runs_on_the_host_isa(dt):
    """The same contract on whatever ``detect_host_isa`` reports -- a machine-dependent case, so
    it is marked rather than folded into the portable parametrization, where a SCALAR host made it
    a byte-for-byte duplicate racing the same ``.dacecache`` directory."""
    fma_lowers_and_runs(HOST_ISA, dt)


def test_cpu_fma_off_by_default():
    """Without the flag the pipeline keeps the plain ``*`` / ``+`` (bit-exact, no FMA)."""
    sdfg = _axpy(dace.float32).to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=HOST_ISA)).apply_pass(sdfg, {})
    assert _count(sdfg, TileFMA) == 0


@pytest.mark.gpu
def test_gpu_fma_lowers_to_native_packed_half_fma(tmp_path):
    """A width-8 fp16 ``tile_fma`` lowers to the native packed half FMA (four half2 FMAs: ``fma.rn.f16x2`` on CUDA,
    ``v_pk_fma_f16`` on HIP), NOT a separate packed multiply and add -- verified in the device assembly."""
    src = (
        '#include "dace/dace.h"\n#include "dace/tile_ops/cuda.h"\n'
        "__global__ void k(dace::float16* o, const dace::float16* a, const dace::float16* b,\n"
        "                  const dace::float16* c) {\n"
        "  dace::tileops::tile_fma<dace::float16, 8, false, false, false, false>(o, a, b, c, nullptr);\n}\n"
    )
    build = device_compile(src, tmp_path, assembly=True)
    assert build.result.returncode == 0, build.result.stderr
    assert PACKED_HALF_FMA[get_gpu_backend()] in build.output.read_text(), "fp16 tile_fma did not lower to a packed FMA"


@pytest.mark.gpu
def test_gpu_fma_runs_fp16():
    """The fp16 GPU vectorizer with ``fuse_multiply_add`` lowers ``A*B + A`` to ``TileFMA`` and
    runs correctly on the device (within fp16 rounding)."""
    import cupy

    sdfg = _axpy(dace.float16).to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(8,), fuse_multiply_add=True)).apply_pass(sdfg, {})
    assert _count(sdfg, TileFMA) >= 1
    sdfg.name = "fma_gpu_run_f16"
    n = 64
    rng = np.random.default_rng(0)
    A = rng.random((16, n)).astype(np.float16)
    B = rng.random((16, n)).astype(np.float16)
    dA, dB, dC = cupy.asarray(A), cupy.asarray(B), cupy.zeros((16, n), cupy.float16)
    sdfg(A=dA, B=dB, C=dC, M=16, N=n)
    ref = A.astype(np.float32) * B.astype(np.float32) + A.astype(np.float32)
    assert np.allclose(dC.get().astype(np.float32), ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    test_fma_symbolic_function()
    test_fuse_pass_rewrites_mul_add_to_fma()
    test_fuse_pass_refuses_reused_intermediate()
    test_tile_fma_registered()
    test_cpu_fma_off_by_default()
    for dt in (dace.float32, dace.float64):
        test_cpu_fma_lowers_and_runs(dt)
        test_cpu_fma_lowers_and_runs_on_the_host_isa(dt)
    test_gpu_fma_lowers_to_native_packed_half_fma(Path(tempfile.mkdtemp()))
    test_gpu_fma_runs_fp16()
    print("fma fusion tests ok")
