# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end checks that K=1 tile ops lower through the per-ISA tile functions
(:mod:`dace.tile_functions`), not just the scalar reference.

For each host-supported ISA the K=1 axpy must (a) compile + run + match numpy,
and (b) actually define and call the chosen backend's function -- proving the ISA
expansion was selected, rather than silently falling back to ``pure``.
"""

import os
import re

import numpy as np
import pytest

import dace
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import (
    VectorizeCPUMultiDim,
)
from tests.corpus.tsvc import tsvc


def _host_flags():
    """Return the set of x86 CPU feature flags from ``/proc/cpuinfo`` (empty on
    non-Linux / non-x86)."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


FLAGS = _host_flags()
# (target_isa, required cpuinfo flag, expected backend).
ISA_CASES = [
    (ISA.AVX512, "avx512f", "avx512"),
    (ISA.AVX2, "avx2", "avx2"),
]


def assert_calls_backend(code: str, kind: str, backend: str) -> None:
    """``code`` defines and calls a ``kind`` tile function of ``backend``."""
    definition = re.search(rf"static inline [^\n]*void (tile_{kind}_\w+_{backend})\(", code)
    assert definition is not None, f"no {kind} function of {backend} defined"
    assert code.count(f"{definition.group(1)}(") >= 2, f"{definition.group(1)} defined but not called"


def _k1_axpy_sdfg(name):
    """K=1 axpy ``C[i] = A[i] + B[i]`` (unique name per case for parallel runs)."""
    N = dace.symbol("N")
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", (N,), dace.float64)
    sdfg.add_array("B", (N,), dace.float64)
    sdfg.add_array("C", (N,), dace.float64)
    state = sdfg.add_state("main")
    state.add_mapped_tasklet(
        "axpy",
        {"i": "0:N"},
        {"_a": dace.Memlet("A[i]"), "_b": dace.Memlet("B[i]")},
        "_c = _a + _b",
        {"_c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("isa,flag,backend", ISA_CASES)
# Reproducer: feat(tileops): TileUnop + max/min + full prep prefix; fix RRA wcr/map-body guard (2ef9b8f3eb)
def test_k1_axpy_isa_backend(isa, flag, backend):
    """K=1 axpy under ``target_isa=<ISA>`` calls the ISA tile function and matches numpy."""
    if flag not in FLAGS:
        pytest.skip(f"host lacks {flag}")
    sdfg = _k1_axpy_sdfg(f"e2e_k1_axpy_{isa.name.lower()}")
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=isa)).apply_pass(sdfg, {})
    sdfg.validate()
    csdfg = sdfg.compile()
    cpp = os.path.join(sdfg.build_folder, "src", "cpu", sdfg.name + ".cpp")
    with open(cpp) as f:
        code = f.read()
    assert_calls_backend(code, "binop", backend)

    rng = np.random.default_rng(seed=tsvc.stable_seed(isa))
    for n in (8, 50, 64, 70):  # aligned, tail, multi-chunk, tail
        A = rng.random(n)
        B = rng.random(n)
        C = np.zeros(n)
        csdfg(A=A, B=B, C=C, N=n)
        np.testing.assert_allclose(C, A + B, rtol=0, atol=0)


# (target_isa, required cpuinfo flag (None = always available), backend).
# SCALAR is always exercised; the SIMD cases skip when the host lacks the flag.
MASKGEN_CASES = [(ISA.SCALAR, None, "scalar")] + ISA_CASES


@pytest.mark.parametrize("isa,flag,backend", MASKGEN_CASES)
def test_k1_mask_gen_isa_backend(isa, flag, backend):
    """A non-divisible masked-remainder axpy lowers ``TileMaskGen`` through the
    per-ISA tile function: the iteration mask's ``base + l < ub`` compare becomes
    the ``tile_maskgen`` function (not the scalar pure loop), and
    the masked load/store read it. Verified against numpy over aligned + non-
    divisible (masked-remainder) sizes."""
    if flag is not None and flag not in FLAGS:
        pytest.skip(f"host lacks {flag}")
    sdfg = _k1_axpy_sdfg(f"e2e_k1_maskgen_{isa.name.lower()}")
    VectorizeCPUMultiDim(
        VectorizeConfig(widths=(8,), target_isa=isa, remainder_strategy=RemainderStrategy.MASKED_TAIL)
    ).apply_pass(sdfg, {})
    sdfg.validate()
    csdfg = sdfg.compile()
    cpp = os.path.join(sdfg.build_folder, "src", "cpu", sdfg.name + ".cpp")
    with open(cpp) as f:
        code = f.read()
    assert_calls_backend(code, "maskgen", backend)
    rng = np.random.default_rng(seed=tsvc.stable_seed(("maskgen", isa)))
    for n in (8, 22, 64, 70):  # aligned + non-divisible tails (masked remainder fires)
        A = rng.random(n)
        B = rng.random(n)
        C = np.zeros(n)
        csdfg(A=A, B=B, C=C, N=n)
        np.testing.assert_allclose(C, A + B, rtol=0, atol=0)


def _k1_masked_ite_sdfg(name):
    """K=1 data-dependent select ``C[i] = A[i]*2 if A[i]>B[i] else B[i]+1``
    (unique name per case for parallel runs)."""
    N = dace.symbol("N")

    @dace.program
    def masked_select(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
        for i in dace.map[0:N]:
            if A[i] > B[i]:
                C[i] = A[i] * 2.0
            else:
                C[i] = B[i] + 1.0

    sdfg = masked_select.to_sdfg(simplify=True)
    sdfg.name = name
    return sdfg


@pytest.mark.parametrize("isa,flag,backend", MASKGEN_CASES)
# Reproducer: fix(vectorization): emit TileMaskGen in a dominating start state (ITE+masked-remainder) (1fa7c27d35)
def test_k1_masked_ite_isa_backend(isa, flag, backend):
    """A data-dependent ``if`` (-> ``TileITE``) under a masked remainder lowers
    ``TileMaskGen`` through the per-ISA function AND reads the iteration mask from a
    state that dominates every then/else/apply-ITE branch.

    Regression guard for the masked-tail + ITE uninitialized-``_tile_iter_mask`` bug:
    the mask producer used to land in one branch's state (``compute_else_if``), so
    the other branches read it uninitialized (flaky lane writes). The fix emits the
    mask in a dedicated dominating ``_tile_mask_init`` start state. Verified
    bit-exact against numpy over aligned + non-divisible (masked-remainder) sizes."""
    if flag is not None and flag not in FLAGS:
        pytest.skip(f"host lacks {flag}")
    sdfg = _k1_masked_ite_sdfg(f"e2e_k1_maskite_{isa.name.lower()}")
    VectorizeCPUMultiDim(
        VectorizeConfig(
            widths=(8,), target_isa=isa, remainder_strategy=RemainderStrategy.MASKED_TAIL, branch_mode=BranchMode.MERGE
        )
    ).apply_pass(sdfg, {})
    sdfg.validate()
    csdfg = sdfg.compile()
    cpp = os.path.join(sdfg.build_folder, "src", "cpu", sdfg.name + ".cpp")
    with open(cpp) as f:
        code = f.read()
    assert_calls_backend(code, "maskgen", backend)
    rng = np.random.default_rng(seed=tsvc.stable_seed(("maskite", isa)))
    for n in (8, 22, 64, 70):  # aligned + non-divisible tails (masked remainder fires)
        A = rng.random(n)
        B = rng.random(n)
        C = np.zeros(n)
        csdfg(A=A, B=B, C=C, N=n)
        np.testing.assert_allclose(C, np.where(A > B, A * 2.0, B + 1.0), rtol=0, atol=0)
