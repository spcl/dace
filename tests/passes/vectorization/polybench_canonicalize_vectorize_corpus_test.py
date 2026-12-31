# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""polybench corpus: canonicalize / canonicalize+vectorize, value-preserving.

For every polybench kernel (see :mod:`tests.corpus.polybench`) the corpus builds a
fresh SDFG from the python frontend, runs ``canon_vec`` (canonicalize then multi-dim
vectorize, round-robin knob), and checks it end-to-end against the untransformed
baseline run (polybench ships no numpy oracle, so this is a value-preservation check).
Canonicalization alone is checked over the same kernels by
:mod:`tests.passes.canonicalize.canonicalize_numerical_corpus_test`.

(``auto_optimize`` phases are intentionally omitted -- canon+vectorize is the
must-pass path here.)
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import copy

import pytest

from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim
from tests.corpus.polybench import polybench
from tests.passes.vectorization.tile_assertions import assert_tiled_unless_pinned

KERNELS = [k.name for k in polybench.collect()]
LAPACK_KERNELS = frozenset(k.name for k in polybench.collect() if k.lapack)
PHASES = ("canon_vec",)

#: Kernels this knob set leaves with no tile lib node, measured after canonicalize. Pinned exactly: the
#: ``canon_vec`` comparison alone passes on a refusal, which hands back the un-tiled graph.
UNTILED_KERNELS = frozenset(
    {
        "atax",
        "bicg",
        "doitgen",
        "k3mm",
        "syr2k",
        "syrk",
        "trisolv",
    }
)


def _cases():
    return [
        pytest.param(name, phase, id=f"{name}-{phase}", marks=pytest.mark.lapack if name in LAPACK_KERNELS else ())
        for name in KERNELS
        for phase in PHASES
    ]


# Round-robin multidim knob set (one config per kernel by index), mirroring the
# TSVC / npbench corpus tests. The SIMD ISA is the HOST's best runnable one
# (``detect_host_isa`` -> AVX512 / AVX2 / ARM_SVE / ARM_NEON / SCALAR), NOT a
# hardcoded AVX-512: vectorization enforces arch-native, so a forced non-host ISA
# would SIGILL at runtime (see ``dace.libraries.tileops.dispatch.host_supported_isas``).
HOST_ISA = detect_host_isa()
MULTIDIM_KNOBS = [
    dict(target_isa=HOST_ISA, remainder_strategy=RemainderStrategy.MASKED_TAIL, branch_mode=BranchMode.MERGE),
    dict(target_isa=ISA.SCALAR, remainder_strategy=RemainderStrategy.SCALAR_POSTAMBLE, branch_mode=BranchMode.MERGE),
    dict(target_isa=HOST_ISA, remainder_strategy=RemainderStrategy.FULL_MASK, branch_mode=BranchMode.MERGE),
    dict(target_isa=ISA.SCALAR, remainder_strategy=RemainderStrategy.MASKED_TAIL, branch_mode=BranchMode.FP_FACTOR),
]

BASE: dict = {}


def _multidim_pass(name):
    knobs = MULTIDIM_KNOBS[KERNELS.index(name) % len(MULTIDIM_KNOBS)]
    return VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), **knobs))


def _base(name):
    """Memoized ``(canon_sdfg, call_arrays, psize, reference)`` for one kernel."""
    if name not in BASE:
        kernel = polybench.collect(name=name)[0]
        call_arrays, psize = polybench.make_inputs(kernel)
        ref = polybench.reference(kernel, call_arrays, psize)
        sdfg = polybench.fresh_sdfg(kernel)
        canonicalize(sdfg, validate=True)
        BASE[name] = (sdfg, call_arrays, psize, ref)
    return BASE[name]


@pytest.mark.parametrize("name,phase", _cases())
# Reproducer: fix(canonicalize): 6 root-cause fixes (+12 corpus kernels) + structured npbench/polybench... (0f2f9d30f4)
def test_polybench_corpus(name, phase):
    canon, call_arrays, psize, ref = _base(name)
    sdfg = copy.deepcopy(canon)
    if phase == "canon_vec":
        _multidim_pass(name).apply_pass(sdfg, {})
        assert_tiled_unless_pinned(sdfg, canon, name, UNTILED_KERNELS)
    # Per-(kernel, phase) name: concurrent xdist builds must not share .dacecache (race -> spurious
    # CompilationError), matching :mod:`tests.passes.vectorization.polybench_normalize_wcr_corpus_test`.
    sdfg.name = f"{sdfg.name}_{phase}"
    sdfg.validate()
    got = polybench.run(sdfg, call_arrays, psize)
    assert polybench.outputs_match(ref, got), f"{name}/{phase}: output diverges from baseline"


#: The kernels that iterate a sweep over time. Canonicalize skews and tiles one, and a skewed tile has empty rows.
SWEEP_KERNELS = ("adi", "fdtd_2d", "heat_3d", "jacobi_1d", "jacobi_2d", "seidel_2d")
#: The knobs that split a map into whole tiles and a remainder
SPLIT_KNOBS = MULTIDIM_KNOBS[:2]


# Reproducer: seidel_2d was wrong with every split remainder, and the round robin above gives it the full mask
@pytest.mark.parametrize("knobs", SPLIT_KNOBS, ids=lambda knobs: knobs["remainder_strategy"].name.lower())
@pytest.mark.parametrize("name", SWEEP_KERNELS)
def test_a_sweep_with_a_split_remainder(name, knobs):
    """The values of a kernel with a time loop, vectorized with each split remainder, match the baseline."""
    kernel = polybench.collect(name=name)[0]
    # The whole mini size: a grid clamped to ``SIZE_CAP`` is too small for a tile with an empty row
    call_arrays, psize = polybench.make_inputs(kernel, size_index=0, cap=None)
    ref = polybench.reference(kernel, call_arrays, psize)
    sdfg = copy.deepcopy(_base(name)[0])
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), **knobs)).apply_pass(sdfg, {})
    sdfg.name = f"{sdfg.name}_{knobs['remainder_strategy'].name.lower()}"
    assert polybench.outputs_match(ref, polybench.run(sdfg, call_arrays, psize))


if __name__ == "__main__":
    for name in KERNELS:
        test_polybench_corpus(name, "canon_vec")
    for name in SWEEP_KERNELS:
        for knobs in SPLIT_KNOBS:
            test_a_sweep_with_a_split_remainder(name, knobs)
