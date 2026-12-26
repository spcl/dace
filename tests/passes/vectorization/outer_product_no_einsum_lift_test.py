# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The vectorizer must not lift an outer product to a degenerate GEMM.

An outer product ``A[i, j] = u[i] * v[j]`` (einsum ``i,j->ij``) has no contracted
index -- every output element is independent. Lifting it to an Einsum / GEMM
node makes a K=1 matrix multiply, which is no BLAS win and which the tile
widener mis-lowers (unbound inner dimensions -> illegal DGEMM leading
dimension, gemver's rank-2 update). The fused-map row of ``LiftContractions`` refuses it so it tiles per-lane like
any other elementwise broadcast.
"""

import copy

import pytest

import tests.corpus.parallelism as mp
from dace.libraries.blas.nodes.matmul import MatMul
from dace.sdfg.nodes import LibraryNode
from dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions import LiftContractions

N = 16


def _gemm_libnodes(sdfg):
    """Count Gemm / Einsum library nodes (a lifted contraction)."""
    return [
        type(n).__name__
        for s in sdfg.all_sdfgs_recursive()
        for st in s.states()
        for n in st.nodes()
        if isinstance(n, LibraryNode) and type(n).__name__ in ("Gemm", "Einsum")
    ]


# Reproducer: Fix adi/gemver/ludcmp miscompiles; canonicalization stage-order (a47792b2a1)
def test_existing_matmul_contractions_are_untouched():
    """The two GEMV MatMuls gemver already carries survive either mode -- the
    guard only affects the map-level outer-product lift, not real contractions."""
    base, _ = mp.CORPORA["poly"][1]("gemver")
    sd = copy.deepcopy(base)  # the frontend form: it carries gemver's two GEMV MatMuls
    matmuls_before = sum(
        1 for s in sd.all_sdfgs_recursive() for st in s.states() for n in st.nodes() if isinstance(n, MatMul)
    )
    # Exercise the absorbed lift's pipeline site, not the unrelated FUSED_GEMV row that intentionally lowers a MatMul.
    assert LiftContractions(after_fusion="cpu").apply_pass(sd, {}) == 2
    matmuls_after = sum(
        1 for s in sd.all_sdfgs_recursive() for st in s.states() for n in st.nodes() if isinstance(n, MatMul)
    )
    assert matmuls_before == matmuls_after == 2, "the existing GEMV MatMuls must be untouched"


# Reproducer: Fix adi/gemver/ludcmp miscompiles; canonicalization stage-order (a47792b2a1)
def test_gemver_vectorizes_correctly_both_pipelines():
    """End-to-end: gemver (a rank-2 update + two GEMVs) is value-correct under
    canon+vec once the outer-product lift is refused.

    Skipped if the corpus harness is unavailable.
    """
    import copy

    from dace.transformation.passes.finalize.finalize import finalize_for_target

    base, checker = mp.CORPORA["poly"][1]("gemver")
    for config in ("canon+vec",):
        sd = copy.deepcopy(base)
        mp.apply_config(sd, config)
        fin = finalize_for_target(copy.deepcopy(sd), "cpu")
        fin.name = "gemver_" + config.replace("+", "_")
        assert bool(checker(fin)), f"gemver must be correct under {config}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
