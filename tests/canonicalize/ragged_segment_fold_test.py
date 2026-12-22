# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Folds into the rows of a ragged segment ``[offsets[b], offsets[b + 1])``, ``offsets`` declared nondecreasing: each
iteration of the parallel map over ``b`` owns its segment, so the CPU form folds with plain updates, not atomics."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target

NB, H, D, T = (dace.symbol(s) for s in ("NB", "H", "D", "T"))


@dace.program
def ragged_rows(offsets: dace.int64[NB + 1], x: dace.float64[T, H, D], out: dace.float64[T, H, D]):
    for b in range(NB):
        start = offsets[b]
        length = offsets[b + 1] - start
        for h in range(H):
            for i in range(length):
                out[start + i, h, :] = 0.0
                for j in range(length):
                    w = np.sum(x[start + i, h, :] * x[start + j, h, :])
                    out[start + i, h, :] += w * x[start + j, h, :]


def canonical_cpu(nondecreasing: bool) -> dace.SDFG:
    ragged_rows.facts = {}
    if nondecreasing:
        zero, last = symbolic.pystr_to_symbolic("0"), symbolic.pystr_to_symbolic("NB")
        ragged_rows.facts = {"offsets": [symbolic.Premise(symbolic.FactKind.ORDER, zero, last)]}
    sdfg = ragged_rows.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    return sdfg


def test_a_fold_into_a_nondecreasing_segment_needs_no_atomic():
    """Without the fact two segments may overlap: the parallel map over ``b`` runs only where a runtime check finds
    ``offsets`` nondecreasing, and no reduction clause privatizes ``out``."""
    code = "\n".join(obj.clean_code for obj in canonical_cpu(True).generate_code())
    assert "#pragma omp parallel for" in code and "reduce_atomic" not in code
    code = "\n".join(obj.clean_code for obj in canonical_cpu(False).generate_code())
    assert "if ((offsets_descents == 0))" in code, code
    assert "reduction(+:out" not in code, code


def ragged_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    offsets = np.array([0, 3, 3, 40, 41, 100], dtype=np.int64)
    x = np.random.default_rng(0).uniform(-1.0, 1.0, (int(offsets[-1]), 3, 5))
    expected = np.zeros_like(x)
    for b in range(len(offsets) - 1):
        seg = x[offsets[b] : offsets[b + 1]]
        expected[offsets[b] : offsets[b + 1]] = np.einsum("ihd,jhd,jhe->ihe", seg, seg, seg)
    return offsets, x, expected


def test_a_fold_into_a_nondecreasing_segment_matches_numpy():
    offsets, x, expected = ragged_inputs()
    out = np.zeros_like(x)
    canonical_cpu(True)(offsets=offsets, x=x, out=out, NB=len(offsets) - 1, H=3, D=5, T=int(offsets[-1]))
    np.testing.assert_allclose(out, expected, rtol=1e-12)


# Reproducer: without the fact, a reduction clause on the b map added what ``out`` held to every row it overwrote
@pytest.mark.parametrize("nondecreasing", [True, False])
def test_a_fold_into_a_segment_overwrites_what_out_held(nondecreasing: bool):
    offsets, x, expected = ragged_inputs()
    out = np.ones_like(x)
    canonical_cpu(nondecreasing)(offsets=offsets, x=x, out=out, NB=len(offsets) - 1, H=3, D=5, T=int(offsets[-1]))
    np.testing.assert_allclose(out, expected, rtol=1e-12)


if __name__ == "__main__":
    test_a_fold_into_a_nondecreasing_segment_needs_no_atomic()
    test_a_fold_into_a_nondecreasing_segment_matches_numpy()
    test_a_fold_into_a_segment_overwrites_what_out_held(True)
    test_a_fold_into_a_segment_overwrites_what_out_held(False)
