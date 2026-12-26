# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A compaction guarded by a negated boolean (QE ``cegterg``'s ``if not conv[i]``) offloads: the per-block count
``run + taken`` becomes ``run + (not conv_index)`` once both scalars are symbols, which SymPy could not add."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def unconverged(conv: dace.bool[N], unconv: dace.int64[N], count: dace.int64[1]):
    np_ = 0
    for i in range(N):
        if not conv[i]:
            unconv[np_] = i
            np_ = np_ + 1
    count[0] = np_


def offloaded() -> dace.SDFG:
    sdfg = unconverged.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    return sdfg


def test_a_negated_truth_value_added_to_a_count_parses_as_zero_or_one():
    run, taken = symbolic.symbol("run"), symbolic.symbol("taken")
    parsed = symbolic.pystr_to_symbolic("run + (not taken)")
    assert parsed == run + symbolic.IfExpr(~taken, 1, 0)
    assert symbolic.pystr_to_symbolic(symbolic.symstr(parsed)) == parsed


def test_a_compaction_under_a_negated_mask_offloads():
    sdfg = offloaded()
    assert sdfg.generate_code()


@pytest.mark.gpu
def test_a_compaction_under_a_negated_mask_matches_numpy_on_the_gpu():
    cupy = pytest.importorskip("cupy")
    conv = np.random.default_rng(0).random(3000) < 0.4
    unconv = cupy.full(conv.size, -1, dtype=np.int64)
    count = cupy.zeros(1, dtype=np.int64)
    offloaded()(conv=cupy.asarray(conv), unconv=unconv, count=count, N=conv.size)
    expected = np.flatnonzero(~conv)
    assert int(count[0]) == expected.size
    assert np.array_equal(cupy.asnumpy(unconv[: expected.size]), expected)


if __name__ == "__main__":
    test_a_negated_truth_value_added_to_a_count_parses_as_zero_or_one()
    test_a_compaction_under_a_negated_mask_offloads()
    test_a_compaction_under_a_negated_mask_matches_numpy_on_the_gpu()
