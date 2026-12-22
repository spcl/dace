# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The lanes of a block-tiled kernel stride the whole flattened space of a collapsed inner map, not its last axis."""

import numpy as np
import pytest

import dace
from dace import dtypes, symbolic
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

NB, H, T = (dace.symbol(s) for s in ("NB", "H", "T"))


@dace.program
def ragged_heads(offsets: dace.int64[NB + 1], x: dace.float64[T, H], out: dace.float64[T, H]):
    for b in range(NB):
        start = offsets[b]
        length = offsets[b + 1] - start
        for h in range(H):
            for i in range(length):
                s = 0.0
                for j in range(length):
                    s += x[start + j, h] * (i + 1)
                out[start + i, h] = s


def canonical_ragged_heads() -> dace.SDFG:
    zero, last = symbolic.pystr_to_symbolic("0"), symbolic.pystr_to_symbolic("NB")
    ragged_heads.facts = {"offsets": [symbolic.Premise(symbolic.FactKind.ORDER, zero, last)]}
    sdfg = ragged_heads.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    return sdfg


def test_the_lanes_stride_the_flattened_rows_and_heads():
    """Lanes over the heads alone would leave all but ``H`` of the block's lanes idle and walk the ragged rows."""
    sdfg = canonical_ragged_heads()
    lanes = [
        n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and "__tid" in n.map.params
    ]
    assert len(lanes) == 1 and lanes[0].map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
    strided = [
        n
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and "__tid" in {str(s) for s in n.map.range.free_symbols}
    ]
    assert len(strided) == 1 and len(strided[0].map.params) == 1
    end = strided[0].map.range[0][1]
    assert {"H", "start"} <= {str(s) for s in end.free_symbols}, "the flat range spans rows times heads"


@pytest.mark.gpu
def test_the_flattened_rows_and_heads_match_numpy():
    cupy = pytest.importorskip("cupy")
    offsets = np.array([0, 3, 3, 40, 41, 300], dtype=np.int64)
    heads = 3
    x = np.random.default_rng(0).uniform(-1.0, 1.0, (int(offsets[-1]), heads))
    expected = np.zeros_like(x)
    for b in range(len(offsets) - 1):
        lo, hi = offsets[b], offsets[b + 1]
        expected[lo:hi] = x[lo:hi].sum(axis=0) * np.arange(1, hi - lo + 1)[:, None]
    out = cupy.zeros_like(cupy.asarray(x))
    canonical_ragged_heads()(
        offsets=cupy.asarray(offsets), x=cupy.asarray(x), out=out, NB=len(offsets) - 1, H=heads, T=int(offsets[-1])
    )
    np.testing.assert_allclose(cupy.asnumpy(out), expected, rtol=1e-12)


if __name__ == "__main__":
    test_the_lanes_stride_the_flattened_rows_and_heads()
    test_the_flattened_rows_and_heads_match_numpy()
