# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The lanes of a block-tiled kernel stride the whole flattened space of a collapsed inner map, not its last axis."""

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace import dtypes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.block_tile_kernels import flatten_collapsed_map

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
    ragged_heads.premises = {"offsets": [P.NONDECREASING]}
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


def test_flatten_collapsed_map_with_no_inputs_keeps_scope_connected():
    """Reproducer (ragged_hstu_attention): a 2-D constant-fill map has no incoming edges; flattening it must still
    connect the new outer map entry to the inner map entry before reconnecting outputs."""
    sdfg = dace.SDFG("constant_fill_2d")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("out", ["M", "K"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry = state.add_mapped_tasklet(
        "zero",
        {"i": "0:M", "j": "0:K"},
        {},
        "o = 0.0",
        {"o": dace.Memlet("out[i, j]")},
        external_edges=True,
    )[1]

    flat_entry = flatten_collapsed_map(state, entry)
    assert state.entry_node(state.exit_node(flat_entry)) is flat_entry
    assert state.entry_node(entry) is flat_entry
    sdfg.validate()

    out = np.ones((3, 4), dtype=np.float64)
    sdfg(out=out, M=3, K=4)
    assert np.all(out == 0.0)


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
