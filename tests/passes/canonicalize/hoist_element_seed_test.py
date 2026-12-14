# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``HoistElementSeed``: the constant a block map's body seeds its output element with is a fill before the map."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = (dace.symbol(s, dace.int64, positive=True) for s in "NM")


@dace.program
def block_max_from(z: dace.float64[N, M], w: dace.float64[N, M], vmax: dace.float64[N], lo: dace.int64[N]):
    for jb in range(N):
        m = 0.0
        for jk in range(lo[jb], M):
            if abs(z[jb, jk]) > 0.5:
                m = max(m, abs(z[jb, jk]))
                w[jb, jk] = 0.5
        vmax[jb] = m


def nested_seeds(sdfg: dace.SDFG, name: str) -> list[str]:
    """The input-free tasklets of nested SDFGs that store into ``name``."""
    return [
        node.label
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet)
        and state.sdfg is not sdfg
        and state.in_degree(node) == 0
        and any(state.memlet_path(e)[-1].dst.data == name for e in state.out_edges(node))
    ]


def test_a_block_maximum_starts_from_one_fill():
    """Reproducer (ICON velocity's ``maxvcfl = 0`` per block): the seed stayed a store in each block's body, which
    the GPU offload wrapped in a one-thread kernel between the body's kernels."""
    sdfg = block_max_from.to_sdfg()
    canonicalize(sdfg)
    assert not nested_seeds(sdfg, "vmax"), nested_seeds(sdfg, "vmax")
    rng = np.random.default_rng(0)
    z, w, vmax = rng.random((4, 5)) * 2 - 1, np.zeros((4, 5)), np.full(4, 7.0)
    lo = np.array([0, 1, 2, 5])
    ref = [np.where(np.abs(z[b, lo[b] :]) > 0.5, np.abs(z[b, lo[b] :]), 0.0).max(initial=0.0) for b in range(4)]
    sdfg(z=z, w=w, vmax=vmax, lo=lo, N=4, M=5)
    assert np.allclose(vmax, ref)


if __name__ == "__main__":
    test_a_block_maximum_starts_from_one_fill()
