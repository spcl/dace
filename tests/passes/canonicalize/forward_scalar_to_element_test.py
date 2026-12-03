# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``ForwardScalarToElement``: a reduction staged in a scalar and copied to one element reduces into that element."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = (dace.symbol(s, dace.int64, positive=True) for s in "NM")


@dace.program
def block_max(z: dace.float64[N, M], w: dace.float64[N, M], vmax: dace.float64[N]):
    for jb in range(N):
        m = 0.0
        for jk in range(M):
            if abs(z[jb, jk]) > 0.5:
                m = max(m, abs(z[jb, jk]))
                w[jb, jk] = 0.5
        vmax[jb] = m


def scalars_copied_into(sdfg: dace.SDFG, name: str) -> list[str]:
    """The one-element transients copied into ``name`` anywhere in ``sdfg``, without accumulating."""
    return [
        edge.src.data
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, dace.nodes.AccessNode)
        and edge.data.wcr is None
        and state.sdfg.arrays[edge.src.data].transient
        and state.sdfg.arrays[edge.src.data].total_size == 1
        and isinstance(state.memlet_path(edge)[-1].dst, dace.nodes.AccessNode)
        and state.memlet_path(edge)[-1].dst.data == name
    ]


def test_a_block_maximum_reduces_into_its_element():
    """Reproducer (ICON velocity's ``vcflmax(jb) = maxvcfl``): the maximum stayed in a scalar copied to the element,
    which the GPU offload wrapped in a one-thread kernel per block."""
    sdfg = block_max.to_sdfg()
    canonicalize(sdfg)
    assert not scalars_copied_into(sdfg, "vmax"), scalars_copied_into(sdfg, "vmax")
    rng = np.random.default_rng(0)
    z, w, vmax = rng.random((4, 5)) * 2 - 1, np.zeros((4, 5)), np.full(4, 7.0)
    ref = np.where(np.abs(z) > 0.5, np.abs(z), 0.0).max(axis=1)
    sdfg(z=z, w=w, vmax=vmax, N=4, M=5)
    assert np.allclose(vmax, ref)
    assert np.allclose(w, np.where(np.abs(z) > 0.5, 0.5, 0.0))


if __name__ == "__main__":
    test_a_block_maximum_reduces_into_its_element()
