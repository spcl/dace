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


@dace.program
def row_sums(a: dace.float64[N, M], b: dace.float64[N]):
    for i in range(N):
        s = 0.0
        for j in range(M):
            s += a[i, j]
        b[i] = s


def test_a_lone_row_reduction_keeps_its_register():
    """Reproducer (SpMV's row sum, CPF review): a row whose only work is the reduction stays one kernel reducing in a
    register; folded into ``b[i]`` it lost its block-per-row form to a seed kernel and atomics."""
    sdfg = row_sums.to_sdfg()
    canonicalize(sdfg)
    assert scalars_copied_into(sdfg, "b"), "the row sum left its scalar"
    a, b = np.random.default_rng(0).random((4, 5)), np.zeros(4)
    sdfg(a=a, b=b, N=4, M=5)
    assert np.allclose(b, a.sum(axis=1))


if __name__ == "__main__":
    test_a_block_maximum_reduces_into_its_element()
    test_a_lone_row_reduction_keeps_its_register()
