# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``LiftReductions``: ``x = op(x, Reduce(op, A))`` is a Reduce folding onto ``x``."""

import numpy as np

import dace
from dace.libraries.standard import nodes as library
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = (dace.symbol(s, dace.int64, positive=True) for s in "NM")


@dace.program
def running_max(vmax: dace.float64[N], out: dace.float64[1]):
    out[0] = max(out[0], np.max(vmax))


@dace.program
def running_sum(v: dace.float64[N], out: dace.float64[1]):
    out[0] = out[0] + np.sum(v)


@dace.program
def blocks_then_running_max(z: dace.float64[N, M], vmax: dace.float64[N], out: dace.float64[1]):
    for jb in range(N):
        m = 0.0
        for jk in range(M):
            m = max(m, abs(z[jb, jk]))
        vmax[jb] = m
    out[0] = max(out[0], np.max(vmax))


def reduce_targets(sdfg: dace.SDFG) -> list[str]:
    return [
        edge.dst.data
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, library.Reduce)
        for edge in state.out_edges(node)
    ]


def test_a_running_maximum_is_one_reduce_onto_it():
    """Reproducer (ICON velocity's ``max_vcfl_dyn = MAX(max_vcfl_dyn, MAXVAL(vcflmax))``): the maximum stayed in a
    scalar combined with ``out`` by a one-element tasklet, which the GPU offload ran as a one-thread kernel."""
    sdfg = running_max.to_sdfg()
    canonicalize(sdfg)
    assert reduce_targets(sdfg) == ["out"], reduce_targets(sdfg)
    for start in (0.3, 5.0):
        vmax, out = np.random.default_rng(0).random(6), np.array([start])
        sdfg(vmax=vmax, out=out, N=6)
        assert np.allclose(out, max(start, vmax.max()))


def test_a_running_sum_is_one_reduce_onto_it():
    sdfg = running_sum.to_sdfg()
    canonicalize(sdfg)
    assert reduce_targets(sdfg) == ["out"], reduce_targets(sdfg)
    v, out = np.random.default_rng(0).random(6), np.array([2.0])
    sdfg(v=v, out=out, N=6)
    assert np.allclose(out, 2.0 + v.sum())


def test_a_running_maximum_over_block_maxima_is_one_reduce_onto_it():
    """Reproducer (ICON velocity's ``max_vcfl_dyn`` after the per-block ``vcflmax(jb) = maxvcfl``): the block maxima
    are forwarded into ``vmax`` only at the finish, after recognize had folded the combines, so the combine stayed a
    one-element tasklet the GPU offload wrapped in a one-thread kernel."""
    sdfg = blocks_then_running_max.to_sdfg()
    canonicalize(sdfg)
    assert "out" in reduce_targets(sdfg), reduce_targets(sdfg)
    z = np.random.default_rng(0).random((4, 5)) * 2 - 1
    for start in (0.3, 5.0):
        vmax, out = np.zeros(4), np.array([start])
        sdfg(z=z, vmax=vmax, out=out, N=4, M=5)
        assert np.allclose(vmax, np.abs(z).max(axis=1))
        assert np.allclose(out, max(start, np.abs(z).max()))


if __name__ == "__main__":
    test_a_running_maximum_is_one_reduce_onto_it()
    test_a_running_maximum_over_block_maxima_is_one_reduce_onto_it()
    test_a_running_sum_is_one_reduce_onto_it()
