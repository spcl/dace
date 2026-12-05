# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``FoldCombineIntoReduce``: ``x = op(x, Reduce(op, A))`` is a Reduce folding onto ``x``."""

import numpy as np

import dace
from dace.libraries.standard import nodes as library
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dace.int64, positive=True)


@dace.program
def running_max(vmax: dace.float64[N], out: dace.float64[1]):
    out[0] = max(out[0], np.max(vmax))


@dace.program
def running_sum(v: dace.float64[N], out: dace.float64[1]):
    out[0] = out[0] + np.sum(v)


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


if __name__ == "__main__":
    test_a_running_maximum_is_one_reduce_onto_it()
    test_a_running_sum_is_one_reduce_onto_it()
