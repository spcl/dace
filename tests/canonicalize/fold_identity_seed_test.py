# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""FoldIdentitySeedIntoReduce: a row sum seeded with 0 is ``Reduce(Sum, identity=0)``, so its map body inlines."""

import numpy as np

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def row_sum(a: dace.float64[N, M], out: dace.float64[N]):
    for i in dace.map[0:N]:
        s = 0.0
        for j in range(M):
            s = s + a[i, j]
        out[i] = s


@dace.program
def row_sum_plus_one(a: dace.float64[N, M], out: dace.float64[N]):
    for i in dace.map[0:N]:
        s = 1.0
        for j in range(M):
            s = s + a[i, j]
        out[i] = s


def reduces(sdfg: dace.SDFG) -> list[Reduce]:
    return [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]


def test_a_zero_seeded_row_sum_inlines_into_its_map():
    # Reproducer: the seed ``s = 0`` stayed a write ordered before the Reduce's input, and InlineSDFG refused the
    # map body (a carrier read from a map entry beside a library node), leaving a nested SDFG per row
    sdfg = row_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert not any(isinstance(n, nodes.NestedSDFG) for n, parent in sdfg.all_nodes_recursive())
    assert [r.identity for r in reduces(sdfg)] == [0.0]
    a = np.random.default_rng(0).random((5, 7))
    out = np.zeros(5)
    sdfg(a=a, out=out, N=5, M=7)
    assert np.allclose(out, a.sum(axis=1))


def test_a_seed_that_is_not_the_identity_stays_the_seed():
    sdfg = row_sum_plus_one.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert all(r.identity is None for r in reduces(sdfg))
    a = np.random.default_rng(1).random((4, 6))
    out = np.zeros(4)
    sdfg(a=a, out=out, N=4, M=6)
    assert np.allclose(out, a.sum(axis=1) + 1.0)


if __name__ == "__main__":
    test_a_zero_seeded_row_sum_inlines_into_its_map()
    test_a_seed_that_is_not_the_identity_stays_the_seed()
