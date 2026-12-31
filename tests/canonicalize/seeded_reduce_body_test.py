# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A map body seeding a reduction with a value other than its identity inlines: one map around one Reduce."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def seeded_row_sum(a: dace.float64[N, M], out: dace.float64[N]):
    for i in dace.map[0:N]:
        s = 5.0
        for j in range(M):
            s += a[i, j]
        out[i] = s


def test_a_seeded_row_sum_is_one_map_around_its_reduce():
    """Reproducer: state fusion ordered the seed ``s = 5`` before the Reduce's input read of ``a`` rather than the
    Reduce, and InlineSDFG refuses an ordered input read from a map entry beside a library node: the body stayed a
    nested SDFG."""
    sdfg = seeded_row_sum.to_sdfg()
    canonicalize(sdfg)
    found = [n for n, parent in sdfg.all_nodes_recursive()]
    assert not any(isinstance(n, dace.nodes.NestedSDFG) for n in found)
    assert sum(isinstance(n, dace.nodes.MapEntry) for n in found) == 1
    a = np.random.default_rng(0).random((5, 4))
    out = np.zeros(5)
    sdfg(a=a, out=out, N=5, M=4)
    assert np.allclose(out, a.sum(axis=1) + 5.0)


if __name__ == "__main__":
    test_a_seeded_row_sum_is_one_map_around_its_reduce()
