# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A map-local row read at a few constant points computes each point alone, into its own scalar."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dace.int64)


@dace.program
def both_ends(a: dace.float64[N, N], out: dace.float64[N]):
    t = np.empty([N, N], dtype=np.float64)
    for i, j in dace.map[0:N, 0:N]:
        t[i, j] = a[i, j] * 2.0
    for i in dace.map[0:N]:
        out[i] = t[i, 0] + t[i, N - 1]


@dace.program
def row_and_ends(a: dace.float64[N, N], out: dace.float64[N, N]):
    t = np.empty([N, N], dtype=np.float64)
    for i, j in dace.map[0:N, 0:N]:
        t[i, j] = a[i, j] * 2.0
    for i, j in dace.map[0:N, 0:N]:
        out[i, j] = t[i, j] + t[i, 0] + t[i, N - 1]


def array_transients(sdfg: dace.SDFG) -> dict[str, dace.data.Data]:
    return {
        name: desc
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and not isinstance(desc, dace.data.Scalar)
    }


def test_a_row_read_at_both_ends_is_two_scalars():
    """Reproducer: fusion kept the ``(1, N)`` temporary and its inner map over all of ``j`` for the two elements
    ``t[i, 0]`` and ``t[i, N - 1]``; dead-row elimination keeps the hull of the reads, which is the whole row."""
    sdfg = both_ends.to_sdfg()
    canonicalize(sdfg)
    assert array_transients(sdfg) == {}
    assert sum(isinstance(n, dace.nodes.MapEntry) for n, parent in sdfg.all_nodes_recursive()) == 1
    a = np.random.default_rng(0).random((6, 6))
    out = np.zeros(6)
    sdfg(a=a, out=out, N=6)
    assert np.allclose(out, 2.0 * (a[:, 0] + a[:, -1]))


def test_a_row_read_whole_beside_its_ends_keeps_its_values():
    sdfg = row_and_ends.to_sdfg()
    canonicalize(sdfg)
    a = np.random.default_rng(1).random((6, 6))
    out = np.zeros((6, 6))
    sdfg(a=a, out=out, N=6)
    assert np.allclose(out, 2.0 * (a + a[:, :1] + a[:, -1:]))


if __name__ == "__main__":
    test_a_row_read_at_both_ends_is_two_scalars()
    test_a_row_read_whole_beside_its_ends_keeps_its_values()
