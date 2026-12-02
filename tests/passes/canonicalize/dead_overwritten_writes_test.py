# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A write that later writes of its state overwrite whole, unread, goes; any other write stays."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


def map_count(sdfg: dace.SDFG) -> int:
    return sum(
        isinstance(node, dace.nodes.MapEntry)
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in state.nodes()
    )


@dace.program
def overwritten_by_two_writes(a: dace.float64[N], b: dace.float64[N]):
    tmp = np.empty(N)
    tmp[:] = a * 3
    tmp[1:] = a[1:] + 1
    tmp[0] = 7.0
    b[:] = tmp


@dace.program
def overwritten_but_a_prefix(a: dace.float64[N], b: dace.float64[N]):
    tmp = np.empty(N)
    tmp[:] = a * 3
    tmp[1:] = a[1:] + 1
    b[:] = tmp


@dace.program
def read_in_between(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    tmp = np.empty(N)
    tmp[:] = a * 3
    c[:] = tmp
    tmp[:] = a + 1
    b[:] = tmp


@dace.program
def accumulated(a: dace.float64[N], b: dace.float64[N]):
    tmp = np.empty(N)
    tmp[:] = a * 3
    tmp[:] += a
    b[:] = tmp


@dace.program
def seeded_row_sum(x: dace.float64[N, N], out: dace.float64[N, N]):
    sm = np.empty((N,), np.float64)
    for i in range(N):
        sm[i] = 1.0
        for j in range(N):
            sm[i] = sm[i] + x[i, j]
    for i in range(N):
        for j in range(N):
            out[i, j] = x[i, j] / sm[i]


def test_a_write_two_later_writes_cover_goes():
    """Reproducer: ``tmp[:] = a * 3`` stayed, a whole map, though ``tmp[1:]`` and ``tmp[0]`` overwrite it unread."""
    sdfg = overwritten_by_two_writes.to_sdfg()
    canonicalize(sdfg)
    assert map_count(sdfg) == 1
    a = np.arange(6.0)
    b = np.zeros(6)
    sdfg(a=a, b=b, N=6)
    expected = a + 1
    expected[0] = 7.0
    assert np.allclose(b, expected)


def test_a_write_left_partly_visible_stays():
    sdfg = overwritten_but_a_prefix.to_sdfg()
    canonicalize(sdfg)
    a = np.arange(6.0)
    b = np.zeros(6)
    sdfg(a=a, b=b, N=6)
    expected = a + 1
    expected[0] = 3 * a[0]
    assert np.allclose(b, expected)


def test_a_write_read_before_the_overwrite_stays():
    sdfg = read_in_between.to_sdfg()
    canonicalize(sdfg)
    a = np.arange(6.0)
    b = np.zeros(6)
    c = np.zeros(6)
    sdfg(a=a, b=b, c=c, N=6)
    assert np.allclose(c, 3 * a)
    assert np.allclose(b, a + 1)


def test_a_write_an_accumulation_reads_stays():
    sdfg = accumulated.to_sdfg()
    canonicalize(sdfg)
    a = np.arange(6.0)
    b = np.zeros(6)
    sdfg(a=a, b=b, N=6)
    assert np.allclose(b, 4 * a)


def test_a_seed_a_reduce_folds_onto_stays():
    """Reproducer: the Reduce without identity lifted from the row sum folds onto ``sm`` and so reads it with no
    edge saying so; its write took the seed for overwritten and the seed went. The seed is not the sum's identity,
    so it cannot fold into the Reduce, and fresh memory that happens to be zero shows as a sum off by one."""
    sdfg = seeded_row_sum.to_sdfg()
    canonicalize(sdfg)
    x = np.random.default_rng(3).random((7, 7)) - 2.0
    out = np.zeros((7, 7))
    sdfg(x=x, out=out, N=7)
    np.testing.assert_allclose(out, x / (1.0 + x.sum(axis=1, keepdims=True)), rtol=1e-12)


if __name__ == "__main__":
    test_a_write_two_later_writes_cover_goes()
    test_a_write_left_partly_visible_stays()
    test_a_write_read_before_the_overwrite_stays()
    test_a_write_an_accumulation_reads_stays()
    test_a_seed_a_reduce_folds_onto_stays()
