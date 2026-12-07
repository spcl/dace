# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A write that later writes of its state overwrite whole, unread, goes; any other write stays."""

import numpy as np

import dace
from dace.memlet import Memlet
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.dead_overwritten_writes import DeadOverwrittenWrites
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination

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


@dace.program
def body_overwritten_by_halves(a: dace.float64[N, 4], b: dace.float64[N, 4]):
    for i in dace.map[0:N]:
        t = np.empty(4)
        t[:] = a[i] * 2
        t[0:2] = a[i, 0:2] + 1
        t[2:4] = a[i, 2:4] - 1
        b[i] = t


@dace.program
def body_overwritten_but_one(a: dace.float64[N, 4], b: dace.float64[N, 4]):
    for i in dace.map[0:N]:
        t = np.empty(4)
        t[:] = a[i] * 2
        t[0:2] = a[i, 0:2] + 1
        t[2:3] = a[i, 2:3] - 1
        b[i] = t


@dace.program
def argument_zeroed_then_written(a: dace.float64[N], out: dace.float64[N]):
    out[:] = 0.0
    for i in dace.map[0:N]:
        out[i] = a[i] * 2.0


@dace.program
def argument_written_four_times(a: dace.float64[N], b: dace.float64[N], out: dace.float64[N]):
    for i in range(N):
        out[i] = a[i]
        out[i] = b[i] * 2.0
    out[0:N] = a
    out[:] = b


@dace.program
def argument_read_between_writes(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], out: dace.float64[N]):
    out[:] = a
    c[:] = out + 1.0
    out[:] = b


@dace.program
def zeroed_then_diagonal(aa: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            aa[j, i] = 0.0
        aa[i, i] = 1.0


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


def body_maps(sdfg: dace.SDFG) -> int:
    return sum(
        isinstance(node, dace.nodes.MapEntry) and state.entry_node(node) is not None
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in state.nodes()
    )


def test_a_map_body_write_its_later_writes_cover_goes():
    """Reproducer: fusion forwards ``t`` into ``b``, so the three writes reach the body's exit with no access node
    between them, and ``t[:] = a[i] * 2`` stayed an inner map though ``t[0:2]`` and ``t[2:4]`` overwrite it."""
    sdfg = body_overwritten_by_halves.to_sdfg()
    canonicalize(sdfg)
    assert body_maps(sdfg) == 1
    a = np.random.default_rng(1).random((5, 4))
    b = np.zeros((5, 4))
    sdfg(a=a, b=b, N=5)
    expected = a * 2
    expected[:, 0:2] = a[:, 0:2] + 1
    expected[:, 2:4] = a[:, 2:4] - 1
    assert np.allclose(b, expected)


def test_a_map_body_write_left_partly_visible_stays():
    sdfg = body_overwritten_but_one.to_sdfg()
    canonicalize(sdfg)
    a = np.random.default_rng(1).random((5, 4))
    b = np.zeros((5, 4))
    sdfg(a=a, b=b, N=5)
    expected = a * 2
    expected[:, 0:2] = a[:, 0:2] + 1
    expected[:, 2:3] = a[:, 2:3] - 1
    assert np.allclose(b, expected)


def test_an_argument_write_later_writes_cover_goes():
    """Reproducer: ``out[:] = 0`` ahead of a map writing every ``out[i]`` stayed, a whole map: the access-node rule
    took only transients, though the caller sees the later writes alone and DaCe arguments do not alias."""
    for prog in (argument_zeroed_then_written, argument_written_four_times):
        sdfg = prog.to_sdfg()
        canonicalize(sdfg)
        assert map_count(sdfg) == 1, prog.name
    a = np.random.default_rng(0).random(6)
    b = np.random.default_rng(1).random(6)
    out = np.zeros(6)
    sdfg(a=a, b=b, out=out, N=6)
    assert np.allclose(out, b)


def test_an_argument_read_between_its_writes_keeps_both():
    sdfg = argument_read_between_writes.to_sdfg()
    canonicalize(sdfg)
    a = np.random.default_rng(0).random(6)
    b = np.random.default_rng(1).random(6)
    c = np.zeros(6)
    out = np.zeros(6)
    sdfg(a=a, b=b, c=c, out=out, N=6)
    assert np.allclose(c, a + 1.0)
    assert np.allclose(out, b)


def test_a_zeroing_a_diagonal_write_only_bounds_stays():
    """Reproducer (tsvc s2102): the diagonal map's propagated memlet ``aa[0:N, 0:N]`` was taken for what it writes, so
    the zeroing looked overwritten and went; the result was the old matrix with ones on the diagonal."""
    sdfg = zeroed_then_diagonal.to_sdfg()
    canonicalize(sdfg)
    aa = np.random.default_rng(0).random((5, 5))
    sdfg(aa=aa, N=5)
    assert np.allclose(aa, np.eye(5))


NPW = dace.symbol("NPW")


@dace.program
def two_scatters(fac: dace.float64[NPW], nl: dace.int32[NPW], nlm: dace.int32[NPW], out: dace.float64[N]):
    facb = np.zeros(N, dtype=np.float64)
    facb[nl] = fac
    facb[nlm] = fac
    out[:] = facb


def test_a_scatter_a_later_scatter_only_bounds_stays():
    """Reproducer (qe_vexx_gamma's facb): the store through ``nlm`` takes ``facb[0:N]`` with volume 1, which was taken
    for what it writes, so the store through ``nl`` looked overwritten and went."""
    sdfg = two_scatters.to_sdfg()
    with dace.config.set_temporary("optimizer", "canonicalization", "guards", value=False):
        canonicalize(sdfg)
    fac = np.array([1.0, 2.0, 3.0])
    nl = np.array([0, 1, 2], dtype=np.int32)
    nlm = np.array([0, 5, 4], dtype=np.int32)
    out = np.zeros(6)
    sdfg(fac=fac, nl=nl, nlm=nlm, out=out, N=6, NPW=3)
    assert np.allclose(out, [1.0, 2.0, 3.0, 0.0, 3.0, 2.0])


def nest_updates_then_store() -> dace.SDFG:
    """``x[0] += 1; y[0] = x[0]`` in a nested SDFG (``x`` in and out, ``y`` out), then ``x[0] = 5`` overwriting ``x``,
    in one state; ``y`` stays live, so the nest does."""
    inner = dace.SDFG("bump")
    inner.add_array("x", [1], dace.float64)
    inner.add_array("y", [1], dace.float64)
    body = inner.add_state()
    t = body.add_tasklet("bump", {"i"}, {"o", "p"}, "o = i + 1\np = i + 1")
    body.add_edge(body.add_read("x"), None, t, "i", Memlet("x[0]"))
    body.add_edge(t, "o", body.add_write("x"), None, Memlet("x[0]"))
    body.add_edge(t, "p", body.add_write("y"), None, Memlet("y[0]"))
    sdfg = dace.SDFG("nest_then_store")
    sdfg.add_array("x", [1], dace.float64)
    sdfg.add_array("y", [1], dace.float64)
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(inner, {"x": None}, {"x": None, "y": None})
    written = state.add_access("x")
    state.add_edge(state.add_read("x"), None, nest, "x", Memlet("x[0]"))
    state.add_edge(nest, "x", written, None, Memlet("x[0]"))
    state.add_edge(nest, "y", state.add_write("y"), None, Memlet("y[0]"))
    store = state.add_tasklet("store", {}, {"o"}, "o = 5.0")
    state.add_nedge(written, store, Memlet())
    state.add_edge(store, "o", state.add_write("x"), None, Memlet("x[0]"))
    return sdfg


def test_a_nested_sdfg_write_stays_though_covered():
    """Reproducer (CloudSC zfrzmax): the covered write came from a nested SDFG; once moved, dead-dataflow elimination
    dropped the nest's output connector while the nest still wrote the container it now had as input only."""
    sdfg = nest_updates_then_store()
    ppl.Pipeline([DeadOverwrittenWrites(), DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    x = np.zeros(1)
    y = np.zeros(1)
    sdfg(x=x, y=y)
    assert x[0] == 5.0 and y[0] == 1.0


if __name__ == "__main__":
    test_a_write_two_later_writes_cover_goes()
    test_a_write_left_partly_visible_stays()
    test_a_write_read_before_the_overwrite_stays()
    test_a_write_an_accumulation_reads_stays()
    test_a_seed_a_reduce_folds_onto_stays()
    test_a_map_body_write_its_later_writes_cover_goes()
    test_a_map_body_write_left_partly_visible_stays()
    test_an_argument_write_later_writes_cover_goes()
    test_an_argument_read_between_its_writes_keeps_both()
    test_a_zeroing_a_diagonal_write_only_bounds_stays()
    test_a_scatter_a_later_scatter_only_bounds_stays()
    test_a_nested_sdfg_write_stays_though_covered()
