# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A write that later writes of its state overwrite whole, unread, goes; any other write stays."""

import numpy as np
import pytest

import dace
from dace import graphlib as nx
from dace.memlet import Memlet
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores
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


def test_an_argument_write_later_writes_cover_goes():
    """Reproducer: ``out[:] = 0`` ahead of a map writing every ``out[i]`` stayed, a whole map: the access-node rule
    took only transients, though the caller sees the later writes alone and DaCe arguments do not alias."""
    for prog in (argument_zeroed_then_written, argument_written_four_times):
        sdfg = prog.to_sdfg()
        canonicalize(sdfg)
        copies = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.LibraryNode)]
        assert map_count(sdfg) + len(copies) == 1, prog.name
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
    EliminateDeadStores().apply_pass(sdfg, {})
    sdfg.validate()
    x = np.zeros(1)
    y = np.zeros(1)
    sdfg(x=x, y=y)
    assert x[0] == 5.0 and y[0] == 1.0


@pytest.mark.parametrize("writes_more", [False, True])
def test_the_order_through_a_dead_write_stays(writes_more: bool):
    """Reproducer (cloudsc, ``ztp1`` restored from ``ztold``): ``y = 2 x``, then the dead ``x = x + 7``, then
    ``x = old``. The removed write alone ordered the copy after the reads of ``x``. With ``writes_more`` the map of the
    dead write also stores ``z = x + 7`` and stays."""
    sdfg = dace.SDFG(f"order_through_a_dead_write_{writes_more}")
    for name in ("x", "y", "z", "old"):
        sdfg.add_array(name, [8], dace.float64)
    state = sdfg.add_state()
    old, restored = state.add_read("old"), state.add_write("x")
    copied = state.add_edge(old, None, restored, None, Memlet(data="old", subset="0:8", other_subset="0:8"))
    first, again, dead = state.add_read("x"), state.add_read("x"), state.add_access("x")
    state.add_mapped_tasklet(
        "use",
        {"i": "0:8"},
        {"v": Memlet("x[i]")},
        "w = 2.0 * v",
        {"w": Memlet("y[i]")},
        external_edges=True,
        input_nodes={"x": first},
    )
    outputs = {"w": Memlet("x[i]")} | ({"u": Memlet("z[i]")} if writes_more else {})
    state.add_mapped_tasklet(
        "update",
        {"i": "0:8"},
        {"v": Memlet("x[i]")},
        "w = v + 7.0" + ("\nu = v + 7.0" if writes_more else ""),
        outputs,
        external_edges=True,
        input_nodes={"x": again},
        output_nodes={"x": dead},
    )
    exits = {n.map.label: n for n in state.nodes() if isinstance(n, dace.nodes.MapExit)}
    state.add_nedge(exits["use_map"], again, Memlet())
    state.add_nedge(dead, old, Memlet())
    sdfg.validate()

    assert EliminateDeadStores().apply_pass(sdfg, {})
    sdfg.validate()
    assert map_count(sdfg) == 1 + writes_more
    assert dead not in state.nodes() or not any(e.data.data for e in state.in_edges(dead))
    assert all(nx.has_path(state.nx, end, copied.src) for end in exits.values() if end in state.nodes())
    x, y, z, old_values = np.arange(8.0), np.zeros(8), np.zeros(8), np.full(8, 5.0)
    expected = 2.0 * x, x + 7.0 if writes_more else z.copy()
    sdfg(x=x, y=y, z=z, old=old_values)
    np.testing.assert_array_equal(y, expected[0])
    np.testing.assert_array_equal(z, expected[1])
    np.testing.assert_array_equal(x, old_values)


# Reproducer (never remove): the first write of the map counted as overwritten by itself and went (jfnk_bratu)
def test_a_map_that_writes_two_nodes_does_not_overwrite_its_own_write():
    sdfg = dace.SDFG("both_columns")
    sdfg.add_array("u", [N, N], dace.float64)
    sdfg.add_array("out", [N, N], dace.float64)
    sdfg.add_transient("F", [N, N], dace.float64)
    state = sdfg.add_state()
    first, last = state.add_access("F"), state.add_access("F")
    entry, exit_node = state.add_map("columns", {"i": "0:N"})
    u = state.add_read("u")
    for column, node in (("0", first), ("N - 1", last)):
        copy = state.add_tasklet(f"copy_{len(state.nodes())}", {"a": None}, {"b": None}, "b = a")
        state.add_memlet_path(u, entry, copy, dst_conn="a", memlet=Memlet(f"u[i, {column}]"))
        state.add_memlet_path(copy, exit_node, node, src_conn="b", memlet=Memlet(f"F[i, {column}]"))
    state.add_nedge(first, last, Memlet())
    state.add_nedge(last, state.add_write("out"), Memlet("F[0:N, 0:N] -> [0:N, 0:N]"))
    sdfg.validate()

    EliminateDeadStores().apply_pass(sdfg, {})

    sdfg.validate()
    values, out = np.random.default_rng(0).random((5, 5)), np.zeros((5, 5))
    sdfg(u=values, out=out, N=5)
    np.testing.assert_array_equal(out[:, [0, 4]], values[:, [0, 4]])


# Reproducer (never remove): the reader of a dropped write ran ahead of the map that writes what it reads
@pytest.mark.parametrize("applied", [EliminateDeadStores, DeadDataflowElimination])
def test_the_reader_of_a_dropped_write_still_runs_after_the_map(applied: type[ppl.Pass]):
    sdfg = dace.SDFG("dropped_write_read")
    for name in ("x", "y"):
        sdfg.add_array(name, [10], dace.float64)
    sdfg.add_transient("tmp", [10], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:10"})
    dead = state.add_tasklet("dead", {}, {"o": None}, "o = 0.0")
    kept = state.add_tasklet("kept", {"a": None}, {"o": None}, "o = a + 1.0")
    state.add_nedge(entry, dead, Memlet())
    state.add_memlet_path(state.add_read("x"), entry, kept, dst_conn="a", memlet=Memlet("x[i]"))
    state.add_nedge(dead, kept, Memlet())
    read, last = state.add_access("tmp"), state.add_access("tmp")
    for tasklet, node, name in ((dead, read, "first"), (kept, last, "second")):
        exit_node.add_in_connector(f"IN_{name}")
        exit_node.add_out_connector(f"OUT_{name}")
        state.add_edge(tasklet, "o", exit_node, f"IN_{name}", Memlet("tmp[i]"))
        state.add_edge(exit_node, f"OUT_{name}", node, None, Memlet("tmp[0:10]"))
    state.add_nedge(read, state.add_write("y"), Memlet("tmp[0:10] -> [0:10]"))
    sdfg.validate()

    ppl.Pipeline([applied()]).apply_pass(sdfg, {})

    assert nx.has_path(state.nx, state.exit_node(entry), read)
    x, y = np.arange(10.0), np.zeros(10)
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, x + 1.0)


# Reproducer (never remove): a write inside a map that runs no iteration overwrote the write ahead of the map
def test_a_write_in_a_map_does_not_overwrite_what_is_ahead_of_the_map():
    sdfg = dace.SDFG("overwritten_in_empty_map")
    sdfg.add_symbol("M", dace.int32)
    for name in ("x", "z", "y"):
        sdfg.add_array(name, [10], dace.float64)
    sdfg.add_transient("tmp", [10], dace.float64)
    state = sdfg.add_state()
    first, inner, outer = (state.add_access("tmp") for _ in range(3))
    state.add_nedge(state.add_read("x"), first, Memlet(data="tmp", subset="0:10", other_subset="0:10"))
    entry, exit_node = state.add_map("m", {"j": "0:M"})
    copy = state.add_tasklet("copy", {"v": None}, {"o": None}, "for i in range(10):\n    o[i] = v[i]")
    state.add_memlet_path(state.add_read("z"), entry, copy, dst_conn="v", memlet=Memlet("z[0:10]"))
    state.add_edge(copy, "o", inner, None, Memlet("tmp[0:10]"))
    state.add_nedge(first, entry, Memlet())
    state.add_memlet_path(inner, exit_node, outer, memlet=Memlet("tmp[0:10]"))
    state.add_nedge(outer, state.add_write("y"), Memlet(data="y", subset="0:10", other_subset="0:10"))
    sdfg.validate()

    EliminateDeadStores().apply_pass(sdfg, {})

    x, y = np.arange(1.0, 11.0), np.zeros(10)
    sdfg(x=x, z=10 * x, y=y, M=0)
    np.testing.assert_array_equal(y, x)


if __name__ == "__main__":
    test_a_map_that_writes_two_nodes_does_not_overwrite_its_own_write()
    test_an_argument_write_later_writes_cover_goes()
    test_an_argument_read_between_its_writes_keeps_both()
    test_a_zeroing_a_diagonal_write_only_bounds_stays()
    test_a_scatter_a_later_scatter_only_bounds_stays()
    test_a_nested_sdfg_write_stays_though_covered()
    test_the_order_through_a_dead_write_stays(False)
    test_the_order_through_a_dead_write_stays(True)
    for applied in (EliminateDeadStores, DeadDataflowElimination):
        test_the_reader_of_a_dropped_write_still_runs_after_the_map(applied)
    test_a_write_in_a_map_does_not_overwrite_what_is_ahead_of_the_map()
