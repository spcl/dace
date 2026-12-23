# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Batched pure-WCR lift: top-level outer reduction with per-slot inner-indexed writes.

A WCR chain ``product -> inner exits -> outer exit -> acc`` where the outer map
carries reduction params (absent from the slot) and batch params (identity-indexed
in the slot) lifts to a zero-initialized product buffer plus one batched ``Reduce``
over the reduction axes and an explicit fold onto the accumulator. Single-level
collapsed shapes stay refused (direct tiling owns them); anything impure refuses
with no graph mutation.
"""

import numpy as np
from ordered_set import OrderedSet

import dace
from dace import nodes
from dace.memlet import Memlet
from dace.sdfg import infer_types
from dace.transformation.passes.vectorization.lift_map_reduction import LiftMapReductionToReduce


def make_batched_fixture(rectangular=True, name="batched"):
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("data", ["N", "M"], dace.float64)
    sdfg.add_array("corr", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    jrng = "0:M" if rectangular else "i + 1:M"
    outer_me, outer_mx = state.add_map("kmap", {"k": "0:N", "i": "0:M"})
    inner_me, inner_mx = state.add_map("col", {"j": jrng})
    outer_me.add_in_connector("IN_data")
    outer_me.add_out_connector("OUT_data")
    outer_mx.add_in_connector("IN_corr")
    outer_mx.add_out_connector("OUT_corr")
    inner_me.add_in_connector("IN_data")
    inner_me.add_out_connector("OUT_data")
    inner_mx.add_in_connector("IN_corr")
    inner_mx.add_out_connector("OUT_corr")
    prod = state.add_tasklet("prod", OrderedSet(("indi", "indj")), OrderedSet(("o",)), "o = indi * indj")
    state.add_edge(state.add_read("data"), None, outer_me, "IN_data", Memlet("data[0:N, 0:M]"))
    state.add_edge(outer_me, "OUT_data", inner_me, "IN_data", Memlet("data[k, i:M]"))
    state.add_edge(inner_me, "OUT_data", prod, "indi", Memlet("data[k, i]"))
    state.add_edge(inner_me, "OUT_data", prod, "indj", Memlet("data[k, j]"))
    priv, _ = sdfg.add_transient("_wcr_priv", [1], dace.float64, find_new_name=True)
    priv_an = state.add_access(priv)
    state.add_edge(prod, "o", priv_an, None, Memlet(f"{priv}[0]"))
    inner = Memlet("corr[i, j]")
    inner.wcr = "lambda x, y: x + y"
    state.add_edge(priv_an, None, inner_mx, "IN_corr", inner)
    mid = Memlet("corr[i, 0:M]" if rectangular else "corr[i, i + 1:M]")
    mid.wcr = "lambda x, y: x + y"
    state.add_edge(inner_mx, "OUT_corr", outer_mx, "IN_corr", mid)
    outer = Memlet("corr[0:M, 0:M]")
    outer.wcr = "lambda x, y: x + y"
    state.add_edge(outer_mx, "OUT_corr", state.add_access("corr"), None, outer)
    sdfg.validate()
    return sdfg


def batched_reference(data, init, rectangular):
    ref = init.copy()
    n, m = data.shape
    for k in range(n):
        for i in range(m):
            js = range(m) if rectangular else range(i + 1, m)
            for j in js:
                ref[i, j] += data[k, i] * data[k, j]
    return ref


def reduce_nodes(state):
    return [n for n in state.nodes() if isinstance(n, nodes.LibraryNode) and type(n).__name__ == "Reduce"]


def wcr_edges(state):
    return [e for e in state.edges() if e.data is not None and e.data.wcr is not None]


def set_all_wcr(sdfg, wcr):
    state = list(sdfg.states())[0]
    for e in state.edges():
        if e.data is not None and e.data.wcr is not None:
            e.data.wcr = wcr


def graph_size(state):
    return (len(list(state.nodes())), len(list(state.edges())))


def test_batched_rectangular_lowers_and_matches_numpy():
    sdfg = make_batched_fixture(rectangular=True, name="batched_rect")
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    state = list(sdfg.states())[0]
    assert len(reduce_nodes(state)) == 1
    assert wcr_edges(state) == []
    sdfg.validate()
    n, m = 4, 5
    rng = np.random.default_rng(1)
    data = rng.random((n, m))
    corr = rng.random((m, m))
    ref = batched_reference(data, corr.copy(), True)
    sdfg(data=data, corr=corr, N=n, M=m)
    assert np.allclose(corr, ref)


def test_batched_triangular_lowers_and_matches_numpy():
    sdfg = make_batched_fixture(rectangular=False, name="batched_tri")
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    state = list(sdfg.states())[0]
    assert len(reduce_nodes(state)) == 1
    assert wcr_edges(state) == []
    sdfg.validate()
    n, m = 4, 6
    rng = np.random.default_rng(2)
    data = rng.random((n, m))
    corr = rng.random((m, m))
    ref = batched_reference(data, corr.copy(), False)
    sdfg(data=data, corr=corr, N=n, M=m)
    assert np.allclose(corr, ref)


def test_batched_zero_trip_preserves_output():
    # Reproducer: the product buffer was written across the map scope, so the Reduce was emitted
    # inside the k loop, never ran for N = 0 and left the partial uninitialized.
    sdfg = make_batched_fixture(rectangular=True, name="batched_zero")
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    state = list(sdfg.states())[0]
    scopes = state.scope_dict()
    for edge in state.edges():
        if isinstance(edge.src, nodes.Tasklet) and not isinstance(edge.dst, nodes.MapExit):
            assert scopes[edge.dst] == scopes[edge.src], edge
    rng = np.random.default_rng(3)
    data = np.zeros((0, 6))
    corr = rng.random((6, 6))
    init = corr.copy()
    sdfg(data=data, corr=corr, N=0, M=6)
    assert np.allclose(corr, init)


def assert_refuses_without_mutation(sdfg):
    state = list(sdfg.states())[0]
    before = graph_size(state)
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) is None
    assert LiftMapReductionToReduce(pure_wcr_only=True).apply_pass(sdfg, {}) is None
    assert graph_size(list(sdfg.states())[0]) == before
    sdfg.validate()


def test_batched_mixed_wcr_ops_refuse():
    sdfg = make_batched_fixture(rectangular=True, name="batched_mixed")
    state = list(sdfg.states())[0]
    for e in state.edges():
        if e.data is not None and e.data.wcr is not None and isinstance(e.dst, nodes.MapExit):
            e.data.wcr = "lambda x, y: x * y"
            break
    assert_refuses_without_mutation(sdfg)


def test_batched_custom_wcr_string_refuses():
    sdfg = make_batched_fixture(rectangular=True, name="batched_custom")
    state = list(sdfg.states())[0]
    for e in state.edges():
        if e.data is not None and e.data.wcr is not None:
            e.data.wcr = "lambda x, y: x - y"
    assert_refuses_without_mutation(sdfg)


def test_batched_carry_in_refuses():
    sdfg = make_batched_fixture(rectangular=True, name="batched_carry")
    state = list(sdfg.states())[0]
    outer_me = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None)
    inner_me = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n is not outer_me)
    outer_me.add_in_connector("IN_corr")
    outer_me.add_out_connector("OUT_corr")
    inner_me.add_in_connector("IN_corr2")
    inner_me.add_out_connector("OUT_corr2")
    trash, _ = sdfg.add_transient("_trash", [1], dace.float64, find_new_name=True)
    reader = state.add_tasklet("reader", {"a"}, {"o"}, "o = a")
    state.add_edge(state.add_read("corr"), None, outer_me, "IN_corr", Memlet("corr[0:M, 0:M]"))
    state.add_edge(outer_me, "OUT_corr", inner_me, "IN_corr2", Memlet("corr[0:M, 0:M]"))
    state.add_edge(inner_me, "OUT_corr2", reader, "a", Memlet("corr[0, 0]"))
    state.add_edge(reader, "o", state.add_access(trash), None, Memlet(f"{trash}[0]"))
    sdfg.validate()
    assert_refuses_without_mutation(sdfg)


def test_batched_in_nest_aliasing_refuses():
    sdfg = make_batched_fixture(rectangular=True, name="batched_alias")
    state = list(sdfg.states())[0]
    inner_me = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is not None)
    inner_me.add_in_connector("IN_corr2")
    inner_me.add_out_connector("OUT_corr2")
    alias = state.add_tasklet("alias", {"a"}, {"o"}, "o = a")
    state.add_edge(state.add_access("corr"), None, inner_me, "IN_corr2", Memlet("corr[0, 0]"))
    state.add_edge(inner_me, "OUT_corr2", alias, "a", Memlet("corr[0, 0]"))
    state.add_edge(alias, "o", state.add_access("corr"), None, Memlet("corr[0, 0]"))
    sdfg.validate()
    assert_refuses_without_mutation(sdfg)


def test_batched_single_level_collapsed_refuses():
    sdfg = dace.SDFG("batched_collapsed")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("data", ["N", "M"], dace.float64)
    sdfg.add_array("mean", ["M"], dace.float64)
    state = sdfg.add_state()
    outer_me, outer_mx = state.add_map("comp_mean", {"j": "0:M", "i": "0:N"})
    outer_me.add_in_connector("IN_data")
    outer_me.add_out_connector("OUT_data")
    outer_mx.add_in_connector("IN_mean")
    outer_mx.add_out_connector("OUT_mean")
    prod = state.add_tasklet("t", {"a"}, {"o"}, "o = a")
    state.add_edge(state.add_read("data"), None, outer_me, "IN_data", Memlet("data[0:N, 0:M]"))
    state.add_edge(outer_me, "OUT_data", prod, "a", Memlet("data[i, j]"))
    inner = Memlet("mean[j]")
    inner.wcr = "lambda x, y: x + y"
    state.add_edge(prod, "o", outer_mx, "IN_mean", inner)
    state.add_edge(outer_mx, "OUT_mean", state.add_access("mean"), None, Memlet("mean[0:M]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    assert_refuses_without_mutation(sdfg)


def test_batched_independent_loop_untouched():
    sdfg = make_batched_fixture(rectangular=True, name="batched_indep")
    state = list(sdfg.states())[0]
    sdfg.add_array("extra", ["M"], dace.float64)
    indep_me, indep_mx = state.add_map("indep", {"q": "0:M"})
    indep_me.add_in_connector("IN_extra")
    indep_me.add_out_connector("OUT_extra")
    indep_mx.add_in_connector("IN_extra")
    indep_mx.add_out_connector("OUT_extra")
    dbl = state.add_tasklet("dbl", {"a"}, {"o"}, "o = 2 * a")
    state.add_edge(state.add_access("extra"), None, indep_me, "IN_extra", Memlet("extra[0:M]"))
    state.add_edge(indep_me, "OUT_extra", dbl, "a", Memlet("extra[q]"))
    state.add_edge(dbl, "o", indep_mx, "IN_extra", Memlet("extra[q]"))
    state.add_edge(indep_mx, "OUT_extra", state.add_access("extra"), None, Memlet("extra[0:M]"))
    sdfg.validate()
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    state = list(sdfg.states())[0]
    assert len(reduce_nodes(state)) == 1
    indep = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == "indep"]
    assert len(indep) == 1 and list(indep[0].map.params) == ["q"]
    sdfg.validate()
    n, m = 3, 4
    rng = np.random.default_rng(4)
    data = rng.random((n, m))
    corr = rng.random((m, m))
    extra = rng.random((m,))
    ref = batched_reference(data, corr.copy(), True)
    refx = 2 * extra.copy()
    sdfg(data=data, corr=corr, extra=extra, N=n, M=m)
    assert np.allclose(corr, ref)
    assert np.allclose(extra, refx)


def test_batched_product_triangular_matches_sequential():
    """Triangular product: unwritten slots keep the seed (identity init, not zero)."""
    sdfg = make_batched_fixture(rectangular=False, name="batched_product_tri")
    set_all_wcr(sdfg, "lambda x, y: x * y")
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    state = list(sdfg.states())[0]
    assert len(reduce_nodes(state)) == 1
    assert wcr_edges(state) == []
    sdfg.validate()
    n, m = 3, 5
    rng = np.random.default_rng(5)
    data = rng.random((n, m)) + 0.5
    corr = rng.random((m, m)) + 0.5
    corr[3, 1] = -0.0  # unwritten triangular slot (j < i)
    ref = corr.copy()
    for k in range(n):
        for i in range(m):
            for j in range(i + 1, m):
                ref[i, j] *= data[k, i] * data[k, j]
    sdfg(data=data, corr=corr, N=n, M=m)
    assert np.allclose(corr, ref)
    assert corr[3, 1] == 0.0 and np.signbit(corr[3, 1]), "empty product must preserve the -0.0 seed"


def test_batched_extra_priv_reader_refuses():
    """A second reader of the private staging transient declines with no mutation."""
    sdfg = make_batched_fixture(rectangular=True, name="batched_privreader")
    state = list(sdfg.states())[0]
    priv = next(n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data.startswith("_wcr_priv"))
    trash, _ = sdfg.add_transient("_priv_trash", [1], dace.float64, find_new_name=True)
    reader = state.add_tasklet("priv_reader", {"a"}, {"o"}, "o = a * 2.0")
    state.add_edge(priv, None, reader, "a", Memlet(f"{priv.data}[0]"))
    state.add_edge(reader, "o", state.add_access(trash), None, Memlet(f"{trash}[0]"))
    sdfg.validate()
    before_json = sdfg.to_json()
    before_size = graph_size(state)
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) is None
    assert LiftMapReductionToReduce(pure_wcr_only=True).apply_pass(sdfg, {}) is None
    assert graph_size(list(sdfg.states())[0]) == before_size
    assert sdfg.to_json() == before_json
    sdfg.validate()
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before_json
    n, m = 3, 4
    rng = np.random.default_rng(6)
    data = rng.random((n, m))
    corr = rng.random((m, m))
    ref = batched_reference(data, corr.copy(), True)
    sdfg(data=data, corr=corr, N=n, M=m)
    assert np.allclose(corr, ref)


def test_batched_custom_connector_labels_cleaned_up():
    """Chain connectors named other than IN_corr/OUT_corr are still removed after the lift."""
    sdfg = make_batched_fixture(rectangular=True, name="batched_customconn")
    state = list(sdfg.states())[0]
    exits = [n for n in state.nodes() if isinstance(n, nodes.MapExit)]
    for mx in exits:
        mx.add_in_connector("IN_z")
        mx.add_out_connector("OUT_z")
    for e in list(state.edges()):
        if e.dst_conn == "IN_corr":
            e.dst_conn = "IN_z"
        if e.src_conn == "OUT_corr":
            e.src_conn = "OUT_z"
    for mx in exits:
        mx.remove_in_connector("IN_corr")
        mx.remove_out_connector("OUT_corr")
    sdfg.validate()
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    for mx in exits:
        assert "IN_z" not in mx.in_connectors
        assert "OUT_z" not in mx.out_connectors
    n, m = 3, 4
    rng = np.random.default_rng(8)
    data = rng.random((n, m))
    corr = rng.random((m, m))
    ref = batched_reference(data, corr.copy(), True)
    sdfg(data=data, corr=corr, N=n, M=m)
    assert np.allclose(corr, ref)


def test_batched_staging_arrays_share_the_device_of_the_accumulator():
    """A fold over a host partial and a device accumulator has no schedule (polybench correlation on the GPU)."""
    sdfg = make_batched_fixture(name="batched_on_device")
    for desc in sdfg.arrays.values():
        desc.storage = dace.StorageType.GPU_Global
    state = sdfg.start_state
    for node in state.nodes():
        if isinstance(node, nodes.MapEntry):
            at_top = state.entry_node(node) is None
            node.map.schedule = dace.ScheduleType.GPU_Device if at_top else dace.ScheduleType.Sequential
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    kernels = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None]
    assert {n.map.schedule for n in kernels} == {dace.ScheduleType.GPU_Device}


if __name__ == "__main__":
    test_batched_rectangular_lowers_and_matches_numpy()
    test_batched_triangular_lowers_and_matches_numpy()
    test_batched_zero_trip_preserves_output()
    test_batched_mixed_wcr_ops_refuse()
    test_batched_custom_wcr_string_refuses()
    test_batched_carry_in_refuses()
    test_batched_in_nest_aliasing_refuses()
    test_batched_single_level_collapsed_refuses()
    test_batched_independent_loop_untouched()
    test_batched_product_triangular_matches_sequential()
    test_batched_extra_priv_reader_refuses()
    test_batched_custom_connector_labels_cleaned_up()
    test_batched_staging_arrays_share_the_device_of_the_accumulator()
