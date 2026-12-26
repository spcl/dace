# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Batched reduction pipeline integration: correlation tiles end to end.

The vectorizer's ``LiftMapReductionToReduce`` call carries the ``lift_batched``
opt-in: top-level batched per-slot folds lift to a buffer plus one batched
``Reduce`` with an explicit fold, after which the tile checker sees no WCR and
the nest tiles. Scalar top-level lifts stay gated; true-RMW / rank-deficient /
carry-in shapes still refuse with the graph unchanged.
"""

import warnings

import numpy as np
from ordered_set import OrderedSet

import dace
from dace import nodes
from dace.memlet import Memlet
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.lift_map_reduction import LiftMapReductionToReduce
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim
from tests.corpus.polybench import polybench

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def corr_mini(data: dace.float64[N, M], corr: dace.float64[M, M]):
    @dace.mapscope
    def row(i: _[0 : M - 1]):
        @dace.mapscope
        def col(j: _[i + 1 : M]):
            @dace.map
            def kmap(k: _[0:N]):
                indi << data[k, i]
                indj << data[k, j]
                cov_ij >> corr(1, lambda x, y: x + y, 0)[i, j]
                cov_ij = indi * indj


@dace.program
def rect_mini(data: dace.float64[N, M], corr: dace.float64[M, M]):
    @dace.mapscope
    def row(i: _[0:M]):
        @dace.mapscope
        def col(j: _[0:M]):
            @dace.map
            def kmap(k: _[0:N]):
                indi << data[k, i]
                indj << data[k, j]
                cov_ij >> corr(1, lambda x, y: x + y, 0)[i, j]
                cov_ij = indi * indj


def vectorize_config():
    return VectorizeConfig(
        widths=(8,),
        target_isa=ISA.SCALAR,
        remainder_strategy=RemainderStrategy.MASKED_TAIL,
        branch_mode=BranchMode.MERGE,
    )


def apply_vectorizer(sdfg):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        VectorizeCPUMultiDim(vectorize_config()).apply_pass(sdfg, {})
    return [str(w.message) for w in caught]


def reduce_nodes(sdfg):
    return [
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode) and type(n).__name__ == "Reduce"
    ]


def wcr_edges(sdfg):
    return [
        e
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for e in st.edges()
        if e.data is not None and e.data.wcr is not None
    ]


def reference_covariance(data, init, triangular):
    ref = init.copy()
    n, m = data.shape
    for k in range(n):
        for i in range(m):
            js = range(i + 1, m) if triangular else range(m)
            for j in js:
                ref[i, j] += data[k, i] * data[k, j]
    return ref


def check_graph_unchanged(before, sdfg):
    state = list(sdfg.states())[0]
    assert (len(list(state.nodes())), len(list(state.edges()))) == before
    sdfg.validate()


def test_correlation_mini_tiles_without_corr_refusal():
    sdfg = corr_mini.to_sdfg(simplify=True)
    sdfg.name = "corr_mini_pipeline"
    canonicalize(sdfg, validate=True)
    assert apply_vectorizer(sdfg) == []
    sdfg.validate()
    tiled = sorted(
        n.map.label
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.label.endswith("__tile_main")
    )
    assert tiled == [
        "_batched_red_fold_corr_map__tile_main",
        "_batched_red_zero_corr_map__tile_main",
        "col__tile_main",
    ]
    assert len(reduce_nodes(sdfg)) == 1
    assert wcr_edges(sdfg) == []
    n, m = 10, 8
    rng = np.random.default_rng(11)
    data = rng.random((n, m))
    corr = rng.random((m, m))
    ref = reference_covariance(data, corr.copy(), True)
    sdfg(data=data, corr=corr, N=n, M=m)
    assert np.allclose(corr, ref)


def test_rectangular_mini_stays_correct_without_loose_wcr():
    sdfg = rect_mini.to_sdfg(simplify=True)
    sdfg.name = "rect_mini_pipeline"
    canonicalize(sdfg, validate=True)
    messages = apply_vectorizer(sdfg)
    assert len(messages) == 1
    assert "tiled nothing" in messages[0]
    assert "loose WCR" not in messages[0] and "refusing" not in messages[0]
    sdfg.validate()
    n, m = 6, 5
    rng = np.random.default_rng(12)
    data = rng.random((n, m))
    corr = rng.random((m, m))
    ref = reference_covariance(data, corr.copy(), False)
    sdfg(data=data, corr=corr, N=n, M=m)
    assert np.allclose(corr, ref)


def test_zero_trip_preserves_output():
    sdfg = corr_mini.to_sdfg(simplify=True)
    sdfg.name = "corr_mini_zero"
    canonicalize(sdfg, validate=True)
    assert apply_vectorizer(sdfg) == []
    sdfg.validate()
    rng = np.random.default_rng(13)
    data = np.zeros((0, 6))
    corr = rng.random((6, 6))
    init = corr.copy()
    sdfg(data=data, corr=corr, N=0, M=6)
    assert np.allclose(corr, init)


def test_pipeline_opt_in_matrix():
    sdfg = corr_mini.to_sdfg(simplify=True)
    sdfg.name = "corr_mini_optin"
    canonicalize(sdfg, validate=True)
    state = list(sdfg.states())[0]
    before = (len(list(state.nodes())), len(list(state.edges())))
    assert LiftMapReductionToReduce(nested_only=True).apply_pass(sdfg, {}) is None
    check_graph_unchanged(before, sdfg)
    assert LiftMapReductionToReduce(nested_only=True, lift_batched=True).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    reds = [
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode) and type(n).__name__ == "Reduce"
    ]
    assert len(reds) == 1


def test_scalar_top_level_stays_gated_with_opt_in():
    sdfg = dace.SDFG("scalar_gated")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("A", ["K"], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"k": "0:K"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit_.add_in_connector("IN_acc")
    exit_.add_out_connector("OUT_acc")
    tasklet = state.add_tasklet("t", OrderedSet(("a",)), OrderedSet(("o",)), "o = a")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", Memlet("A[0:K]"))
    state.add_edge(entry, "OUT_A", tasklet, "a", Memlet("A[k]"))
    inner = Memlet("acc[0]")
    inner.wcr = "lambda x, y: x + y"
    state.add_edge(tasklet, "o", exit_, "IN_acc", inner)
    state.add_edge(exit_, "OUT_acc", state.add_write("acc"), None, Memlet("acc[0]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    before = (len(list(state.nodes())), len(list(state.edges())))
    assert LiftMapReductionToReduce(nested_only=True).apply_pass(sdfg, {}) is None
    check_graph_unchanged(before, sdfg)
    assert LiftMapReductionToReduce(nested_only=True, lift_batched=True).apply_pass(sdfg, {}) is None
    check_graph_unchanged(before, sdfg)
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1


def make_refusal_fixture(kind):
    sdfg = dace.SDFG(f"refuse_{kind}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("data", ["N", "M"], dace.float64)
    sdfg.add_array("corr", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    outer_me, outer_mx = state.add_map("kmap", {"k": "0:N", "i": "0:M"})
    inner_me, inner_mx = state.add_map("col", {"j": "0:M"})
    for me, mx in ((outer_me, outer_mx), (inner_me, inner_mx)):
        me.add_in_connector("IN_data")
        me.add_out_connector("OUT_data")
        mx.add_in_connector("IN_corr")
        mx.add_out_connector("OUT_corr")
    if kind == "true_rmw":
        prod = state.add_tasklet(
            "prod", OrderedSet(("indi", "indj", "old")), OrderedSet(("o",)), "o = old + indi * indj"
        )
    else:
        prod = state.add_tasklet("prod", OrderedSet(("indi", "indj")), OrderedSet(("o",)), "o = indi * indj")
    state.add_edge(state.add_read("data"), None, outer_me, "IN_data", Memlet("data[0:N, 0:M]"))
    state.add_edge(outer_me, "OUT_data", inner_me, "IN_data", Memlet("data[k, i:M]"))
    state.add_edge(inner_me, "OUT_data", prod, "indi", Memlet("data[k, i]"))
    state.add_edge(inner_me, "OUT_data", prod, "indj", Memlet("data[k, j]"))
    if kind == "carry_in":
        outer_me.add_in_connector("IN_carry")
        outer_me.add_out_connector("OUT_carry")
        inner_me.add_in_connector("IN_carry2")
        inner_me.add_out_connector("OUT_carry2")
        reader = state.add_tasklet("reader", OrderedSet(("a",)), OrderedSet(("o",)), "o = a")
        trash, _ = sdfg.add_transient("_trash", [1], dace.float64, find_new_name=True)
        state.add_edge(state.add_read("corr"), None, outer_me, "IN_carry", Memlet("corr[0:M, 0:M]"))
        state.add_edge(outer_me, "OUT_carry", inner_me, "IN_carry2", Memlet("corr[0:M, 0:M]"))
        state.add_edge(inner_me, "OUT_carry2", reader, "a", Memlet("corr[0, 0]"))
        state.add_edge(reader, "o", state.add_access(trash), None, Memlet(f"{trash}[0]"))
    if kind == "true_rmw":
        inner_me.add_in_connector("IN_old")
        inner_me.add_out_connector("OUT_old")
        state.add_edge(state.add_access("corr"), None, inner_me, "IN_old", Memlet("corr[0:M, 0:M]"))
        state.add_edge(inner_me, "OUT_old", prod, "old", Memlet("corr[i, j]"))
    priv, _ = sdfg.add_transient("_wcr_priv", [1], dace.float64, find_new_name=True)
    priv_an = state.add_access(priv)
    state.add_edge(prod, "o", priv_an, None, Memlet(f"{priv}[0]"))
    slot = "corr[i, 0]" if kind == "rankdeficient" else "corr[i, j]"
    inner = Memlet(slot)
    inner.wcr = "lambda x, y: x + y"
    state.add_edge(priv_an, None, inner_mx, "IN_corr", inner)
    mid = Memlet("corr[i, 0:M]")
    mid.wcr = "lambda x, y: x + y"
    state.add_edge(inner_mx, "OUT_corr", outer_mx, "IN_corr", mid)
    outer = Memlet("corr[0:M, 0:M]")
    outer.wcr = "lambda x, y: x + y"
    state.add_edge(outer_mx, "OUT_corr", state.add_access("corr"), None, outer)
    sdfg.validate()
    return sdfg


def test_opt_in_preserves_refusals():
    for kind in ("carry_in", "rankdeficient", "true_rmw"):
        sdfg = make_refusal_fixture(kind)
        state = list(sdfg.states())[0]
        before = (len(list(state.nodes())), len(list(state.edges())))
        assert LiftMapReductionToReduce(nested_only=True, lift_batched=True).apply_pass(sdfg, {}) is None
        check_graph_unchanged(before, sdfg)


def test_second_lift_is_idempotent():
    sdfg = corr_mini.to_sdfg(simplify=True)
    sdfg.name = "corr_mini_idem"
    canonicalize(sdfg, validate=True)
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) is None
    sdfg.validate()


def test_corpus_vectorizer_messages():
    kernel = polybench.collect(name="correlation")[0]
    sdfg = polybench.fresh_sdfg(kernel)
    canonicalize(sdfg, validate=True)
    sdfg.name = "corr_vec_msgs"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        VectorizeCPUMultiDim(vectorize_config()).apply_pass(sdfg, {})
    messages = [str(w.message) for w in caught]
    assert not any("comp_corr_col" in m or "comp_cov_k" in m for m in messages)
    assert not any("entry/exit plumbing" in m for m in messages)
    leaving = [m for m in messages if "leaving map(s)" in m]
    assert len(leaving) == 1
    # The stddev sum is lifted to a Reduce on comp_stddev_i's exit: that boundary WCR is canonical and
    # now tiles. comp_mean_i keeps its in-body WCR and stays scalar.
    assert "comp_mean_i" in leaving[0]
    assert "comp_stddev_i" not in leaving[0]
    assert "inside a map body" in leaving[0]


def test_corpus_vectorized_stddev_tiles_and_matches_numpy():
    kernel = polybench.collect(name="correlation")[0]
    call_arrays, psize = polybench.make_inputs(kernel)
    sdfg = polybench.fresh_sdfg(kernel)
    canonicalize(sdfg, validate=True)
    sdfg.name = "corr_stddev_tiled"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        VectorizeCPUMultiDim(vectorize_config()).apply_pass(sdfg, {})
    messages = [str(w.message) for w in caught]
    assert not any("comp_stddev_i" in m for m in messages), messages
    tile = next(
        (
            n
            for n, _ in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.MapEntry) and n.map.label == "comp_stddev_i_i__tile_main"
        ),
        None,
    )
    assert tile is not None, "the stddev reduction map was left untiled"
    assert str(tile.map.range[-1][2]) == "8"
    got = polybench.run(sdfg, call_arrays, psize)
    ref = polybench.numpy_reference(kernel, call_arrays, psize)
    assert polybench.outputs_match(ref, got)


def test_corpus_correlation_structure_and_oracle():
    kernel = polybench.collect(name="correlation")[0]
    call_arrays, psize = polybench.make_inputs(kernel)
    sdfg = polybench.fresh_sdfg(kernel)
    canonicalize(sdfg, validate=True)
    sdfg.name = "corr_canon_vec"
    assert LiftMapReductionToReduce(nested_only=True, lift_batched=True).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert LiftMapReductionToReduce(nested_only=True, lift_batched=True).apply_pass(sdfg, {}) is None
    reds = [
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode) and type(n).__name__ == "Reduce"
    ]
    assert len(reds) == 1
    leftovers = [
        (e.data.data, str(e.data.subset))
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for e in st.edges()
        if e.data is not None and e.data.wcr is not None and e.data.data == "corr"
    ]
    assert leftovers == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = polybench.run(sdfg, call_arrays, psize)
    assert caught == [], [str(w.message)[:160] for w in caught]
    ref = polybench.numpy_reference(kernel, call_arrays, psize)
    assert polybench.outputs_match(ref, got)


if __name__ == "__main__":
    test_correlation_mini_tiles_without_corr_refusal()
    test_rectangular_mini_stays_correct_without_loose_wcr()
    test_zero_trip_preserves_output()
    test_pipeline_opt_in_matrix()
    test_scalar_top_level_stays_gated_with_opt_in()
    test_opt_in_preserves_refusals()
    test_second_lift_is_idempotent()
    test_corpus_vectorizer_messages()
    test_corpus_vectorized_stddev_tiles_and_matches_numpy()
    test_corpus_correlation_structure_and_oracle()
