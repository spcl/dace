# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Correlation keeps a per-(i, j)-slot k reduction with a sourced WCR drain.

Canonicalize permutes the fresh row > col > kmap nest into a top-level
kmap(k, i) holding col(j), threading the k accumulation through a sourced WCR
drain (priv -> col exit -> kmap exit -> corr). That threading is load-bearing:
every k iteration folds into the slot owned by its (i, j); erasing the WCR lets
the last writer win. These tests pin the safe structure, value preservation
against an independent oracle, the red counterfactual, second-run stability,
the dense-slot (not scatter) index contract, and the same slot structure on
full correlation. Tiling the batched reduction belongs to the batched-lift
lane; no vectorizer warning assertion lives here.
"""

import os

# Four threads, not one: a reduction lowered onto a Map that carries a dependence is right on one
# thread and wrong on many, so pinning to 1 hides exactly the defect these assertions exist to
# catch. Four exposes it without oversubscribing the box under xdist.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import copy

import numpy as np

import dace
from dace import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize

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
def corr_mini_small(data: dace.float64[3, 4], corr: dace.float64[4, 4]):

    @dace.mapscope
    def row(i: _[0:3]):

        @dace.mapscope
        def col(j: _[i + 1 : 4]):

            @dace.map
            def kmap(k: _[0:3]):
                indi << data[k, i]
                indj << data[k, j]
                cov_ij >> corr(1, lambda x, y: x + y, 0)[i, j]
                cov_ij = indi * indj


def _entries(sdfg):
    """Map label -> (params, parent map label or None)."""
    out = {}
    for st in sdfg.states():
        scope = st.scope_dict()
        for n in st.nodes():
            if isinstance(n, nodes.MapEntry):
                pe = scope.get(n)
                out[n.map.label] = (list(n.map.params), pe.map.label if pe is not None else None)
    return out


def _wcr_drains(sdfg):
    """Every WCR edge as (src kind, src conn, dst kind, dst conn, data, subset)."""
    out = [
        (
            type(e.src).__name__,
            str(e.src_conn),
            type(e.dst).__name__,
            str(e.dst_conn),
            str(e.data.data),
            str(e.data.subset),
        )
        for st in sdfg.states()
        for e in st.edges()
        if e.data is not None and e.data.wcr is not None
    ]
    return sorted(out)


def _col_exit(sdfg):
    """The MapExit of the col map and its state."""
    for st in sdfg.states():
        for n in st.nodes():
            if isinstance(n, nodes.MapEntry) and n.map.label == "col":
                return st, st.exit_node(n)
    raise AssertionError("no col map")


def _oracle_covariance(data):
    """Independent upper-triangle covariance (diagonal untouched, like the kernel)."""
    n, m = data.shape
    out = np.zeros((m, m))
    for i in range(m - 1):
        for j in range(i + 1, m):
            out[i, j] = float(np.dot(data[:, i], data[:, j]))
    return out


def test_correlation_keeps_per_slot_k_reduction_nested():
    sdfg = corr_mini.to_sdfg(simplify=True)
    sdfg.name = "corr_nest_struct"
    canonicalize(sdfg, validate=True)
    assert _entries(sdfg) == {"col": (["j"], "kmap"), "kmap": (["k", "i"], None)}
    drains = _wcr_drains(sdfg)
    assert len(drains) == 3 and all(d[4] == "corr" for d in drains)
    per_element = [d for d in drains if d[5] == "i, j"]
    assert len(per_element) == 1
    state, col_exit = _col_exit(sdfg)
    (src_kind, _, dst_kind, dst_conn, _, _) = per_element[0]
    assert (src_kind, dst_kind, dst_conn) == ("AccessNode", "MapExit", "IN_corr")
    priv = next(iter(state.in_edges(col_exit)))
    assert isinstance(priv.src, nodes.AccessNode) and priv.src.data.startswith("_wcr_priv_")
    assert state.entry_node(priv.src).map.label == "col"
    sdfg.validate()


def test_canonical_mini_matches_independent_oracle():
    sdfg = corr_mini_small.to_sdfg(simplify=True)
    sdfg.name = "corr_nest_oracle"
    pre = copy.deepcopy(sdfg)
    canonicalize(sdfg, validate=True)
    rng = np.random.default_rng(0)
    data = rng.uniform(-1.0, 1.0, (3, 4))
    expected = _oracle_covariance(data)
    got_pre, got_post = np.zeros((4, 4)), np.zeros((4, 4))
    pre(data=data.copy(), corr=got_pre)
    sdfg(data=data.copy(), corr=got_post)
    assert np.allclose(got_pre, expected)
    assert np.allclose(got_post, expected)
    sdfg.validate()


def test_stripped_wcr_drain_mismatches_oracle():
    sdfg = corr_mini_small.to_sdfg(simplify=True)
    sdfg.name = "corr_nest_stripped"
    canonicalize(sdfg, validate=True)
    stripped, count = copy.deepcopy(sdfg), 0
    for st in stripped.states():
        for e in st.edges():
            if e.data is not None and e.data.wcr is not None:
                e.data.wcr = None
                count += 1
    assert count == 3
    rng = np.random.default_rng(0)
    data = rng.uniform(-1.0, 1.0, (3, 4))
    got = np.zeros((4, 4))
    stripped(data=data.copy(), corr=got)
    assert not np.allclose(got, _oracle_covariance(data))
    assert float(np.max(np.abs(got - _oracle_covariance(data)))) > 0


def test_second_canonicalize_keeps_nesting_and_drain():
    sdfg = corr_mini.to_sdfg(simplify=True)
    sdfg.name = "corr_nest_stable"
    canonicalize(sdfg, validate=True)
    before = (_entries(sdfg), _wcr_drains(sdfg))
    canonicalize(sdfg, validate=True)
    assert (_entries(sdfg), _wcr_drains(sdfg)) == before
    sdfg.validate()


def test_dense_slot_index_uses_only_iteration_parameters():
    sdfg = corr_mini.to_sdfg(simplify=True)
    sdfg.name = "corr_nest_dense"
    canonicalize(sdfg, validate=True)
    state, col_exit = _col_exit(sdfg)
    scope = state.scope_dict()
    params = set()
    node = scope.get(col_exit)
    while node is not None:
        params.update(node.map.params)
        node = scope.get(node)
    per_element = [e for e in state.in_edges(col_exit) if e.data is not None and e.data.wcr is not None]
    assert len(per_element) == 1
    subset = per_element[0].data.subset
    assert isinstance(subset, dace.subsets.Range)
    assert {str(s) for s in subset.free_symbols} <= params
    sdfg.validate()


def test_full_correlation_keeps_slot_drain_structure():
    from tests.corpus.polybench import polybench

    kernel = polybench.collect(name="correlation")[0]
    sdfg = polybench.fresh_sdfg(kernel)
    canonicalize(sdfg, validate=True)
    entries = _entries(sdfg)
    assert entries["comp_cov_k"] == (["k", "i"], None)
    assert entries["comp_corr_col"] == (["j"], "comp_cov_k")
    drains = [d for d in _wcr_drains(sdfg) if d[4] == "corr"]
    assert len(drains) == 3
    assert sorted(d[5] for d in drains) == ["0:M - 1, 1:M", "i, i + 1:M", "i, j"]
    sdfg.validate()


if __name__ == "__main__":
    test_correlation_keeps_per_slot_k_reduction_nested()
    test_canonical_mini_matches_independent_oracle()
    test_stripped_wcr_drain_mismatches_oracle()
    test_second_canonicalize_keeps_nesting_and_drain()
    test_dense_slot_index_uses_only_iteration_parameters()
    test_full_correlation_keeps_slot_drain_structure()
    print("OK")
