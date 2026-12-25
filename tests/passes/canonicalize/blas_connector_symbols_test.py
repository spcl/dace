# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""BLAS connector-SDFG symbols: nested wrapper descriptors declare parent symbols."""

import warnings

import numpy as np

import dace
from dace.libraries import blas
from dace.libraries.blas import blas_helpers


def connector_parent_sdfg():
    sdfg = dace.SDFG("connector_symbol_provenance_parent")
    sdfg.add_symbol("M", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["M", "N"], dace.float64)
    sdfg.add_array("x", ["N"], dace.float64)
    sdfg.add_array("y", ["M"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = blas.Gemv("gemv", transA=False, alpha=1, beta=0)
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_A", dace.Memlet("A[0:M, 0:N]"))
    state.add_edge(state.add_read("x"), None, node, "_x", dace.Memlet("x[0:N]"))
    state.add_edge(node, "_y", state.add_write("y"), None, dace.Memlet("y[0:M]"))
    return sdfg, state, node


def connector_counts(sdfg, state, node):
    from unittest.mock import patch

    from dace.sdfg import symbol_repo
    from dace.sdfg.state import SDFGState

    orig_defined = SDFGState.symbols_defined_at
    orig_scope = symbol_repo.scope_bound_names
    defined_calls: list = []
    scope_calls: list = []

    def counting_defined(self, node_arg, *args, **kwargs):
        if self is state and node_arg is node:
            defined_calls.append(1)
        return orig_defined(self, node_arg, *args, **kwargs)

    def counting_scope(sdfg_arg):
        scope_calls.append(1)
        return orig_scope(sdfg_arg)

    nested_holder: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with patch.object(SDFGState, "symbols_defined_at", counting_defined):
            with patch.object(symbol_repo, "scope_bound_names", counting_scope):
                nested_holder["nsdfg"] = blas_helpers.connector_sdfg(node, state, sdfg)
    return nested_holder["nsdfg"], len(defined_calls), len(scope_calls)


def test_connector_declares_only_used_parent_symbols_with_assumptions():
    sdfg, state, node = connector_parent_sdfg()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested = blas_helpers.connector_sdfg(node, state, sdfg)
    assert sorted(nested.symbols) == ["M", "N"]
    assert nested.symbols["M"] == dace.int64
    assert nested.symbols["N"] == dace.int64
    assert dace.symbolic.Predicate.POSITIVE in nested.symbol_repo.params.predicates.get("M", frozenset())
    assert not nested.symbol_repo.params.predicates.get("N", frozenset())
    desc, shape, strides = blas_helpers.operand(node, state, sdfg, "_A")
    assert list(nested.arrays["_A"].shape) == list(shape)
    assert list(nested.arrays["_A"].strides) == list(strides)


def test_connector_common_path_walks_nothing():
    sdfg, state, node = connector_parent_sdfg()
    _, defined_calls, scope_calls = connector_counts(sdfg, state, node)
    assert defined_calls == 0
    assert scope_calls == 0


def test_connector_scoped_shape_uses_scope_dtype_without_leaks():
    sdfg = dace.SDFG("connector_scoped_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    me, mx = state.add_map("m", {"K": "0:N"})
    node = blas.Gemv("gemv", transA=False, alpha=1, beta=0)
    state.add_node(node)
    state.add_memlet_path(state.add_read("A"), me, node, dst_conn="_A", memlet=dace.Memlet("A[0:N, 0:K]"))
    state.add_memlet_path(state.add_read("A"), me, node, dst_conn="_x", memlet=dace.Memlet("A[0:K, 0]"))
    state.add_memlet_path(node, mx, state.add_write("B"), src_conn="_y", memlet=dace.Memlet("B[0:N]"))
    nested, defined_calls, scope_calls = connector_counts(sdfg, state, node)
    assert scope_calls == 1
    assert defined_calls == 1
    assert nested.symbols["K"] == dace.int64
    assert nested.symbols["N"] == dace.int64
    assert not nested.symbol_repo.params.predicates.get("K", frozenset())
    assert "K" not in sdfg.symbols


def test_connector_declares_interstate_symbol_from_defined_once():
    sdfg = dace.SDFG("connector_interstate_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_array("x", ["N"], dace.float64)
    sdfg.add_array("y", ["N"], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    comp = sdfg.add_state("comp")
    sdfg.add_edge(init, comp, dace.InterstateEdge(assignments={"K": "N"}))
    node = blas.Gemv("gemv", transA=False, alpha=1, beta=0)
    comp.add_node(node)
    comp.add_edge(comp.add_read("A"), None, node, "_A", dace.Memlet("A[0:K, 0:K]"))
    comp.add_edge(comp.add_read("x"), None, node, "_x", dace.Memlet("x[0:K]"))
    comp.add_edge(node, "_y", comp.add_write("y"), None, dace.Memlet("y[0:K]"))
    nested, defined_calls, scope_calls = connector_counts(sdfg, comp, node)
    assert scope_calls == 1
    assert defined_calls == 1
    assert "K" in nested.symbols
    assert "N" in nested.symbols
    desc, shape, strides = blas_helpers.operand(node, comp, sdfg, "_A")
    assert list(nested.arrays["_A"].shape) == list(shape)
    assert list(nested.arrays["_A"].strides) == list(strides)


def test_in_place_call_wrapper_validates_and_computes():
    n = 8
    sdfg = dace.SDFG("connector_in_place_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_array("x", ["N"], dace.float64)
    sdfg.add_array("y", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = blas.Gemv("gemv", transA=False, alpha=1, beta=1.0)
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_A", dace.Memlet("A"))
    state.add_edge(state.add_read("x"), None, node, "_x", dace.Memlet("x"))
    state.add_edge(state.add_read("y"), None, node, "_y", dace.Memlet("y"))
    state.add_edge(node, "_y", state.add_write("y"), None, dace.Memlet("y"))
    code = "for (long _i = 0; _i < N; ++_i) __y[_i] = __y_in[_i] * 2;"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wrapper = blas_helpers.in_place_call(node, state, sdfg, "_y", "_y", code)
        again = blas_helpers.in_place_call(node, state, sdfg, "_y", "_y", code)
    assert sorted(again.symbols) == sorted(wrapper.symbols)
    again.validate()
    wrapper.validate()
    assert wrapper.symbols["N"] == dace.int64
    nested_node = state.add_nested_sdfg(wrapper, {"_A": None, "_x": None, "_y": None}, {"_y": None})
    state.add_edge(state.add_read("A"), None, nested_node, "_A", dace.Memlet("A"))
    state.add_edge(state.add_read("x"), None, nested_node, "_x", dace.Memlet("x"))
    state.add_edge(state.add_read("y"), None, nested_node, "_y", dace.Memlet("y"))
    state.add_edge(nested_node, "_y", state.add_write("y"), None, dace.Memlet("y"))
    state.remove_node(node)
    for isolated in list(state.nodes()):
        if isinstance(isolated, dace.sdfg.nodes.AccessNode) and state.degree(isolated) == 0:
            state.remove_node(isolated)
    rng = np.random.default_rng(0)
    y = rng.random(n)
    want = y * 2
    got = y.copy()
    sdfg(A=rng.random((n, n)), x=rng.random(n), y=got, N=n)
    assert np.allclose(got, want)


if __name__ == "__main__":
    test_connector_declares_only_used_parent_symbols_with_assumptions()
    test_connector_common_path_walks_nothing()
    test_connector_scoped_shape_uses_scope_dtype_without_leaks()
    test_connector_declares_interstate_symbol_from_defined_once()
    test_in_place_call_wrapper_validates_and_computes()
    print("OK")
