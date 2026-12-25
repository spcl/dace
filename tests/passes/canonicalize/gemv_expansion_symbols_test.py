# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gemv expansion symbols: nested descriptors declare the parent symbols they use."""

import warnings

import numpy as np

import dace
from dace.libraries import blas
from dace.libraries.blas.nodes.gemv import ExpandGemvCUDABlock, ExpandGemvPure
from dace.sdfg.symbol_repo import declare_parent_symbols


def _parent_symbols():
    return frozenset({dace.symbolic.Predicate.POSITIVE})


def gemv_parent_sdfg():
    sdfg = dace.SDFG("gemv_symbol_provenance_parent")
    sdfg.add_symbol("N", dace.int64, predicates=_parent_symbols())
    sdfg.add_symbol("M", dace.int64)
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


def gemv_counts(sdfg, state, node, exprs):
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

    nested = dace.SDFG("gemv_counted_nested")
    with patch.object(SDFGState, "symbols_defined_at", counting_defined):
        with patch.object(symbol_repo, "scope_bound_names", counting_scope):
            declare_parent_symbols(nested, sdfg, exprs, state, node)
    return nested, len(defined_calls), len(scope_calls)


def test_pure_declares_only_used_parent_symbols_with_assumptions():
    from dace.libraries.blas.nodes.gemv import gemv_operands

    sdfg, state, node = gemv_parent_sdfg()
    (_, _, shape_a, strides_a), (_, _, _, _, shape_x, strides_x), (_, _, _, _, shape_y, strides_y) = gemv_operands(
        node, state, sdfg
    )
    nested, defined_calls, scope_calls = gemv_counts(
        sdfg,
        state,
        node,
        [shape_a, strides_a, shape_x, strides_x, shape_y, strides_y, node.alpha, node.beta, node.m, node.n],
    )
    assert defined_calls == 0
    assert scope_calls == 0
    assert nested.symbols["N"] == dace.int64
    assert nested.symbols["M"] == dace.int64
    assert dace.symbolic.Predicate.POSITIVE in nested.symbol_repo.params.predicates.get("N", frozenset())
    assert not nested.symbol_repo.params.predicates.get("M", frozenset())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expanded = ExpandGemvPure.expansion(node, state, sdfg)
    assert expanded.symbols["N"] == dace.int64
    expanded.validate()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        declare_parent_symbols(nested, sdfg, [shape_a, strides_a, shape_x, strides_x, shape_y, strides_y], state, node)
    assert sorted(nested.symbols) == sorted(expanded.symbols)


def test_pure_declares_interstate_symbol_from_defined_once():
    sdfg = dace.SDFG("gemv_interstate_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [5, 5], dace.float64)
    sdfg.add_array("x", [5], dace.float64)
    sdfg.add_array("y", [5], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    comp = sdfg.add_state("comp")
    sdfg.add_edge(init, comp, dace.InterstateEdge(assignments={"K": "N"}))
    node = blas.Gemv("gemv", transA=False, alpha="K", beta=0)
    node.implementation = "pure"
    comp.add_node(node)
    comp.add_edge(comp.add_read("A"), None, node, "_A", dace.Memlet("A"))
    comp.add_edge(comp.add_read("x"), None, node, "_x", dace.Memlet("x"))
    comp.add_edge(node, "_y", comp.add_write("y"), None, dace.Memlet("y"))
    nested, defined_calls, scope_calls = gemv_counts(
        sdfg, comp, node, [[dace.symbol("N"), dace.symbol("K"), node.alpha]]
    )
    assert scope_calls == 1
    assert defined_calls == 1
    assert nested.symbols["K"] == dace.int64
    assert nested.symbols["N"] == dace.int64
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expanded = ExpandGemvPure.expansion(node, comp, sdfg)
    assert expanded.symbols["K"] == dace.int64
    expanded.validate()


def test_pure_scoped_shape_symbol_uses_scope_dtype_without_leaks():
    sdfg = dace.SDFG("gemv_scoped_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    me, mx = state.add_map("m", {"K": "0:N"})
    node = blas.Gemv("gemv", transA=False, alpha=1, beta=0)
    node.implementation = "pure"
    state.add_node(node)
    state.add_memlet_path(state.add_read("A"), me, node, dst_conn="_A", memlet=dace.Memlet("A[0:N, 0:K]"))
    state.add_memlet_path(state.add_read("A"), me, node, dst_conn="_x", memlet=dace.Memlet("A[0:K, 0]"))
    state.add_memlet_path(node, mx, state.add_write("B"), src_conn="_y", memlet=dace.Memlet("B[0:N]"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested = ExpandGemvPure.expansion(node, state, sdfg)
    assert nested.symbols["K"] == dace.int64
    assert nested.symbols["N"] == dace.int64
    assert not nested.symbol_repo.params.predicates.get("K", frozenset())
    assert "K" not in sdfg.symbols
    nested.validate()
    sdfg.validate()


def test_cudablock_expansion_is_warning_free():
    sdfg, state, node = gemv_parent_sdfg()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested = ExpandGemvCUDABlock.expansion(node, state, sdfg)
    assert nested.symbols["M"] == dace.int64
    assert nested.symbols["N"] == dace.int64
    assert dace.symbolic.Predicate.POSITIVE in nested.symbol_repo.params.predicates.get("N", frozenset())
    nested.validate()


def test_pure_value_preserving_cpu_gemv():
    n = 8
    sdfg = dace.SDFG("gemv_value_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_array("x", ["N"], dace.float64)
    sdfg.add_array("y", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = blas.Gemv("gemv", transA=False, alpha=2.0, beta=1.0)
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_A", dace.Memlet("A"))
    state.add_edge(state.add_read("x"), None, node, "_x", dace.Memlet("x"))
    state.add_edge(state.add_read("y"), None, node, "_y", dace.Memlet("y"))
    state.add_edge(node, "_y", state.add_write("y"), None, dace.Memlet("y"))
    rng = np.random.default_rng(0)
    a = rng.random((n, n))
    x = rng.random(n)
    y = rng.random(n)
    want = 2.0 * (a @ x) + y
    got_y = y.copy()
    sdfg(A=a, x=x, y=got_y, N=n)
    assert np.allclose(got_y, want)


if __name__ == "__main__":
    test_pure_declares_only_used_parent_symbols_with_assumptions()
    test_pure_declares_interstate_symbol_from_defined_once()
    test_pure_scoped_shape_symbol_uses_scope_dtype_without_leaks()
    test_cudablock_expansion_is_warning_free()
    test_pure_value_preserving_cpu_gemv()
    print("OK")
