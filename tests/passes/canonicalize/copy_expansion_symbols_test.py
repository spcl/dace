# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Wrapper-expansion symbols: collapsed shapes/strides declare parent symbols."""

import warnings

import dace
from dace.libraries.standard.nodes.copy.common import _make_expansion_sdfg, _make_mapped_tasklet_expansion
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode


def _copy_sdfg_1d():
    sdfg = dace.SDFG("copy_sym_1d_parent")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.NONNEGATIVE}))
    sdfg.add_array("x", ["N"], dace.float64)
    sdfg.add_array("y", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = CopyLibraryNode("cp")
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[0:N]"))
    state.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("y"), None, dace.Memlet("y[0:N]"))
    return sdfg, state, node


def test_wrapper_declares_symbolic_extent_with_parent_dtype():
    sdfg, state, node = _copy_sdfg_1d()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ctx = _make_expansion_sdfg(node, state, allow_cross_storage=True)
    assert "N" in ctx.sdfg.symbols
    assert ctx.sdfg.symbols["N"] == dace.int64
    assert dace.symbolic.Predicate.NONNEGATIVE in ctx.sdfg.symbol_repo.params.predicates.get("N", frozenset())
    assert tuple(ctx.sdfg.arrays[ctx.inp_name].shape) == tuple(ctx.in_shape_collapsed)
    ctx.sdfg.validate()


def _copy_sdfg_2d():
    sdfg = dace.SDFG("copy_sym_2d_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_array("a", ["N", "M"], dace.float64)
    sdfg.add_array("b", ["N", "M"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = CopyLibraryNode("cp2")
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("a[0:N, 0:M]"))
    state.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet("b[0:N, 0:M]"))
    return sdfg, state, node


def test_wrapper_declares_symbolic_extent_and_stride():
    sdfg, state, node = _copy_sdfg_2d()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ctx = _make_expansion_sdfg(node, state, allow_cross_storage=True)
    assert ctx.sdfg.symbols["N"] == dace.int64
    assert ctx.sdfg.symbols["M"] == dace.int64
    assert dace.symbolic.Predicate.POSITIVE in ctx.sdfg.symbol_repo.params.predicates.get("M", frozenset())
    assert dace.symbolic.Predicate.POSITIVE not in ctx.sdfg.symbol_repo.params.predicates.get("N", frozenset())
    ctx.sdfg.validate()


def test_mapped_tasklet_expansion_is_warning_free():
    sdfg, state, node = _copy_sdfg_1d()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expanded = _make_mapped_tasklet_expansion(node, state, allow_cross_storage=True)
    assert "N" in expanded.symbols
    assert expanded.symbols["N"] == dace.int64
    expanded.validate()


def test_wrapper_never_declares_enclosing_map_param():
    sdfg = dace.SDFG("copy_scope_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("x", ["N"], dace.float64)
    sdfg.add_array("y", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    me, mx = state.add_map("m", {"i": "0:N"})
    node = CopyLibraryNode("cp_map")
    state.add_node(node)
    r = state.add_read("x")
    w = state.add_write("y")
    state.add_memlet_path(r, me, node, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("x[0:N]"))
    state.add_memlet_path(node, mx, w, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("y[0:N]"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ctx = _make_expansion_sdfg(node, state, allow_cross_storage=True)
    assert "N" in ctx.sdfg.symbols
    assert "i" not in ctx.sdfg.symbols
    ctx.sdfg.validate()


if __name__ == "__main__":
    test_wrapper_declares_symbolic_extent_with_parent_dtype()
    test_wrapper_declares_symbolic_extent_and_stride()
    test_mapped_tasklet_expansion_is_warning_free()
    test_wrapper_never_declares_enclosing_map_param()
    print("OK")
