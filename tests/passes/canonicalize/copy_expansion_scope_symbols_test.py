# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Copy-expansion wrappers spanning enclosing scopes: scope-owned extents declare exact scope dtype."""

import warnings

import numpy as np

import dace
from dace.libraries.standard.nodes.copy.common import (
    _declare_wrapper_symbols,
    _enclosing_scope_names,
    _make_expansion_sdfg,
)
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.sdfg import nodes as dn
from dace.sdfg.state import LoopRegion


def triangular_loop_parent(name):
    """Loop ``i`` with a triangular mirror copy ``cov[i:M, i] = cov[i, i:M]``."""
    M = dace.symbol("M")
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("cov", [M, M], dace.float64)
    loop = LoopRegion("loop", condition_expr="i < M", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    state = loop.add_state("body", is_start_block=True)
    node = CopyLibraryNode("cp_tri")
    state.add_node(node)
    state.add_edge(state.add_read("cov"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("cov[i, i:M]"))
    state.add_edge(
        node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("cov"), None, dace.Memlet("cov[i:M, i]")
    )
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()
    return sdfg, state, node


def triangular_map_parent(name):
    """Map ``k`` with the same triangular mirror copy."""
    M = dace.symbol("M")
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("cov", [M, M], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    entry, leave = state.add_map("m", {"k": "0:M"})
    node = CopyLibraryNode("cp_map_tri")
    state.add_node(node)
    state.add_memlet_path(
        state.add_read("cov"),
        entry,
        node,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
        memlet=dace.Memlet("cov[k, k:M]"),
    )
    state.add_memlet_path(
        node,
        leave,
        state.add_write("cov"),
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.Memlet("cov[k:M, k]"),
    )
    sdfg.validate()
    return sdfg, state, node


def sibling_scope_parent(name):
    """Triangular loop copy plus an unrelated map ``j`` in another state."""
    M = dace.symbol("M")
    N = dace.symbol("N")
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("cov", [M, M], dace.float64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    loop = LoopRegion("loop", condition_expr="i < M", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    lstate = loop.add_state("body", is_start_block=True)
    node = CopyLibraryNode("cp_tri")
    lstate.add_node(node)
    lstate.add_edge(
        lstate.add_read("cov"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("cov[i, i:M]")
    )
    lstate.add_edge(
        node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, lstate.add_write("cov"), None, dace.Memlet("cov[i:M, i]")
    )
    sdfg.add_node(loop, is_start_block=True)
    mstate = sdfg.add_state("mstate")
    entry, leave = mstate.add_map("m", {"j": "0:N"})
    other = CopyLibraryNode("cp_other")
    mstate.add_node(other)
    mstate.add_memlet_path(
        mstate.add_read("a"), entry, other, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("a[j]")
    )
    mstate.add_memlet_path(
        other, leave, mstate.add_write("b"), src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("b[j]")
    )
    sdfg.validate()
    return sdfg, lstate, node


def interstate_offset_parent(name):
    """Copy ``a[0:off] = ...`` with ``off`` assigned on the incoming interstate edge."""
    N = dace.symbol("N")
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    pre = sdfg.add_state("pre", is_start_block=True)
    state = sdfg.add_state("s")
    sdfg.add_edge(pre, state, dace.InterstateEdge(assignments={"off": "3"}))
    node = CopyLibraryNode("cp_off")
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("a[0:off]"))
    state.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet("b[0:off]"))
    sdfg.validate()
    return sdfg, state, node


def expand_strict(node, state):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return _make_expansion_sdfg(node, state, allow_cross_storage=True)


def test_scope_owned_extent_declares_exact_scope_dtype_only():
    sdfg, state, node = triangular_loop_parent("scope_dtype_parent")
    before = (dict(sdfg.symbols), set(sdfg.arrays))
    ctx = expand_strict(node, state)
    assert ctx.sdfg.symbols["i"] == state.symbols_defined_at(node)["i"]
    assert ctx.sdfg.symbols["i"] == dace.int64
    assert not ctx.sdfg.symbol_repo.params.predicates.get("i", frozenset())
    assert "i" not in ctx.sdfg.symbol_repo.small
    assert "i" not in ctx.sdfg.symbol_repo.shape_declared
    assert "i" not in ctx.sdfg.constants_prop
    assert (dict(sdfg.symbols), set(sdfg.arrays)) == before
    ctx.sdfg.validate()


def test_unrelated_scope_names_are_not_declared():
    sdfg, state, node = sibling_scope_parent("scope_sibling_parent")
    ctx = expand_strict(node, state)
    assert "i" in ctx.sdfg.symbols
    assert "j" not in ctx.sdfg.symbols
    assert "j" not in ctx.sdfg.symbol_repo.shape_declared
    ctx.sdfg.validate()


def test_parent_globals_keep_full_metadata():
    M = dace.symbol("M")
    sdfg = dace.SDFG("scope_meta_parent")
    sdfg.add_symbol("M", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("cov", [M, M], dace.float64)
    loop = LoopRegion("loop", condition_expr="i < M", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    state = loop.add_state("body", is_start_block=True)
    node = CopyLibraryNode("cp_tri")
    state.add_node(node)
    state.add_edge(state.add_read("cov"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("cov[i, i:M]"))
    state.add_edge(
        node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("cov"), None, dace.Memlet("cov[i:M, i]")
    )
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()
    ctx = expand_strict(node, state)
    assert ctx.sdfg.symbols["M"] == dace.int64
    assert dace.symbolic.Predicate.POSITIVE in ctx.sdfg.symbol_repo.params.predicates.get("M", frozenset())
    assert ctx.sdfg.symbols["i"] == dace.int64
    assert not ctx.sdfg.symbol_repo.params.predicates.get("i", frozenset())
    assert sdfg.symbols["M"] == dace.int64
    ctx.sdfg.validate()


def test_interstate_only_name_declares_dtype_only():
    sdfg, state, node = interstate_offset_parent("scope_ise_parent")
    ctx = expand_strict(node, state)
    assert ctx.sdfg.symbols["off"] == state.symbols_defined_at(node)["off"]
    assert not ctx.sdfg.symbol_repo.params.predicates.get("off", frozenset())
    ctx.sdfg.validate()


def mirror_reference(cov):
    ref = cov.copy()
    for ii in range(ref.shape[0]):
        ref[ii + 1 :, ii] = ref[ii, ii + 1 :]
    return ref


def test_triangular_copy_in_loop_is_value_preserving():
    sdfg, state, node = triangular_loop_parent("scope_loop_numeric")
    m = 6
    rng = np.random.default_rng(0)
    cov = rng.standard_normal((m, m))
    expected = mirror_reference(cov)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        node.expand(state, "MappedTasklet")
    nests = [n for s in sdfg.states() for n in s.nodes() if isinstance(n, dn.NestedSDFG)]
    assert len(nests) == 1
    mapping = {str(k): str(v) for k, v in nests[0].symbol_mapping.items()}
    assert mapping == {"M": "M", "i": "i"}
    assert nests[0].sdfg.symbols["i"] == dace.int64
    sdfg.validate()
    got = cov.copy()
    sdfg(cov=got, M=m)
    assert np.array_equal(got, expected)


def test_triangular_copy_in_map_is_value_preserving():
    sdfg, state, node = triangular_map_parent("scope_map_numeric")
    m = 6
    rng = np.random.default_rng(1)
    cov = rng.standard_normal((m, m))
    expected = mirror_reference(cov)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        node.expand(state, "MappedTasklet")
    nests = [n for s in sdfg.states() for n in s.nodes() if isinstance(n, dn.NestedSDFG)]
    assert len(nests) == 1
    mapping = {str(k): str(v) for k, v in nests[0].symbol_mapping.items()}
    assert mapping == {"M": "M", "k": "k"}
    sdfg.validate()
    got = cov.copy()
    sdfg(cov=got, M=m)
    assert np.array_equal(got, expected)


def test_scope_declaration_is_idempotent():
    sdfg, state, node = triangular_loop_parent("scope_idempotent_parent")
    ctx = expand_strict(node, state)
    before = (dict(ctx.sdfg.symbols), sdfg.to_json())
    inp_desc = ctx.sdfg.arrays[ctx.inp_name]
    out_desc = ctx.sdfg.arrays[ctx.out_name]
    exprs = ctx.in_shape_collapsed + list(inp_desc.strides) + ctx.out_shape_collapsed + list(out_desc.strides)
    _declare_wrapper_symbols(ctx.sdfg, state, node, exprs)
    assert dict(ctx.sdfg.symbols) == before[0]
    assert _enclosing_scope_names(state, node) == _enclosing_scope_names(state, node)
    assert sdfg.to_json() == before[1]


if __name__ == "__main__":
    test_scope_owned_extent_declares_exact_scope_dtype_only()
    test_unrelated_scope_names_are_not_declared()
    test_parent_globals_keep_full_metadata()
    test_interstate_only_name_declares_dtype_only()
    test_triangular_copy_in_loop_is_value_preserving()
    test_triangular_copy_in_map_is_value_preserving()
    test_scope_declaration_is_idempotent()
    print("OK")
