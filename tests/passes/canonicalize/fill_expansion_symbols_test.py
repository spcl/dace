# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fill-expansion wrappers spanning enclosing scopes: parent symbols declare exact metadata."""

import warnings

import numpy as np

import dace
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.standard.nodes.fill.common import make_fill_skeleton
from dace.sdfg.state import LoopRegion
from dace.sdfg.symbol_repo import declare_parent_symbols

N = dace.symbol("N")
K = dace.symbol("K")
M = dace.symbol("M")


def loop_fill_parent(name):
    """Loop ``it`` filling ``b[0:N]``: the hoist shape whose wrapper dropped ``N``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    loop = LoopRegion(
        "outer", condition_expr="it < N", loop_var="it", initialize_expr="it = 0", update_expr="it = it + 1"
    )
    state = loop.add_state("body", is_start_block=True)
    node = FillLibraryNode("fill_n", value=3.0)
    state.add_node(node)
    state.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet("b[0:N]"))
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()
    return sdfg, state, node


def small_scale_parent(name):
    """Loop ``it`` filling ``b[0:N, 0:K]`` with ``K`` SMALL: the nested-fill hoist shape."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.set_symbol_scale("K", dace.symbolic.Scale.SMALL)
    sdfg.add_array("b", [N, K], dace.float64)
    loop = LoopRegion(
        "outer", condition_expr="it < N", loop_var="it", initialize_expr="it = 0", update_expr="it = it + 1"
    )
    state = loop.add_state("body", is_start_block=True)
    node = FillLibraryNode("fill_nk")
    state.add_node(node)
    state.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet("b[0:N, 0:K]"))
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()
    return sdfg, state, node


def meta_parent(name):
    """Top-level fill over ``[N, K]`` with a predicated, shape-declared ``N`` and SMALL ``K``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_symbol("K", dace.int64)
    sdfg.set_symbol_scale("K", dace.symbolic.Scale.SMALL)
    sdfg.symbol_repo.shape_declared.add("N")
    sdfg.add_array("b", [N, K], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = FillLibraryNode("fill_meta")
    state.add_node(node)
    state.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet("b[0:N, 0:K]"))
    sdfg.validate()
    return sdfg, state, node


def interstate_offset_parent(name):
    """Fill ``b[0:off]`` with ``off`` assigned on the incoming interstate edge."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    pre = sdfg.add_state("pre", is_start_block=True)
    state = sdfg.add_state("s")
    sdfg.add_edge(pre, state, dace.InterstateEdge(assignments={"off": "N"}))
    node = FillLibraryNode("fill_off")
    state.add_node(node)
    state.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet("b[0:off]"))
    sdfg.validate()
    return sdfg, state, node


def map_scope_parent(name):
    """Map ``k`` filling ``b[k:N]``: the collapsed extent names the iterator, which maps in."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    entry, leave = state.add_map("m", {"k": "0:N"})
    node = FillLibraryNode("fill_tail", value=2.0)
    state.add_node(node)
    state.add_nedge(entry, node, dace.Memlet())
    state.add_memlet_path(
        node, leave, state.add_write("b"), src_conn=FillLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("b[k:N]")
    )
    sdfg.validate()
    return sdfg, state, node


def sibling_scope_parent(name):
    """Loop fill over ``N`` plus an unrelated map ``j`` in another state."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    loop = LoopRegion(
        "loop", condition_expr="it < N", loop_var="it", initialize_expr="it = 0", update_expr="it = it + 1"
    )
    lstate = loop.add_state("body", is_start_block=True)
    node = FillLibraryNode("fill_n", value=3.0)
    lstate.add_node(node)
    lstate.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, lstate.add_write("b"), None, dace.Memlet("b[0:N]"))
    sdfg.add_node(loop, is_start_block=True)
    mstate = sdfg.add_state("mstate")
    entry, leave = mstate.add_map("m", {"j": "0:N"})
    t = mstate.add_tasklet("t", {"x"}, {"y"}, "y = x")
    mstate.add_memlet_path(mstate.add_read("b"), entry, t, dst_conn="x", memlet=dace.Memlet("b[j]"))
    mstate.add_memlet_path(t, leave, mstate.add_write("c"), src_conn="y", memlet=dace.Memlet("c[j]"))
    sdfg.validate()
    return sdfg, lstate, node


def expand_strict(node, state, implementation="pure"):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return node.expand(state, implementation)


def skeleton_strict(node, state):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return make_fill_skeleton(node, state)


def test_parent_shape_symbols_keep_full_metadata():
    sdfg, state, node = meta_parent("fill_meta_parent")
    before = (dict(sdfg.symbols), set(sdfg.arrays))
    skel, _, _, _, _ = skeleton_strict(node, state)
    assert skel.symbols["N"] == dace.int64
    assert dace.symbolic.Predicate.POSITIVE in skel.symbol_repo.params.predicates.get("N", frozenset())
    assert "N" in skel.symbol_repo.shape_declared
    assert skel.symbols["K"] == dace.int64
    assert "K" in skel.symbol_repo.small
    assert not skel.symbol_repo.params.predicates.get("K", frozenset())
    assert (dict(sdfg.symbols), set(sdfg.arrays)) == before
    skel.validate()


def test_small_scale_survives_nested_expansion():
    sdfg, state, node = small_scale_parent("fill_small_parent")
    skel, _, _, _, _ = skeleton_strict(node, state)
    assert "K" in skel.symbol_repo.small
    assert "N" not in skel.symbol_repo.small
    skel.validate()


def test_interstate_only_name_declares_dtype_only():
    sdfg, state, node = interstate_offset_parent("fill_ise_parent")
    skel, _, _, _, _ = skeleton_strict(node, state)
    assert skel.symbols["off"] == state.symbols_defined_at(node)["off"]
    assert not skel.symbol_repo.params.predicates.get("off", frozenset())
    skel.validate()


def test_scope_param_maps_in_with_exact_scope_dtype():
    sdfg, state, node = map_scope_parent("fill_map_parent")
    skel, _, _, _, _ = skeleton_strict(node, state)
    assert skel.symbols["k"] == state.symbols_defined_at(node)["k"]
    assert skel.symbols["N"] == dace.int64
    skel.validate()


def test_unrelated_scope_names_are_not_declared():
    sdfg, state, node = sibling_scope_parent("fill_sibling_parent")
    skel, _, _, _, _ = skeleton_strict(node, state)
    assert "j" not in skel.symbols
    assert "j" not in skel.symbol_repo.shape_declared
    skel.validate()


def test_zero_size_fill_builds_without_warnings():
    sdfg = dace.SDFG("fill_zero_size")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [8], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = FillLibraryNode("fill_zero")
    state.add_node(node)
    state.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet("b[0:0]"))
    sdfg.validate()
    skel, _, _, _, _ = skeleton_strict(node, state)
    skel.validate()


def test_skeleton_declaration_is_idempotent():
    sdfg, state, node = loop_fill_parent("fill_idempotent_parent")
    skel, _, _, _, _ = skeleton_strict(node, state)
    before = (dict(skel.symbols), sdfg.to_json())
    out_desc = skel.arrays[FillLibraryNode.OUTPUT_CONNECTOR_NAME]
    declare_parent_symbols(skel, state.sdfg, list(out_desc.shape) + list(out_desc.strides), state, node)
    assert dict(skel.symbols) == before[0]
    assert sdfg.to_json() == before[1]


def test_large_symbolic_fill_runs_exact():
    sdfg, state, node = loop_fill_parent("fill_numeric_parent")
    expand_strict(node, state)
    nests = [n for s in sdfg.states() for n in s.nodes() if isinstance(n, dace.sdfg.nodes.NestedSDFG)]
    assert len(nests) == 1
    mapping = {str(k): str(v) for k, v in nests[0].symbol_mapping.items()}
    assert mapping == {"N": "N"}
    sdfg.validate()
    got = np.zeros(64)
    sdfg(b=got, N=64)
    assert np.array_equal(got, np.full(64, 3.0))


def test_map_scoped_fill_runs_exact():
    sdfg, state, node = map_scope_parent("fill_map_numeric")
    expand_strict(node, state)
    nests = [n for s in sdfg.states() for n in s.nodes() if isinstance(n, dace.sdfg.nodes.NestedSDFG)]
    assert len(nests) == 1
    mapping = {str(k): str(v) for k, v in nests[0].symbol_mapping.items()}
    assert mapping == {"N": "N", "k": "k"}
    sdfg.validate()
    got = np.zeros(5)
    sdfg(b=got, N=5)
    assert np.array_equal(got, np.full(5, 2.0))


if __name__ == "__main__":
    test_parent_shape_symbols_keep_full_metadata()
    test_small_scale_survives_nested_expansion()
    test_interstate_only_name_declares_dtype_only()
    test_scope_param_maps_in_with_exact_scope_dtype()
    test_unrelated_scope_names_are_not_declared()
    test_zero_size_fill_builds_without_warnings()
    test_skeleton_declaration_is_idempotent()
    test_large_symbolic_fill_runs_exact()
    test_map_scoped_fill_runs_exact()
    print("OK")
