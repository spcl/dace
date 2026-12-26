# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symmetrize expansion declares its nested free symbols with parent metadata.

``ExpandSymmetrize{,BoundingBox}.expansion`` clones the parent descriptor into a
fresh nested SDFG; every free name used there (descriptor shapes/strides, window
bounds) must be declared first with the parent's dtype, predicates, scale and
constant provenance -- never re-minted, never hardcoded -- or ``add_datadesc``
falls back to the default ``int`` type. Scope-owned names resolve through the
enclosing scope instead of becoming bogus globals; genuinely unknown names still
warn.
"""

import warnings

import numpy as np

import dace
from dace.libraries.standard.nodes.symmetrize import ExpandSymmetrizeBoundingBox, ExpandSymmetrizePure, Symmetrize
from dace.memlet import Memlet

M = dace.symbol("M", dtype=dace.int64)
T = dace.symbol("T", dtype=dace.int64)


def make_symm_sdfg(name, shape, row_lo, row_hi, col_offset=1, col_hi="M", dtype=dace.float64, source_upper=True):
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("X", shape, dtype)
    state = sdfg.add_state()
    node = Symmetrize(
        "sym", row_lo=row_lo, row_hi=row_hi, col_offset=col_offset, col_hi=col_hi, source_upper=source_upper
    )
    state.add_node(node)
    state.add_edge(state.add_read("X"), None, node, "_in", Memlet(f"X[0:{shape[0]}, 0:{shape[1]}]"))
    state.add_edge(node, "_out", state.add_write("X"), None, Memlet(f"X[0:{shape[0]}, 0:{shape[1]}]"))
    sdfg.validate()
    return sdfg, next(n for n in state.nodes() if isinstance(n, Symmetrize))


def mirror_oracle(a, source_upper, row_lo, col_offset):
    exp = a.copy()
    m = a.shape[0]
    for i in range(row_lo, m):
        for j in range(max(i + col_offset, 0), m):
            if source_upper:
                exp[j, i] = exp[i, j]
            else:
                exp[i, j] = exp[j, i]
    return exp


def test_pure_expansion_declares_parent_symbol_with_parent_dtype():
    sdfg, node = make_symm_sdfg("sym_pure", ["M", "M"], "0", "M", col_offset=1, col_hi="M")
    state = list(sdfg.states())[0]
    nsdfg = ExpandSymmetrizePure.expansion(node, state, sdfg)
    assert set(nsdfg.symbols) == {"M"}
    assert nsdfg.symbols["M"] == sdfg.symbols["M"] == dace.int64
    assert "__i" not in nsdfg.symbols and "__j" not in nsdfg.symbols
    nsdfg.validate()


def test_bounding_box_expansion_declares_symbols_too():
    sdfg, node = make_symm_sdfg("sym_bbox", ["M", "M"], "0", "M", col_offset=1, col_hi="M")
    node.implementation = "bounding_box"
    state = list(sdfg.states())[0]
    nsdfg = ExpandSymmetrizeBoundingBox.expansion(node, state, sdfg)
    assert set(nsdfg.symbols) == {"M"}
    assert nsdfg.symbols["M"] == dace.int64
    nsdfg.validate()
    m = 6
    rng = np.random.default_rng(1)
    got, ref = rng.standard_normal((m, m)), None
    ref = mirror_oracle(got, True, 0, 1)
    sdfg.expand_library_nodes()
    sdfg(X=got, M=m)
    assert np.allclose(got, ref)


def test_lower_triangle_with_offset_window_matches_oracle():
    sdfg, node = make_symm_sdfg("sym_lower", ["M", "M"], "1", "M", col_offset=2, col_hi="M", source_upper=False)
    state = list(sdfg.states())[0]
    nsdfg = ExpandSymmetrizePure.expansion(node, state, sdfg)
    assert set(nsdfg.symbols) == {"M"}
    sdfg.expand_library_nodes()
    sdfg.validate()
    m = 7
    rng = np.random.default_rng(2)
    got = rng.standard_normal((m, m))
    want = got.copy()
    for i in range(1, m):
        for j in range(i + 2, m):
            want[i, j] = want[j, i]
    sdfg(X=got, M=m)
    assert np.allclose(got, want)


def test_single_element_is_a_noop():
    sdfg, node = make_symm_sdfg("sym_m1", ["M", "M"], "0", "M", col_offset=1, col_hi="M")
    assert set(ExpandSymmetrizePure.expansion(node, list(sdfg.states())[0], sdfg).symbols) == {"M"}
    sdfg.expand_library_nodes()
    sdfg.validate()
    got = np.random.default_rng(3).standard_normal((1, 1))
    want = got.copy()
    sdfg(X=got, M=1)
    assert np.array_equal(got, want)


def test_scope_bound_name_gets_scope_dtype_not_global():
    sdfg = dace.SDFG("sym_scoped")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("T", dace.int64)
    sdfg.add_array("X", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    outer, outer_mx = state.add_map("outer", {"t": "0:T"})
    node = Symmetrize("sym", row_lo="0", row_hi="t", col_offset=1, col_hi="M", source_upper=True)
    state.add_node(node)
    state.add_edge(state.add_read("X"), None, outer, "IN_X", Memlet("X[0:M, 0:M]"))
    outer.add_in_connector("IN_X")
    outer.add_out_connector("OUT_X")
    outer_mx.add_in_connector("IN_X")
    outer_mx.add_out_connector("OUT_X")
    state.add_edge(outer, "OUT_X", node, "_in", Memlet("X[0:M, 0:M]"))
    state.add_edge(node, "_out", outer_mx, "IN_X", Memlet("X[0:M, 0:M]"))
    state.add_edge(outer_mx, "OUT_X", state.add_write("X"), None, Memlet("X[0:M, 0:M]"))
    sdfg.validate()
    expected = dict(state.symbols_defined_at(node))
    nsdfg = ExpandSymmetrizePure.expansion(node, state, sdfg)
    assert set(nsdfg.symbols) == {"M", "t"}
    assert nsdfg.symbols["M"] == dace.int64
    assert nsdfg.symbols["t"] == expected["t"]
    assert "T" not in nsdfg.symbols
    nsdfg.validate()


def test_constant_bound_is_copied_not_redeclared():
    sdfg = dace.SDFG("sym_const")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_constant("K", 5, dace.data.Scalar(dace.int64))
    sdfg.add_array("X", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    node = Symmetrize("sym", row_lo="0", row_hi="K", col_offset=1, col_hi="M", source_upper=True)
    state.add_node(node)
    state.add_edge(state.add_read("X"), None, node, "_in", Memlet("X[0:M, 0:M]"))
    state.add_edge(node, "_out", state.add_write("X"), None, Memlet("X[0:M, 0:M]"))
    sdfg.validate()
    nsdfg = ExpandSymmetrizePure.expansion(node, state, sdfg)
    assert "K" not in nsdfg.symbols
    assert nsdfg.constants_prop["K"] == sdfg.constants_prop["K"]
    nsdfg.validate()


def test_missing_provenance_still_warns():
    sdfg, node = make_symm_sdfg("sym_missing", ["M", "M"], "0", "M", col_offset=1, col_hi="M")
    sdfg.remove_symbol("M")
    state = list(sdfg.states())[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ExpandSymmetrizePure.expansion(node, state, sdfg)
    assert len(caught) == 1
    assert "_in" in str(caught[0].message) and "not declared" in str(caught[0].message)


def test_expansion_is_idempotent():
    sdfg, node = make_symm_sdfg("sym_idem", ["M", "M"], "0", "M", col_offset=1, col_hi="M")
    state = list(sdfg.states())[0]
    first = ExpandSymmetrizePure.expansion(node, state, sdfg)
    second = ExpandSymmetrizePure.expansion(node, state, sdfg)
    first.validate()
    second.validate()
    assert set(first.symbols) == set(second.symbols) == {"M"}


def test_upper_triangle_matches_oracle_in_place():
    sdfg, _ = make_symm_sdfg("sym_oracle", ["M", "M"], "0", "M", col_offset=1, col_hi="M", source_upper=True)
    sdfg.expand_library_nodes()
    sdfg.validate()
    m = 8
    rng = np.random.default_rng(0)
    got = rng.standard_normal((m, m))
    want = mirror_oracle(got, True, 0, 1)
    sdfg(X=got, M=m)
    assert np.allclose(got, want)
    assert np.allclose(got, got.T)
    assert np.allclose(np.diag(got), np.diag(want))


if __name__ == "__main__":
    test_pure_expansion_declares_parent_symbol_with_parent_dtype()
    test_bounding_box_expansion_declares_symbols_too()
    test_lower_triangle_with_offset_window_matches_oracle()
    test_single_element_is_a_noop()
    test_scope_bound_name_gets_scope_dtype_not_global()
    test_constant_bound_is_copied_not_redeclared()
    test_missing_provenance_still_warns()
    test_expansion_is_idempotent()
    test_upper_triangle_matches_oracle_in_place()
