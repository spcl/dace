# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for G4 -- tile-dependent symbol classifier.

Covers:

* ``is_tile_dependent`` direct check (symbol is itself a tile iter-var).
* ``is_tile_dependent`` one-hop transitive (sym <- i + 3 -> tile-dependent).
* ``is_tile_dependent`` two-hop transitive (sym2 <- syma + 1, sym <- i -> tile-dep).
* ``is_tile_dependent`` outer-scope (sym <- N + 1 -> not tile-dependent).
* End-to-end classifier integration: ``a[2*syma + 1]`` with ``sym`` tile-dep
  classifies as GATHER instead of CONSTANT/AFFINE.
"""

import dace
from dace.subsets import Range
from dace.transformation.passes.vectorization.utils.tile_access import (
    PerDimKind,
    classify_tile_access,
    is_tile_dependent,
)


def _build_body_with_assign(symbol_name: str, rhs: str, arrays=()) -> dace.SDFG:
    """Build a body NSDFG with one interstate edge assigning ``rhs`` to
    ``symbol_name`` (so ``is_tile_dependent`` has something to walk).
    ``arrays`` names any data arrays the RHS reads (e.g. a data-dependent
    ``syma <- arr[i]``)."""
    sdfg = dace.SDFG("body_build_body_with_assign")
    sdfg.add_symbol(symbol_name, dace.int64)
    for a in arrays:
        sdfg.add_array(a, [16], dace.int64)
    s0 = sdfg.add_state("entry", is_start_block=True)
    s1 = sdfg.add_state("after")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={symbol_name: rhs}))
    return sdfg


def test_direct_iter_var_is_tile_dependent():
    """A tile iter-var is trivially tile-dependent (no interstate walk needed)."""
    assert is_tile_dependent("i", {"i", "j"}, inner_sdfg=None) is True


def test_outer_scope_symbol_is_not_tile_dependent():
    """A symbol with no interstate definition is outer-scope; not tile-dep."""
    sdfg = dace.SDFG("body_outer_scope_symbol_is_not_tile_dependent")
    sdfg.add_state("s")
    assert is_tile_dependent("N", {"i"}, inner_sdfg=sdfg) is False


def test_one_hop_transitive_is_tile_dependent():
    """``sym <- i + 3`` makes ``sym`` tile-dependent."""
    sdfg = _build_body_with_assign("syma", "i + 3")
    assert is_tile_dependent("syma", {"i", "j"}, inner_sdfg=sdfg) is True


def test_two_hop_transitive_is_tile_dependent():
    """``sym2 <- syma + 1`` and ``sym <- j`` makes both transitive tile-deps."""
    sdfg = dace.SDFG("body_two_hop_transitive_is_tile_dependent")
    for s in ("syma", "sym2"):
        sdfg.add_symbol(s, dace.int64)
    s0 = sdfg.add_state("entry", is_start_block=True)
    s1 = sdfg.add_state("mid")
    s2 = sdfg.add_state("after")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"syma": "j"}))
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"sym2": "syma + 1"}))
    assert is_tile_dependent("syma", {"i", "j"}, inner_sdfg=sdfg) is True
    assert is_tile_dependent("sym2", {"i", "j"}, inner_sdfg=sdfg) is True


def test_outer_scope_chain_stays_outer():
    """``sym <- N + 1`` (no tile iter-var anywhere) stays non-tile-dependent."""
    sdfg = _build_body_with_assign("syma", "N + 1")
    sdfg.add_symbol("N", dace.int64)
    assert is_tile_dependent("syma", {"i", "j"}, inner_sdfg=sdfg) is False


def test_classifier_inlines_affine_symbol_to_affine():
    """``a[2*syma + 1]`` with ``syma <- i + 3`` is inlined (resolve_index_expr / symbol
    propagation) to ``2*i + 7`` -> AFFINE strided access, NOT a gather. A symbol that merely
    aliases an affine-of-tile-var is contiguous-with-stride; only a *data-dependent* symbol
    definition forces a gather (see the two tests below)."""
    sdfg = _build_body_with_assign("syma", "i + 3")
    subset = Range([(dace.symbolic.pystr_to_symbolic("2*syma + 1"), dace.symbolic.pystr_to_symbolic("2*syma + 1"), 1)])
    record = classify_tile_access(subset, iter_vars=("i",), inner_sdfg=sdfg)
    assert record.per_dim_kind == (PerDimKind.AFFINE,)


def test_classifier_data_dependent_symbol_forces_gather():
    """``a[2*syma + 1]`` with ``syma <- arr[i]`` (data-dependent: the symbol reads an array)
    classifies as GATHER -- the resolved index contains an array Subscript, so the access is
    non-contiguous and must gather."""
    sdfg = _build_body_with_assign("syma", "arr[i]", arrays=("arr",))
    subset = Range([(dace.symbolic.pystr_to_symbolic("2*syma + 1"), dace.symbolic.pystr_to_symbolic("2*syma + 1"), 1)])
    record = classify_tile_access(subset, iter_vars=("i",), inner_sdfg=sdfg)
    assert record.per_dim_kind == (PerDimKind.GATHER,)


def test_classifier_transitive_data_dependent_symbol_forces_gather():
    """``syma <- sc`` and ``sc <- arr[i]`` -> ``syma`` is *transitively* data-dependent
    (the array read reaches it through a scalar hop) -> GATHER."""
    sdfg = dace.SDFG("body_classifier_transitive_data_dependent_symbol_forces_gather")
    sdfg.add_symbol("syma", dace.int64)
    sdfg.add_scalar("sc", dace.int64, transient=True)
    sdfg.add_array("arr", [16], dace.int64)
    s0 = sdfg.add_state("entry", is_start_block=True)
    s1 = sdfg.add_state("mid")
    s2 = sdfg.add_state("after")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"sc": "arr[i]"}))
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"syma": "sc"}))
    subset = Range([(dace.symbolic.pystr_to_symbolic("2*syma + 1"), dace.symbolic.pystr_to_symbolic("2*syma + 1"), 1)])
    record = classify_tile_access(subset, iter_vars=("i",), inner_sdfg=sdfg)
    assert record.per_dim_kind == (PerDimKind.GATHER,)


def test_classifier_outer_scope_symbol_does_not_force_gather():
    """``a[2*N + 1]`` with ``N`` outer stays CONSTANT (no tile-dep promotion)."""
    sdfg = dace.SDFG("body_classifier_outer_scope_symbol_does_not_force_gather")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_state("s")
    subset = Range([(dace.symbolic.pystr_to_symbolic("2*N + 1"), dace.symbolic.pystr_to_symbolic("2*N + 1"), 1)])
    record = classify_tile_access(subset, iter_vars=("i",), inner_sdfg=sdfg)
    assert record.per_dim_kind == (PerDimKind.CONSTANT,)


def test_tasklet_computed_index_from_gathered_value_is_a_gather() -> None:
    """``k = idx[i] * 2; a[k]``: the index differs per lane, so the read is not CONSTANT."""
    sdfg = dace.SDFG("body_tasklet_computed_index_from_gathered_value_is_a_gather")
    sdfg.add_array("idx", [16], dace.int64)
    sdfg.add_scalar("k", dace.int64, transient=True)
    compute, use = sdfg.add_state("compute", is_start_block=True), sdfg.add_state("use")
    tasklet = compute.add_tasklet("times_two", {"__in1"}, {"__out"}, "__out = __in1 * 2")
    compute.add_edge(compute.add_access("idx"), None, tasklet, "__in1", dace.Memlet("idx[i]"))
    compute.add_edge(tasklet, "__out", compute.add_access("k"), None, dace.Memlet("k[0]"))
    sdfg.add_edge(compute, use, dace.InterstateEdge(assignments={"__sym_k": "k"}))
    subset = Range.from_string("__sym_k")
    record = classify_tile_access(subset, iter_vars=("i",), inner_sdfg=sdfg, state=use)
    assert record.per_dim_kind == (PerDimKind.GATHER,)


if __name__ == "__main__":
    test_direct_iter_var_is_tile_dependent()
    test_outer_scope_symbol_is_not_tile_dependent()
    test_one_hop_transitive_is_tile_dependent()
    test_two_hop_transitive_is_tile_dependent()
    test_outer_scope_chain_stays_outer()
    test_classifier_inlines_affine_symbol_to_affine()
    test_classifier_data_dependent_symbol_forces_gather()
    test_classifier_transitive_data_dependent_symbol_forces_gather()
    test_classifier_outer_scope_symbol_does_not_force_gather()
    test_tasklet_computed_index_from_gathered_value_is_a_gather()
