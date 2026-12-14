# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Narrowing helpers of :mod:`dace.sdfg.narrowing` return the narrowed object or raise ``TypeError``."""

import pytest
import sympy

import dace
from dace import dtypes, subsets, symbolic
from dace.sdfg import narrowing as nw
from dace.sdfg.state import LoopRegion

N = symbolic.symbol("N")


def test_as_expr_accepts_numbers_strings_and_symexpr():
    assert nw.as_expr(3) == 3
    assert nw.as_expr("N + 1") == N + 1
    assert nw.as_expr(symbolic.SymExpr(N * 2)) == N * 2


def test_as_expr_rejects_a_relational_but_as_basic_keeps_it():
    with pytest.raises(TypeError):
        nw.as_expr(N < 4)
    assert nw.as_basic(N < 4) == (N < 4)


def test_simplified_collapses_the_expression():
    assert nw.simplified("N + N - N") == N


def test_as_range_and_ndrange_exprs():
    rng = subsets.Range([(0, N - 1, 1)])
    assert nw.as_range(rng) is rng
    assert nw.ndrange_exprs(rng) == [(0, N - 1, 1)]
    with pytest.raises(TypeError):
        nw.as_range(None)


def test_node_and_block_narrowing():
    sdfg = dace.SDFG("narrowing_nodes")
    state = sdfg.add_state()
    sdfg.add_array("A", [4], dace.float64)
    access = state.add_read("A")
    entry, _ = state.add_map("m", {"i": "0:4"})
    loop = LoopRegion("loop")
    sdfg.add_node(loop)
    assert nw.as_access(access) is access
    assert nw.as_map_entry(entry) is entry
    assert nw.as_state(state) is state
    assert nw.as_loop(loop) is loop
    for fn, wrong in ((nw.as_access, entry), (nw.as_map_entry, access), (nw.as_loop, state)):
        with pytest.raises(TypeError):
            fn(wrong)
    with pytest.raises(TypeError):
        nw.as_state(loop)
    with pytest.raises(TypeError):
        nw.as_map_entry(None)


def test_as_typeclass():
    assert nw.as_typeclass(dace.float32) is dace.float32
    with pytest.raises(TypeError):
        nw.as_typeclass("float32")
    assert isinstance(nw.as_typeclass(dtypes.typeclass(int)), dtypes.typeclass)


def test_free_symbols_and_names():
    expr = N * symbolic.symbol("M") + 1
    assert {str(s) for s in nw.free_symbols(expr)} == {"N", "M"}
    assert nw.free_symbol_names(expr) == {"N", "M"}
    assert nw.free_symbol_names(symbolic.SymExpr(N + 1)) == {"N"}
    assert nw.free_symbol_names(5) == set()
    with pytest.raises(TypeError):
        nw.free_symbols(sympy.Indexed(sympy.IndexedBase("a"), 1))


def test_coeff_of():
    assert nw.coeff_of(3 * N + 2, N) == 3
    assert nw.coeff_of(3 * N**2, N, 2) == 3
    assert nw.coeff_of(3 * N, N, 2) == 0


def test_config_helpers():
    assert nw.config_str("compiler", "build_type") == dace.Config.get("compiler", "build_type")
    assert nw.config_int("compiler", "cuda", "max_concurrent_streams") == dace.Config.get(
        "compiler", "cuda", "max_concurrent_streams"
    )
    with pytest.raises(TypeError):
        nw.config_int("debugprint")
    with pytest.raises(TypeError):
        nw.config_int("compiler", "build_type")
    with pytest.raises(TypeError):
        nw.config_str("debugprint")


if __name__ == "__main__":
    test_as_expr_accepts_numbers_strings_and_symexpr()
    test_as_expr_rejects_a_relational_but_as_basic_keeps_it()
    test_simplified_collapses_the_expression()
    test_as_range_and_ndrange_exprs()
    test_node_and_block_narrowing()
    test_as_typeclass()
    test_free_symbols_and_names()
    test_coeff_of()
    test_config_helpers()
