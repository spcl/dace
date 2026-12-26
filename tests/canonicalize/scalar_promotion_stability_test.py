# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A non-structural scalar (a count) stays a scalar across promotion and canonicalization rounds, and a structural one
(an index) stays a symbol: promotion and demotion ask one predicate."""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import (
    DemoteNonStructuralSymbols,
    structural_scalars,
)
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.scalar_to_symbol import ScalarToSymbolPromotion

N = dace.symbol("N", dace.int64, positive=True)


def loop_counter_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("loop_counter")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("C", [1], dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"k": "0"}))
    body = loop.add_state("body", is_start_block=True)
    tail = loop.add_state_after(body, "tail")
    loop.edges_between(body, tail)[0].data.assignments["k"] = "k + 1"
    end = sdfg.add_state("end")
    sdfg.add_edge(loop, end, dace.InterstateEdge())
    store = end.add_tasklet("store", {}, {"o"}, "o = k")
    end.add_edge(store, "o", end.add_write("C"), None, dace.Memlet("C[0]"))
    return sdfg


def test_loop_carried_scalar_is_not_promoted_back():
    sdfg = loop_counter_sdfg()
    sdfg.validate()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "k" in sdfg.arrays and "k" not in sdfg.symbols

    promote = ScalarToSymbolPromotion()
    promote.transients_only = False
    promote.structural_only = True
    assert promote.apply_pass(sdfg, {}) is None
    assert "k" in sdfg.arrays and "k" not in sdfg.symbols
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None
    sdfg.validate()

    C = np.zeros(1, dtype=np.int64)
    sdfg(A=np.zeros(5), C=C, N=5)
    assert C[0] == 5


@dace.program
def compact_above_half(A: dace.float64[N], B: dace.float64[N], C: dace.int64[1]):
    j = 0
    for i in range(N):
        if A[i] > 0.5:
            B[j] = A[i]
            j = j + 1
    C[0] = j


def test_an_index_counter_is_structural_and_stays_a_symbol():
    sdfg = compact_above_half.to_sdfg(simplify=False)
    scalars = {name for name, desc in sdfg.arrays.items() if isinstance(desc, dace.data.Scalar)}
    assert "j" in structural_scalars(sdfg, scalars)
    canonicalize(sdfg, validate=True)
    assert "j" not in sdfg.arrays
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None

    A = np.array([0.1, 0.9, 0.2, 0.8, 0.3], dtype=np.float64)
    B, C = np.zeros(5), np.zeros(1, dtype=np.int64)
    sdfg(A=A, B=B, C=C, N=5)
    assert C[0] == 2 and np.allclose(B[:2], [0.9, 0.8])


def test_assigned_once_scalar_still_promotes():
    sdfg = dace.SDFG("assigned_once")
    sdfg.add_scalar("j", dace.int64, transient=True)
    sdfg.add_array("A", [1], dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    assign = first.add_tasklet("assign", {}, {"o"}, "o = 3")
    first.add_edge(assign, "o", first.add_write("j"), None, dace.Memlet("j[0]"))
    second = sdfg.add_state_after(first, "second")
    read = second.add_tasklet("read", {"i"}, {"o"}, "o = i + 1")
    second.add_edge(second.add_read("j"), None, read, "i", dace.Memlet("j[0]"))
    second.add_edge(read, "o", second.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.validate()

    assert ScalarToSymbolPromotion().apply_pass(sdfg, {}) == {"j"}
    assert "j" in sdfg.symbols and "j" not in sdfg.arrays

    A = np.zeros(1, dtype=np.int64)
    sdfg(A=A)
    assert A[0] == 4


@dace.program
def count_above_half(A: dace.float64[N], C: dace.int64[1]):
    k = 0
    for i in range(N):
        if A[i] > 0.5:
            k = k + 1
    C[0] = k


def test_canonicalize_rounds_keep_the_counter_scalar():
    sdfg = count_above_half.to_sdfg(simplify=False)
    for _ in range(2):
        canonicalize(sdfg, validate=True)
        assert "k" in sdfg.arrays and "k" not in sdfg.symbols

    A = np.array([0.1, 0.9, 0.2, 0.8, 0.3], dtype=np.float64)
    C = np.zeros(1, dtype=np.int64)
    sdfg(A=A, C=C, N=5)
    assert C[0] == 2


def offset_store_sdfg(name: str, definition: str, offset: str) -> dace.SDFG:
    """``k = <definition>`` in a state, then ``B[j] = 1`` with ``j = <offset>`` bound on the edge."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("j", dace.int64)
    sdfg.add_symbol("m", dace.int64)
    sdfg.add_array("A", [1], dace.int64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_scalar("k", dace.int64, transient=True)
    load = sdfg.add_state("load", is_start_block=True)
    reads = "inp" in definition
    define = load.add_tasklet("define", {"inp"} if reads else {}, {"o"}, f"o = {definition}")
    if reads:
        load.add_edge(load.add_read("A"), None, define, "inp", dace.Memlet("A[0]"))
    load.add_edge(define, "o", load.add_write("k"), None, dace.Memlet("k[0]"))
    store = sdfg.add_state("store")
    sdfg.add_edge(load, store, dace.InterstateEdge(assignments={"j": offset}))
    one = store.add_tasklet("one", {}, {"o"}, "o = 1.0")
    store.add_edge(one, "o", store.add_write("B"), None, dace.Memlet("B[j]"))
    sdfg.validate()
    return sdfg


def promoted(sdfg: dace.SDFG) -> set[str]:
    promote = ScalarToSymbolPromotion()
    promote.structural_only = True
    return promote.apply_pass(sdfg, {}) or set()


def test_a_loaded_scalar_an_index_is_computed_from_stays_data():
    sdfg = offset_store_sdfg("loaded_offset", "inp", "k + 1")
    assert promoted(sdfg) == set()
    B = np.zeros(8)
    sdfg(A=np.array([4], dtype=np.int64), B=B, m=0)
    assert np.flatnonzero(B).tolist() == [5]


def test_a_scalar_an_index_is_a_copy_of_is_the_index():
    sdfg = offset_store_sdfg("copied_index", "inp", "k")
    assert promoted(sdfg) == {"k"}
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None
    B = np.zeros(8)
    sdfg(A=np.array([4], dtype=np.int64), B=B, m=0)
    assert np.flatnonzero(B).tolist() == [4]


def test_an_intermediate_symbols_alone_compute_is_promoted():
    sdfg = offset_store_sdfg("symbolic_offset", "m * 2", "k + 1")
    assert promoted(sdfg) == {"k"}
    B = np.zeros(8)
    sdfg(A=np.zeros(1, dtype=np.int64), B=B, m=3)
    assert np.flatnonzero(B).tolist() == [7]


def test_a_nested_scalar_is_judged_by_its_own_sdfg():
    """The parent's ``k`` is symbolic, the nested SDFG's ``k`` is loaded: only the parent's is promoted."""
    sdfg = offset_store_sdfg("outer_k", "m * 2", "k + 1")
    inner = offset_store_sdfg("inner_k", "inp", "k + 1")
    call = sdfg.add_state_after(sdfg.sink_nodes()[0], "call")
    node = call.add_nested_sdfg(inner, {"A"}, {"B"}, {"m": "m"})
    call.add_edge(call.add_read("A"), None, node, "A", dace.Memlet("A[0]"))
    call.add_edge(node, "B", call.add_write("B"), None, dace.Memlet("B[0:8]"))
    sdfg.validate()
    assert structural_scalars(sdfg, {"k"}) == {"k"}
    assert structural_scalars(inner, {"k"}) == set()
    assert promoted(sdfg) == {"k"}
    assert "k" in inner.arrays and "k" not in inner.symbols
    B = np.zeros(8)
    sdfg(A=np.array([4], dtype=np.int64), B=B, m=3)
    assert np.flatnonzero(B).tolist() == [5, 7]


if __name__ == "__main__":
    test_loop_carried_scalar_is_not_promoted_back()
    test_an_index_counter_is_structural_and_stays_a_symbol()
    test_assigned_once_scalar_still_promotes()
    test_canonicalize_rounds_keep_the_counter_scalar()
    test_a_loaded_scalar_an_index_is_computed_from_stays_data()
    test_a_scalar_an_index_is_a_copy_of_is_the_index()
    test_an_intermediate_symbols_alone_compute_is_promoted()
    test_a_nested_scalar_is_judged_by_its_own_sdfg()
