# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import ctypes

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.sdfg.symbol_repo import assumption_check, program_assumptions
from dace.transformation.interstate import InlineSDFG


def test_a_broken_declared_fact_raises_on_initialize_and_on_every_call():
    sdfg = dace.SDFG("declared_entry_checks")
    for name in ("M", "N", "used"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = used + M + N")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LE, symbolic.symbol("M"), symbolic.symbol("N")))
    compiled = sdfg.compile()

    with pytest.raises(ValueError, match=r"M <= N.*M=9.*N=8"):
        compiled.initialize(A=np.zeros(1, dtype=np.int64), used=1, M=9, N=8)

    A = np.zeros(1, dtype=np.int64)
    compiled(A=A, used=1, M=5, N=8)
    assert A[0] == 14
    for used in (2, 3):
        with pytest.raises(ValueError, match=r"M <= N.*M=9.*N=8"):
            compiled(A=A, used=used, M=9, N=8)


def test_comparisons_of_symbols_and_constants_are_facts_checked_on_entry():
    A, B, X = (symbolic.symbol(name, dace.int64) for name in ("A", "B", "X"))
    sdfg = dace.SDFG("comparison_facts")
    for symbol in (A, B, X):
        sdfg.add_symbol(symbol)
    sdfg.add_array("out", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = A + B + X")
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    for fact in (A > B, A > 2, A < X):
        sdfg.add_symbol_relation(fact)
    sdfg = dace.SDFG.from_json(sdfg.to_json())
    assert symbolic.holds(symbolic.as_relation(X > B + 1), sdfg.facts())

    compiled = sdfg.compile()
    out = np.zeros(1, dtype=np.int64)
    compiled(out=out, A=4, B=3, X=5)
    assert out[0] == 12
    for broken, values in (("B < A", (4, 4, 5)), ("2 < A", (2, 1, 5)), ("A < X", (4, 3, 4))):
        with pytest.raises(ValueError, match=broken):
            compiled(out=out, **dict(zip("ABX", values)))


def test_fast_call_names_the_values_of_a_broken_fact():
    sdfg = dace.SDFG("declared_entry_checks_fast_call")
    for name in ("M", "N"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = M + N")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LE, symbolic.symbol("M"), symbolic.symbol("N")))
    compiled = sdfg.compile()
    values = {"M": 9, "N": 8}
    initargs = tuple(ctypes.c_int64(values[name]) for name in compiled._initarg_names)
    with pytest.raises(ValueError, match=r"M=9.*N=8"):
        compiled.fast_call((), initargs)


def test_constants_are_substituted_before_declared_facts_are_filtered():
    """``K <= N`` with ``N`` specialized to 5 is checked on entry; an unreadable fact is still refused."""
    sdfg = dace.SDFG("declared_constant_check")
    for name in ("N", "K", "Z"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = N + K")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[0]"))
    k, n, z = (symbolic.symbol(name) for name in ("K", "N", "Z"))
    sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LE, k, n))
    sdfg.add_constant("N", 5)
    substituted = symbolic.Relation(symbolic.RelationKind.LE, k, symbolic.pystr_to_symbolic("5"))
    assert program_assumptions(sdfg) == [substituted]

    compiled = sdfg.compile()
    A = np.zeros(1, dtype=np.float64)
    with pytest.raises(ValueError, match=r"K <= 5.*K=10"):
        compiled(A=A, K=10)
    compiled(A=A, K=3)
    assert A[0] == 8

    # A relation still naming a symbol outside the signature stays out of the checks and is refused loudly.
    unreadable = symbolic.Relation(symbolic.RelationKind.LE, k, z)
    sdfg.add_symbol_relation(unreadable)
    assert program_assumptions(sdfg) == [substituted]
    with pytest.raises(ValueError, match=r"names \['Z'\].*does not take"):
        assumption_check(sdfg.name, "long long K", [substituted, unreadable], {"K": dace.int64})


@pytest.mark.parametrize("guard", ["conditional", "loop"])
def test_a_nested_fact_that_may_not_run_is_not_checked_on_entry(guard: str):
    """A nested SDFG under a branch or a loop may not run, so its declared ``0 < k`` is no entry check, before and
    after inlining."""
    inner = dace.SDFG(f"guarded_fact_inner_{guard}")
    inner.add_symbol("k", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    inner.add_array("A", [1], dace.int64)
    inner_state = inner.add_state(is_start_block=True)
    tasklet = inner_state.add_tasklet("set", {}, {"out"}, "out = k")
    inner_state.add_edge(tasklet, "out", inner_state.add_write("A"), None, dace.Memlet("A[0]"))

    outer = dace.SDFG(f"guarded_fact_outer_{guard}")
    outer.add_symbol("k", dace.int64)
    outer.add_symbol("n", dace.int64)
    outer.add_array("A", [1], dace.int64)
    if guard == "conditional":
        block = ConditionalBlock("guard", sdfg=outer)
        body = ControlFlowRegion("then", sdfg=outer)
        block.add_branch(CodeBlock("n > 0"), body)
    else:
        block = body = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1", sdfg=outer)
    outer.add_node(block, is_start_block=True)
    body_state = body.add_state(is_start_block=True)
    nested = body_state.add_nested_sdfg(inner, set(), {"A"}, symbol_mapping={"k": "k"})
    body_state.add_edge(nested, "A", body_state.add_write("A"), None, dace.Memlet("A[0]"))

    assert program_assumptions(outer) == []
    InlineSDFG().apply_to(outer, nested_sdfg=nested, validate=False)
    assert program_assumptions(outer) == []

    compiled = outer.compile()
    A = np.array([7], dtype=np.int64)
    compiled(A=A, k=-1, n=0)
    assert A[0] == 7
    compiled(A=A, k=5, n=1)
    assert A[0] == 5


def test_a_fact_between_a_signed_and_an_unsigned_symbol_accepts_negative_values():
    """Reproducer: C++ converts ``-1`` to unsigned in ``M < N``, so the entry check refused a valid call."""
    sdfg = dace.SDFG("mixed_sign_fact")
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_symbol("N", dace.uint32)
    sdfg.add_symbol_relation("M < N")
    sdfg.add_array("A", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = N + M")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[0]"))
    A = np.zeros(1, dtype=np.int64)
    compiled = sdfg.compile()
    compiled(A=A, M=-1, N=5)
    assert A[0] == 4
    with pytest.raises(ValueError, match="M < N"):
        compiled(A=A, M=5, N=5)


if __name__ == "__main__":
    test_a_broken_declared_fact_raises_on_initialize_and_on_every_call()
    test_comparisons_of_symbols_and_constants_are_facts_checked_on_entry()
    test_fast_call_names_the_values_of_a_broken_fact()
    test_constants_are_substituted_before_declared_facts_are_filtered()
    test_a_nested_fact_that_may_not_run_is_not_checked_on_entry("conditional")
    test_a_nested_fact_that_may_not_run_is_not_checked_on_entry("loop")
    test_a_fact_between_a_signed_and_an_unsigned_symbol_accepts_negative_values()
