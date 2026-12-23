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

M = dace.symbol("M", dace.int64)
N = dace.symbol("N", dace.int64)
P = dace.symbol("P", dace.int64, positive=True)


@dace.program
def sum_of_ordered_symbols(A: dace.int64[1]):
    A[0] = M + P


def ordered_symbols_program() -> dace.SDFG:
    """``A[0] = M + P`` under ``0 < P`` and ``M <= P``."""
    sdfg = sum_of_ordered_symbols.to_sdfg()
    sdfg.add_symbol_relation(M <= P)
    return sdfg


def test_a_broken_declared_fact_raises_on_initialize_and_on_every_call():
    compiled = ordered_symbols_program().compile()
    A = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError, match=r"M <= P.*M=9.*P=8"):
        compiled.initialize(A=A, M=9, P=8)
    compiled(A=A, M=5, P=8)
    assert A[0] == 13
    for _ in range(2):
        with pytest.raises(ValueError, match=r"M <= P.*M=9.*P=8"):
            compiled(A=A, M=9, P=8)
    with pytest.raises(ValueError, match="0 < P"):
        compiled(A=A, M=-1, P=0)


def test_the_exported_init_refuses_values_that_break_a_fact():
    sdfg = ordered_symbols_program()
    compiled = sdfg.compile()
    init = compiled._lib.get_symbol(f"__dace_init_{sdfg.name}", restype=ctypes.c_void_p)
    assert init(ctypes.c_longlong(9), ctypes.c_longlong(8)) is None


def test_comparisons_of_symbols_and_constants_are_facts_checked_on_entry():
    A, B, X = (dace.symbol(name, dace.int64) for name in ("A", "B", "X"))

    @dace.program
    def comparison_facts(out: dace.int64[1]):
        out[0] = A + B + X

    sdfg = comparison_facts.to_sdfg()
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
    compiled = ordered_symbols_program().compile()
    values = {"M": 9, "P": 8}
    initargs = tuple(ctypes.c_int64(values[name]) for name in compiled._initarg_names)
    with pytest.raises(ValueError, match=r"M=9.*P=8"):
        compiled.fast_call((), initargs)


def test_constants_are_substituted_before_declared_facts_are_filtered():
    """``K <= N`` with ``N`` specialized to 5 is checked on entry; an unreadable fact is still refused."""
    k, z = dace.symbol("K", dace.int64), dace.symbol("Z", dace.int64)

    @dace.program
    def declared_constant_check(A: dace.float64[1]):
        A[0] = N + k

    sdfg = declared_constant_check.to_sdfg()
    sdfg.add_symbol(z)
    sdfg.add_symbol_relation(k <= N)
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
    """Reproducer: C++ converts ``-1`` to unsigned in ``S < U``, so the entry check refused a valid call."""
    S, U = dace.symbol("S", dace.int32), dace.symbol("U", dace.uint32)

    @dace.program
    def mixed_sign_fact(A: dace.int64[1]):
        A[0] = S + U

    sdfg = mixed_sign_fact.to_sdfg()
    sdfg.add_symbol_relation(S < U)
    compiled = sdfg.compile()
    A = np.zeros(1, dtype=np.int64)
    compiled(A=A, S=-1, U=5)
    assert A[0] == 4
    with pytest.raises(ValueError, match="S < U"):
        compiled(A=A, S=5, U=5)


if __name__ == "__main__":
    test_a_broken_declared_fact_raises_on_initialize_and_on_every_call()
    test_comparisons_of_symbols_and_constants_are_facts_checked_on_entry()
    test_the_exported_init_refuses_values_that_break_a_fact()
    test_fast_call_names_the_values_of_a_broken_fact()
    test_constants_are_substituted_before_declared_facts_are_filtered()
    test_a_nested_fact_that_may_not_run_is_not_checked_on_entry("conditional")
    test_a_nested_fact_that_may_not_run_is_not_checked_on_entry("loop")
    test_a_fact_between_a_signed_and_an_unsigned_symbol_accepts_negative_values()
