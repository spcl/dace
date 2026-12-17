# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import ctypes

import numpy as np
import pytest

import dace
from dace import symbolic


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


def test_conditional_nested_declared_fact_is_not_hoisted_to_entry():
    from dace.sdfg.symbol_repo import program_assumptions
    from dace.transformation.interstate import InlineSDFG

    inner = dace.SDFG("cond_declared_inner")
    inner.add_symbol("k", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    inner.add_array("A", [1], dace.int64)
    istate = inner.add_state(is_start_block=True)
    itask = istate.add_tasklet("set", {}, {"out"}, "out = k")
    istate.add_edge(itask, "out", istate.add_write("A"), None, dace.Memlet("A[0]"))

    outer = dace.SDFG("cond_declared_outer")
    outer.add_symbol("k", dace.int64)
    outer.add_array("A", [1], dace.int64)
    cond = dace.sdfg.state.ConditionalBlock("guard", sdfg=outer)
    body = dace.sdfg.state.ControlFlowRegion("then", sdfg=outer)
    bstate = body.add_state(is_start_block=True)
    nsdfg = bstate.add_nested_sdfg(inner, set(), {"A"}, symbol_mapping={"k": "k"})
    bstate.add_edge(nsdfg, "A", bstate.add_write("A"), None, dace.Memlet("A[0]"))
    cond.add_branch(dace.properties.CodeBlock("k > 0"), body)
    outer.add_node(cond, is_start_block=True)

    assert program_assumptions(outer) == []
    InlineSDFG().apply_to(outer, nested_sdfg=nsdfg, validate=False)
    assert program_assumptions(outer) == []

    compiled = outer.compile()
    A = np.array([7], dtype=np.int64)
    compiled(A=A, k=-1)
    assert A[0] == 7
    compiled(A=A, k=5)
    assert A[0] == 5


if __name__ == "__main__":
    test_a_broken_declared_fact_raises_on_initialize_and_on_every_call()
    test_fast_call_names_the_values_of_a_broken_fact()
    test_conditional_nested_declared_fact_is_not_hoisted_to_entry()
