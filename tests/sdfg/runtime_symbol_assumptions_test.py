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


if __name__ == "__main__":
    test_a_broken_declared_fact_raises_on_initialize_and_on_every_call()
    test_fast_call_names_the_values_of_a_broken_fact()
