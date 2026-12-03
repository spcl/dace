# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The readable CPU generator declares a ``LoopRegion`` counter in the for-init clause when nothing outside the loop
reads it, and hoisted otherwise. The legacy generator always hoists it."""

import numpy as np
import pytest

import dace
from tests.codegen.readable.common import EXPERIMENTAL, LEGACY, assert_bit_exact, code_for

N = dace.symbol("N")


@dace.program
def accumulate(A: dace.float64[N, 8], B: dace.float64[N]):
    for i in dace.map[0:N]:
        s = 0.0
        for k in range(8):
            s = s + A[i, k]
        B[i] = s


def accumulate_sdfg(name: str) -> dace.SDFG:
    sdfg = accumulate.to_sdfg(simplify=True)
    sdfg.name = name
    return sdfg


@pytest.mark.parametrize("implementation, hoisted", [(EXPERIMENTAL, False), (LEGACY, True)])
def test_loop_counter_declaration(implementation, hoisted):
    code = code_for(accumulate_sdfg, f"loop_counter_{implementation}", implementation)
    assert ("int k;" in code) == hoisted and ("for (int k = 0;" in code) != hoisted, code


def test_counter_used_after_loop_stays_hoisted():
    """A counter read after its loop stays hoisted."""
    sdfg = dace.SDFG("after_loop")
    sdfg.add_array("out", [1], dace.float64)
    loop = dace.sdfg.state.LoopRegion("lp", "j < 5", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    after = sdfg.add_state_after(loop, "after")
    tasklet = after.add_tasklet("use", {}, {"o"}, "o = j")
    after.add_edge(tasklet, "o", after.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    code = code_for(lambda name: sdfg, "after_loop")
    assert "j;" in code, code
    assert "for (int64_t j = 0;" not in code and "for (long long j = 0;" not in code, code


def test_accumulator_matches_legacy():
    A = np.random.default_rng(0).random((4, 8))
    experimental = assert_bit_exact(accumulate_sdfg, "loop_counter_run", dict(A=A, B=np.zeros(4), N=4))[1]
    assert np.allclose(experimental["B"], A.sum(axis=1))


if __name__ == "__main__":
    test_loop_counter_declaration(EXPERIMENTAL, False)
    test_loop_counter_declaration(LEGACY, True)
    test_counter_used_after_loop_stays_hoisted()
    test_accumulator_matches_legacy()
