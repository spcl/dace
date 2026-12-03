# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The readable generator keeps a reassigned scalar as one mutable variable, without SSA versions."""

import re

import numpy as np

import dace
from dace import dtypes
from tests.codegen.readable.common import assert_bit_exact, code_for


def reassign_scalar_sdfg(name):
    """State-scope value scalar ``s`` reassigned three times -- one mutable variable, three writes."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True, storage=dtypes.StorageType.Register)
    state = sdfg.add_state("main")
    a = state.add_read("A")
    prev = state.add_access("s")
    t1 = state.add_tasklet("t1", {"inp"}, {"o"}, "o = inp + 1.0")
    state.add_edge(a, None, t1, "inp", dace.Memlet("A[0]"))
    state.add_edge(t1, "o", prev, None, dace.Memlet("s[0]"))
    for k in (2, 3):
        nxt = state.add_access("s")
        t = state.add_tasklet(f"t{k}", {"inp"}, {"o"}, f"o = inp + {float(k)}")
        state.add_edge(prev, None, t, "inp", dace.Memlet("s[0]"))
        state.add_edge(t, "o", nxt, None, dace.Memlet("s[0]"))
        prev = nxt
    w = state.add_write("out")
    t_out = state.add_tasklet("t4", {"inp"}, {"o"}, "o = inp")
    state.add_edge(prev, None, t_out, "inp", dace.Memlet("s[0]"))
    state.add_edge(t_out, "o", w, None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


def assignment_targets(code):
    """Every target of a write to ``s`` (a versioned ``s_0`` included), declared or not."""
    targets = []
    for raw in code.splitlines():
        line = raw.split("////")[0].strip()
        match = re.match(r"(?:(?:const\s+)?\w+\s+)?(s(?:_\d+)?)\s*=\s*\(", line)
        if match:
            targets.append(match.group(1))
    return targets


def test_reassigned_scalar_stays_one_variable():
    code = code_for(reassign_scalar_sdfg, "nofission")
    assert assignment_targets(code) == ["s", "s", "s"], code
    assert "const double s" not in code and code.count("double s;") == 1, code
    experimental = assert_bit_exact(reassign_scalar_sdfg, "nofission_run", dict(A=np.array([2.0]), out=np.zeros(1)))[1]
    assert np.array_equal(experimental["out"], [8.0])


if __name__ == "__main__":
    test_reassigned_scalar_stays_one_variable()
