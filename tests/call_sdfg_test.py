# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest

import dace

sdfg = dace.SDFG("internal")
sdfg.add_array("inp", [2], dace.float32)
state = sdfg.add_state()
t = state.add_tasklet("p", {"i"}, set(), 'printf("hello world %f\\n", i)')
r = state.add_read("inp")
state.add_edge(r, None, t, "i", dace.Memlet.simple("inp", "1"))


@dace.program
def caller(A: dace.float32[4]):
    sdfg(inp=A[1:3])


def test():
    A = np.random.rand(4).astype(np.float32)
    caller(A)
    print("Should print", A[2])


def test_missing_size_is_inferred():
    """An SDFG uses the size of an array that the caller does not give, but that is known from the array."""
    N = dace.symbol("N")
    M = dace.symbol("M")
    sdfg = dace.SDFG("missing_size_is_inferred")
    sdfg.add_array("A", [N, 2 * M + 1], dace.int64)
    sdfg.add_array("result", [2], dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("sizes", {}, {"first", "second"}, "first = N\nsecond = M")
    access = state.add_access("result")
    state.add_edge(tasklet, "first", access, None, dace.Memlet("result[0]"))
    state.add_edge(tasklet, "second", access, None, dace.Memlet("result[1]"))
    compiled = sdfg.compile()
    for given in ({}, {"M": 3}, {"N": 5, "M": 3}):
        result = np.zeros(2, np.int64)
        compiled(A=np.zeros((5, 7), np.int64), result=result, **given)
        assert result.tolist() == [5, 3]


def test_missing_symbol_is_an_error():
    """A symbol that is not the size of an array cannot be inferred."""
    sdfg = dace.SDFG("missing_symbol_is_an_error")
    sdfg.add_symbol("value", dace.int64)
    sdfg.add_array("result", [dace.symbol("N")], dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = value + N")
    state.add_edge(tasklet, "out", state.add_access("result"), None, dace.Memlet("result[0]"))
    with pytest.raises(KeyError, match='Missing program argument "value"'):
        sdfg(result=np.zeros(2, np.int64))


if __name__ == "__main__":
    test_missing_size_is_inferred()
    test_missing_symbol_is_an_error()
    test()
