# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""LiftReductions lifts an index carrier ``idx := i + c`` as it lifts ``idx := i``: NormalizeLoopAndMapOrigin rebases
``range(1, n)`` to ``range(0, n - 1)``, so the position the body records becomes ``i + 1`` and the gather ``a[i + 1]``."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes import ArgReduce
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


@dace.program
def argmax_from_one(a: dace.float64[N], result: dace.float64[1], idx_result: dace.int64[1]):
    index = 0
    maxv = a[0]
    for i in range(1, N):
        if a[i] > maxv:
            index = i
            maxv = a[i]
    result[0] = maxv
    idx_result[0] = index


@dace.program
def abs_argmax_from_one(a: dace.float64[N], result: dace.float64[1], idx_result: dace.int64[1]):
    index = 0
    maxv = abs(a[0])
    for i in range(1, N):
        v = abs(a[i])
        if v > maxv:
            index = i
            maxv = v
    result[0] = maxv
    idx_result[0] = index


@dace.program
def last_negative_from_two(a: dace.float64[N], b: dace.int64[1]):
    j = -1
    for i in range(2, N):
        if a[i] < 0.0:
            j = i
    b[0] = j


def loops(sdfg: dace.SDFG) -> int:
    return sum(1 for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)


# Reproducer: LiftReductions took only idx := i, so after NormalizeLoopAndMapOrigin (idx := _loop_it_0 + 1, a[_loop_it_0 + 1]) the TSVC argmax loops stayed sequential (s315/s318, induction_variable_corpus s318, CI 5b74516f70)
@pytest.mark.parametrize("origin", [False, True])
@pytest.mark.parametrize("program", [argmax_from_one, abs_argmax_from_one])
def test_an_argmax_from_one_lifts_with_either_origin(program, origin: bool):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, normalize_loop_and_map_origin=origin)
    assert loops(sdfg) == 0 and any(isinstance(n, ArgReduce) for n, owner in sdfg.all_nodes_recursive())
    a = np.random.default_rng(7).standard_normal(37)
    value, index = np.zeros(1), np.zeros(1, dtype=np.int64)
    sdfg(a=a, result=value, idx_result=index, N=a.size)
    keys = np.abs(a) if program is abs_argmax_from_one else a
    assert index[0] == int(np.argmax(keys)) and value[0] == keys.max()


@pytest.mark.parametrize("origin", [False, True])
def test_a_last_position_from_two_lifts_with_either_origin(origin: bool):
    sdfg = last_negative_from_two.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, normalize_loop_and_map_origin=origin)
    assert loops(sdfg) == 0
    for a in (np.random.default_rng(3).standard_normal(29), np.abs(np.random.default_rng(4).standard_normal(29))):
        b = np.zeros(1, dtype=np.int64)
        sdfg(a=a, b=b, N=a.size)
        negative = [i for i in range(2, a.size) if a[i] < 0.0]
        assert b[0] == (negative[-1] if negative else -1)


# Reproducer: LiftReductions subtracted the loop variable from a guarded flag write ``x = not y``, TypeError
# "unsupported operand type(s) for -: 'Not' and 'symbol'" (QE vexx_k render, L sweep 927060)
@pytest.mark.parametrize("rhs", ["not done", "i > 3"])
def test_a_flag_is_no_index_offset(rhs: str) -> None:
    loop = LoopRegion("scan", "i < N", "i", "i = 0", "i = i + 1")
    assert LiftReductions.loop_var_offset(rhs, loop) is None
    assert LiftReductions.loop_var_offset("i + 2", loop) == 2


if __name__ == "__main__":
    test_a_flag_is_no_index_offset("not done")
    test_a_flag_is_no_index_offset("i > 3")
    for origin in (False, True):
        test_an_argmax_from_one_lifts_with_either_origin(argmax_from_one, origin)
        test_an_argmax_from_one_lifts_with_either_origin(abs_argmax_from_one, origin)
        test_a_last_position_from_two_lifts_with_either_origin(origin)
