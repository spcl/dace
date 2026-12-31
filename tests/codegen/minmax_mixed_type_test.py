# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests that C++ ``Min``/``Max`` promote arguments to their wider common type.

Previously ``Min(1, x)`` (int + double) and ``Max(1, N)`` (int32 + int64) cast the result to the
first argument's type, silently truncating doubles to integers and wrapping 64-bit integers.
"""

import numpy as np
import pytest

import dace
from dace.sdfg import SDFG, InterstateEdge


def _build_minmax_interstate_sdfg(rhs: str) -> SDFG:
    """Build an SDFG whose only work is a ``zanew = <rhs>`` interstate assignment."""
    sdfg = SDFG("minmax_interstate")
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_symbol("zanew", dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    middle = sdfg.add_state("middle")
    final = sdfg.add_state("final")
    sdfg.add_edge(init, middle, InterstateEdge(assignments={"zanew": "0.375"}))
    sdfg.add_edge(middle, final, InterstateEdge(assignments={"zanew": rhs}))
    write = final.add_write("out")
    tasklet = final.add_tasklet("write_zanew", {}, {"o"}, "o = zanew")
    final.add_edge(tasklet, "o", write, None, dace.Memlet("out[0]"))
    return sdfg


def test_min_mixed_int_double_keeps_double():
    """``Min(1, double)`` must promote to double rather than truncating to int."""
    sdfg = _build_minmax_interstate_sdfg("Min(1, zanew)")
    out = np.zeros(1, dtype=np.float64)
    sdfg(out=out)
    assert out[0] == 0.375


def test_max_mixed_int_double_keeps_double():
    """``Max(0, double)`` must promote to double rather than truncating to int."""
    sdfg = _build_minmax_interstate_sdfg("Max(0, zanew)")
    out = np.zeros(1, dtype=np.float64)
    sdfg(out=out)
    assert out[0] == 0.375


def test_max_keeps_the_wider_integer():
    """``Max(1, int64)`` must promote to int64 rather than wrapping to int32."""
    sdfg = dace.SDFG("max_int64")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("result", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("wide", {}, {"o": None}, "o = Max(1, N)")
    state.add_edge(tasklet, "o", state.add_write("result"), None, dace.Memlet("result[0]"))

    result = np.zeros(1, dtype=np.int64)
    sdfg(result=result, N=3000000000)

    assert result[0] == 3000000000


def branch_on(condition: str, dtype: dace.typeclass) -> SDFG:
    """``out[0] = 1 if condition else 2`` over ``x`` of type ``dtype``, a signed ``n``, and an unsigned ``u``."""
    sdfg = SDFG(f"minmax_condition_{dtype.to_string()}")
    for name, kind in (("x", dtype), ("n", dace.int64), ("u", dace.uint32)):
        sdfg.add_symbol(name, kind)
    sdfg.add_array("a", [2], dtype)
    sdfg.add_array("out", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    for value, taken in ((1, condition), (2, f"not ({condition})")):
        state = sdfg.add_state(f"branch_{value}")
        sdfg.add_edge(start, state, InterstateEdge(taken))
        tasklet = state.add_tasklet("store", {}, {"o"}, f"o = {value}")
        state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


# Reproducer: a condition with the ``min`` or ``max`` of a floating-point and an integer value did not compile, as the
# runtime functions refuse to mix them.
@pytest.mark.parametrize("dtype", [dace.float32, dace.float64])
@pytest.mark.parametrize(
    "condition",
    [
        "min(x, n) > 2",
        "max(x, 3) == x",
        "max(n, 1, x) == 2.5",
        "min(a[1], n) < 0",
        "max(min(x, n), u) > 2.25",
        "min(n / 2, 1) == 1",
        "max(n, u) == 2",
    ],
)
def test_a_condition_mixes_types_in_min_and_max(condition: str, dtype: dace.typeclass):
    values = {"x": 2.5, "n": 2, "u": 1}
    a, out = np.array([1.5, -0.5], dtype=dtype.type), np.zeros(1)

    branch_on(condition, dtype)(a=a, out=out, **values)

    assert out[0] == (1 if eval(condition, {}, {**values, "a": a}) else 2)


if __name__ == "__main__":
    test_min_mixed_int_double_keeps_double()
    test_max_mixed_int_double_keeps_double()
    test_max_keeps_the_wider_integer()
