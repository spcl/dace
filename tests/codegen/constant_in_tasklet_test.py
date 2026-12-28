# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An integer constant written into tasklet code computes what the typed symbol did: C++ types a small literal
``int``, so literal arithmetic is folded and a literal beside a narrower variable keeps its type."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

VALUES = {"k": 100000, "s": 40}
EXPRESSIONS = [
    "k * k",
    "k ** 2",
    "k << 20",
    "1 << s",
    "PyMod(-k, 7)",
    "(-k) // 7",
    "k * x",
    "x * k * k",
    "-k * x",
    "(x - k) // 7",
    "min(k, x) * k",
    "s * s * x",
    "x * 0.5 * k",
]


def constant_program(expression: str) -> dace.SDFG:
    """``res = expression`` with the ``int64`` symbols of ``VALUES`` assigned on an edge and ``x`` an ``int32``."""
    sdfg = dace.SDFG(f"constant_in_tasklet_{EXPRESSIONS.index(expression)}")
    sdfg.add_array("res", [1], dace.int64)
    sdfg.add_array("x", [1], dace.int32)
    for name in VALUES:
        sdfg.add_symbol(name, dace.int64)
    assigned = {name: str(value) for name, value in VALUES.items()}
    state = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments=assigned)
    reads = {"in_x"} if "x" in expression else set()
    task = state.add_tasklet("t", reads, {"out"}, "out = " + expression.replace("x", "in_x"))
    if reads:
        state.add_edge(state.add_read("x"), None, task, "in_x", dace.Memlet("x[0]"))
    state.add_edge(task, "out", state.add_write("res"), None, dace.Memlet("res[0]"))
    return sdfg


# Reproducer (never remove): k = 100000; k * k gave 1410065408 after simplify (canonicalize review)
@pytest.mark.parametrize("stage", ["simplify", "canonicalize"])
@pytest.mark.parametrize("expression", EXPRESSIONS)
def test_a_propagated_integer_constant_computes_what_numpy_does(expression: str, stage: str):
    sdfg = constant_program(expression)
    if stage == "simplify":
        sdfg.simplify()
    else:
        canonicalize(sdfg)
    x = np.array([70000], np.int32)
    names = {name: np.int64(value) for name, value in VALUES.items()} | {"x": x[0], "PyMod": np.mod}
    res = np.zeros(1, np.int64)
    sdfg(res=res, x=x)
    np.testing.assert_array_equal(res, [np.int64(eval(expression, names))])


@dace.program
def square_of_a_constant(res: dace.int64[1]):
    k = 100000
    res[0] = k * k


def test_a_constant_squared_in_a_program():
    res = np.zeros(1, np.int64)
    sdfg = square_of_a_constant.to_sdfg(simplify=True)
    sdfg(res=res)
    np.testing.assert_array_equal(res, [10**10])


@pytest.mark.parametrize("left, right", [(-7, 3), (7, -3), (-7, -3), (-(10**11) - 7, 100000)])
def test_the_modulo_of_two_literals_is_that_of_two_variables(left: int, right: int):
    """``%`` in a tasklet is C's, between literals too (doc/sdfg/ir.rst)."""
    sdfg = dace.SDFG("modulo_of_literals")
    for name in ("literals", "variables"):
        sdfg.add_array(name, [1], dace.int64)
    for name in ("left", "right"):
        sdfg.add_scalar(name, dace.int64)
    state = sdfg.add_state()
    literals = state.add_tasklet("literals", {}, {"o"}, f"o = ({left}) % ({right})")
    state.add_edge(literals, "o", state.add_write("literals"), None, dace.Memlet("literals[0]"))
    variables = state.add_tasklet("variables", {"a", "b"}, {"o"}, "o = a % b")
    state.add_edge(state.add_read("left"), None, variables, "a", dace.Memlet("left[0]"))
    state.add_edge(state.add_read("right"), None, variables, "b", dace.Memlet("right[0]"))
    state.add_edge(variables, "o", state.add_write("variables"), None, dace.Memlet("variables[0]"))
    of_literals, of_variables = np.zeros(1, np.int64), np.zeros(1, np.int64)
    sdfg(literals=of_literals, variables=of_variables, left=left, right=right)
    assert of_literals[0] == of_variables[0] == int(np.fmod(left, right))


if __name__ == "__main__":
    for chosen in EXPRESSIONS:
        test_a_propagated_integer_constant_computes_what_numpy_does(chosen, "simplify")
        test_a_propagated_integer_constant_computes_what_numpy_does(chosen, "canonicalize")
    test_a_constant_squared_in_a_program()
    for pair in ((-7, 3), (7, -3), (-7, -3), (-(10**11) - 7, 100000)):
        test_the_modulo_of_two_literals_is_that_of_two_variables(*pair)
