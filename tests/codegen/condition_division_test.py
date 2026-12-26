# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``/`` on two integers in a condition or a loop header truncates, whatever passes read it before the code is made."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.sdfg.type_inference import truncated_code
from dace.transformation.interstate import LoopToMap

SIZE = 24


def program(init: str, condition: str, update: str, guard: str | None, name: str) -> dace.SDFG:
    """``out[i + 8] = 1`` for every ``i`` the loop reaches and ``guard`` admits."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("out", [SIZE], dace.float64)
    loop = LoopRegion("loop", condition, "i", f"i = {init}", f"i = {update}", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    region = loop
    if guard is not None:
        block = ConditionalBlock("guard", sdfg=sdfg)
        loop.add_node(block, is_start_block=True)
        region = ControlFlowRegion("then", sdfg=sdfg)
        block.add_branch(dace.properties.CodeBlock(guard), region)
    state = region.add_state("store", is_start_block=True)
    tasklet = state.add_tasklet("store", {}, {"o"}, "o = 1.0")
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[i + 8]"))
    return sdfg


def simplify(sdfg: dace.SDFG) -> None:
    sdfg.simplify()


def maps(sdfg: dace.SDFG) -> None:
    sdfg.apply_transformations_repeated(LoopToMap)


CASES = {
    "even": (("0", "i < N", "i + 1", "(i / 2) * 2 == i"), 5, [0, 2, 4]),
    "half_above_one": (("3", "i < N", "i + 1", "i / 2 > 1"), 8, range(4, 8)),
    "halves": (("0", "i < 6", "i + 1", "N / 2 + N / 2 == N"), 5, []),
    "upper": (("-8", "i <= N / 2", "i + 1", None), -5, range(-8, -1)),
    "lower": (("10", "i > N / 2", "i - 1", None), 5, range(3, 11)),
    "start": (("N / 2", "i < 8", "i + 1", None), -5, range(-2, 8)),
}


# Reproducer (never remove): SymPy's exact quotient folded ``(i / 2) * 2 == i`` to True and moved a map bound by one
@pytest.mark.parametrize("prepare", [simplify, maps])
@pytest.mark.parametrize("case", CASES)
def test_a_pass_reads_an_integer_quotient_as_truncated(case: str, prepare) -> None:
    header, n, reached = CASES[case]
    sdfg = program(*header, f"condition_division_{case}_{prepare.__name__}")
    prepare(sdfg)
    out = np.zeros(SIZE)
    sdfg(out=out, N=n)
    np.testing.assert_array_equal(np.flatnonzero(out) - 8, list(reached))


def test_a_floating_point_quotient_is_left_as_written() -> None:
    sdfg = program("0", "i < N / 2.0", "i + 1", None, "condition_division_float")
    assert truncated_code("i < N / 2.0", sdfg) == "i < N / 2.0"


if __name__ == "__main__":
    for prepare in (simplify, maps):
        for case in CASES:
            test_a_pass_reads_an_integer_quotient_as_truncated(case, prepare)
    test_a_floating_point_quotient_is_left_as_written()
