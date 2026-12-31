# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""LoopToMap asks the dependence question ParallelizeLoops asks."""

import numpy as np

import dace
from dace import SDFG, Memlet
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize import annotate_loop_kinds

ROW = "CMod(i - 1, N)"
COLUMN = "int_floor(i - CMod(i - 1, N) - 1, N)"


def flat_fill(index: str) -> tuple[SDFG, LoopRegion]:
    """``for i in 1..N*M: a[index] = i``."""
    sdfg = SDFG("flat_fill")
    for name in ("N", "M"):
        sdfg.add_symbol(name, dace.int32)
    sdfg.add_array("a", ["N", "M"], dace.float64)
    loop = LoopRegion("loop", "i < N * M + 1", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("fill", {}, {"out"}, "out = i")
    state.add_edge(tasklet, "out", state.add_write("a"), None, Memlet(f"a[{index}]"))
    return sdfg, loop


def test_loop_to_map_lifts_a_delinearized_fill_the_annotation_calls_parallel():
    # Reproducer (never remove): LoopToMap refused flat fills that refusal_reason reported as accepted (ICON solve_nh)
    sdfg, loop = flat_fill(f"{ROW}, {COLUMN}")
    assert annotate_loop_kinds.refusal_reason(loop) is None
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1
    a = np.zeros((3, 4), order="C")
    sdfg(a=a, N=3, M=4)
    assert np.array_equal(a, np.arange(1, 13).reshape(4, 3).T)


def test_loop_to_map_keeps_a_fill_that_stores_an_element_twice():
    sdfg, loop = flat_fill(f"{ROW}, 0")
    assert annotate_loop_kinds.refusal_reason(loop) is not None
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)


if __name__ == "__main__":
    test_loop_to_map_lifts_a_delinearized_fill_the_annotation_calls_parallel()
    test_loop_to_map_keeps_a_fill_that_stores_an_element_twice()
