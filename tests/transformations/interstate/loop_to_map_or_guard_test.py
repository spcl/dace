# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""LoopToMap follows ``or`` between the condition of a store and the condition of a read."""

import numpy as np
import pytest

import dace
from dace import SDFG, Memlet
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap

STORE_GUARD = "o == 4 or o == 24"


def scratch_under_guards(read_guard: str) -> tuple[SDFG, LoopRegion]:
    """``for k: if STORE_GUARD: t[:] = a[:, k]`` then ``if read_guard: b[:, k] = t[:]``."""
    sdfg = SDFG("scratch_under_guards")
    for name in ("o", "d", "N", "M"):
        sdfg.add_symbol(name, dace.int32)
    sdfg.add_array("a", ["N", "M"], dace.float64)
    sdfg.add_array("b", ["N", "M"], dace.float64)
    sdfg.add_transient("t", ["N"], dace.float64)
    loop = LoopRegion("loop", "k < M", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    previous = None
    for guard, source, target in ((STORE_GUARD, "a[i, k]", "t[i]"), (read_guard, "t[i]", "b[i, k]")):
        block = ConditionalBlock(f"if_{len(loop.nodes())}")
        loop.add_node(block, is_start_block=previous is None)
        body = ControlFlowRegion(f"body_{len(loop.nodes())}", sdfg=sdfg)
        block.add_branch(dace.properties.CodeBlock(guard), body)
        body.add_state(is_start_block=True).add_mapped_tasklet(
            "copy",
            {"i": "0:N"},
            {"inp": Memlet(source)},
            "out = inp",
            {"out": Memlet(target)},
            external_edges=True,
        )
        if previous is not None:
            loop.add_edge(previous, block, dace.InterstateEdge())
        previous = block
    return sdfg, loop


@pytest.mark.parametrize("read_guard", ["o == 4 or (o == 24 and d > 0)", "o == 24"])
def test_a_read_whose_condition_implies_the_store_leaves_the_scratch_private(read_guard: str):
    # Reproducer (never remove): a store under `a or b` did not cover a read under `a or (b and c)` (ICON solve_nh)
    sdfg, loop = scratch_under_guards(read_guard)
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1
    a = np.arange(12.0).reshape(3, 4).copy()
    b = np.zeros_like(a)
    sdfg(a=a, b=b, o=24, d=1, N=3, M=4)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("read_guard", ["o == 4 or o == 2", "o == 4 or d > 0", "o == 24 or d > 0"])
def test_a_read_that_can_run_without_the_store_keeps_the_loop_in_order(read_guard: str):
    sdfg, loop = scratch_under_guards(read_guard)
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)


if __name__ == "__main__":
    test_a_read_whose_condition_implies_the_store_leaves_the_scratch_private("o == 4 or (o == 24 and d > 0)")
    test_a_read_whose_condition_implies_the_store_leaves_the_scratch_private("o == 24")
    test_a_read_that_can_run_without_the_store_keeps_the_loop_in_order("o == 4 or o == 2")
    test_a_read_that_can_run_without_the_store_keeps_the_loop_in_order("o == 4 or d > 0")
    test_a_read_that_can_run_without_the_store_keeps_the_loop_in_order("o == 24 or d > 0")
