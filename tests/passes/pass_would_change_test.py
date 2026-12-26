# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass.would_change answers on a copy and leaves the SDFG alone."""

import dace
from dace.transformation.passes.dead_state_elimination import DeadStateElimination


def sdfg_with_dead_branch() -> dace.SDFG:
    sdfg = dace.SDFG("would_change_dead_branch")
    sdfg.add_array("A", [1], dace.int32)
    start = sdfg.add_state(is_start_block=True)
    dead = sdfg.add_state("dead")
    live = sdfg.add_state("live")
    sdfg.add_edge(start, dead, dace.InterstateEdge(condition="False"))
    sdfg.add_edge(start, live, dace.InterstateEdge(condition="True"))
    return sdfg


def test_would_change_is_true_for_a_pass_that_applies_and_leaves_the_sdfg_alone():
    sdfg = sdfg_with_dead_branch()
    before = sdfg.hash_sdfg()
    assert DeadStateElimination().would_change(sdfg)
    assert sdfg.hash_sdfg() == before
    assert DeadStateElimination().apply_pass(sdfg, {}) is not None


def test_would_change_is_false_once_the_pass_has_nothing_left_to_do():
    sdfg = sdfg_with_dead_branch()
    DeadStateElimination().apply_pass(sdfg, {})
    assert not DeadStateElimination().would_change(sdfg)


if __name__ == "__main__":
    test_would_change_is_true_for_a_pass_that_applies_and_leaves_the_sdfg_alone()
    test_would_change_is_false_once_the_pass_has_nothing_left_to_do()
