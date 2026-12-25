# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""HoistInterstateAssignments must not speculate integer / or % by a possibly-zero divisor out of a loop or branch."""

import numpy as np

import dace
from dace import symbolic
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.hoist_interstate_assignments import HoistInterstateAssignments


def apply(sdfg: dace.SDFG) -> int:
    return HoistInterstateAssignments().apply_pass(sdfg, {}) or 0


def conditionals(sdfg: dace.SDFG) -> int:
    return sum(1 for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock))


def loop_division_sdfg(rhs: str, symbol: str = "d", predicates: frozenset = frozenset()) -> dace.SDFG:
    """Zero-trip loop assigning ``q = rhs`` on its body edge, then writing 42 to ``out[0]``."""
    sdfg = dace.SDFG("hoist_loop_division_safety")
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_symbol(symbol, dace.int64, predicates=predicates)
    sdfg.add_symbol("q", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first, second = loop.add_state("first", is_start_block=True), loop.add_state("second")
    loop.add_edge(first, second, InterstateEdge(assignments={"q": rhs}))
    store = sdfg.add_state_after(loop, "store")
    tasklet = store.add_tasklet("put", {}, {"o"}, "o = 42")
    store.add_edge(tasklet, "o", store.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


def branch_division_sdfg(rhs: str, symbol: str = "d", predicates: frozenset = frozenset()) -> dace.SDFG:
    """``q = rhs if c > 0 else 0`` behind a conditional, then write ``q`` to ``out[0]``."""
    sdfg = dace.SDFG("hoist_branch_division_safety")
    sdfg.add_array("out", [1], dace.int64)
    for name in ("c", "q"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_symbol(symbol, dace.int64, predicates=predicates)
    entry = sdfg.add_state("entry", is_start_block=True)
    choose = ConditionalBlock("choose")
    sdfg.add_node(choose)
    sdfg.add_edge(entry, choose, InterstateEdge())
    for condition, value in (("c > 0", rhs), (None, "0")):
        branch = ControlFlowRegion(f"arm_{len(choose.branches)}", sdfg=sdfg)
        first = branch.add_state("first", is_start_block=True)
        branch.add_edge(first, branch.add_state("assign"), InterstateEdge(assignments={"q": value}))
        choose.add_branch(None if condition is None else dace.properties.CodeBlock(condition), branch)
    store = sdfg.add_state_after(choose, "store")
    tasklet = store.add_tasklet("put", {}, {"o"}, "o = q")
    store.add_edge(tasklet, "o", store.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


def assignment_texts(sdfg: dace.SDFG) -> set[str]:
    return {str(rhs) for e in sdfg.all_interstate_edges() for rhs in e.data.assignments.values()}


def test_branch_division_by_maybe_zero_stays_and_is_skipped_when_branch_is_not_taken():
    sdfg = branch_division_sdfg("10 / d")
    assert apply(sdfg) == 0
    assert conditionals(sdfg) == 1
    assert "10 / d" in assignment_texts(sdfg)
    for c, d, expected in ((0, 0, 0), (1, 2, 5)):
        out = np.zeros(1, dtype=np.int64)
        sdfg(out=out, c=c, d=d)
        assert out[0] == expected


def test_loop_division_by_maybe_zero_stays_and_is_skipped_when_loop_is_zero_trip():
    sdfg = loop_division_sdfg("10 / d")
    assert apply(sdfg) == 0
    assert "10 / d" in assignment_texts(sdfg)
    assert any(
        str(rhs) == "10 / d"
        for loop in sdfg.all_control_flow_regions()
        if isinstance(loop, LoopRegion)
        for e in loop.edges()
        for rhs in e.data.assignments.values()
    )
    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out, N=0, d=0)
    assert out[0] == 42
    out[:] = 0
    sdfg(out=out, N=1, d=2)
    assert out[0] == 42


def test_modulo_by_maybe_zero_stays_in_branch_and_loop():
    branch = branch_division_sdfg("10 % d")
    assert apply(branch) == 0
    assert conditionals(branch) == 1
    assert "10 % d" in assignment_texts(branch)
    for c, d, expected in ((0, 0, 0), (1, 3, 1)):
        out = np.zeros(1, dtype=np.int64)
        branch(out=out, c=c, d=d)
        assert out[0] == expected

    loop = loop_division_sdfg("10 % d")
    assert apply(loop) == 0
    assert "10 % d" in assignment_texts(loop)
    out = np.zeros(1, dtype=np.int64)
    loop(out=out, N=0, d=0)
    assert out[0] == 42


def test_nonzero_literal_and_proven_symbol_divisors_still_fold_and_hoist():
    literal = branch_division_sdfg("10 / 2")
    assert apply(literal) > 0
    assert conditionals(literal) == 0
    for c in (0, 1):
        out = np.zeros(1, dtype=np.int64)
        literal(out=out, c=c, d=0)
        assert out[0] == (5 if c else 0)

    modulo = branch_division_sdfg("10 % 3")
    assert apply(modulo) > 0
    assert conditionals(modulo) == 0
    out = np.zeros(1, dtype=np.int64)
    modulo(out=out, c=1, d=0)
    assert out[0] == 1

    proven = branch_division_sdfg("10 / d", predicates=frozenset({symbolic.Predicate.NONZERO}))
    assert apply(proven) > 0
    assert conditionals(proven) == 0
    out = np.zeros(1, dtype=np.int64)
    proven(out=out, c=1, d=2)
    assert out[0] == 5

    loop = loop_division_sdfg("10 / (d + 1)", predicates=frozenset({symbolic.Predicate.POSITIVE}))
    assert apply(loop) == 1
    assert not any(
        str(rhs) == "10 / (d + 1)"
        for loop_region in loop.all_control_flow_regions()
        if isinstance(loop_region, LoopRegion)
        for e in loop_region.edges()
        for rhs in e.data.assignments.values()
    )
    out = np.zeros(1, dtype=np.int64)
    loop(out=out, N=0, d=1)
    assert out[0] == 42


if __name__ == "__main__":
    test_branch_division_by_maybe_zero_stays_and_is_skipped_when_branch_is_not_taken()
    test_loop_division_by_maybe_zero_stays_and_is_skipped_when_loop_is_zero_trip()
    test_modulo_by_maybe_zero_stays_in_branch_and_loop()
    test_nonzero_literal_and_proven_symbol_divisors_still_fold_and_hoist()
