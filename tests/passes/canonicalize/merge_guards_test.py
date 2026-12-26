# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Row 4's merge: equal or opposite consecutive guards merge, a guard alone inside another folds into it, and
anything else stays apart, so no body is ever copied."""

import numpy as np

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.guards import (
    changed_by,
    merge_consecutive,
    merge_equal_or_opposite_guards,
    merge_match,
)


def guard(
    sdfg: dace.SDFG, label: str, condition: str, target: str, value: str, read: str | None = None
) -> ConditionalBlock:
    """``if condition: target[0] = value``, ``value`` naming ``i`` for ``read[0]`` if ``read`` is given."""
    block = ConditionalBlock(label, sdfg=sdfg)
    body = ControlFlowRegion(f"{label}_body")
    state = body.add_state(is_start_block=True)
    write = state.add_tasklet(f"{label}_write", {"i"} if read else set(), {"o"}, f"o = {value}")
    if read:
        state.add_edge(state.add_read(read), None, write, "i", dace.Memlet(f"{read}[0]"))
    state.add_edge(write, "o", state.add_write(target), None, dace.Memlet(f"{target}[0]"))
    block.add_branch(CodeBlock(condition), body)
    return block


def two_guards(name: str, first: str, second: str, second_value: str = "2.0") -> dace.SDFG:
    """``if first: R[0] = 1``, then ``if second: S[0] = second_value``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_array("R", [1], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    one = guard(sdfg, "one", first, "R", "1.0")
    two = guard(sdfg, "two", second, "S", second_value)
    sdfg.add_node(one, is_start_block=True)
    sdfg.add_node(two)
    sdfg.add_edge(one, two, dace.InterstateEdge())
    return sdfg


def conditionals(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    return [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]


def run(sdfg: dace.SDFG, c: int) -> tuple[float, float]:
    R, S = np.zeros(1), np.zeros(1)
    sdfg(R=R, S=S, c=c)
    return R[0], S[0]


def test_equal_guards_merge_into_one_branch():
    sdfg = two_guards("merge_guards_equal", "c > 0", "c > 0")
    assert merge_equal_or_opposite_guards(sdfg) == 1
    sdfg.validate()
    (block,) = conditionals(sdfg)
    assert len(block.branches) == 1
    assert run(sdfg, 1) == (1.0, 2.0) and run(sdfg, 0) == (0.0, 0.0)


def test_opposite_guards_become_an_if_else():
    sdfg = two_guards("merge_guards_opposite", "c > 0", "c <= 0")
    assert merge_equal_or_opposite_guards(sdfg) == 1
    sdfg.validate()
    (block,) = conditionals(sdfg)
    assert [condition is None for condition, _ in block.branches] == [False, True]
    assert run(sdfg, 1) == (1.0, 0.0) and run(sdfg, 0) == (0.0, 2.0)


def test_different_guards_stay_apart():
    """Merging ``c > 0`` with ``c > 5`` takes a copy of a body per combination of branches: no merge."""
    sdfg = two_guards("merge_guards_different", "c > 0", "c > 5")
    assert merge_equal_or_opposite_guards(sdfg) is None
    assert len(conditionals(sdfg)) == 2


def test_a_second_guard_reading_what_the_first_body_writes_stays_apart():
    """``if R[0] > 0`` after the body that writes ``R`` must test the written value."""
    sdfg = dace.SDFG("merge_guards_reads_write")
    sdfg.add_array("R", [1], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    one = guard(sdfg, "one", "R[0] > 0", "R", "i - 1.0", read="R")
    two = guard(sdfg, "two", "R[0] > 0", "S", "2.0")
    sdfg.add_node(one, is_start_block=True)
    sdfg.add_node(two)
    sdfg.add_edge(one, two, dace.InterstateEdge())
    sdfg.validate()
    assert merge_equal_or_opposite_guards(sdfg) is None


def test_a_loop_variable_left_by_the_first_guard_keeps_the_second_apart():
    """``if c > 0: for c in ...: pass`` then ``if c <= 0``: the second tests the value the loop left in ``c``."""
    sdfg = two_guards("merge_guards_loop_variable", "c > 0", "c <= 0")
    one = sdfg.start_block
    body = one.branches[0][1]
    loop = LoopRegion("l", "c > 5", "c", "c = -1", "c = c + 1", sdfg=sdfg)
    loop.add_state("l_body", is_start_block=True)
    body.add_edge(body.sink_nodes()[0], loop, dace.InterstateEdge())
    assert "c" in changed_by(one)
    assert not merge_consecutive(one, sdfg.successors(one)[0])


def test_a_link_with_assignments_keeps_its_guards_apart():
    """Merged, ``k = 3`` between the guards would run only on the guarded path."""
    sdfg = two_guards("merge_guards_link_assignment", "c > 0", "c > 0")
    sdfg.add_symbol("k", dace.int64)
    (edge,) = sdfg.edges()
    edge.data.assignments["k"] = "3"
    assert merge_equal_or_opposite_guards(sdfg) is None


def test_a_guard_alone_inside_another_folds_into_it():
    sdfg = dace.SDFG("merge_guards_nested")
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_array("R", [1], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    outer = ConditionalBlock("outer", sdfg=sdfg)
    branch = ControlFlowRegion("outer_body")
    inner = guard(sdfg, "inner", "c < 5", "R", "1.0")
    branch.add_node(inner, is_start_block=True)
    outer.add_branch(CodeBlock("c > 0"), branch)
    sdfg.add_node(outer, is_start_block=True)
    sdfg.validate()
    assert merge_equal_or_opposite_guards(sdfg) == 1
    sdfg.validate()
    (block,) = conditionals(sdfg)
    assert len(block.branches) == 1 and "and" in block.branches[0][0].as_string
    assert [run(sdfg, c)[0] for c in (0, 3, 7)] == [0.0, 1.0, 0.0]


def guard_behind_load(name: str, index: str, load: str = "A[{index}]") -> dace.SDFG:
    """``if c > 0: {k = A[index]; if k > 2: R[0] = 1}``; ``load`` is the expression assigned to ``k``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_array("A", [2], dace.int64)
    sdfg.add_array("R", [1], dace.float64)
    outer = ConditionalBlock("outer", sdfg=sdfg)
    branch = ControlFlowRegion("outer_body")
    loading = branch.add_state("load", is_start_block=True)
    inner = guard(sdfg, "inner", "k > 2", "R", "1.0")
    branch.add_node(inner)
    branch.add_edge(loading, inner, dace.InterstateEdge(assignments={"k": load.format(index=index)}))
    outer.add_branch(CodeBlock("c > 0"), branch)
    sdfg.add_node(outer, is_start_block=True)
    return sdfg


def test_a_guard_behind_an_in_bounds_load_folds_into_the_guard_around_it():
    sdfg = guard_behind_load("merge_guards_behind_load", "1")
    assert merge_equal_or_opposite_guards(sdfg) == 1
    sdfg.validate()
    (block,) = conditionals(sdfg)
    assert len(block.branches) == 1 and "and" in block.branches[0][0].as_string
    for c, a, expected in ((0, 5, 0.0), (1, 5, 1.0), (1, 2, 0.0)):
        R = np.zeros(1)
        sdfg(A=np.array([0, a], dtype=np.int64), R=R, c=c)
        assert R[0] == expected
    # Hoisted, ``A[c]`` would also read where ``c > 0`` keeps it out of bounds
    assert merge_equal_or_opposite_guards(guard_behind_load("merge_guards_behind_unsafe_load", "c")) is None


# Reproducer: a guard flag loaded as a comparison (dace-fortran's ``if_cond = levelmask(jk) .OR. levelmask(jk+1)``,
# ICON velocity tendencies) was not a safe load, so the nested guard stayed apart and the column map never reached the
# level map around it
def test_a_guard_behind_a_compared_load_folds_into_the_guard_around_it():
    sdfg = guard_behind_load("merge_guards_behind_compare", "1", "3 * ((A[{index}] != 0) or (A[0] > 1))")
    assert merge_equal_or_opposite_guards(sdfg) == 1
    sdfg.validate()
    (block,) = conditionals(sdfg)
    assert len(block.branches) == 1 and "and" in block.branches[0][0].as_string
    for c, a, expected in ((0, 5, 0.0), (1, 5, 1.0), (1, 0, 0.0)):
        R = np.zeros(1)
        sdfg(A=np.array([0, a], dtype=np.int64), R=R, c=c)
        assert R[0] == expected


def arm(label: str, value: str) -> ControlFlowRegion:
    """A branch body writing ``R[0] = value``."""
    body = ControlFlowRegion(label)
    state = body.add_state(is_start_block=True)
    write = state.add_tasklet(f"{label}_write", set(), {"o"}, f"o = {value}")
    state.add_edge(write, "o", state.add_write("R"), None, dace.Memlet("R[0]"))
    return body


# Reproducer: the row-4 merge lifts a guard alone in an else into elif arms; CI fixes (5125dd72f7)
def test_a_guard_alone_in_an_else_becomes_elif_arms():
    sdfg = dace.SDFG("merge_guards_else_ladder")
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_array("R", [1], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    inner = ConditionalBlock("inner", sdfg=sdfg)
    inner.add_branch(CodeBlock("c > 2"), arm("middle", "2.0"))
    inner.add_branch(None, arm("low", "3.0"))
    otherwise = ControlFlowRegion("otherwise")
    otherwise.add_node(inner, is_start_block=True)
    outer = ConditionalBlock("outer", sdfg=sdfg)
    outer.add_branch(CodeBlock("c > 5"), arm("high", "1.0"))
    outer.add_branch(None, otherwise)
    sdfg.add_node(outer, is_start_block=True)
    sdfg.validate()

    assert merge_equal_or_opposite_guards(sdfg) == 1
    sdfg.validate()

    (block,) = conditionals(sdfg)
    assert [c.as_string if c is not None else None for c, body in block.branches] == ["(c > 5)", "(c > 2)", None]
    assert [run(sdfg, c)[0] for c in (7, 3, 0)] == [1.0, 2.0, 3.0]


def test_merge_match_refuses_when_else_branch_writes_condition_data():
    """# Reproducer (minife): ``merge_match`` checked ``state.in_degree(node)`` for nodes in ``other``,
    raising KeyError whenever the else state contained an AccessNode for a condition array."""
    sdfg = dace.SDFG("merge_match_cond_in_else")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("flag", [1], dace.int64)

    block = ConditionalBlock("if_else", sdfg=sdfg)

    then_region = ControlFlowRegion("then_body", sdfg=sdfg)
    then_state = then_region.add_state("then_state", is_start_block=True)
    then_state.add_mapped_tasklet("t_map", {"i": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet("A[i]")}, external_edges=True)

    else_region = ControlFlowRegion("else_body", sdfg=sdfg)
    else_state = else_region.add_state("else_state", is_start_block=True)
    # Write ``flag`` via the map in the else branch so ``branch_map_of(else_region)`` succeeds
    # while ``other.in_degree(flag_node) > 0`` and ``flag_node`` is not in ``then_state``.
    else_state.add_mapped_tasklet(
        "f_map",
        {"i": "0:4"},
        {},
        "o = 2.0; f = 0",
        {"o": dace.Memlet("A[i]"), "f": dace.Memlet("flag[0]")},
        external_edges=True,
    )

    block.add_branch(CodeBlock("flag[0] > 0"), then_region)
    block.add_branch(None, else_region)
    sdfg.add_node(block, is_start_block=True)
    sdfg.validate()

    assert merge_match(sdfg, block, set(sdfg.arrays)) is None


if __name__ == "__main__":
    test_equal_guards_merge_into_one_branch()
    test_opposite_guards_become_an_if_else()
    test_different_guards_stay_apart()
    test_a_second_guard_reading_what_the_first_body_writes_stays_apart()
    test_a_link_with_assignments_keeps_its_guards_apart()
    test_a_guard_alone_inside_another_folds_into_it()
    test_a_guard_behind_an_in_bounds_load_folds_into_the_guard_around_it()
    test_a_guard_alone_in_an_else_becomes_elif_arms()
    test_a_guard_behind_a_compared_load_folds_into_the_guard_around_it()
