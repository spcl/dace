# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""HoistSymbolAssignments: assignment-only conditionals fold into one assignment, and straight-line assignments move
to the start of the SDFG (ICON velocity tendencies' ``cfl_w_limit``, ``l_vert_nested`` and ``get_indices``)."""

import numpy as np

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.hoist_symbol_assignments import HoistSymbolAssignments


def conditionals(sdfg: dace.SDFG) -> int:
    return sum(1 for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock))


def scale_sdfg() -> dace.SDFG:
    """``out[0:N] = a * w`` after a map that writes ``a``, with ``w = 0.65 / dt if flag[0] else 0.85 / dt`` assigned
    behind it and ``k = lim[1]`` read from data nothing writes."""
    sdfg = dace.SDFG("hoist_scale")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_array("flag", [1], dace.int32)
    sdfg.add_array("lim", [2], dace.int32)
    sdfg.add_symbol("dt", dace.float64)
    sdfg.add_symbol("w", dace.float64)
    sdfg.add_symbol("k", dace.int32)
    first = sdfg.add_state("double_a", is_start_block=True)
    first.add_mapped_tasklet(
        "double", {"i": "0:8"}, {"x": dace.Memlet("a[i]")}, "y = 2 * x", {"y": dace.Memlet("a[i]")}, external_edges=True
    )
    choose = ConditionalBlock("choose_w")
    sdfg.add_node(choose)
    sdfg.add_edge(first, choose, dace.InterstateEdge(assignments={"k": "lim[1]"}))
    for condition, value in (("flag[0] != 0", "0.65 / dt"), (None, "0.85 / dt")):
        branch = ControlFlowRegion(f"w_{value[:4]}", sdfg=sdfg)
        start = branch.add_state("start", is_start_block=True)
        branch.add_edge(start, branch.add_state("set"), dace.InterstateEdge(assignments={"w": value}))
        choose.add_branch(None if condition is None else dace.properties.CodeBlock(condition), branch)
    last = sdfg.add_state("scale")
    sdfg.add_edge(choose, last, dace.InterstateEdge())
    last.add_mapped_tasklet(
        "scale",
        {"i": "0:k"},
        {"x": dace.Memlet("a[i]")},
        "y = x * w",
        {"y": dace.Memlet("out[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def run(sdfg: dace.SDFG, flag: int) -> np.ndarray:
    a = np.arange(8, dtype=np.float64)
    out = np.zeros(8)
    sdfg(a=a, out=out, flag=np.array([flag], dtype=np.int32), lim=np.array([0, 6], dtype=np.int32), dt=2.0)
    return out


def test_an_assignment_only_if_else_folds_and_invariant_assignments_move_to_the_start():
    # Reproducer: VT's cfl_w_limit (an if/else of two assignments) and the block bounds read from p_patch arrays sat
    # behind the conditional blocks and maps of the program instead of at its start
    sdfg = scale_sdfg()
    want = [run(scale_sdfg(), flag) for flag in (0, 1)]
    assert HoistSymbolAssignments().apply_pass(sdfg, {}) == 3  # one fold, two hoists
    sdfg.validate()
    assert conditionals(sdfg) == 0
    head = {k for e in sdfg.out_edges(sdfg.start_block) for k in e.data.assignments}
    assert head == {"k", "w"}
    for flag, expected in zip((0, 1), want):
        assert np.allclose(run(sdfg, flag), expected)
    assert np.allclose(want[1][:6], 2 * np.arange(6) * 0.325) and np.allclose(want[1][6:], 0.0)


def test_a_branch_left_alone_keeps_the_value_the_edge_into_it_assigned():
    # Reproducer: ICON's get_indices: ``e = nproma; if jb == endblk: e = e_in`` has no else; it folds into
    # ``e = (e_in if jb == endblk else nproma)`` once composed with the edge before it
    sdfg = dace.SDFG("hoist_get_indices")
    sdfg.add_array("out", [1], dace.int64)
    for name in ("jb", "endblk", "e_in", "e"):
        sdfg.add_symbol(name, dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    check = ConditionalBlock("last_block")
    sdfg.add_node(check)
    sdfg.add_edge(start, check, dace.InterstateEdge(assignments={"e": "16"}))
    branch = ControlFlowRegion("last", sdfg=sdfg)
    inner = branch.add_state("inner", is_start_block=True)
    branch.add_edge(inner, branch.add_state("set"), dace.InterstateEdge(assignments={"e": "e_in"}))
    check.add_branch(dace.properties.CodeBlock("jb == endblk"), branch)
    store = sdfg.add_state("store")
    sdfg.add_edge(check, store, dace.InterstateEdge())
    tasklet = store.add_tasklet("put", {}, {"o"}, "o = e")
    store.add_edge(tasklet, "o", store.add_write("out"), None, dace.Memlet("out[0]"))
    assert HoistSymbolAssignments().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert conditionals(sdfg) == 0
    for jb, expected in ((3, 7), (2, 16)):
        out = np.zeros(1, dtype=np.int64)
        sdfg(out=out, jb=jb, endblk=3, e_in=7)
        assert out[0] == expected


def test_a_branch_with_dataflow_and_a_read_of_written_data_stay():
    sdfg = scale_sdfg()
    # The map writes lim before k reads it, and a branch now computes data
    first = sdfg.start_block
    first.add_mapped_tasklet("touch", {"i": "0:2"}, {}, "y = 3", {"y": dace.Memlet("lim[i]")}, external_edges=True)
    branch = next(b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock))
    branch.branches[0][1].start_block.add_tasklet("work", {}, {}, "")
    assert HoistSymbolAssignments().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_an_assignment_only_if_else_folds_and_invariant_assignments_move_to_the_start()
    test_a_branch_left_alone_keeps_the_value_the_edge_into_it_assigned()
    test_a_branch_with_dataflow_and_a_read_of_written_data_stay()
