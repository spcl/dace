# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A copy of a block takes its own transients: never one something outside still reads, always one only maps hold,
which the threads of a map would share."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition


def loop_then_read(read: str) -> tuple[dace.SDFG, LoopRegion]:
    """A loop that leaves ``t`` behind, read after it as text: by a branch ``condition`` or an interstate ``edge``."""
    sdfg = dace.SDFG(f"loop_then_{read}_read")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", ["N"], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    loop = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("keep_last", is_start_block=True)
    keep = body.add_tasklet("keep", {"v": None}, {"o": None}, "o = v")
    body.add_edge(body.add_read("a"), None, keep, "v", dace.Memlet("a[i]"))
    body.add_edge(keep, "o", body.add_write("t"), None, dace.Memlet("t[0]"))
    if read == "condition":
        after = ConditionalBlock("if_t")
        sdfg.add_node(after)
        sdfg.add_edge(loop, after, dace.InterstateEdge())
        branch = ControlFlowRegion("if_t_body", sdfg=sdfg)
        after.add_branch(CodeBlock("t > 0"), branch)
        branch.add_state("positive", is_start_block=True)
    else:
        sdfg.add_state_after(loop, "after", assignments={"last": "t"})
    return sdfg, loop


@pytest.mark.parametrize("read", ["condition", "edge"])
def test_a_scalar_read_as_text_after_the_loop_keeps_its_name_in_both_arms(read: str):
    sdfg, loop = loop_then_read(read)

    conditional = specialize_loop_under_condition(loop, "N > 1", lambda *_: None)

    written = [
        {
            node.data
            for block in branch.all_control_flow_blocks()
            if isinstance(block, dace.SDFGState)
            for node in block.data_nodes()
        }
        for _, branch in conditional.branches
    ]
    assert all("t" in names for names in written), written


def map_scopes_of_locals(sdfg: dace.SDFG) -> dict[str, int]:
    """The number of top-level maps that hold each transient only maps hold: more than one shares it among threads."""
    held: dict[str, set] = {}
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for node in state.data_nodes():
                scope = state.entry_node(node)
                if not nested.arrays[node.data].transient:
                    continue
                while scope is not None and state.entry_node(scope) is not None:
                    scope = state.entry_node(scope)
                held.setdefault((nested.cfg_id, node.data), set()).add(scope)
    return {name: len(scopes) for (_, name), scopes in held.items() if None not in scopes}


def add_accumulating_map(sdfg: dace.SDFG, state: dace.SDFGState, target: str) -> dace.nodes.AccessNode:
    """``target[i] += sum(a[i, :])`` for each ``i`` in a parallel map, over a copy of the row in the map-local ``t``."""
    sdfg.add_transient("t", ["M"], dace.float64)
    entry, exit_node = state.add_map("sums", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    row = state.add_access("t")
    # The copy names its source alone: no later pass can tell that it overwrites ``t``
    state.add_memlet_path(state.add_read("a"), entry, row, memlet=dace.Memlet("a[i, 0:M]"))
    fold, fold_exit = state.add_map("fold", {"j": "0:M"}, schedule=dace.ScheduleType.Sequential)
    add = state.add_tasklet("add", {"v": None}, {"o": None}, "o = v")
    written = state.add_access(target)
    state.add_memlet_path(row, fold, add, dst_conn="v", memlet=dace.Memlet("t[j]"))
    total = dace.Memlet(f"{target}[i]", wcr="lambda x, y: x + y")
    state.add_memlet_path(add, fold_exit, exit_node, written, src_conn="o", memlet=total)
    return written


def row_sums_then_scatter() -> dace.SDFG:
    """Twice ``b[i] += sum(a[i, :])``, then ``out[(7 * i) % K] += b[i]`` and ``out[(3 * i) % K] += b[i]``, two parallel maps of one state."""
    sdfg = dace.SDFG("row_sums_then_scatter")
    for name in ("N", "M", "K"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", ["N", "M"], dace.float64)
    sdfg.add_array("b", ["N"], dace.float64)
    sdfg.add_array("out", ["K"], dace.float64)
    steps = LoopRegion("steps", "s < 2", "s", "s = 0", "s = s + 1", sdfg=sdfg)
    sdfg.add_node(steps, is_start_block=True)
    state = steps.add_state("work", is_start_block=True)
    summed = add_accumulating_map(sdfg, state, "b")
    entry, exit_node = state.add_map("scatter", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    folded = state.add_write("out")
    for step in (7, 3):
        fold = state.add_tasklet(f"fold_{step}", {"v": None}, {"o": None}, "o = v")
        state.add_memlet_path(summed, entry, fold, dst_conn="v", memlet=dace.Memlet("b[i]"))
        total = dace.Memlet(data="out", subset=f"({step} * i) % K", wcr="lambda x, y: x + y")
        state.add_memlet_path(fold, exit_node, folded, src_conn="o", memlet=total)
    # A second edge into the target keeps the two maps in one state when the scatter is versioned
    state.add_nedge(summed, folded, dace.Memlet())
    return sdfg


def test_the_versions_of_a_scatter_state_have_their_own_map_locals():
    sdfg = row_sums_then_scatter()

    assert privatize_cpu_scatters(sdfg) == 1

    sdfg.validate()
    assert any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks())
    assert max(map_scopes_of_locals(sdfg).values()) == 1, map_scopes_of_locals(sdfg)


def test_the_versions_of_a_scatter_state_compute_the_sums_on_many_threads():
    sdfg = row_sums_then_scatter()
    privatize_cpu_scatters(sdfg)
    assert MoveLoopInvariantIfUp().apply_pass(sdfg, {}) == 1  # each version in a loop of its own
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.MapEntry) and node.map.label == "sums":
                    node.map.schedule = node.map.schedule.replace(num_threads=16)
    a = np.random.default_rng(0).random((4096, 256))
    b, out = np.zeros(4096), np.zeros(97)
    expected = np.zeros(97)
    for step in (7, 3):
        np.add.at(expected, (step * np.arange(4096)) % 97, 3 * a.sum(axis=1))

    sdfg(a=a, b=b, out=out, N=4096, M=256, K=97)

    assert np.allclose(b, 2 * a.sum(axis=1), rtol=1e-12, atol=0)
    assert np.allclose(out, expected, rtol=1e-12, atol=0)


def loop_with_equal_guards() -> dace.SDFG:
    """``for k: { if C > 0: c[k] = 1; b[i] = sum(a[i, :]) in a parallel map; if C > 0: d[k] = 1 }``."""
    sdfg = dace.SDFG("loop_with_equal_guards")
    for name in ("N", "M", "K", "C"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", ["N", "M"], dace.float64)
    sdfg.add_array("b", ["N"], dace.float64)
    loop = LoopRegion("steps", "k < K", "k", "k = 0", "k = k + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)

    def guarded(name: str) -> ConditionalBlock:
        sdfg.add_array(name, ["K"], dace.float64)
        guard = ConditionalBlock(f"if_{name}", sdfg=sdfg)
        branch = ControlFlowRegion(f"if_{name}_body", sdfg=sdfg)
        guard.add_branch(CodeBlock("C > 0"), branch)
        mark = branch.add_state(f"mark_{name}", is_start_block=True)
        one = mark.add_tasklet("one", {}, {"o"}, "o = 1.0")
        mark.add_edge(one, "o", mark.add_write(name), None, dace.Memlet(f"{name}[k]"))
        return guard

    before, after = guarded("c"), guarded("d")
    loop.add_node(before, is_start_block=True)
    work = loop.add_state("work")
    add_accumulating_map(sdfg, work, "b")
    loop.add_node(after)
    loop.add_edge(before, work, dace.InterstateEdge())
    loop.add_edge(work, after, dace.InterstateEdge())
    return sdfg


def test_the_loops_an_unswitched_guard_leaves_have_their_own_map_locals():
    sdfg = loop_with_equal_guards()

    assert MoveLoopInvariantIfUp().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    assert map_scopes_of_locals(sdfg) == {"t": 1, "t_seq": 1}


def first_step_fills_a_table() -> dace.SDFG:
    """``for k: for i: { if k == 0: table[i] = a[i]; else: b[i] += table[i] }``: the table outlives a step."""
    sdfg = dace.SDFG("first_step_fills_a_table")
    for name in ("N", "K"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", ["N"], dace.float64)
    sdfg.add_array("b", ["N"], dace.float64)
    sdfg.add_transient("table", ["N"], dace.float64)
    steps = LoopRegion("steps", "k < K", "k", "k = 0", "k = k + 1", sdfg=sdfg)
    sdfg.add_node(steps, is_start_block=True)
    rows = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    steps.add_node(rows, is_start_block=True)
    guard = ConditionalBlock("first_step", sdfg=sdfg)
    rows.add_node(guard, is_start_block=True)
    for condition, source, target in ((CodeBlock("k == 0"), "a", "table"), (None, "table", "b")):
        branch = ControlFlowRegion(f"write_{target}", sdfg=sdfg)
        guard.add_branch(condition, branch)
        state = branch.add_state(f"to_{target}", is_start_block=True)
        copy = state.add_tasklet("copy", {"v"}, {"o"}, "o = v")
        state.add_edge(state.add_read(source), None, copy, "v", dace.Memlet(f"{source}[i]"))
        wcr = "lambda x, y: x + y" if target == "b" else None
        state.add_edge(copy, "o", state.add_write(target), None, dace.Memlet(f"{target}[i]", wcr=wcr))
    return sdfg


def test_a_table_one_step_fills_for_the_next_keeps_its_name_in_both_loops():
    sdfg = first_step_fills_a_table()

    assert MoveLoopInvariantIfUp().apply_pass(sdfg, {}) == 1

    a, b = np.arange(1.0, 9.0), np.zeros(8)
    sdfg(a=a, b=b, N=8, K=4)
    assert np.array_equal(b, 3 * a)


if __name__ == "__main__":
    test_a_scalar_read_as_text_after_the_loop_keeps_its_name_in_both_arms("condition")
    test_a_scalar_read_as_text_after_the_loop_keeps_its_name_in_both_arms("edge")
    test_the_versions_of_a_scatter_state_have_their_own_map_locals()
    test_the_versions_of_a_scatter_state_compute_the_sums_on_many_threads()
    test_the_loops_an_unswitched_guard_leaves_have_their_own_map_locals()
    test_a_table_one_step_fills_for_the_next_keeps_its_name_in_both_loops()
