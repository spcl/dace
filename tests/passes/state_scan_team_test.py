# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""When a finite-state or GF(2) loop runs its state scan: on a CPU team the scan pays on, else the loop runs as it was."""

import ctypes

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.analysis.finite_state import finite_state, transition_table
from dace.transformation.passes.canonicalize import pipeline
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans
from dace.transformation.passes.empty_loop_elimination import EmptyLoopElimination
from dace.transformation.passes.finalize import finalize
from tests.passes.loop_to_state_scan_test import (
    NS,
    N,
    automaton,
    batched_dfa,
    before_lifting,
    crc16,
    dfa,
    failure_table,
    kmp,
    reference_crc16,
    reference_dfa,
    reference_kmp,
    state_scans,
)


def team_choices(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    """The run-time tests of the thread count in ``sdfg``."""
    return [
        block
        for block in sdfg.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock)
        and block.branches[0][0] is not None
        and dace.symbolic.NUM_THREADS_SYMBOL in block.branches[0][0].get_free_symbols()
    ]


def versioned(program) -> tuple[ConditionalBlock, dace.SDFG]:
    """``program`` after the lift on a CPU, and the test it put around the scan."""
    sdfg = before_lifting(program)
    LiftScans().apply_pass(sdfg, {})
    choice = team_choices(sdfg)[-1]
    return choice, sdfg


def scans_at(choice: ConditionalBlock, threads: int, length: int, merges: int = 1, states: int = 4) -> bool:
    test = choice.branches[0][0].as_string
    return bool(
        eval(
            test,
            {},
            {dace.symbolic.NUM_THREADS_SYMBOL: threads, "N": length, "NS": states, "NA": 4, "trans_merges": merges},
        )
    )


# Reproducer: on one thread a KMP search took 2.3 times and a DFA 2.1 times the loop's time, on two threads 2.0 and 1.6
@pytest.mark.parametrize(("program", "work"), [(dfa, 3), (kmp, 3), (crc16, 2)])
def test_a_loop_runs_its_scan_only_on_more_threads_than_the_scan_does_steps(program, work):
    choice, _ = versioned(program)

    assert [scans_at(choice, threads, 10**8) for threads in (1, work, work + 1, 16)] == [False, False, True, True]
    assert not scans_at(choice, threads=16, length=1000)


# Reproducer: counters modulo 16 and 4 on 16 threads took 1.21 and 1.10 times the loop's time: a speculation that never
# meets, then the step once more or the tables
def test_a_table_that_permutes_the_states_is_scanned_only_on_more_threads_than_its_tables_take_steps():
    choice, _ = versioned(dfa)

    # 4 states: five rounds and five runs for the tables at two steps each, and the three steps of any scan
    assert [scans_at(choice, threads, 10**8, merges=0) for threads in (4, 23, 24)] == [False, False, True]


# Reproducer: over 20000 iterations on 8 threads an automaton of 16 states gains 14 % and one of 256 states, whose runs
# take longer to meet, took 2.3 times the loop's time; a CRC took 1.2 times on 4 threads and 0.85 times on 16
def test_a_short_loop_pays_for_its_runs_to_meet_and_for_the_powers_of_its_matrix():
    finite, affine = versioned(dfa)[0], versioned(crc16)[0]

    assert [scans_at(finite, 8, 20000, states=states) for states in (4, 16, 256)] == [True, True, False]
    assert scans_at(finite, 8, 200000, states=256)
    assert [scans_at(affine, threads, 20000) for threads in (4, 16)] == [False, True]


@pytest.mark.parametrize(("columns", "merges"), [("counter", False), ("one_merging", True), ("all_merging", True)])
def test_the_check_of_a_table_tells_whether_an_input_merges_two_states(columns, merges):
    trans = (np.arange(16)[:, None] + np.arange(4)) % 16
    if columns == "one_merging":
        trans[3, 2] = trans[4, 2]
    elif columns == "all_merging":
        trans[:] = 0
    sdfg = before_lifting(dfa)
    LiftScans().apply_pass(sdfg, {})
    check, choice = team_choices(sdfg)
    # the check runs on any team, and its result leaves through ``counts``
    check.branches[0] = [CodeBlock("True"), check.branches[0][1]]
    sdfg.remove_node(choice)
    report = sdfg.add_state("report")
    sdfg.add_edge(check, report, dace.InterstateEdge())
    write = report.add_tasklet("write", {}, {"out"}, "out = trans_merges")
    report.add_edge(write, "out", report.add_write("counts"), None, dace.Memlet("counts[0]"))
    counts = np.zeros(16, np.int64)

    sdfg(trans=trans, symbols=np.zeros(8, np.int64), counts=counts, N=8, NS=16, NA=4)

    assert (counts[0] > 0) == merges


@pytest.mark.parametrize("program", [kmp, crc16])
def test_a_step_that_is_no_table_lookup_has_no_table_check(program):
    assert len(team_choices(versioned(program)[1])) == 1


@dace.program
def guarded_lookup(trans: dace.int64[NS, 2], gate: dace.int64[NS], symbols: dace.int64[N], visited: dace.int64[N]):
    k = 0
    for i in range(N):
        s = gate[k]
        if s > 0:
            k = trans[k, symbols[i]]
        visited[i] = k


def test_a_lookup_under_a_guard_loaded_from_a_table_has_no_table_check():
    rng = np.random.default_rng(4)
    trans, gate, symbols = rng.integers(0, 4, (4, 2)), np.array([1, 1, 0, 1]), rng.integers(0, 2, 300)
    trans[:2] %= 2  # the walk stays where the gate is open
    expected, k = np.zeros(300, np.int64), 0
    for i in range(300):
        k = trans[k, symbols[i]] if gate[k] > 0 else k
        expected[i] = k
    sdfg = guarded_lookup.to_sdfg(simplify=False)
    pipeline.canonicalize(sdfg)
    actual = np.zeros(300, np.int64)

    sdfg(trans=trans, gate=gate, symbols=symbols, visited=actual, N=300, NS=4)

    assert len(state_scans(sdfg)) == 1
    assert len(team_choices(sdfg)) == 1
    np.testing.assert_array_equal(actual, expected)


# Reproducer: the copy ``gate[k] -> s`` names ``gate`` in its memlet, so the column ``s`` passed for one free of the state
def test_a_column_the_state_picks_through_a_copied_scalar_is_no_transition_table():
    sdfg = dace.SDFG("state_picks_the_column")
    sdfg.add_array("trans", [NS, 2], dace.int64)
    sdfg.add_array("gate", [NS], dace.int64)
    sdfg.add_array("visited", [N], dace.int64)
    sdfg.add_scalar("s", dace.int64, transient=True)
    for name in ("k", "column"):
        sdfg.add_symbol(name, dace.int64)
    loop = LoopRegion("walk", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_edge(sdfg.add_state(is_start_block=True), loop, dace.InterstateEdge(assignments={"k": "0"}))
    load, picked, store = (loop.add_state(label, is_start_block=label == "load") for label in ("load", "pick", "store"))
    load.add_nedge(load.add_read("gate"), load.add_write("s"), dace.Memlet("gate[k]"))
    loop.add_edge(load, picked, dace.InterstateEdge(assignments={"column": "s"}))
    loop.add_edge(picked, store, dace.InterstateEdge(assignments={"k": "trans[k, column]"}))
    write = store.add_tasklet("write", {}, {"out"}, "out = k")
    store.add_edge(write, "out", store.add_write("visited"), None, dace.Memlet("visited[i]"))
    found = finite_state(loop)

    assert found is not None and {"s", "column", "k"} <= found.step.values
    assert transition_table(loop, found) is None


@pytest.mark.parametrize("program", [dfa, kmp, crc16])
def test_the_arm_of_a_small_team_is_the_loop_without_a_scan(program):
    choice, _ = versioned(program)
    (_, scan_arm), (otherwise, loop_arm) = choice.branches

    assert otherwise is None
    assert [type(block) for block in loop_arm.nodes()] == [LoopRegion]
    held = [
        [node for node, _ in region.all_nodes_recursive() if isinstance(node, StateScan)]
        for region in (scan_arm, loop_arm)
    ]
    assert [len(scans) for scans in held] == [1, 0]


@pytest.mark.parametrize("program", [dfa, crc16])
def test_a_second_lift_leaves_the_loop_of_a_small_team(program):
    _, sdfg = versioned(program)

    assert not LiftScans().lift_finite_scans(sdfg, {})


def test_a_loop_for_the_gpu_is_lifted_without_a_test_of_the_host_threads():
    sdfg = before_lifting(dfa)
    LiftScans(target="gpu").apply_pass(sdfg, {})

    assert len(state_scans(sdfg)) == 1
    assert not team_choices(sdfg)


@pytest.mark.parametrize("length", [0, 1, 3000, 200000])
@pytest.mark.parametrize("threads", [1, 4, 8])
def test_either_arm_counts_what_the_loop_counts(threads, length):
    rng = np.random.default_rng(length)
    trans, symbols = automaton(rng, 16, 4, length)
    pattern = np.array([0, 1, 0, 1, 1], dtype=np.int64)
    text = rng.integers(0, 2, length)
    data = rng.integers(0, 256, length).astype(np.uint8)
    counts, found, crc = np.zeros(16, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64)
    want_counts, want_found = np.zeros(16, np.int64), np.zeros(1, np.int64)
    reference_dfa(trans, symbols, want_counts)
    reference_kmp(text, pattern, failure_table(pattern), want_found)
    size = max(length, 1)
    symbols, text, data = (np.resize(a, size) if length == 0 else a for a in (symbols, text, data))
    calls = [
        (dfa, {"trans": trans, "symbols": symbols, "counts": counts, "NS": 16, "NA": 4}),
        (kmp, {"text": text, "pattern": pattern, "fail": failure_table(pattern), "found": found, "NA": 5}),
        (crc16, {"data": data, "crc": crc, "polynomial": np.int64(0x8408)}),
    ]
    runtime = ctypes.CDLL("libgomp.so.1")
    before = runtime.omp_get_max_threads()
    try:
        for program, arguments in calls:
            compiled = versioned(program)[1].compile()
            runtime.omp_set_num_threads(threads)
            compiled(**arguments, N=length)
    finally:
        runtime.omp_set_num_threads(before)

    np.testing.assert_array_equal(counts, want_counts)
    np.testing.assert_array_equal(found, want_found)
    assert crc[0] == reference_crc16(data[:length], 0x8408)


@dace.program
def packed_triangle(source: dace.float64[N, N], packed: dace.float64[N * N]):
    for i in range(N):
        k = (i + 1) * i // 2 + i
        for j in range(i, N):
            packed[k] = packed[k] + source[j, i]
            k = k + j + 1


# Reproducer: the test asked for ``N - i`` iterations to pay for ``128 * N**2`` states, so its scan arm never ran (tsvc s141)
def test_a_loop_no_longer_than_its_states_cost_is_not_lifted():
    sdfg = before_lifting(packed_triangle)
    LiftScans().lift_finite_scans(sdfg, {})

    assert not state_scans(sdfg)
    assert not team_choices(sdfg)


# Reproducer: one thread ran the scan and then the map of its states, two passes for the loop's one
def test_a_loop_inside_a_parallel_map_stays_the_loop():
    rng = np.random.default_rng(9)
    trans, rows = rng.integers(0, 8, (8, 4)), rng.integers(0, 4, (30, 700))
    expected = np.zeros(30, np.int64)
    for row, symbols in enumerate(rows):
        for symbol in symbols:
            expected[row] = trans[expected[row], symbol]
    sdfg = batched_dfa.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg)
    finalize.finalize_for_target(sdfg, "cpu")
    actual = np.zeros(30, np.int64)

    assert not state_scans(sdfg)
    # Reproducer: the loop still named the test it was the else arm of (tsvc s141)
    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert loops and not any(loop.pinned_by or loop.specialization_hint for loop in loops)
    assert "omp_get_max_threads" not in "".join(unit.clean_code for unit in sdfg.generate_code())
    assert "state_states" not in "".join(unit.clean_code for unit in sdfg.generate_code())
    sdfg(trans=trans, symbols=rows, final=actual, R=30, N=700)

    np.testing.assert_array_equal(actual, expected)


@dace.program
def crc16_and_last_byte(data: dace.uint8[N], crc: dace.int64[1], last: dace.int64[1], polynomial: dace.int64):
    c = 0xFFFF
    seen = 0
    for b in range(N):
        seen = 0xFF & data[b]
        cur_byte = seen
        for bit in range(0, 8):
            if (c & 0x0001) ^ (cur_byte & 0x0001):
                c = (c >> 1) ^ polynomial
            else:
                c = c >> 1
            cur_byte = cur_byte >> 1
    crc[0] = (c ^ 0xFFFF) & 0xFFFF
    last[0] = seen


# Reproducer: the scan of crc16's register was followed by the loop itself, whose results nothing read
@pytest.mark.parametrize(("program", "loops"), [(crc16, 0), (crc16_and_last_byte, 1)])
def test_a_loop_that_only_computes_its_state_does_not_run_after_the_scan(program, loops):
    choice, sdfg = versioned(program)
    EmptyLoopElimination().apply_pass(sdfg, {})
    scan, fallback = [branch for _, branch in choice.branches]

    assert len([block for block in scan.nodes() if isinstance(block, LoopRegion)]) == loops
    assert len([block for block in fallback.nodes() if isinstance(block, LoopRegion)]) == 1


if __name__ == "__main__":
    pytest.main([__file__])
