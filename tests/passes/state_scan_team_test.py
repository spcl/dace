# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""When a finite-state or GF(2) loop runs its state scan: on a CPU team the scan pays on, else the loop runs as it was."""

import ctypes

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize import pipeline
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans
from dace.transformation.passes.finalize import finalize
from tests.passes.loop_to_state_scan_test import (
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
    (choice,) = team_choices(sdfg)
    return choice, sdfg


def scans_at(choice: ConditionalBlock, threads: int, length: int) -> bool:
    test = choice.branches[0][0].as_string
    return bool(eval(test, {}, {dace.symbolic.NUM_THREADS_SYMBOL: threads, "N": length, "NS": 4}))


# Reproducer: on one thread a KMP search took 2.3 times and a DFA 2.1 times the loop's time, on two threads 2.0 and 1.6
@pytest.mark.parametrize(("program", "work"), [(dfa, 3), (kmp, 3), (crc16, 2)])
def test_a_loop_runs_its_scan_only_on_more_threads_than_the_scan_does_steps(program, work):
    choice, _ = versioned(program)

    assert [scans_at(choice, threads, 10**8) for threads in (1, work, work + 1, 16)] == [False, False, True, True]
    assert not scans_at(choice, threads=16, length=1000)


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
    assert "state_states" not in "".join(unit.clean_code for unit in sdfg.generate_code())
    sdfg(trans=trans, symbols=rows, final=actual, R=30, N=700)

    np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    pytest.main([__file__])
