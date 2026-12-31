# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :class:`~dace.transformation.passes.canonicalize.idiom_recognition.lift_scans.LiftScans` (FINITE_STATE row) and the finite-state analysis."""

import ctypes
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.state_scan import StateScan, StateScanKind
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.analysis.carried_state import gf2_state
from dace.transformation.passes.analysis.finite_state import finite_state
from dace.transformation.passes.canonicalize import pipeline
from dace.transformation.passes.canonicalize.idiom_recognition import lift_scans
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans

#: The scan is under test here; ``state_scan_team_test`` tests when a loop runs it.
pytestmark = pytest.mark.usefixtures("scan_on_every_team")

N, NS, NA, NI = (dace.symbol(name, dace.int64) for name in ("N", "NS", "NA", "NI"))


@dace.program
def dfa(trans: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    state = 0
    for i in range(N):
        state = trans[state, symbols[i]]
        counts[state] += 1


@dace.program
def huffman(child: dace.int64[NI, 2], bits: dace.int64[N], counts: dace.int64[NI + 1]):
    node = 0
    for i in range(N):
        nxt = child[node, bits[i]]
        if nxt >= NI:
            counts[nxt - NI] += 1
            node = 0
        else:
            node = nxt


@dace.program
def matches(delta: dace.int64[NS, 4], accept: dace.int64[NS], text: dace.int64[N], found: dace.int64[1]):
    state = 0
    total = 0
    for i in range(N):
        state = delta[state, text[i]]
        total = total + accept[state]
    found[0] = total


@dace.program
def kmp(text: dace.int64[N], pattern: dace.int64[NA], fail: dace.int64[NA], found: dace.int64[1]):
    count = 0
    q = 0
    for i in range(N):
        while q > 0 and pattern[q] != text[i]:
            q = fail[q - 1]
        if pattern[q] == text[i]:
            q = q + 1
        if q == NA:
            count = count + 1
            q = fail[q - 1]
    found[0] = count


@dace.program
def crc16(data: dace.uint8[N], crc: dace.int64[1], polynomial: dace.int64):
    c = 0xFFFF
    for b in range(N):
        cur_byte = 0xFF & data[b]
        for bit in range(0, 8):
            if (c & 0x0001) ^ (cur_byte & 0x0001):
                c = (c >> 1) ^ polynomial
            else:
                c = c >> 1
            cur_byte = cur_byte >> 1
    crc[0] = (c ^ 0xFFFF) & 0xFFFF


@dace.program
def squared(values: dace.int64[N], out: dace.int64[1]):
    state = 1
    for i in range(N):
        state = (state * state) ^ values[i]
    out[0] = state


@dace.program
def classified(classes: dace.int64[256], trans: dace.int64[NS, NA], text: dace.int64[N], counts: dace.int64[2]):
    state = 1
    for i in range(N):
        state = trans[state, classes[text[i]]]
        if state <= 1:
            counts[state] += 1


@dace.program
def shifted(trans: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    state = 1
    for i in range(N):
        state = trans[state - 1, symbols[i]]
        counts[state - 1] += 1


@dace.program
def strided_index(trans: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    state = 0
    for i in range(N):
        state = trans[2 * state, symbols[i]]
        counts[state] += 1


@dace.program
def rewritten_table(trans: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    state = 0
    for i in range(N):
        state = trans[state, symbols[i]]
        symbols[i] = state


@dace.program
def unbounded(values: dace.int64[N], out: dace.int64[1]):
    state = 0
    for i in range(N):
        state = state + values[i]
    out[0] = state


@dace.program
def anded_state_bits(values: dace.int64[N], out: dace.int64[1]):
    state = 0x5A
    for i in range(N):
        state = (state & (state >> 1)) ^ values[i]
    out[0] = state


@dace.program
def gated_and_of_state_bits(values: dace.int64[N], out: dace.int64[1], polynomial: dace.int64):
    state = 0x5A
    for i in range(N):
        state = state ^ values[i]
        state = (state & (state >> 1)) if polynomial == 3 else state
    out[0] = state


def reference_dfa(trans, symbols, counts):
    state = 0
    for symbol in symbols:
        state = trans[state, symbol]
        counts[state] += 1


def reference_huffman(child, bits, counts):
    inner = child.shape[0]
    node = 0
    for bit in bits:
        nxt = child[node, bit]
        if nxt >= inner:
            counts[nxt - inner] += 1
            node = 0
        else:
            node = nxt


def reference_matches(delta, accept, text, found):
    state = 0
    for symbol in text:
        state = delta[state, symbol]
        found[0] += accept[state]


def reference_kmp(text, pattern, fail, found):
    q = 0
    for symbol in text:
        while q > 0 and pattern[q] != symbol:
            q = fail[q - 1]
        if pattern[q] == symbol:
            q += 1
        if q == len(pattern):
            found[0] += 1
            q = fail[q - 1]


def failure_table(pattern):
    fail = np.zeros(len(pattern), np.int64)
    k = 0
    for i in range(1, len(pattern)):
        while k > 0 and pattern[k] != pattern[i]:
            k = fail[k - 1]
        if pattern[k] == pattern[i]:
            k += 1
        fail[i] = k
    return fail


def reference_crc16(data, polynomial):
    c = 0xFFFF
    for byte in data:
        cur = int(byte)
        for bit in range(8):
            c = (c >> 1) ^ polynomial if (c ^ cur) & 1 else c >> 1
            cur >>= 1
    return (c ^ 0xFFFF) & 0xFFFF


def reference_classified(classes, trans, text, counts):
    state = 1
    for symbol in text:
        state = trans[state, classes[symbol]]
        if state <= 1:
            counts[state] += 1


def before_lifting(program) -> dace.SDFG:
    """``program`` canonicalized up to the stage that lifts loops to library nodes."""
    sdfg = program.to_sdfg(simplify=True)
    labels = pipeline.stage_labels()
    pipeline.canonicalize(sdfg, stages=labels[: labels.index(pipeline.LIFT_SEMANTICS)])
    return sdfg


def only_loop(sdfg: dace.SDFG) -> LoopRegion:
    loops = [region for region in sdfg.all_control_flow_regions(recursive=True) if isinstance(region, LoopRegion)]
    assert len(loops) == 1
    return loops[0]


def top_loop(sdfg: dace.SDFG) -> LoopRegion:
    """The one loop at the top of ``sdfg``; inner loops (a CRC's bit loop) are its body."""
    loops = [region for region in sdfg.nodes() if isinstance(region, LoopRegion)]
    assert len(loops) == 1
    return loops[0]


def state_scans(sdfg: dace.SDFG) -> list[StateScan]:
    return [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, StateScan)]


def automaton(rng: np.random.Generator, states: int, symbols: int, length: int):
    return rng.integers(0, states, (states, symbols)), rng.integers(0, symbols, length)


def test_a_table_driven_state_is_bounded_by_the_extent_it_indexes():
    sut = finite_state(only_loop(before_lifting(dfa)))

    assert sut is not None
    assert (sut.step.symbol, sut.base, sut.count) == ("state", 0, NS)
    assert sut.step.tables == {"trans", "symbols"}


def test_a_state_read_at_an_offset_starts_at_the_offset():
    sut = finite_state(only_loop(before_lifting(shifted)))

    assert sut is not None
    assert (sut.base, sut.count) == (1, NS)


@pytest.mark.parametrize("program", [strided_index, rewritten_table, unbounded])
def test_a_state_without_a_unit_stride_table_bound_or_with_a_written_table_is_not_finite(program):
    assert finite_state(only_loop(before_lifting(program))) is None


@dace.program
def two_states(trans: dace.int64[NS, NA], other: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    left = 0
    right = 1
    for i in range(N):
        left = trans[left, symbols[i]]
        right = other[right, symbols[i]]
        counts[left] += 1
        counts[right] += 1


# Reproducer: IdiomRecognition sliced CloudSC's block and level loops once per carried value and did not finish
def test_a_loop_carrying_two_states_is_refused_before_any_step_is_sliced():
    loop = only_loop(before_lifting(two_states))
    with mock.patch.object(lift_scans, "step_slices", autospec=True, side_effect=AssertionError("sliced")):
        assert lift_scans.scan_node(loop) is None


def test_the_huffman_step_keeps_the_branch_that_resets_the_node():
    sut = finite_state(only_loop(before_lifting(huffman)))

    assert sut is not None
    assert (sut.step.symbol, sut.count) == ("node", NI)
    assert {"nxt", "node"} <= sut.step.values


@dace.program
def gated_by_a_loaded_scalar(gate: dace.float64[NS], nxt: dace.int64[N], visited: dace.int64[N]):
    k = 0
    for i in range(N):
        s = gate[k]
        if s > 0:
            k = nxt[i]
        visited[i] = k


def test_the_step_keeps_a_copy_whose_memlet_names_the_table():
    """The step dropped ``gate[k] -> s``, as the memlet names ``gate``, and its guard read an ``s`` nothing declared."""
    rng = np.random.default_rng(13)
    gate, nxt = np.array([1.0, 1.0, -1.0, 1.0]), rng.integers(0, 4, 300)
    nxt[:200] %= 2  # state 2 closes the gate for good
    expected, k = np.zeros(300, np.int64), 0
    for i in range(300):
        k = nxt[i] if gate[k] > 0 else k
        expected[i] = k
    sdfg = gated_by_a_loaded_scalar.to_sdfg(simplify=False)
    pipeline.canonicalize(sdfg)
    actual = np.zeros(300, np.int64)

    sdfg(gate=gate, nxt=nxt, visited=actual, N=300, NS=4)

    assert len(state_scans(sdfg)) == 1
    np.testing.assert_array_equal(actual, expected)


def test_a_dfa_scan_leaves_a_map_and_counts_the_states_the_loop_counted():
    rng = np.random.default_rng(7)
    trans, symbols = automaton(rng, 16, 4, 3000)
    expected = np.zeros(16, np.int64)
    reference_dfa(trans, symbols, expected)
    sdfg = dfa.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg)
    actual = np.zeros(16, np.int64)

    sdfg(trans=trans, symbols=symbols, counts=actual, N=3000, NS=16, NA=4)

    assert len(state_scans(sdfg)) == 1
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    np.testing.assert_array_equal(actual, expected)


def test_a_match_count_reduction_rides_along_the_lifted_state():
    rng = np.random.default_rng(11)
    delta, text = automaton(rng, 16, 4, 3000)
    accept = rng.integers(0, 3, 16)
    expected = np.zeros(1, np.int64)
    reference_matches(delta, accept, text, expected)
    sdfg = before_lifting(matches)

    lifted = LiftScans().apply_pass(sdfg, {})
    actual = np.zeros(1, np.int64)
    sdfg(delta=delta, accept=accept, text=text, found=actual, N=3000, NS=16)

    assert lifted == 1
    np.testing.assert_array_equal(actual, expected)


def test_a_huffman_decode_through_the_scan_tallies_the_symbols_the_loop_tallied():
    rng = np.random.default_rng(3)
    child = np.array([[1, 2], [4, 5], [3, 6], [7, 8]], dtype=np.int64)
    bits = rng.integers(0, 2, 4000)
    expected = np.zeros(5, np.int64)
    reference_huffman(child, bits, expected)
    sdfg = before_lifting(huffman)

    lifted = LiftScans().apply_pass(sdfg, {})
    actual = np.zeros(5, np.int64)
    sdfg(child=child, bits=bits, counts=actual, N=4000, NI=4)

    assert lifted == 1
    np.testing.assert_array_equal(actual, expected)


def test_a_loop_shorter_than_the_block_count_still_scans_exactly():
    rng = np.random.default_rng(5)
    trans, symbols = automaton(rng, 8, 3, 5)
    expected = np.zeros(8, np.int64)
    reference_dfa(trans, symbols, expected)
    sdfg = before_lifting(dfa)
    LiftScans().apply_pass(sdfg, {})
    actual = np.zeros(8, np.int64)

    sdfg(trans=trans, symbols=symbols, counts=actual, N=5, NS=8, NA=3)

    np.testing.assert_array_equal(actual, expected)


@dace.program
def dfa_into_out(trans: dace.int64[NS, NA], symbols: dace.int64[N], out: dace.int64[NS]):
    state = 0
    for i in range(N):
        state = trans[state, symbols[i]]
        out[state] += 1


# Reproducer: LiftScans FINITE_STATE row: the seed tasklet's connector takes a name the SDFG does not use, so a pro... (c5b3712df8)
def test_a_program_with_an_array_named_out_lifts_and_counts_the_same():
    """The seed tasklet's connector must not take the name of an array of the program (max_pooling_2d's ``out``)."""
    rng = np.random.default_rng(5)
    trans, symbols = automaton(rng, 8, 3, 5)
    expected = np.zeros(8, np.int64)
    reference_dfa(trans, symbols, expected)
    sdfg = before_lifting(dfa_into_out)
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    actual = np.zeros(8, np.int64)

    sdfg(trans=trans, symbols=symbols, out=actual, N=5, NS=8, NA=3)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "implementation, schedule",
    [
        ("CPU", dace.ScheduleType.CPU_Multicore),
        ("CUDA", dace.ScheduleType.GPU_Device),
        ("pure", dace.ScheduleType.Sequential),
    ],
)
def test_each_expansion_runs_the_block_maps_on_its_device(implementation, schedule):
    sdfg = before_lifting(dfa)
    LiftScans().apply_pass(sdfg, {})
    node = state_scans(sdfg)[0]
    node.implementation = implementation

    sdfg.expand_library_nodes(recursive=False)
    block_maps = [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.label.startswith("block_")
    ]

    # table and states; the device expansions also speculate first (block_guess), the tables their fallback
    want = {"block_table", "block_states"} | ({"block_guess"} if implementation != "pure" else set())
    assert sorted(entry.map.label for entry in block_maps) == sorted(want)
    assert {entry.map.schedule for entry in block_maps} == {schedule}


@pytest.mark.parametrize("implementation", ["CPU", "CUDA", "pure"])
def test_a_gf2_scan_expands_to_python_tasklets_only(implementation):
    """A C++ tasklet hides its locals from the symbol analysis (a local ``c`` read as the program's ``c``), so every
    expansion, the GF(2) compose included, is built from Python tasklets and control flow."""
    sdfg = before_lifting(crc16)
    LiftScans().apply_pass(sdfg, {})
    (node,) = state_scans(sdfg)
    assert node.kind is StateScanKind.GF2_AFFINE
    node.implementation = implementation

    sdfg.expand_library_nodes(recursive=False)

    languages = {n.language for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)}
    assert languages == {dace.Language.Python}


def test_a_kmp_search_whose_step_holds_a_while_loop_becomes_a_map_around_it():
    rng = np.random.default_rng(13)
    text = rng.integers(0, 2, 4000)
    pattern = np.array([0, 1, 0, 1, 1], dtype=np.int64)
    fail = failure_table(pattern)
    expected = np.zeros(1, np.int64)
    reference_kmp(text, pattern, fail, expected)
    sdfg = kmp.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg)
    actual = np.zeros(1, np.int64)

    sdfg(text=text, pattern=pattern, fail=fail, found=actual, N=4000, NA=5)

    loops = [region for region in sdfg.all_control_flow_regions(recursive=True) if isinstance(region, LoopRegion)]
    assert len(state_scans(sdfg)) == 1
    # The step's search loop, counted by WhileToFor, stays one sequential loop inside the scan's step
    assert len(loops) == 1
    assert all(loop.sdfg is not sdfg for loop in loops)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu
def test_a_dfa_scan_offloaded_to_the_gpu_counts_the_states_the_loop_counted():
    import cupy  # Only present on GPU runners.

    from dace.transformation.passes.finalize import finalize

    rng = np.random.default_rng(17)
    trans, symbols = automaton(rng, 64, 4, 200000)
    expected = np.zeros(64, np.int64)
    reference_dfa(trans, symbols, expected)
    sdfg = dfa.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg, target="gpu")
    finalize.offload_to_gpu(sdfg)
    finalize.finalize_for_target(sdfg, "gpu")
    actual = cupy.zeros(64, cupy.int64)

    sdfg(trans=cupy.asarray(trans), symbols=cupy.asarray(symbols), counts=actual, N=200000, NS=64, NA=4)

    assert [node.schedule for node in state_scans(sdfg)] == [dace.ScheduleType.GPU_Device]
    np.testing.assert_array_equal(cupy.asnumpy(actual), expected)


def test_a_crc_register_is_proven_gf2_affine_with_the_polynomial_as_a_parameter():
    sut = gf2_state(top_loop(before_lifting(crc16)))

    assert sut is not None
    assert (sut.step.symbol, sut.bits) == ("c", 64)
    # A read-only scalar argument names no shape, range or access, so it is data: an input of the step
    assert "polynomial" in sut.step.tables and "polynomial" not in sut.step.values


@pytest.mark.parametrize("program", [squared, unbounded, dfa])
def test_a_step_squaring_adding_or_looking_up_its_state_is_not_gf2_affine(program):
    assert gf2_state(top_loop(before_lifting(program))) is None


def test_a_step_anding_two_state_bits_is_not_gf2_affine():
    assert gf2_state(top_loop(before_lifting(anded_state_bits))) is None
    assert gf2_state(top_loop(before_lifting(gated_and_of_state_bits))) is None


@pytest.mark.parametrize("length", [0, 1, 7, 1600, 5000])
def test_a_crc_through_the_gf2_scan_equals_the_bytewise_crc(length):
    data = np.random.default_rng(length).integers(0, 256, length).astype(np.uint8)
    sdfg = crc16.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg)
    actual = np.zeros(1, np.int64)

    sdfg(data=data, crc=actual, polynomial=np.int64(0x8408), N=length)

    assert [node.kind for node in state_scans(sdfg)] == [StateScanKind.GF2_AFFINE]
    assert actual[0] == reference_crc16(data, 0x8408)


@pytest.mark.gpu
def test_a_crc_through_the_gf2_scan_on_the_gpu_equals_the_bytewise_crc():
    import cupy  # Only present on GPU runners.

    from dace.transformation.passes.finalize import finalize

    data = np.random.default_rng(19).integers(0, 256, 100000).astype(np.uint8)
    sdfg = crc16.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg, target="gpu")
    finalize.offload_to_gpu(sdfg)
    finalize.finalize_for_target(sdfg, "gpu")
    actual = cupy.zeros(1, cupy.int64)

    sdfg(data=cupy.asarray(data), crc=actual, polynomial=np.int64(0x8408), N=100000)

    assert [node.schedule for node in state_scans(sdfg)] == [dace.ScheduleType.GPU_Device]
    assert int(actual[0]) == reference_crc16(data, 0x8408)


@pytest.mark.parametrize("states, classes", [(9, 12), (5, 4)])
def test_a_byte_classifying_automaton_counts_its_accept_and_reject_states_as_the_loop_did(states, classes):
    """The shape of UTF-8 validation (9 states, 12 byte classes) and CSV tokenizing (5 states, 4 classes): a
    class table between the input and the transition table, a start state of 1, and a count only in states 0
    and 1."""
    rng = np.random.default_rng(states)
    byte_class = rng.integers(0, classes, 256)
    trans = rng.integers(0, states, (states, classes))
    text = rng.integers(0, 256, 6000)
    expected = np.zeros(2, np.int64)
    reference_classified(byte_class, trans, text, expected)
    sdfg = classified.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg)
    actual = np.zeros(2, np.int64)

    sdfg(classes=byte_class, trans=trans, text=text, counts=actual, N=6000, NS=states, NA=classes)

    assert [node.kind for node in state_scans(sdfg)] == [StateScanKind.FINITE]
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("chunks", [1, 3, 64, 5000])
def test_the_block_count_does_not_change_the_states_a_scan_records(chunks):
    rng = np.random.default_rng(chunks)
    trans, symbols = automaton(rng, 16, 4, 3000)
    expected = np.zeros(16, np.int64)
    reference_dfa(trans, symbols, expected)
    sdfg = before_lifting(dfa)
    LiftScans().apply_pass(sdfg, {})
    state_scans(sdfg)[0].chunks = chunks
    actual = np.zeros(16, np.int64)

    sdfg(trans=trans, symbols=symbols, counts=actual, N=3000, NS=16, NA=4)

    np.testing.assert_array_equal(actual, expected)


def forms_at(sdfg: dace.SDFG, threads: int, changed: int, length: int = 100000) -> set[str]:
    """The labels of the scan's maps a team of ``threads`` runs over ``length`` iterations, with ``changed`` end states
    left moving."""
    values = {dace.symbolic.NUM_THREADS_SYMBOL: threads, "__changed": changed, "NS": 4, "N": length}
    values |= {"int_ceil": lambda a, b: -(-a // b), "min": min, "max": max}

    def visit(region) -> set[str]:
        found: set[str] = set()
        for block in region.nodes():
            if isinstance(block, ConditionalBlock):
                taken = next(
                    (body for test, body in block.branches if test is None or eval(test.as_string, {}, values)), None
                )
                found |= visit(taken) if taken is not None else set()
            elif isinstance(block, dace.SDFGState):
                found |= {n.map.label for n in block.nodes() if isinstance(n, dace.nodes.MapEntry)}
            else:
                found |= visit(block)
        return found

    (expansion,) = [
        n.sdfg
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.NestedSDFG) and "scan" in n.sdfg.name and n.sdfg.parent_sdfg is sdfg
    ]
    return visit(expansion)


# Reproducer: a speculation that failed ran every table on any team (a counter: 30 times the loop on one thread)
def test_a_failed_speculation_runs_the_tables_only_on_a_team_larger_than_their_work():
    finite = before_lifting(dfa)
    LiftScans().apply_pass(finite, {})
    state_scans(finite)[0].implementation = "CPU"
    finite.expand_library_nodes(recursive=False)

    speculation = {"block_guess", "fixup", "advance_map", "any_moved"}
    assert forms_at(finite, threads=4, changed=0) == speculation | {"final"}
    # 4 states: the tables take 5 steps per step of the loop
    assert forms_at(finite, threads=5, changed=1) == speculation | {"sequential_scan"}
    assert forms_at(finite, threads=6, changed=1) == speculation | {"block_table", "compose", "block_states"}


@pytest.mark.parametrize("threads", [1, 2, 3, 8])
@pytest.mark.parametrize("states", [4, 16])
@pytest.mark.parametrize("forgets", [True, False])
def test_a_finite_scan_is_exact_on_any_team(threads, states, forgets):
    rng = np.random.default_rng(states)
    trans, symbols = automaton(rng, states, 4, 3000)
    if not forgets:
        trans = (np.arange(states)[:, None] + np.arange(4)) % states
    expected = np.zeros(states, np.int64)
    reference_dfa(trans, symbols, expected)
    sdfg = before_lifting(dfa)
    LiftScans().apply_pass(sdfg, {})
    compiled = sdfg.compile()
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(threads)
    actual = np.zeros(states, np.int64)

    compiled(trans=trans, symbols=symbols, counts=actual, N=3000, NS=states, NA=4)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("threads", [1, 2, 3])
def test_a_gf2_scan_is_exact_on_any_team(threads):
    data = np.random.default_rng(threads).integers(0, 256, 1500).astype(np.uint8)
    sdfg = before_lifting(crc16)
    LiftScans().apply_pass(sdfg, {})
    compiled = sdfg.compile()
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(threads)
    actual = np.zeros(1, np.int64)

    compiled(data=data, crc=actual, polynomial=np.int64(0x8408), N=1500)

    assert actual[0] == reference_crc16(data, 0x8408)


# Reproducer: the work guard counted the blocks and not their iterations, so a scan cut into fewer than 256 blocks (a
# machine of fewer than 64 cores, or a stream under 65536 symbols) ran them all on one thread
def test_the_blocks_of_a_scan_run_on_a_team_however_few_they_are():
    from dace.transformation.passes.finalize import finalize

    for program in (dfa, crc16):
        sdfg = program.to_sdfg(simplify=True)
        pipeline.canonicalize(sdfg)
        finalize.finalize_for_target(sdfg, "cpu")
        assert "N" in {str(sym) for sym in state_scans(sdfg)[0].chunks.free_symbols}

        sdfg.expand_library_nodes()

        blocks = [
            node.map
            for node, _ in sdfg.all_nodes_recursive()
            if isinstance(node, dace.nodes.MapEntry) and node.map.label in ("block_guess", "block_constant", "fixup")
        ]
        assert blocks
        assert {(entry.schedule, entry.omp_parallel_if) for entry in blocks} == {
            (dace.ScheduleType.CPU_Multicore, None)
        }


# Reproducer: the chunk choice left a scan inside a parallel map at 256 chunks, each run from every state on one thread
def test_a_scan_inside_a_parallel_map_runs_in_one_chunk():
    from dace.transformation.passes.finalize import finalize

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

    assert [node.chunks for node in state_scans(sdfg)] == [1]
    sdfg(trans=trans, symbols=rows, final=actual, R=30, N=700)

    np.testing.assert_array_equal(actual, expected)


def test_a_state_scan_survives_serialization_with_its_step():
    sdfg = before_lifting(crc16)
    LiftScans().apply_pass(sdfg, {})

    sut = dace.SDFG.from_json(sdfg.to_json())

    node = state_scans(sut)[0]
    assert (node.kind, node.bits, node.state) == (StateScanKind.GF2_AFFINE, 64, "c")
    assert node.step is not None and "polynomial" in node.step.arrays
    sut.validate()


@pytest.mark.parametrize("chunks, length", [(1, 1000), (3, 1000), (256, 1600), (7, 50), (64, 6)])
def test_a_gf2_scan_whose_last_block_is_short_still_equals_the_bytewise_crc(chunks, length):
    """Lengths that do not divide into equal blocks leave one short block; its power of ``A`` is its own."""
    data = np.random.default_rng(chunks).integers(0, 256, length).astype(np.uint8)
    sdfg = before_lifting(crc16)
    LiftScans().apply_pass(sdfg, {})
    state_scans(sdfg)[0].chunks = chunks
    actual = np.zeros(1, np.int64)

    sdfg(data=data, crc=actual, polynomial=np.int64(0x8408), N=length)

    assert actual[0] == reference_crc16(data, 0x8408)


@dace.program
def last_state(trans: dace.int64[NS, NA], symbols: dace.int64[N], final: dace.int64[1]):
    state = 0
    for i in range(N):
        state = trans[state, symbols[i]]
    final[0] = state


@pytest.mark.parametrize("implementation", ["CPU", "pure"])
def test_a_table_entry_of_an_unreachable_state_may_hold_anything(implementation):
    """The blocks run from every state, the ones the program never reaches included: a missing transition of state 3
    is no index to continue from."""
    trans = np.array([[0, 1], [2, 0], [1, 2], [10**12, -(10**12)]], np.int64)
    symbols = np.random.default_rng(2).integers(0, 2, 3000)
    state = 0
    for symbol in symbols:
        state = trans[state, symbol]
    sdfg = before_lifting(last_state)
    LiftScans().apply_pass(sdfg, {})
    (node,) = state_scans(sdfg)
    node.implementation = implementation
    actual = np.zeros(1, np.int64)

    sdfg(trans=trans, symbols=symbols, final=actual, N=3000, NS=4, NA=2)

    assert actual[0] == state


@dace.program
def states_from_one(trans: dace.int64[NS, NA], symbols: dace.int64[N], seen: dace.int64[N], final: dace.int64[1]):
    state = 1
    for i in range(N):
        seen[i] = state
        state = trans[state, symbols[i]]
    final[0] = state


#: State 0, the guess every chunk but the first starts from, is never reached, and its entries are no states.
UNREACHABLE_GUESS = {
    "meets the recorded run": np.array([[10**12, -(10**12)], [1, 2], [1, 3], [1, 2]], np.int64),
    "never meets it": np.array([[10**12, -(10**12)], [2, 1], [3, 2], [1, 3]], np.int64),
}


@pytest.mark.gpu
@pytest.mark.parametrize("trans", UNREACHABLE_GUESS.values(), ids=UNREACHABLE_GUESS.keys())
@pytest.mark.parametrize("last_leaves_the_range", [False, True])
def test_a_guess_that_leaves_the_range_on_the_gpu_gives_no_state_of_the_result(trans, last_leaves_the_range):
    """A run from the guess clamps what it reads to a state. Such a state must not survive in ``seen`` or ``final``,
    and the state after the last iteration, which no table is indexed with, must stay unclamped."""
    import cupy  # Only present on GPU runners.

    from dace.transformation.passes.finalize import finalize

    trans = np.column_stack([trans, np.full(4, 4)])  # symbol 2 leads out of the range
    symbols = np.random.default_rng(23).integers(0, 2, 200000)
    if last_leaves_the_range:
        symbols[-1] = 2
    expected, state = np.zeros(200000, np.int64), 1
    for i, symbol in enumerate(symbols):
        expected[i] = state
        state = trans[state, symbol]
    sdfg = states_from_one.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg, target="gpu")
    finalize.offload_to_gpu(sdfg)
    finalize.finalize_for_target(sdfg, "gpu")
    assert [node.schedule for node in state_scans(sdfg)] == [dace.ScheduleType.GPU_Device]
    seen, final = cupy.zeros(200000, cupy.int64), cupy.zeros(1, cupy.int64)

    sdfg(trans=cupy.asarray(trans), symbols=cupy.asarray(symbols), seen=seen, final=final, N=200000, NS=4, NA=3)

    np.testing.assert_array_equal(cupy.asnumpy(seen), expected)
    assert int(final[0]) == state
    assert (state == 4) == last_leaves_the_range


def test_a_run_from_a_guess_on_the_gpu_does_not_branch_on_its_state():
    """aho_corasick, huffman_decode, csv_tokenize: a thread waited for its table read before it read the next symbol."""
    sdfg = before_lifting(last_state)
    LiftScans().apply_pass(sdfg, {})
    (node,) = state_scans(sdfg)
    node.schedule = dace.ScheduleType.GPU_Device
    node.implementation = "CUDA"
    state = node.state

    sdfg.expand_library_nodes(recursive=False)

    runs = {
        region.label: region.loop_condition.get_free_symbols()
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion) and region.label.startswith(("block_guess", "block_table"))
    }
    assert len(runs) == 2
    assert not [label for label, names in runs.items() if state in names]


def test_a_run_from_a_guess_on_the_gpu_clamps_its_state_with_one_comparison():
    """aho_corasick on an RTX 3090: a minimum and a maximum per step cost 1.25 times the time of one comparison."""
    sdfg = before_lifting(last_state)
    LiftScans().apply_pass(sdfg, {})
    (node,) = state_scans(sdfg)
    node.schedule = dace.ScheduleType.GPU_Device
    node.implementation = "CUDA"

    sdfg.expand_library_nodes(recursive=False)

    clamps = {
        edge.data.assignments[node.state]
        for sd in sdfg.all_sdfgs_recursive()
        for edge in sd.all_interstate_edges()
        if edge.src.label.endswith("_head") and node.state in edge.data.assignments
    }
    assert len(clamps) == 1
    (clamp,) = clamps
    assert clamp.count("min(") == 1 and "max(" not in clamp
    casts = SimpleNamespace(uint64=lambda value: value % 2**64, int64=int)
    for state in (0, 1, 3, 4, -1, 10**12, -(10**12), 2**32 + 2):
        kept = eval(clamp, {"dace": casts, "min": min, "NS": 4, node.state: state})
        assert kept == state if 0 <= state < 4 else 0 <= kept < 4


def test_the_chunks_of_a_gpu_scan_count_the_moved_ones_together():
    """huffman_decode: one GPU thread added up 126000 chunks in every round, a fifth of the scan's time."""
    sdfg = before_lifting(last_state)
    LiftScans().apply_pass(sdfg, {})
    (node,) = state_scans(sdfg)
    node.schedule = dace.ScheduleType.GPU_Device
    node.implementation = "CUDA"

    sdfg.expand_library_nodes(recursive=False)

    chunks = {
        n.map.label.removesuffix("_map"): n.map.range.num_elements()
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry)
    }
    assert dace.symbolic.simplify(chunks["any_moved"] - chunks["fixup"]) == 0
    assert not [r for r in sdfg.all_control_flow_regions(recursive=True) if r.label == "any_chunk"]


@pytest.mark.parametrize("implementation", ["CPU", "pure"])
@pytest.mark.parametrize("length", [0, 5, 3000])
def test_the_state_after_the_last_iteration_may_leave_the_range(implementation, length):
    """No iteration indexes a table with the last state, so it may be one past the table: an end-of-input state."""
    trans = np.array([[0, 1, 4], [2, 0, 4], [1, 3, 4], [3, 2, 4]], np.int64)
    symbols = np.random.default_rng(4).integers(0, 2, length)
    symbols[-1:] = 2
    sdfg = before_lifting(last_state)
    LiftScans().apply_pass(sdfg, {})
    (node,) = state_scans(sdfg)
    node.implementation = implementation
    actual = np.zeros(1, np.int64)

    sdfg(trans=trans, symbols=symbols, final=actual, N=length, NS=4, NA=3)

    assert actual[0] == (4 if length else 0)


R = dace.symbol("R", dace.int64)


@dace.program
def batched_dfa(trans: dace.int64[8, 4], symbols: dace.int64[R, N], final: dace.int64[R]):
    for r in dace.map[0:R]:
        state = 0
        for i in range(N):
            state = trans[state, symbols[r, i]]
        final[r] = state


def offloaded_batched_dfa() -> dace.SDFG:
    from dace.transformation.passes.finalize import finalize

    sdfg = batched_dfa.to_sdfg(simplify=True)
    pipeline.canonicalize(sdfg, target="gpu")
    finalize.offload_to_gpu(sdfg)
    return sdfg


def test_a_map_around_a_state_scan_is_the_kernel_it_runs_in():
    sdfg = offloaded_batched_dfa()

    (scan,) = state_scans(sdfg)
    kernels = [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert [str(kernel.map.range) for kernel in kernels] == ["0:R"]
    assert scan.schedule == dace.ScheduleType.Sequential


def test_a_state_scan_in_a_kernel_takes_the_block_and_keeps_its_states_where_the_lanes_share_them():
    """Each thread held its own copy of the states, which lanes splitting the scan cannot fill; in global memory, one
    slice per block, they can."""
    from dace.transformation.passes.finalize import finalize

    sdfg = offloaded_batched_dfa()
    (scan,) = state_scans(sdfg)
    (out,) = (edge.data.data for edge, _ in sdfg.all_edges_recursive() if edge.src is scan)

    finalize.finalize_for_target(sdfg, "gpu")

    assert scan.implementation == "CUDA (block)"
    assert sdfg.arrays[out].storage == dace.StorageType.GPU_Global


@pytest.mark.gpu
def test_a_state_scan_in_a_kernel_runs_on_the_block_and_matches_each_row():
    import cupy  # Only present on GPU runners.

    from dace.transformation.passes.finalize import finalize

    rng = np.random.default_rng(5)
    trans, rows = rng.integers(0, 8, (8, 4)), rng.integers(0, 4, (300, 700))
    expected = np.zeros(300, np.int64)
    for row, symbols in enumerate(rows):
        state = 0
        for symbol in symbols:
            state = trans[state, symbol]
        expected[row] = state
    sdfg = offloaded_batched_dfa()
    finalize.finalize_for_target(sdfg, "gpu")
    actual = cupy.zeros(300, cupy.int64)

    sdfg(trans=cupy.asarray(trans), symbols=cupy.asarray(rows), final=actual, R=300, N=700)

    np.testing.assert_array_equal(cupy.asnumpy(actual), expected)
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "__shared__" in code
