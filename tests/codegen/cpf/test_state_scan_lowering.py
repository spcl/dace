# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A host ``StateScan`` renders through its parallel ``CPU`` expansion, not the sequential ``pure`` one.

Rendered ``pure``, the unit does the table form's extra work -- ``(count + 1) * N`` steps for a finite scan, ``2 * N``
for a GF(2) one -- on one thread, slower than the loop the scan replaced. ``CPU`` puts the block maps on
``CPU_Multicore``; a finite scan there speculates (every chunk runs from a guess, then fix-up rounds rerun each chunk
from its predecessor's end until it meets its recorded states) and falls back on the table form only when the rounds
keep moving states. The ``CPU`` expansion reaches no runtime symbol (maps, nested SDFGs and plain tasklets), so the
standalone unit needs nothing past OpenMP.
"""

import re

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.codegen import cpf
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.codegen.cpf.conftest import build_standalone, call_standalone
from tests.corpus.automata.automata import kmp, reference_kmp

#: The scan is under test here; ``state_scan_team_test`` tests when a loop runs it.
pytestmark = pytest.mark.usefixtures("scan_on_every_team")

N, NS, NA = (dace.symbol(name, dace.int64) for name in ("N", "NS", "NA"))


@dace.program
def dfa(trans: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    state = 0
    for i in range(N):
        state = trans[state, symbols[i]]
        counts[state] += 1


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


def reference_dfa(trans: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    counts = np.zeros(trans.shape[0], np.int64)
    state = 0
    for symbol in symbols:
        state = trans[state, symbol]
        counts[state] += 1
    return counts


def reference_crc16(data: np.ndarray, polynomial: int) -> int:
    c = 0xFFFF
    for byte in data:
        cur = int(byte)
        for _ in range(8):
            c = (c >> 1) ^ polynomial if (c ^ cur) & 1 else c >> 1
            cur >>= 1
    return (c ^ 0xFFFF) & 0xFFFF


def canonical(program, name: str) -> dace.SDFG:
    """``program`` through the CPU canonicalize pipeline and its tail, with exactly one lifted ``StateScan``."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    scans = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, StateScan)]
    assert len(scans) == 1, "the fixture is meant to lift its loop to one StateScan"
    sdfg.name = name
    return sdfg


def owners(sdfg: dace.SDFG, entries: list) -> list[dace.SDFGState]:
    return [state for node, state in sdfg.all_nodes_recursive() if node in entries]


def ancestors(state: dace.SDFGState) -> list:
    """The regions around ``state``, through the nested SDFGs."""
    found = []
    block = state
    while block is not None:
        found.append(block.parent_graph)
        block = block.parent_graph
        if isinstance(block, dace.SDFG):
            block = block.parent
    return found


def parallel_block_loops(code: str) -> int:
    """How many loops over the block index ``__c`` (rendered ``c``, or ``c1`` where the program names a ``c``; a second
    loop over it ``c1_2``, as every counter is unique in the file) an OpenMP worksharing pragma opens."""
    return len(re.findall(r"#pragma omp parallel for[^\n]*\n\s*for \(int64_t c\d*(?:_\d+)? = 0;", code))


def test_a_host_state_scan_is_offered_its_cpu_expansion_first():
    sdfg = canonical(dfa, "cpf_state_scan_offer")
    node, state = next((n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, StateScan))

    offered = [name for name in cpf.renderable_implementations(node, state) if name in StateScan.implementations]

    assert offered[0] == "CPU"


@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_finite_state_scan_runs_its_block_maps_in_parallel_and_counts_what_the_loop_counted(language):
    sdfg = canonical(dfa, f"cpf_state_scan_dfa_{'c' if language == 'c' else 'cpp'}")
    rng = np.random.default_rng(23)
    trans = rng.integers(0, 16, (16, 4)).astype(np.int64)
    symbols = rng.integers(0, 4, 5000).astype(np.int64)
    counts = np.zeros(16, np.int64)

    rendering = cpf.render(sdfg, language=language)
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language=language),
        rendering.sdfg,
        {"trans": trans, "symbols": symbols, "counts": counts, "N": symbols.size, "NS": 16, "NA": 4},
    )

    # The speculative run, and the fallback's block-table and block-states maps; the fix-ups start at chunk 1.
    assert parallel_block_loops(rendering.code) == 3, rendering.code
    np.testing.assert_array_equal(counts, reference_dfa(trans, symbols))


def run_dfa(trans: np.ndarray, symbols: np.ndarray, name: str) -> np.ndarray:
    sdfg = canonical(dfa, name)
    counts = np.zeros(trans.shape[0], np.int64)
    rendering = cpf.render(sdfg, language="c")
    sizes = {"N": symbols.size, "NS": trans.shape[0], "NA": trans.shape[1]}
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language="c"),
        rendering.sdfg,
        {"trans": trans, "symbols": symbols, "counts": counts, **sizes},
    )
    return counts


def test_a_finite_scan_whose_runs_never_meet_falls_back_on_the_tables():
    """A counter modulo 16: two runs from different states never agree, so every fix-up round moves states."""
    trans = np.array([[(state + symbol) % 16 for symbol in range(4)] for state in range(16)], np.int64)
    symbols = np.random.default_rng(5).integers(0, 4, 5000).astype(np.int64)

    np.testing.assert_array_equal(run_dfa(trans, symbols, "cpf_state_scan_counter"), reference_dfa(trans, symbols))


# Reproducer: the fix-up of a reloaded SDFG re-declared the step's M as int64 next to the int its shapes gave it,
# "Inconsistent facts about M" (kmp and dfa through the HPCAgent-Bench render cache, L sweep 927097)
def test_a_reloaded_finite_scan_expands():
    sdfg = canonical(kmp, "cpf_state_scan_kmp_reloaded")
    reloaded = dace.SDFG.from_json(sdfg.to_json())

    reloaded.expand_library_nodes()

    reloaded.validate()


def kmp_failure(pattern: np.ndarray) -> np.ndarray:
    fail = np.zeros(pattern.size, np.int64)
    k = 0
    for q in range(1, pattern.size):
        while k > 0 and pattern[k] != pattern[q]:
            k = fail[k - 1]
        if pattern[k] == pattern[q]:
            k += 1
        fail[q] = k
    return fail


# Reproducer: a FINITE StateScan stepped every chunk from all count start states, (count + 1) * N steps, at a fixed
# 256 chunks (kmp, StateScan chunking handoff 2026-11-29)
def test_a_kmp_scan_speculates_with_the_tables_only_as_fallback_and_counts_straddling_matches():
    sdfg = canonical(kmp, "cpf_state_scan_kmp")
    node = next(n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, StateScan))
    assert symbolic.symstr(node.chunks) != "256", "the chunk count comes from the machine"
    expanded = canonical(kmp, "cpf_state_scan_kmp_expanded")
    expanded.expand_library_nodes()
    fallback = next(
        block
        for block in expanded.all_control_flow_blocks(recursive=True)
        if isinstance(block, ConditionalBlock) and block.label == "speculation_failed"
    )
    table_maps = [
        n
        for n, owner in expanded.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.label == "block_table"
    ]
    assert table_maps and all(fallback in ancestors(state) for state in owners(expanded, table_maps))

    rng = np.random.default_rng(11)
    pattern = np.array([1, 2, 1, 2, 3], np.int64)
    # pattern copies and overlapping near-misses every few symbols, so matches straddle every chunk boundary
    text = np.concatenate([np.concatenate([pattern, rng.integers(1, 4, rng.integers(0, 4))]) for copy in range(6000)])
    matches = np.zeros(1, np.int64)
    want = np.zeros(1, np.int64)
    reference_kmp(text, pattern, kmp_failure(pattern), want)
    rendering = cpf.render(sdfg, language="c")
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language="c"),
        rendering.sdfg,
        {"text": text, "pattern": pattern, "fail": kmp_failure(pattern), "matches": matches, "N": text.size, "M": 5},
    )
    assert matches[0] == want[0] > 0


@pytest.mark.parametrize("language", ["c", "c++"])
@pytest.mark.parametrize("length", [0, 7, 5000])
def test_a_gf2_state_scan_runs_its_block_maps_in_parallel_and_equals_the_bytewise_crc(language, length):
    sdfg = canonical(crc16, f"cpf_state_scan_crc16_{'c' if language == 'c' else 'cpp'}_{length}")
    data = np.random.default_rng(length).integers(0, 256, length).astype(np.uint8)
    crc = np.zeros(1, np.int64)

    rendering = cpf.render(sdfg, language=language)
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language=language),
        rendering.sdfg,
        {"data": data, "crc": crc, "polynomial": 0x8408, "N": length},
    )

    # The block-constant map and the block-states map; the basis-step map runs over ``__j``.
    assert parallel_block_loops(rendering.code) == 2, rendering.code
    assert crc[0] == reference_crc16(data, 0x8408)


if __name__ == "__main__":
    test_a_host_state_scan_is_offered_its_cpu_expansion_first()
    test_a_finite_scan_whose_runs_never_meet_falls_back_on_the_tables()
    test_a_reloaded_finite_scan_expands()
    test_a_kmp_scan_speculates_with_the_tables_only_as_fallback_and_counts_straddling_matches()
    for lang in ("c", "c++"):
        test_a_finite_state_scan_runs_its_block_maps_in_parallel_and_counts_what_the_loop_counted(lang)
        for size in (0, 7, 5000):
            test_a_gf2_state_scan_runs_its_block_maps_in_parallel_and_equals_the_bytewise_crc(lang, size)
