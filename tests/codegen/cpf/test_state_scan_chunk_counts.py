# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A FINITE ``StateScan`` stays exact at any chunk count, symbolic or constant, and whatever the history its automaton
keeps. Speculation is the bounded-history fast path: a chunk run from a guess meets the true run once both have read
the last ``W`` symbols, so a fix-up round reruns at most ``W`` iterations per chunk. A history longer than a chunk
(a chunk shorter than the pattern, a counter that never forgets) needs further rounds or the table fallback."""

import numpy as np
import pytest

import dace
from dace.codegen import cpf
from dace.libraries.standard.nodes.state_scan import StateScan
from tests.codegen.cpf.conftest import build_standalone, call_standalone
from tests.codegen.cpf.test_state_scan_lowering import canonical, dfa, kmp_failure, reference_dfa
from tests.corpus.automata.automata import kmp, reference_kmp

#: The scan is under test here; ``state_scan_team_test`` tests when a loop runs it.
pytestmark = pytest.mark.usefixtures("scan_on_every_team")

CHUNKS = dace.symbol("CHUNKS", dace.int64, positive=True)


def scan_node(sdfg: dace.SDFG) -> StateScan:
    return next(node for node, owner in sdfg.all_nodes_recursive() if isinstance(node, StateScan))


def run(sdfg: dace.SDFG, arguments: dict) -> None:
    rendering = cpf.render(sdfg, language="c")
    call_standalone(build_standalone(rendering.code, sdfg.name, language="c"), rendering.sdfg, arguments)


@pytest.mark.parametrize("chunks", ["machine", 2, 7, 4096, "symbolic"])
@pytest.mark.parametrize("length", [3, 40, 30000])
def test_a_kmp_scan_counts_every_match_at_any_chunk_count(chunks, length):
    """History of the pattern length (5 symbols): chunks of 2, 3 and 4 symbols are shorter than it."""
    sdfg = canonical(kmp, f"cpf_scan_kmp_{chunks}_{length}")
    extra = {}
    if chunks == "symbolic":
        scan_node(sdfg).chunks = CHUNKS
        sdfg.add_symbol("CHUNKS", dace.int64)
        extra["CHUNKS"] = 9
    elif chunks != "machine":
        scan_node(sdfg).chunks = chunks
    rng = np.random.default_rng(length)
    pattern = np.array([1, 2, 1, 2, 3], np.int64)
    text = np.concatenate(
        [np.concatenate([pattern, rng.integers(1, 4, rng.integers(0, 4))]) for repeat in range(length)]
    )
    text = text[:length]
    matches, want = np.zeros(1, np.int64), np.zeros(1, np.int64)
    reference_kmp(text, pattern, kmp_failure(pattern), want)
    run(
        sdfg,
        {
            "text": text,
            "pattern": pattern,
            "fail": kmp_failure(pattern),
            "matches": matches,
            "N": text.size,
            "M": pattern.size,
            **extra,
        },
    )
    assert matches[0] == want[0]


@pytest.mark.parametrize("chunks", [2, 7, "symbolic"])
def test_a_one_symbol_history_and_a_counter_stay_exact_at_a_constant_or_symbolic_chunk_count(chunks):
    """``k = 1``: the state is the last symbol. A counter modulo 16 never forgets and falls back on the tables."""
    memoryless = np.tile(np.arange(4, dtype=np.int64), (4, 1))
    counter = np.array([[(state + symbol) % 16 for symbol in range(4)] for state in range(16)], np.int64)
    for label, trans in (("k1", memoryless), ("counter", counter)):
        sdfg = canonical(dfa, f"cpf_scan_{label}_{chunks}")
        extra = {}
        if chunks == "symbolic":
            scan_node(sdfg).chunks = CHUNKS
            sdfg.add_symbol("CHUNKS", dace.int64)
            extra["CHUNKS"] = 5
        else:
            scan_node(sdfg).chunks = chunks
        symbols = np.random.default_rng(3).integers(0, 4, 5000).astype(np.int64)
        counts = np.zeros(trans.shape[0], np.int64)
        run(
            sdfg,
            {
                "trans": trans,
                "symbols": symbols,
                "counts": counts,
                "N": symbols.size,
                "NS": trans.shape[0],
                "NA": 4,
                **extra,
            },
        )
        np.testing.assert_array_equal(counts, reference_dfa(trans, symbols), err_msg=label)


# Reproducer: a literal chunk count of 1 rendered an empty fix-up map under an OpenMP pragma, C that does not compile
# ("not enough nested loops")
def test_one_chunk_is_a_plain_sequential_scan():
    sdfg = canonical(kmp, "cpf_scan_kmp_one_chunk")
    scan_node(sdfg).chunks = 1
    pattern = np.array([1, 2, 1, 2, 3], np.int64)
    text = np.tile(np.array([1, 2, 1, 2, 3, 2], np.int64), 50)
    matches, want = np.zeros(1, np.int64), np.zeros(1, np.int64)
    reference_kmp(text, pattern, kmp_failure(pattern), want)
    rendering = cpf.render(sdfg, language="c")
    pragmas = [line for line in rendering.code.splitlines() if "#pragma omp" in line]
    # the match count's reduction is the only parallel loop left: the scan runs in order
    assert len(pragmas) == 1 and "reduction" in pragmas[0], pragmas
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language="c"),
        rendering.sdfg,
        {"text": text, "pattern": pattern, "fail": kmp_failure(pattern), "matches": matches, "N": text.size, "M": 5},
    )
    assert matches[0] == want[0] > 0
