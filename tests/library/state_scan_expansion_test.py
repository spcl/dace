# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A ``StateScan`` expansion declares scratch containers next to the node's own operands, so the scratch names must
not be names a program can give its arrays. An operand called ``full`` used to raise
``FileExistsError: Data descriptor "full" already exists in SDFG`` at the first ``add_array``.
"""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target

#: The scan is under test here; ``state_scan_team_test`` tests when a loop runs it.
pytestmark = pytest.mark.usefixtures("scan_on_every_team")

M, N, NS, NA = (dace.symbol(name, dace.int64) for name in ("M", "N", "NS", "NA"))


@dace.program
def crc16_full(full: dace.uint8[N], crc: dace.int64[1], polynomial: dace.int64):
    """A GF(2) scan whose data array has the name of a block power of the expansion."""
    c = 0xFFFF
    for b in range(N):
        cur_byte = 0xFF & full[b]
        for bit in range(0, 8):
            if (c & 0x0001) ^ (cur_byte & 0x0001):
                c = (c >> 1) ^ polynomial
            else:
                c = c >> 1
            cur_byte = cur_byte >> 1
    crc[0] = (c ^ 0xFFFF) & 0xFFFF


@dace.program
def crc16_raw(raw: dace.uint8[N], crc: dace.int64[1], polynomial: dace.int64):
    """A GF(2) scan whose data array has the name of the expansion's basis images."""
    c = 0xFFFF
    for b in range(N):
        cur_byte = 0xFF & raw[b]
        for bit in range(0, 8):
            if (c & 0x0001) ^ (cur_byte & 0x0001):
                c = (c >> 1) ^ polynomial
            else:
                c = c >> 1
            cur_byte = cur_byte >> 1
    crc[0] = (c ^ 0xFFFF) & 0xFFFF


@dace.program
def dfa_table(table: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    """A finite scan whose transition table has the name of the expansion's table of end states."""
    state = 0
    for i in range(N):
        state = table[state, symbols[i]]
        counts[state] += 1


@dace.program
def dfa_per_row(trans: dace.int64[NS, NA], symbols: dace.int64[M, N], visited: dace.int64[M, N]):
    """One finite scan per iteration of a map."""
    for r in dace.map[0:M]:
        state = 0
        for i in range(N):
            state = trans[state, symbols[r, i]]
            visited[r, i] = state


def expand_pure(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    scans = [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, StateScan)]
    assert len(scans) == 1, "the fixture is meant to lift its loop to one StateScan"
    scans[0].implementation = "pure"
    sdfg.expand_library_nodes()
    return sdfg


@pytest.mark.parametrize(("program", "operand"), [(crc16_full, "full"), (crc16_raw, "raw"), (dfa_table, "table")])
def test_a_scan_expands_when_an_operand_is_named_like_its_scratch(program, operand):
    sdfg = expand_pure(program)

    sdfg.validate()
    assert operand in sdfg.arrays


# Reproducer: every step divided the iterations by the chunks to test for the chunk's end, which doubled the time of
# aho_corasick's and huffman_decode's speculative runs
@pytest.mark.parametrize("program", [crc16_full, dfa_table])
def test_a_run_over_a_chunk_computes_the_end_of_the_chunk_once(program):
    sdfg = expand_pure(program)
    tests = [
        region.loop_condition.as_string
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion) and region.label.endswith("_iterations")
    ]

    assert tests
    assert not any("int_ceil" in test or "min(" in test for test in tests)


def test_a_scan_inside_a_map_runs_as_one_chunk_without_scratch():
    """The block tables used to be host heap arrays that a kernel around the scan could not see."""
    sdfg = expand_pure(dfa_per_row)

    assert not [name for _, name, _ in sdfg.arrays_recursive() if name.startswith("__scan_")]
    rng = np.random.default_rng(0)
    trans, symbols = rng.integers(0, 5, (5, 3)), rng.integers(0, 3, (4, 700))
    visited = np.zeros((4, 700), np.int64)
    sdfg(trans=trans, symbols=symbols, visited=visited, M=4, N=700, NS=5, NA=3)
    state = np.zeros(4, np.int64)
    for i in range(700):
        state = trans[state, symbols[:, i]]
        assert np.array_equal(visited[:, i], state)


def test_renaming_a_symbol_around_a_scan_renames_it_in_the_step():
    """The step is an SDFG of its own that reads ``symbols[r, i]`` in the row ``r`` of the map around the scan."""
    sdfg = dfa_per_row.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    ((scan, state),) = [(n, parent) for n, parent in sdfg.all_nodes_recursive() if isinstance(n, StateScan)]
    (row,) = state.entry_node(scan).map.params
    assert row in scan.free_symbols

    state.replace_dict({row: "line"})

    assert "line" in scan.free_symbols
    assert row not in scan.free_symbols
    sdfg.validate()


if __name__ == "__main__":
    for program, operand in [(crc16_full, "full"), (crc16_raw, "raw"), (dfa_table, "table")]:
        test_a_scan_expands_when_an_operand_is_named_like_its_scratch(program, operand)
    test_a_scan_inside_a_map_runs_as_one_chunk_without_scratch()
    for program in (crc16_full, dfa_table):
        test_a_run_over_a_chunk_computes_the_end_of_the_chunk_once(program)
