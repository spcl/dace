# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The per-row duplicate check gives every thread a marker of ``capacity`` slots. Thread 0 uses the DaCe-owned tag
array; every other thread keeps its own marker across calls and grows it only with ``capacity``, so a check inside a
time loop allocates nothing after its first call.
"""

import pathlib

import numpy as np

import dace
from dace import cpf_lowering
from dace.codegen.cpf import render as render_sdfg
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N")
ROWS = 4
RUNTIME = pathlib.Path(dace.__file__).parent / "runtime" / "include" / "dace"


def per_row_check_sdfg() -> dace.SDFG:
    """``count[0]`` as whether any of ``ROWS`` consecutive rows of ``ip`` repeats a value, tags in ``owner``."""
    sdfg = dace.SDFG("per_row_marker_reuse")
    sdfg.add_array("ip", [N], dace.int32)
    sdfg.add_array("count", [1], dace.int64)
    sdfg.add_array("owner", [N], dace.int64, transient=True)
    state = sdfg.add_state()
    node = ScatterConflictCheck("check", rows=ROWS)
    node.implementation = "CPU"
    node.add_out_connector(ScatterConflictCheck.SCRATCH_CONNECTOR_NAME)
    state.add_node(node)
    state.add_edge(state.add_read("ip"), None, node, ScatterConflictCheck.INPUT_CONNECTOR_NAME, dace.Memlet("ip[0:N]"))
    state.add_edge(
        node, ScatterConflictCheck.OUTPUT_CONNECTOR_NAME, state.add_write("count"), None, dace.Memlet("count[0]")
    )
    state.add_edge(
        node, ScatterConflictCheck.SCRATCH_CONNECTOR_NAME, state.add_write("owner"), None, dace.Memlet("owner[0:N]")
    )
    return sdfg


def rows_of_permutations(n: int, seed: int) -> np.ndarray:
    """``ROWS`` rows, each a permutation of ``0 .. n / ROWS - 1``: values repeat across rows, never inside one."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n // ROWS) for _ in range(ROWS)]).astype(np.int32)


# Reproducer (never remove): every thread but 0 allocated and freed its per-row marker on every call of the check
# (camera-ready item 3, cpf-workspace notes/TODO.md sec. 3)
def test_per_row_markers_are_kept_across_calls():
    sdfg = per_row_check_sdfg()
    rendering = render_sdfg(sdfg, language="c")
    for label, code in (
        ("C rendering", rendering.code),
        ("C++ rendering", cpf_lowering.INLINE_DEFINITIONS["detect_collision"]),
        ("runtime detect.h", (RUNTIME / "detect.h").read_text()),
    ):
        assert "free(mark)" not in code and ".reset(new" not in code, f"{label}: a marker is freed per call"
        assert "thread_local" in code or "_Thread_local" in code, f"{label}: no marker survives the call"

    library = build_standalone(rendering.code, sdfg.name, language="c")
    # Two sizes in a row: the second call grows the markers the first left behind
    for n, seed in ((40_000, 1), (80_000, 2)):
        for repeat in (False, True):
            ip = rows_of_permutations(n, seed)
            if repeat:
                row = 2 * (n // ROWS)
                ip[row + 5] = ip[row + 900]
            count = np.zeros(1, dtype=np.int64)
            call_standalone(library, rendering.sdfg, {"ip": ip, "count": count, "N": n})
            assert count[0] == int(repeat), (n, repeat, count)


def sized_check_sdfg() -> dace.SDFG:
    """``count[0]`` as whether ``ip`` repeats a value, with no tag array wired: the check sizes its own."""
    sdfg = dace.SDFG("sized_marker_reuse")
    sdfg.add_array("ip", [N], dace.int32)
    sdfg.add_array("count", [1], dace.int64)
    state = sdfg.add_state()
    node = ScatterConflictCheck("check")
    node.implementation = "CPU"
    state.add_node(node)
    state.add_edge(state.add_read("ip"), None, node, ScatterConflictCheck.INPUT_CONNECTOR_NAME, dace.Memlet("ip[0:N]"))
    state.add_edge(
        node, ScatterConflictCheck.OUTPUT_CONNECTOR_NAME, state.add_write("count"), None, dace.Memlet("count[0]")
    )
    return sdfg


# Reproducer (never remove): the self-sizing check malloc'd and freed its tag buffer on every call, so a check
# inside a loop (the per-row guard, which wires no tag array) allocated per row (camera-ready item 3)
def test_sized_check_keeps_its_buffer_across_calls():
    sdfg = sized_check_sdfg()
    rendering = render_sdfg(sdfg, language="c")
    for label, code in (
        ("C rendering", rendering.code),
        ("C++ rendering", cpf_lowering.INLINE_DEFINITIONS["detect_collision"]),
        ("runtime detect.h", (RUNTIME / "detect.h").read_text()),
    ):
        assert "free(owner)" not in code and "unique_ptr" not in code, f"{label}: the tag buffer is freed per call"
        assert "thread_local" in code or "_Thread_local" in code, f"{label}: no tag buffer survives the call"

    library = build_standalone(rendering.code, sdfg.name, language="c")
    # Two sizes in a row: the second call grows the buffer the first left behind
    for n, seed in ((40_000, 1), (80_000, 2)):
        for repeat in (False, True):
            ip = np.random.default_rng(seed).permutation(n).astype(np.int32)
            if repeat:
                ip[5] = ip[900]
            count = np.zeros(1, dtype=np.int64)
            call_standalone(library, rendering.sdfg, {"ip": ip, "count": count, "N": n})
            assert count[0] == int(repeat), (n, repeat, count)


if __name__ == "__main__":
    test_per_row_markers_are_kept_across_calls()
    test_sized_check_keeps_its_buffer_across_calls()
