# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rows packed one after another at the exclusive prefix sum of their widths: the facts that keep the rows apart."""

import dace
from dace.libraries.standard.nodes.scan import Scan
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import array_facts


def packed_rows(
    step: str | None = None,
    rebound: str | None = None,
    before_scan: str | None = None,
    width: str = "Max(0, m - i)",
    summed: str = "n",
) -> tuple[dace.SDFG, LoopRegion]:
    """``for j: n = nh[j]; width[i] = max(0, n - i) (``width``, over ``m = nh[j]``); start = scan(width); for k < n: out[start[k] : start[k] + n - k]``,
    and the ``k`` loop. ``step`` is a value stored in a container before the ``j`` loop and added to every width,
    ``rebound`` a value ``n`` takes between the scan and the ``k`` loop, ``before_scan`` one it takes between the widths
    and the scan, which sums ``summed`` of them."""
    sdfg = dace.SDFG("packed_rows")
    for name in ("M", "NH", "n", "first"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("nh", ["M"], dace.int64)
    sdfg.add_array("out", ["NH * NH"], dace.float64)
    sdfg.add_transient("width", ["NH"], dace.int64)
    sdfg.add_transient("start", ["NH"], dace.int64)
    before = sdfg.add_state("before", is_start_block=True)
    inputs = {}
    if step is not None:
        sdfg.add_scalar("step", dace.int64, transient=True)
        constant = before.add_tasklet("step", {}, {"o"}, f"o = {step}")
        before.add_edge(constant, "o", before.add_write("step"), None, dace.Memlet("step[0]"))
        inputs = {"s": dace.Memlet("step[0]")}
    outer = LoopRegion("species", "j < M", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer)
    sdfg.add_edge(before, outer, dace.InterstateEdge())
    entry = outer.add_state("entry", is_start_block=True)
    widths = outer.add_state("widths")
    outer.add_edge(entry, widths, dace.InterstateEdge(assignments={"n": "nh[j]"}))
    inputs["m"] = dace.Memlet("nh[j]")
    code = "o = " + ("s + " if step is not None else "") + width
    widths.add_mapped_tasklet("widths", {"i": "0:n"}, inputs, code, {"o": dace.Memlet("width[i]")}, external_edges=True)
    scanned = outer.add_state("scanned")
    outer.add_edge(widths, scanned, dace.InterstateEdge(assignments={} if before_scan is None else {"n": before_scan}))
    scan = Scan("scan", exclusive=True)
    scanned.add_node(scan)
    scanned.add_edge(
        scanned.add_read("width"), None, scan, Scan.INPUT_CONNECTOR_NAME, dace.Memlet(f"width[0:{summed}]")
    )
    scanned.add_edge(
        scan, Scan.OUTPUT_CONNECTOR_NAME, scanned.add_write("start"), None, dace.Memlet(f"start[0:{summed}]")
    )
    rows = LoopRegion("rows", "k < n", "k", "k = 0", "k = k + 1")
    outer.add_node(rows)
    outer.add_edge(scanned, rows, dace.InterstateEdge(assignments={} if rebound is None else {"n": rebound}))
    bind = rows.add_state("bind", is_start_block=True)
    store = rows.add_state("store")
    rows.add_edge(bind, store, dace.InterstateEdge(assignments={"first": "start[k]"}))
    code, out = "o = j + l", {"o": dace.Memlet("out[first + l]")}
    store.add_mapped_tasklet("store", {"l": "0:nh[j] - k"}, {}, code, out, external_edges=True)
    return sdfg, rows


def rows_are_apart(sdfg: dace.SDFG, rows: LoopRegion) -> bool:
    return array_facts.conflict_free_under_facts(sdfg, rows, "out") is not None


# Reproducer: the constant was looked up only in the blocks before the scan in its own loop body (QE vexx ijh)
def test_a_step_hoisted_out_of_the_enclosing_loop_is_a_known_width():
    sdfg, rows = packed_rows(step="0")
    start = next(state for state in sdfg.states() if state.label == "scanned")
    chain, _ = array_facts.preceding_chain(rows)
    assert array_facts.scan_segments(chain, start, "start") is not None
    sdfg, rows = packed_rows(step="M")
    start = next(state for state in sdfg.states() if state.label == "scanned")
    assert array_facts.scan_segments(array_facts.preceding_chain(rows)[0], start, "start") is None


# Reproducer: the loop's range was read as ``nh[j]`` and the segments as ``n``, two unrelated values (QE vexx ijh)
def test_segments_and_loop_range_are_read_under_the_same_names():
    assert rows_are_apart(*packed_rows())
    assert rows_are_apart(*packed_rows(step="0"))


def test_segments_of_a_symbol_reassigned_since_the_scan_are_no_fact():
    assert not rows_are_apart(*packed_rows(rebound="2 * nh[j]"))


# Reproducer: the width ``n - i`` was read under the ``n`` assigned after the widths were stored
def test_widths_of_a_symbol_reassigned_before_the_scan_are_no_fact():
    sdfg, rows = packed_rows(before_scan="n + 1", width="Max(0, n - i)")
    start = next(state for state in sdfg.states() if state.label == "scanned")
    assert array_facts.scan_segments(array_facts.preceding_chain(rows)[0], start, "start") is None


# Reproducer: the fact took the widths past the ones the loop stores for its closed form too
def test_a_scan_of_more_widths_than_are_stored_is_no_fact():
    for summed, known in (("n", True), ("NH", False)):
        sdfg, rows = packed_rows(summed=summed)
        start = next(state for state in sdfg.states() if state.label == "scanned")
        fact = array_facts.scan_segments(array_facts.preceding_chain(rows)[0], start, "start")
        assert (fact is not None) is known, summed


if __name__ == "__main__":
    test_a_step_hoisted_out_of_the_enclosing_loop_is_a_known_width()
    test_segments_and_loop_range_are_read_under_the_same_names()
    test_segments_of_a_symbol_reassigned_since_the_scan_are_no_fact()
    test_widths_of_a_symbol_reassigned_before_the_scan_are_no_fact()
    test_a_scan_of_more_widths_than_are_stored_is_no_fact()
