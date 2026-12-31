# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rows packed one after another at the exclusive prefix sum of their widths: the facts that keep the rows apart."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.scan import Scan
from dace.properties import CodeBlock
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.analysis import array_facts
from dace.transformation.passes.canonicalize.pipeline import canonicalize


def packed_rows(
    step: str | None = None,
    rebound: str | None = None,
    before_scan: str | None = None,
    width: str = "Max(0, m - i)",
    summed: str = "n",
    extent: str = "nh[j]",
) -> tuple[dace.SDFG, LoopRegion]:
    """``for j: n = nh[j]; width[i] = max(0, n - i) (``width``, over ``m = nh[j]``); start = scan(width);
    for k < n: out[start[k] : start[k] + n - k]``, and the ``k`` loop, whose rows are ``extent - k`` wide. ``step`` is a
    value stored in a container before the ``j`` loop and added to every width, ``rebound`` a value ``n`` takes between
    the scan and the ``k`` loop, ``before_scan`` one it takes between the widths and the scan, which sums ``summed`` of
    them."""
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
    store.add_mapped_tasklet("store", {"l": f"0:{extent} - k"}, {}, code, out, external_edges=True)
    return sdfg, rows


def packed_triangles(
    summand: str = "Max(0, m - k)",
    width: str = "Max(0, m - i)",
    terms: str = "nh[j]",
    extent: str = "nh[j] - k",
    guard: str = "j >= 0",
    rewrite: bool = False,
    late: bool = False,
) -> tuple[dace.SDFG, LoopRegion]:
    """:func:`packed_rows` with the rows of each ``j`` behind ``base[j]``, the exclusive prefix sum over ``j`` of
    ``total[j] = sum(summand for k < terms) if guard else 0``, and the ``j`` loop. The rows are ``extent`` wide,
    ``width`` is what the scan inside ``j`` sums.
    ``rewrite`` stores into ``nh`` between the totals and the rows. With ``late``, the scan inside ``j`` sums ``p``
    widths, and ``p`` becomes ``nh[j]`` only after it."""
    sdfg, rows = packed_rows(width=width, summed="p" if late else "n", rebound="nh[j]" if late else None)
    outer = rows.parent_graph
    for name in ("total", "base"):
        sdfg.add_transient(name, ["M"], dace.int64)
    body = dace.SDFG("species_total")
    for name in ("M", "j"):
        body.add_symbol(name, dace.int64)
    body.add_array("nh", ["M"], dace.int64)
    body.add_array("total", ["M"], dace.int64)
    body.add_scalar("sum", dace.int64, transient=True)
    zero = body.add_state("zero", is_start_block=True)
    zero.add_edge(zero.add_tasklet("zero", {}, {"o"}, "o = 0"), "o", zero.add_write("sum"), None, dace.Memlet("sum[0]"))
    branch = ControlFlowRegion("counted", sdfg=body)
    choice = ConditionalBlock("choice")
    choice.add_branch(CodeBlock(guard), branch)
    body.add_node(choice)
    body.add_edge(zero, choice, dace.InterstateEdge())
    add = branch.add_state("add", is_start_block=True)
    reduced = dace.Memlet("sum[0]", wcr="lambda a, b: a + b")
    ranges = {"k": f"0:{terms}"}
    add.add_mapped_tasklet(
        "add", ranges, {"m": dace.Memlet("nh[j]")}, f"o = {summand}", {"o": reduced}, external_edges=True
    )
    keep = body.add_state("keep")
    body.add_edge(choice, keep, dace.InterstateEdge())
    keep.add_nedge(keep.add_read("sum"), keep.add_write("total"), dace.Memlet("sum[0] -> [j]"))
    before = sdfg.start_state
    totals = sdfg.add_state_before(before, "totals", is_start_block=True)
    entry, leave = totals.add_map("species", {"j": "0:M"})
    node = totals.add_nested_sdfg(body, {"nh"}, {"total"}, {"M": "M", "j": "j"})
    whole = dace.Memlet("nh[0:M]"), dace.Memlet("total[0:M]")
    totals.add_memlet_path(totals.add_read("nh"), entry, node, dst_conn="nh", memlet=whole[0])
    totals.add_memlet_path(node, leave, totals.add_write("total"), src_conn="total", memlet=dace.Memlet("total[j]"))
    based = sdfg.add_state_after(totals, "based")
    scan = Scan("species_scan", exclusive=True)
    based.add_node(scan)
    based.add_edge(based.add_read("total"), None, scan, Scan.INPUT_CONNECTOR_NAME, whole[1])
    based.add_edge(scan, Scan.OUTPUT_CONNECTOR_NAME, based.add_write("base"), None, dace.Memlet("base[0:M]"))
    if rewrite:
        out = {"o": dace.Memlet("nh[j]")}
        sdfg.add_state_after(based, "rewrite").add_mapped_tasklet(
            "rewrite", {"j": "0:M"}, {}, "o = j", out, external_edges=True
        )
    if late:
        sdfg.add_symbol("p", dace.int64)
        next(e for e in outer.edges() if e.dst is rows).data.assignments = {"p": "nh[j]"}
        widths = next(state for state in outer.nodes() if state.label == "widths")
        next(
            n for n in widths.nodes() if isinstance(n, dace.nodes.MapEntry)
        ).map.range = dace.subsets.Range.from_string("0:p")
    rows.edges()[0].data.assignments["first"] = "base[j] + start[k]"
    store = next(state for state in rows.nodes() if state.label == "store")
    entry = next(n for n in store.nodes() if isinstance(n, dace.nodes.MapEntry))
    entry.map.range = dace.subsets.Range.from_string(f"0:{extent}")
    propagate_memlets_state(sdfg, store)
    return sdfg, outer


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


# Reproducer: the segments were read as ``nh[j]`` and the stores as ``n`` (QE vexx vkbp, ``nhnt = nh(nt)``)
def test_segments_and_stores_are_read_under_the_same_names():
    assert rows_are_apart(*packed_rows(extent="n"))


def test_segments_of_a_symbol_reassigned_since_the_scan_are_no_fact():
    assert not rows_are_apart(*packed_rows(rebound="2 * nh[j]"))
    assert not rows_are_apart(*packed_rows(rebound="2 * nh[j]", extent="n"))


# Reproducer: the width ``n - i`` was read under the ``n`` assigned after the widths were stored
def test_widths_of_a_symbol_reassigned_before_the_scan_are_no_fact():
    sdfg, rows = packed_rows(before_scan="n + 1", width="Max(0, n - i)")
    start = next(state for state in sdfg.states() if state.label == "scanned")
    assert array_facts.scan_segments(array_facts.preceding_chain(rows)[0], start, "start") is None


def counted_in_a_body(width: str) -> tuple[dace.SDFG, dace.SDFGState]:
    """``width[j] = step + max(0, nh[j])`` (``width``) by a nested SDFG in a map over ``j``, whose connectors are the
    whole containers while the memlets into it name element ``j``, and ``step`` a constant 1 stored before it."""
    sdfg = dace.SDFG("counted_in_a_body")
    for name in ("M", "j"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("nh", ["M"], dace.int64)
    sdfg.add_array("width", ["M"], dace.int64)
    sdfg.add_scalar("step", dace.int64, transient=True)
    state = sdfg.add_state("counted", is_start_block=True)
    body = dace.SDFG("body")
    for name in ("M", "j"):
        body.add_symbol(name, dace.int64)
    body.add_array("nh", ["M"], dace.int64)
    body.add_array("width", ["M"], dace.int64)
    body.add_scalar("step", dace.int64)
    inside = body.add_state("inside", is_start_block=True)
    tasklet = inside.add_tasklet("width", {"s", "m"}, {"o"}, f"o = {width}")
    inside.add_edge(inside.add_read("step"), None, tasklet, "s", dace.Memlet("step[0]"))
    inside.add_edge(inside.add_read("nh"), None, tasklet, "m", dace.Memlet("nh[j]"))
    inside.add_edge(tasklet, "o", inside.add_write("width"), None, dace.Memlet("width[j]"))
    node = state.add_nested_sdfg(body, {"nh", "step"}, {"width"}, {"M": "M", "j": "j"})
    entry, leave = state.add_map("counted", {"j": "0:M"})
    step = state.add_access("step")
    state.add_edge(state.add_tasklet("one", {}, {"o"}, "o = 1"), "o", step, None, dace.Memlet("step[0]"))
    state.add_memlet_path(step, entry, node, dst_conn="step", memlet=dace.Memlet("step[0]"))
    state.add_memlet_path(state.add_read("nh"), entry, node, dst_conn="nh", memlet=dace.Memlet("nh[j]"))
    state.add_memlet_path(node, leave, state.add_write("width"), src_conn="width", memlet=dace.Memlet("width[j]"))
    return sdfg, state


# Reproducer: the memlet into a connector was added to the index the body reads: ``nh[2*j]`` for ``nh[j]``
def test_a_connector_of_the_containers_shape_is_read_at_the_containers_index():
    _, state = counted_in_a_body("s + Max(0, m)")
    store = array_facts.iteration_store(state, "width", reads=True)
    assert (str(store.index), str(store.value)) == ("j", "step[0] + Max(0, nh[j])")


# Reproducer: the element a copy stores was read off the source's side of its memlet
def test_a_copy_stores_the_element_its_memlet_names_on_the_target():
    sdfg = dace.SDFG("copied")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_scalar("total", dace.int64)
    sdfg.add_array("offsets", ["M + 1"], dace.int64)
    loop = LoopRegion("species", "j < M", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("copy", is_start_block=True)
    state.add_nedge(state.add_read("total"), state.add_write("offsets"), dace.Memlet("total[0] -> [j + 1]"))
    store = array_facts.iteration_store(loop, "offsets")
    assert (str(store.index), store.source) == ("j + 1", "total")


# Reproducer: a hoisted constant handed to a loop's body was an unknown value inside it (QE vexx ijh)
def test_a_constant_handed_to_a_nested_sdfg_is_known_inside_it():
    _, state = counted_in_a_body("s + Max(0, m)")
    body = next(node.sdfg for node in state.nodes() if isinstance(node, dace.nodes.NestedSDFG))
    assert array_facts.constant_element([], body.start_state, "step") == 1
    assert array_facts.constant_element([], body.start_state, "nh") is None


# Reproducer: the fact took the widths past the ones the loop stores for its closed form too
def test_a_scan_of_more_widths_than_are_stored_is_no_fact():
    for summed, known in (("n", True), ("NH", False)):
        sdfg, rows = packed_rows(summed=summed)
        start = next(state for state in sdfg.states() if state.label == "scanned")
        fact = array_facts.scan_segments(array_facts.preceding_chain(rows)[0], start, "start")
        assert (fact is not None) is known, summed


# Reproducer: the total of the widths and the inner scan of the same widths were two unrelated values (QE vexx ijh)
def test_triangles_packed_at_their_totals_are_apart():
    assert rows_are_apart(*packed_triangles())


REFUSED = {
    "a width that may be negative": {"summand": "m - 2 * k", "width": "m - 2 * i", "extent": "nh[j] - 2 * k"},
    "a total over fewer rows": {"terms": "nh[j] - 1"},
    "a total of other widths": {"summand": "Max(0, m - k - 1)"},
    "a total taken under a guard the rows are not": {"guard": "j < 5"},
    "a table rewritten between the total and the rows": {"rewrite": True},
    "a scan of the count of the iteration before": {"late": True},
    "rows one element wider than their width": {"extent": "nh[j] - k + 1"},
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_triangles_whose_totals_do_not_bound_them_are_not_apart(case: str):
    assert not rows_are_apart(*packed_triangles(**REFUSED[case]))


# Later rows overwrite earlier ones here, so only the program's order gives the last value of every element
def test_overlapping_triangles_keep_the_order_of_the_program():
    sdfg, _ = packed_triangles(extent="nh[j] - k + 1")
    sdfg.name = "overlapping_triangles"
    canonicalize(sdfg, target="cpu")
    nh = np.array([3, 0, 5, 1, 4, 5, 2, 5])
    out, expected = np.zeros(400), np.zeros(400)
    base = 0
    for j, count in enumerate(nh):
        for k in range(count):
            for l in range(count - k + 1):
                expected[base + l] = j + l
            base += count - k
    sdfg(nh=nh, out=out, M=len(nh), NH=20)
    assert np.array_equal(out, expected)


if __name__ == "__main__":
    test_a_step_hoisted_out_of_the_enclosing_loop_is_a_known_width()
    test_segments_and_loop_range_are_read_under_the_same_names()
    test_segments_of_a_symbol_reassigned_since_the_scan_are_no_fact()
    test_widths_of_a_symbol_reassigned_before_the_scan_are_no_fact()
    test_a_connector_of_the_containers_shape_is_read_at_the_containers_index()
    test_a_copy_stores_the_element_its_memlet_names_on_the_target()
    test_a_constant_handed_to_a_nested_sdfg_is_known_inside_it()
    test_a_scan_of_more_widths_than_are_stored_is_no_fact()
    test_triangles_packed_at_their_totals_are_apart()
    for case in REFUSED:
        test_triangles_whose_totals_do_not_bound_them_are_not_apart(case)
    test_overlapping_triangles_keep_the_order_of_the_program()
