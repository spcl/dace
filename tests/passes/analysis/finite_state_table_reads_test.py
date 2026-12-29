# Copyright 2026-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A finite-state step reads its table index through state memlets as well as interstate assignments."""

import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.analysis.finite_state import finite_state, step_slices
from dace.transformation.passes.canonicalize import pipeline

N, NA, NB = (dace.symbol(name, dace.int64) for name in ("N", "NA", "NB"))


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
def strided_kmp(text: dace.int64[N], pattern: dace.int64[NA], fail: dace.int64[NA], found: dace.int64[1]):
    count = 0
    q = 0
    for i in range(N):
        while q > 0 and pattern[2 * q] != text[i]:
            q = fail[q - 1]
        if pattern[2 * q] == text[i]:
            q = q + 1
        if q == NA:
            count = count + 1
            q = fail[q - 1]
    found[0] = count


@dace.program
def offset_kmp(text: dace.int64[N], pattern: dace.int64[NA], fail: dace.int64[NA], found: dace.int64[1]):
    count = 0
    q = 0
    for i in range(N):
        while q > 0 and pattern[q + i] != text[i]:
            q = fail[q - 1]
        if pattern[q + i] == text[i]:
            q = q + 1
        if q == NA:
            count = count + 1
            q = fail[q - 1]
    found[0] = count


@dace.program
def loaded_offset(pattern: dace.int64[NA], offset: dace.int64[1], text: dace.int64[N], out: dace.int64[1]):
    q = 0
    for i in range(N):
        q = pattern[q + offset[0]] ^ text[i]
        offset[0] = text[i]
    out[0] = q


@dace.program
def kmp_with_wildcard(text: dace.int64[N], pattern: dace.int64[NA], fail: dace.int64[NA], found: dace.int64[1]):
    q = 0
    for i in range(N):
        while q > 0 and (text[i] == 7 or pattern[q] != text[i]):
            q = fail[q - 1]
        if pattern[q] == text[i]:
            q = q + 1
    found[0] = q


@dace.program
def wide_then_narrow(wide: dace.int64[2 * NA], narrow: dace.int64[NA], text: dace.int64[N], counts: dace.int64[2 * NA]):
    q = 0
    for i in range(N):
        x = wide[q]
        y = narrow[q]
        q = (x ^ y) ^ text[i]
        counts[q] += 1


@dace.program
def unrelated_sizes(a: dace.int64[NA], b: dace.int64[NB], text: dace.int64[N], counts: dace.int64[NA]):
    q = 0
    for i in range(N):
        x = a[q]
        y = b[q]
        q = (x ^ y) ^ text[i]
        counts[q] += 1


@dace.program
def foreign_table(text: dace.int64[N], pattern: dace.int64[NA], other: dace.int64[2 * NA], found: dace.int64[2]):
    q = 0
    for i in range(N):
        if other[q] > 0:
            found[1] = 1
        if pattern[q] == text[i]:
            q = q + 1
    found[0] = q


def before_lifting(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    labels = pipeline.stage_labels()
    pipeline.canonicalize(sdfg, stages=labels[: labels.index(pipeline.LIFT_SEMANTICS)])
    return sdfg


def top_loop(sdfg: dace.SDFG) -> LoopRegion:
    (loop,) = [region for region in sdfg.nodes() if isinstance(region, LoopRegion)]
    return loop


def test_a_kmp_step_is_bounded_by_a_table_read_on_a_state_memlet():
    sut = finite_state(top_loop(before_lifting(kmp)))

    assert sut is not None
    assert (sut.step.symbol, sut.base, sut.count) == ("q", 0, NA)


def test_a_state_memlet_read_at_a_non_unit_stride_is_not_a_bound():
    assert finite_state(top_loop(before_lifting(strided_kmp))) is None


@pytest.mark.parametrize("program", [offset_kmp, loaded_offset])
def test_a_read_at_an_offset_the_loop_changes_is_not_a_bound(program):
    assert finite_state(top_loop(before_lifting(program))) is None


def test_a_read_under_a_second_condition_of_the_short_circuit_is_not_a_bound():
    """Where the text holds the wildcard, the match reads no pattern element, so ``q == NA`` is legal there."""
    assert finite_state(top_loop(before_lifting(kmp_with_wildcard))) is None


@pytest.mark.parametrize("program", [wide_then_narrow, foreign_table])
def test_the_range_is_the_one_every_table_read_allows(program):
    sut = finite_state(top_loop(before_lifting(program)))

    assert sut is not None
    assert (sut.step.symbol, sut.base, sut.count) == ("q", 0, NA)


def test_step_tables_whose_sizes_do_not_compare_give_no_range():
    assert finite_state(top_loop(before_lifting(unrelated_sizes))) is None


def table_loop(guard: str) -> tuple[dace.SDFG, LoopRegion]:
    """``for i: <read table[q]>; q = q + step[i]`` with the read built as ``guard`` says."""
    sdfg = dace.SDFG("table_loop")
    for name in ("N", "M", "q"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("table", [8], dace.int64)
    sdfg.add_array("step", ["N"], dace.int64)
    sdfg.add_array("out", ["M"], dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"q": "0"}))
    body = loop.add_state("body", is_start_block=True)
    tail = loop.add_state("tail")
    loop.add_edge(body, tail, dace.InterstateEdge(assignments={"q": "q + step[i]"}))
    memlet = dace.Memlet("table[q]", dynamic=guard == "dynamic")
    if guard == "map":
        body.add_mapped_tasklet(
            "read", {"j": "0:M"}, {"v": memlet}, "o = v", {"o": dace.Memlet("out[j]")}, external_edges=True
        )
        (entry,) = body.scope_entries()
        (outer,) = body.in_edges(entry)
        outer.data = dace.Memlet("table[q]")
    else:
        read = body.add_tasklet("read", {"v": None}, {"o": None}, "o = v")
        body.add_edge(body.add_read("table"), None, read, "v", memlet)
        body.add_edge(read, "o", body.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg, loop


@pytest.mark.parametrize("guard, bounded", [("plain", True), ("dynamic", False), ("map", False)])
def test_only_a_read_that_always_happens_is_a_bound(guard, bounded):
    """A map may have no iteration and a dynamic memlet may move nothing."""
    sdfg, loop = table_loop(guard)
    sdfg.validate()

    assert (finite_state(loop) is not None) == bounded


@pytest.mark.parametrize("writer", ["copy", "wcr", "map"])
def test_a_step_reading_a_scalar_it_cannot_replay_is_no_step(writer):
    """``x`` is written by the body, not an input of the step: a map or a WCR store into it cannot run alone."""
    sdfg, loop = table_loop("plain")
    sdfg.add_scalar("x", dace.int64, transient=True)
    (body, tail) = loop.nodes()
    before = loop.add_state_before(body, "before", is_start_block=True)
    if writer == "map":
        before.add_mapped_tasklet(
            "sum",
            {"j": "0:N"},
            {"v": dace.Memlet("step[j]")},
            "o = v",
            {"o": dace.Memlet("x[0]", wcr="lambda a, b: a + b")},
            external_edges=True,
        )
    else:
        wcr = "lambda a, b: a + b" if writer == "wcr" else None
        load = before.add_tasklet("load", {"v": None}, {"o": None}, "o = v")
        before.add_edge(before.add_read("step"), None, load, "v", dace.Memlet("step[i]"))
        before.add_edge(load, "o", before.add_write("x"), None, dace.Memlet("x[0]", wcr=wcr))
    loop.edges_between(body, tail)[0].data.assignments["q"] = "q + x"

    steps = step_slices(loop)

    assert [step.symbol for step in steps] == (["q"] if writer == "copy" else [])
    assert all("x" in step.values for step in steps)


def test_the_symbol_a_data_read_is_indexed_by_belongs_to_the_step():
    """``x = step[k]`` with ``k`` carried: the step of ``q`` reads another carried value through a memlet."""
    sdfg, loop = table_loop("plain")
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_scalar("x", dace.int64, transient=True)
    (body, tail) = loop.nodes()
    before = loop.add_state_before(body, "before", is_start_block=True)
    before.add_nedge(before.add_read("step"), before.add_write("x"), dace.Memlet("step[k]"))
    loop.edges_between(body, tail)[0].data.assignments.update({"q": "q + x", "k": "k + q"})

    assert "q" not in [step.symbol for step in step_slices(loop)]


def test_a_scalar_carried_through_an_interstate_edge_is_carried():
    """``q = q + x`` on an edge reads the ``x`` an earlier iteration stored: ``q`` alone is no step."""
    sdfg, loop = table_loop("plain")
    sdfg.add_scalar("x", dace.int64, transient=True)
    (body, tail) = loop.nodes()
    store = tail.add_tasklet("store", {"v": None}, {"o": None}, "o = v")
    tail.add_edge(tail.add_read("step"), None, store, "v", dace.Memlet("step[i]"))
    tail.add_edge(store, "o", tail.add_write("x"), None, dace.Memlet("x[0]"))
    loop.edges_between(body, tail)[0].data.assignments["q"] = "q + x"

    assert "q" not in [step.symbol for step in step_slices(loop)]


def test_a_read_after_a_branch_that_assigns_the_symbol_is_not_a_bound():
    """``if i > 0: q = q + 16`` runs before the read, so ``table[q]`` bounds the new ``q``, not the carried one."""
    sdfg, loop = table_loop("plain")
    (body, _) = loop.nodes()
    branch = ControlFlowRegion("advance", sdfg=sdfg)
    first = branch.add_state("first", is_start_block=True)
    branch.add_edge(first, branch.add_state("second"), dace.InterstateEdge(assignments={"q": "q + 16"}))
    choice = ConditionalBlock("choice", sdfg=sdfg)
    choice.add_branch(CodeBlock("i > 0"), branch)
    loop.add_node(choice, is_start_block=True)
    loop.add_edge(choice, body, dace.InterstateEdge())
    sdfg.validate()

    assert finite_state(loop) is None


if __name__ == "__main__":
    test_a_kmp_step_is_bounded_by_a_table_read_on_a_state_memlet()
    test_a_state_memlet_read_at_a_non_unit_stride_is_not_a_bound()
    test_a_read_at_an_offset_the_loop_changes_is_not_a_bound(offset_kmp)
    test_a_read_at_an_offset_the_loop_changes_is_not_a_bound(loaded_offset)
    test_a_read_under_a_second_condition_of_the_short_circuit_is_not_a_bound()
    test_the_range_is_the_one_every_table_read_allows(wide_then_narrow)
    test_the_range_is_the_one_every_table_read_allows(foreign_table)
    test_step_tables_whose_sizes_do_not_compare_give_no_range()
    test_only_a_read_that_always_happens_is_a_bound("plain", True)
    test_only_a_read_that_always_happens_is_a_bound("dynamic", False)
    test_only_a_read_that_always_happens_is_a_bound("map", False)
    test_a_step_reading_a_scalar_it_cannot_replay_is_no_step("copy")
    test_a_step_reading_a_scalar_it_cannot_replay_is_no_step("wcr")
    test_a_step_reading_a_scalar_it_cannot_replay_is_no_step("map")
    test_the_symbol_a_data_read_is_indexed_by_belongs_to_the_step()
    test_a_scalar_carried_through_an_interstate_edge_is_carried()
    test_a_read_after_a_branch_that_assigns_the_symbol_is_not_a_bound()
