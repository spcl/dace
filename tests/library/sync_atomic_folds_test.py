# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A worksharing loop and later work of its team need no barrier between them where both only fold into one container
with atomics of one commutative operator."""

import pytest

import dace
from dace import dtypes
from dace.libraries.standard.nodes.sync import nowait_violations

SUM = "lambda a, b: a + b"


def two_folds(first: str = SUM, then: str = SUM) -> dace.SDFGState:
    """Two worksharing loops over other ranges, each folding every iteration into ``out[0]``."""
    sdfg = dace.SDFG("sync_two_folds")
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    out, done = state.add_access("out"), None
    for label, size, wcr in (("first", 8, first), ("then", 16, then)):
        entry, exit_ = state.add_map(label, {f"{label}_i": f"0:{size}"}, schedule=dtypes.ScheduleType.CPU_Multicore)
        tasklet = state.add_tasklet(label, {}, {"__out"}, "__out = 1")
        state.add_nedge(entry, tasklet, dace.Memlet())
        written = state.add_access("out") if label == "first" else out
        state.add_memlet_path(tasklet, exit_, written, src_conn="__out", memlet=dace.Memlet("out[0]", wcr=wcr))
        if done is not None:
            state.add_nedge(done, entry, dace.Memlet())
        done = written
    return state


def refused(state: dace.SDFGState) -> list[str]:
    return [later.map.label for _, later, _, _ in nowait_violations(state)]


@pytest.mark.parametrize("wcr", [SUM, "lambda a, b: a * b", "lambda a, b: min(a, b)", "lambda a, b: a | b"])
def test_atomic_folds_of_one_commutative_operator_need_no_barrier(wcr: str):
    assert not refused(two_folds(wcr, wcr))


@pytest.mark.parametrize("wcr", ["lambda a, b: a - b", "lambda a, b: a + 2 * b", "lambda a, b: b"])
def test_an_operator_that_does_not_commute_needs_one(wcr: str):
    assert refused(two_folds(wcr, wcr)) == ["then"]


def test_two_different_operators_need_one():
    assert refused(two_folds(SUM, "lambda a, b: a * b")) == ["then"]


@pytest.mark.parametrize("label", ["first", "then"])
def test_a_plain_update_needs_one(label: str):
    state = two_folds()
    for edge in state.edges():
        if isinstance(edge.src, dace.nodes.Tasklet) and edge.src.label == label:
            edge.data.wcr_nonatomic = True
    assert refused(state) == ["then"]


def test_a_reader_of_the_folded_container_needs_one():
    state = two_folds()
    sdfg = state.sdfg
    sdfg.add_array("seen", [1], dace.float64)
    folded = next(n for n in state.sink_nodes() if n.data == "out")
    tasklet = state.add_tasklet("reader", {"__in"}, {"__out"}, "__out = __in")
    state.add_edge(folded, None, tasklet, "__in", dace.Memlet("out[0]"))
    state.add_edge(tasklet, "__out", state.add_access("seen"), None, dace.Memlet("seen[0]"))
    assert [later.label for _, later, _, _ in nowait_violations(state)] == ["reader", "reader"]


# Reproducer (never remove): loops over one range that both touch out[0] counted as distance zero, though every
# thread reaches that element (sync distance_zero_refusal, B12 review)
def test_one_element_shared_by_all_iterations_is_not_distance_zero():
    sdfg = dace.SDFG("sync_shared_element")
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("seen", [8], dace.float64)
    state = sdfg.add_state()
    out = state.add_access("out")
    _, first, _ = state.add_mapped_tasklet(
        "first",
        {"i": "0:8"},
        {},
        "__out = 1",
        {"__out": dace.Memlet("out[0]", wcr=SUM)},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        output_nodes={"out": out},
        external_edges=True,
    )
    _, then, _ = state.add_mapped_tasklet(
        "then",
        {"i": "0:8"},
        {"__in": dace.Memlet("out[0]")},
        "__out = __in",
        {"__out": dace.Memlet("seen[i]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        input_nodes={"out": out},
        external_edges=True,
    )
    for entry in (first, then):
        entry.map.schedule = entry.map.schedule.replace(schedule=dtypes.OMPScheduleType.Static)

    assert [name for _, _, name, _ in nowait_violations(state)] == ["out"]


if __name__ == "__main__":
    for operator in (SUM, "lambda a, b: a * b", "lambda a, b: min(a, b)", "lambda a, b: a | b"):
        test_atomic_folds_of_one_commutative_operator_need_no_barrier(operator)
    for operator in ("lambda a, b: a - b", "lambda a, b: a + 2 * b", "lambda a, b: b"):
        test_an_operator_that_does_not_commute_needs_one(operator)
    test_two_different_operators_need_one()
    test_a_plain_update_needs_one("first")
    test_a_plain_update_needs_one("then")
    test_a_reader_of_the_folded_container_needs_one()
    test_one_element_shared_by_all_iterations_is_not_distance_zero()
