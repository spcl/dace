# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :func:`classify_scan` and :class:`LiftScans`: one test program per scan row, plus negatives."""

import dataclasses
from unittest import mock

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.libraries.standard.nodes.scan import Scan, ScanOp
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_to_map import LoopLift
from dace.transformation.passes.canonicalize.idiom_recognition import lift_scans
from dace.transformation.passes.canonicalize.idiom_recognition.carried import (
    ScanRow,
    carried_values,
    classify_scan,
)
from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans

N = dace.symbol("N")
NS = dace.symbol("NS")
NA = dace.symbol("NA")


def loops_of(sdfg: dace.SDFG) -> list[LoopRegion]:
    """Every loop of ``sdfg``, outer before inner."""
    return [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]


def by_container(loop: LoopRegion) -> dict[str, object]:
    """The carried values of ``loop`` keyed by container, first update wins."""
    table: dict[str, object] = {}
    for carried in carried_values(loop):
        table.setdefault(carried.container, carried)
    return table


@dace.program
def prefix_sum(out: dace.float64[N + 1], delta: dace.float64[N]):
    for i in range(N):
        out[i + 1] = out[i] + delta[i]


def test_classify_scan_affine_array():
    """LoopToScan: ``out[i + 1] = out[i] + delta[i]`` is an affine scan over a moving subset."""
    sdfg = prefix_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["out"]) is ScanRow.AFFINE


@dace.program
def running_prefix(a: dace.float64[N], b: dace.float64[N], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        a[i] = s
        s = s + b[i]
    out[0] = s


def test_classify_scan_affine_scalar():
    """LoopToScan (scalar carry): ``a[i] = s; s = s + b[i]`` is an affine scan the body reads."""
    sdfg = running_prefix.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["s"]) is ScanRow.AFFINE


@dace.program
def doubling(out: dace.float64[N + 1]):
    out[0] = 1.0
    for i in range(N):
        out[i + 1] = out[i] + out[i]


def test_classify_scan_doubled_carry_is_affine():
    """SymPy reads ``out[i] + out[i]`` as ``2 * out[i]``: scaling is a product fold, an affine scan."""
    sdfg = doubling.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["out"]) is ScanRow.AFFINE


def test_classify_scan_linear_recurrence():
    """LoopToScan (affine map): ``2 * x + 1`` is linear in the carry but no fold.

    Synthetic: the frontend splits a multi-op update across tasklets, so the analysis never sees
    ``a * x + b`` with a nonzero ``b`` end to end; the 13-S tickets feed the row from the value
    walk instead. The shape itself (``split_linear_in_carry`` with no fold head) is the row.
    """
    sdfg = doubling.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    linear = dataclasses.replace(by_container(loop)["out"], update=symbolic.pystr_to_symbolic("2 * acc_prev + 1"))
    assert classify_scan(linear) is ScanRow.LINEAR_RECURRENCE


@dace.program
def guarded_counter(a: dace.float64[N], m: dace.float64[N], start: dace.float64[N]):
    s = 0.0
    for i in range(N):
        start[i] = s
        if m[i] > 0.0:
            s = s + a[i]


def test_classify_scan_counter():
    """LiftScans (COUNTER row): a guarded ``s = s + a[i]`` bump the body reads is a counter, not an affine scan."""
    sdfg = guarded_counter.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["s"]) is ScanRow.COUNTER


@dace.program
def compact(a: dace.float64[N], b: dace.float64[N], jout: dace.int64[1]):
    j = -1
    for i in range(N):
        if b[i] > 0.0:
            j = j + 1
            a[j] = b[i]
    jout[0] = j


def test_classify_scan_compaction():
    """LiftScans: a guarded fresh store at the carried cursor ``j`` is a compaction."""
    sdfg = compact.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["a"]) is ScanRow.COMPACTION


@dace.program
def automaton(trans: dace.int64[NS, NA], symbols: dace.int64[N], state: dace.int64[1], counts: dace.int64[NS]):
    state[0] = 0
    for i in range(N):
        state[0] = trans[state[0], symbols[i]]
        counts[state[0]] += 1


def test_classify_scan_finite_state():
    """LiftScans FINITE_STATE row: ``state = trans[state, symbols[i]]`` advances by a loop-defined table read."""
    sdfg = automaton.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["state"]) is ScanRow.FINITE_STATE


@dace.program
def scalar_sum(a: dace.float64[N], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        s = s + a[i]
    out[0] = s


def test_classify_scan_reduction_is_none():
    """Task 12 owns values the body never reads: a plain sum is no scan."""
    sdfg = scalar_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["s"]) is None


def test_classify_scan_opaque_guard_is_counter():
    """An opaque guard still guards: a fold under ``symbol("guard")`` is a counter, never affine."""
    sdfg = running_prefix.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    opaque = dataclasses.replace(by_container(loop)["s"], guard=symbolic.pystr_to_symbolic("guard"))
    assert classify_scan(opaque) is ScanRow.COUNTER


@dace.program
def square(out: dace.float64[N + 1]):
    out[0] = 1.5
    for i in range(N):
        out[i + 1] = out[i] * out[i]


def test_classify_scan_nonlinear_is_none():
    """``out[i + 1] = out[i] * out[i]`` is quadratic in the carry: neither a fold nor linear."""
    sdfg = square.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["out"]) is None


@dace.program
def masked_copy(a: dace.float64[N], b: dace.float64[N], m: dace.float64[N]):
    for i in range(N):
        if m[i] > 0.0:
            a[i] = b[i]


def test_classify_scan_masked_copy_is_none():
    """A guarded fresh store at the loop variable names no cursor: a masked copy, not a compaction."""
    sdfg = masked_copy.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["a"]) is None


@dace.program
def stale(table: dace.float64[N], t: dace.float64[N], s: dace.float64[1]):
    s[0] = 0.0
    for i in range(N):
        t[i] = s[0]
        s[0] = table[i]


def test_classify_scan_input_store_is_none():
    """``s = table[i]`` stores an input, not a state derived from ``s``: last-wins, not finite-state."""
    sdfg = stale.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify_scan(by_container(loop)["s"]) is None


def test_lift_scans_default_params():
    """The pass carries the ``recurrence_recognizers`` parameters: interchange on, CPU target."""
    assert LiftScans().interchange_carry_with_map is True
    assert LiftScans().target == "cpu"
    assert LiftScans(interchange_carry_with_map=False, target="gpu").target == "gpu"


def test_lift_scans_lifts_a_compaction():
    """The finite-state program decides only; the compaction program lifts natively and validates."""
    sdfg = automaton.to_sdfg(simplify=True)
    assert LiftScans().apply_pass(sdfg, {}) is None
    sdfg.validate()
    sdfg = compact.to_sdfg(simplify=True)
    assert LiftScans().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert not [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]


def test_lift_scans_lifts_the_affine_row():
    """13-S4a: the affine array-carry program lifts to one inclusive SUM scan matching the sequential oracle."""
    sdfg = prefix_sum.to_sdfg(simplify=True)
    assert LiftScans().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    scans = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Scan)]
    assert len(scans) == 1
    assert scans[0].op is ScanOp.SUM
    assert scans[0].exclusive is False
    assert len(loops_of(sdfg)) == 1
    n = 16
    delta = np.random.default_rng(0).uniform(-1.0, 1.0, size=n)
    got = np.zeros(n + 1)
    got[0] = 0.5
    expected = got.copy()
    for i in range(n):
        expected[i + 1] = expected[i] + delta[i]
    sdfg(out=got, delta=delta, N=n)
    assert np.allclose(got, expected)


def two_state_loop(second: bool) -> LoopRegion:
    """A loop that carries the state ``q = table[q, i]`` and, with ``second``, ``r = table[r, i]`` too."""
    sdfg = dace.SDFG("two_state_loop")
    sdfg.add_array("table", [4, N], dace.int64)
    for name in ("i", "q", "r"):
        sdfg.add_symbol(name, dace.int64)
    loop = LoopRegion("walk", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    assignments = {"q": "table[q, i]", **({"r": "table[r, i]"} if second else {})}
    loop.add_edge(loop.add_state(is_start_block=True), loop.add_state(), dace.InterstateEdge(assignments=assignments))
    return loop


def test_a_loop_carrying_two_states_is_not_sliced():
    """Reproducer: slicing walks the body once per carried value, over 500 s of CloudSC, and no slice could qualify."""
    with mock.patch.object(lift_scans, "step_slices", autospec=True, side_effect=lift_scans.step_slices) as sliced:
        assert lift_scans.scan_node(two_state_loop(second=True)) is None
        assert not sliced.called
        assert lift_scans.scan_node(two_state_loop(second=False)) is not None
        assert sliced.called


M = dace.symbol("M")
K = dace.symbol("K")


@dace.program
def scan_in_2d_parallel_loops(inp: dace.float64[M, K, N], out: dace.float64[M, K, N + 1]):
    for i in range(M):
        for j in range(K):
            for k in range(N):
                out[i, j, k + 1] = max(out[i, j, k], inp[i, j, k])


@dace.program
def scan_in_1d_parallel_loop(inp: dace.float64[M, N], out: dace.float64[M, N + 1]):
    for i in range(M):
        for k in range(N):
            out[i, k + 1] = max(out[i, k], inp[i, k])


def test_lift_scans_gpu_skips_scan_inside_2d_parallel_loops():
    """On GPU, a scan inside 2+ parallel outer loops stays sequential so it does not allocate 5D global staging buffers,
    while a scan inside a single parallel outer loop still lifts (for BatchRowScans / block scan)."""
    sdfg_2d = scan_in_2d_parallel_loops.to_sdfg(simplify=True)
    assert LiftScans(target="gpu").apply_pass(sdfg_2d, {}) is None
    sdfg_2d.validate()
    assert not [node for node, _ in sdfg_2d.all_nodes_recursive() if isinstance(node, Scan)]

    sdfg_1d = scan_in_1d_parallel_loop.to_sdfg(simplify=True)
    assert LiftScans(target="gpu").apply_pass(sdfg_1d, {}) == 1
    sdfg_1d.validate()
    assert len([node for node, _ in sdfg_1d.all_nodes_recursive() if isinstance(node, Scan)]) == 1


@dace.program
def three_scans_in_2d_parallel_loops(inp: dace.float64[M, K, N], out: dace.float64[3, M, K, N + 1]):
    for i in range(M):
        for j in range(K):
            for k in range(N):
                out[0, i, j, k + 1] = max(out[0, i, j, k], inp[i, j, k])
            for k in range(N):
                out[1, i, j, k + 1] = min(out[1, i, j, k], inp[i, j, k])
            for k in range(N):
                out[2, i, j, k + 1] = out[2, i, j, k] + inp[i, j, k]


def test_loops_around_several_scans_are_probed_once():
    """The outer loops were probed again for every loop inside them, 87 % of bout_elm_pb's transform for the GPU."""
    sdfg = three_scans_in_2d_parallel_loops.to_sdfg(simplify=True)
    outer = [loop for loop in loops_of(sdfg) if loop.loop_variable in ("i", "j")]
    probed = []
    probe = LoopLift.probe

    def recorded(self, *args):
        probed.append(self.loop)
        return probe(self, *args)

    with mock.patch.object(LoopLift, "probe", recorded):
        lifts = LiftScans(target="gpu").lift_general_scans(sdfg)
    assert lifts == 0 and not [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Scan)]
    assert len(outer) == 2 and [sum(loop is seen for seen in probed) for loop in outer] == [1, 1]


def ascending_scan(size):
    @dace.program
    def ascending(b: dace.float64[size], c: dace.float64[size], out: dace.float64[size]):
        for i in range(size - 1):
            out[i + 1] = out[i] + b[i]

    return ascending


def carried_scalar_scan(size):
    @dace.program
    def carried_scalar(b: dace.float64[size], c: dace.float64[size], out: dace.float64[size]):
        s = dace.float64(0)
        for i in range(size):
            s = s + b[i]
            out[i] = s

    return carried_scalar


def reversed_sum(size):
    @dace.program
    def reversed_sums(b: dace.float64[size], c: dace.float64[size], out: dace.float64[size]):
        for i in range(size - 1):
            out[size - 2 - i] = out[size - 1 - i] + b[i]

    return reversed_sums


def descending_scan(size):
    @dace.program
    def descending(b: dace.float64[size], c: dace.float64[size], out: dace.float64[size]):
        for i in range(size - 1):
            out[size - 2 - i] = c[size - 2 - i] * out[size - 1 - i] + b[size - 2 - i]

    return descending


@pytest.mark.parametrize("name", ["_i", "_k", "__k", "L"])
@pytest.mark.parametrize("program", [ascending_scan, carried_scalar_scan, reversed_sum, descending_scan])
def test_a_scan_length_named_like_a_parameter_of_the_lift_keeps_its_value(program, name: str):
    """The maps around a scan run over ``_i`` or ``_k``: a length of that name was hidden by the parameter."""
    sdfg = program(dace.symbol(name)).to_sdfg(simplify=True)
    sdfg.name = f"{sdfg.name}_{name}"
    LiftPreprocess().apply_pass(sdfg, {})
    assert LiftScans(lift_residual=True).apply_pass(sdfg, {})
    assert [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Scan)]
    sdfg.validate()
    rng = np.random.default_rng(0)
    b, c, out = rng.random(9), rng.random(9), rng.random(9)
    expected = out.copy()
    program(9).f(b, c, expected)
    sdfg(b=b, c=c, out=out, **{name: 9})
    assert np.allclose(out, expected, rtol=1e-14)


@dace.program
def scan_per_row(b: dace.float64[M, N], out: dace.float64[M, N]):
    for _i in range(M):
        for k in range(N - 1):
            out[_i, k + 1] = out[_i, k] + b[_i, k]


def test_a_scan_in_a_loop_named_like_a_parameter_of_the_lift_stays_in_its_row():
    """The map that stores the scan ran over ``_i``, which hid the row: every row wrote along the diagonal."""
    sdfg = scan_per_row.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert LiftScans().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    rng = np.random.default_rng(0)
    b, out = rng.random((4, 9)), rng.random((4, 9))
    expected = np.cumsum(np.concatenate([out[:, :1], b[:, :-1]], axis=1), axis=1)
    sdfg(b=b, out=out, M=4, N=9)
    assert np.allclose(out, expected, rtol=1e-14)


# Reproducer (never remove): fusing two body states dropped the assignments on the edge between them
# (canonicalize review carried-masked-2)
def test_preprocess_keeps_states_whose_edge_assigns_apart():
    sdfg = dace.SDFG("preprocess_edge")
    for name in "xy":
        sdfg.add_array(name, [16], dace.int64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    empty = loop.add_state("empty", is_start_block=True)
    first, second = loop.add_state("first"), loop.add_state("second")
    for state, name, index, code in ((first, "x", "i", "o = i"), (second, "y", "k", "o = 7")):
        tasklet = state.add_tasklet("write_" + name, {}, {"o"}, code)
        state.add_edge(tasklet, "o", state.add_write(name), None, dace.Memlet(f"{name}[{index}]"))
    loop.add_edge(empty, first, dace.InterstateEdge())
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"k": "i + 8"}))
    LiftPreprocess().apply_pass(sdfg, {})
    sdfg.validate()
    x, y = np.zeros(16, np.int64), np.zeros(16, np.int64)
    sdfg(x=x, y=y)
    assert np.array_equal(x[:8], np.arange(8)) and np.array_equal(y[8:], np.full(8, 7))


def two_recurrences_over_a_reused_scalar(read: str) -> tuple[dace.SDFG, LoopRegion]:
    """``t = x[i]; a[i] = t * a[i - 1]; b[i] = x[i] * b[i - 1]`` with ``t`` read in a state ``read`` the loop."""
    sdfg = dace.SDFG("reused_scalar_" + read)
    for name in ("x", "a", "b", "out"):
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < 8", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    held = body.add_access("t")
    copy = body.add_tasklet("load", {"v"}, {"o"}, "o = v")
    body.add_edge(body.add_read("x"), None, copy, "v", dace.Memlet("x[i]"))
    body.add_edge(copy, "o", held, None, dace.Memlet("t[0]"))
    for name, factor, node in (("a", "t", held), ("b", "x", body.add_read("x"))):
        tasklet = body.add_tasklet("step_" + name, {"f", "p"}, {"o"}, "o = f * p")
        body.add_edge(node, None, tasklet, "f", dace.Memlet("t[0]" if factor == "t" else "x[i]"))
        body.add_edge(body.add_read(name), None, tasklet, "p", dace.Memlet(f"{name}[i - 1]"))
        body.add_edge(tasklet, "o", body.add_write(name), None, dace.Memlet(f"{name}[i]"))
    other = sdfg.add_state_before(loop, "other") if read == "before" else sdfg.add_state_after(loop, "other")
    other.add_edge(other.add_read("t"), None, other.add_write("out"), None, dace.Memlet("t[0] -> out[0]"))
    sdfg.validate()
    return sdfg, loop


@pytest.mark.parametrize("read, scans", [("before", 2), ("after", 0)])
def test_a_carrier_split_needs_the_computed_transients_unread_afterwards(read: str, scans: int):
    sdfg, loop = two_recurrences_over_a_reused_scalar(read)
    assert lift_scans.lift_split_carriers(sdfg, loop, sdfg) == scans
    sdfg.validate()
    x, a, b = np.linspace(0.5, 1.5, 8), np.ones(8), np.ones(8)
    out = np.zeros(8)
    sdfg(x=x, a=a, b=b, out=out)
    assert np.allclose(a, np.cumprod(np.concatenate([[1.0], x[1:]]))) and np.allclose(b, a)
    assert read == "before" or out[0] == x[-1]


if __name__ == "__main__":
    test_loops_around_several_scans_are_probed_once()
    test_classify_scan_affine_array()
    test_classify_scan_affine_scalar()
    test_classify_scan_doubled_carry_is_affine()
    test_classify_scan_linear_recurrence()
    test_classify_scan_counter()
    test_classify_scan_compaction()
    test_classify_scan_finite_state()
    test_classify_scan_reduction_is_none()
    test_classify_scan_opaque_guard_is_counter()
    test_classify_scan_nonlinear_is_none()
    test_classify_scan_masked_copy_is_none()
    test_classify_scan_input_store_is_none()
    test_lift_scans_default_params()
    test_lift_scans_lifts_a_compaction()
    test_lift_scans_lifts_the_affine_row()
    test_a_loop_carrying_two_states_is_not_sliced()
    test_lift_scans_gpu_skips_scan_inside_2d_parallel_loops()
    test_preprocess_keeps_states_whose_edge_assigns_apart()
    test_a_carrier_split_needs_the_computed_transients_unread_afterwards("before", 2)
    test_a_carrier_split_needs_the_computed_transients_unread_afterwards("after", 0)
