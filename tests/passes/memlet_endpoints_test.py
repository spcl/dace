# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A copy edge's memlet names one of its two ends, and ``subset`` belongs to that end. Every pass that asks what a
copy reads or writes must answer the same for both spellings."""

from types import SimpleNamespace

import numpy as np
import pytest
from ordered_set import OrderedSet

import dace
from dace import Memlet, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow.map_for_loop import _map_body_has_data_dependent_wcr
from dace.transformation.passes.analysis import recurrence
from dace.transformation.passes.analysis.owner_axes import reduction_output_params
from dace.transformation.passes.canonicalize import dead_stores
from dace.transformation.passes.canonicalize.idiom_recognition import lift_contractions, lift_scans, loop_to_scan
from dace.transformation.passes.canonicalize.induction_variable_substitution import ClosedFormSubstitution
from dace.transformation.passes.canonicalize.reroll_unrolled_loops import RerollUnrolledLoops
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import (
    mark_owned_folds_nonatomic,
    stripe_inside_reduced_axes,
)
from dace.transformation.passes.cpu_specialization.strip_mine_interchange import mark_tile_owned_folds
from dace.transformation.passes.cpu_specialization.supply_num_threads import SupplyNumThreads
from dace.transformation.passes.gpu_specialization.owner_axes_to_threads import owner_axes
from dace.transformation.passes.loop_to_reduce import LoopToReduce
from dace.transformation.passes.parallelization.contracts import guarded_scatter
from dace.transformation.passes.parallelization_prep import LoopPeelingPass
from dace.transformation.passes.vectorization.widen_accesses import WidenAccesses

NAMES = ("source", "destination")


def copy(state: SDFGState, src, dst, src_subset: str, dst_subset: str, names: str, wcr=None):
    """``src[src_subset] -> dst[dst_subset]``, the memlet named after ``names``."""
    named, here, there = (src, src_subset, dst_subset) if names == "source" else (dst, dst_subset, src_subset)
    return state.add_edge(src, None, dst, None, Memlet(data=named.data, subset=here, other_subset=there, wcr=wcr))


def one_loop(sdfg: SDFG, end: str = "N") -> LoopRegion:
    loop = LoopRegion("loop", f"i < {end}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    return loop


@pytest.mark.parametrize("names", NAMES)
def test_dead_store_elimination_compares_the_written_elements(names):
    """Two stores in different columns are no kill, whichever end the copies name."""
    sdfg = SDFG("dead_store")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [5, 2], dace.float64)
    loop = one_loop(sdfg, "4")
    first = loop.add_state("first", is_start_block=True)
    copy(first, first.add_read("A"), first.add_write("B"), "0", "i + 1, 0", names)
    second = loop.add_state_after(first, "second")
    copy(second, second.add_read("A"), second.add_write("B"), "0", "i, 1", names)

    dead_stores.EliminateDeadStores().apply_pass(sdfg, {})
    b = np.zeros((5, 2))
    sdfg(A=np.array([7.0]), B=b)

    expected = np.zeros((5, 2))
    expected[1:, 0] = 7
    expected[:4, 1] = 7
    np.testing.assert_array_equal(b, expected)


@pytest.mark.parametrize("names", NAMES)
def test_induction_substitution_writes_the_slot_the_copy_writes(names):
    """``tmp = A[0] + 1; A[2] = tmp`` is no accumulation into ``A[0]``."""
    sdfg = SDFG("iv_forward")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    loop = one_loop(sdfg, "3")
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("inc", {"v"}, {"o"}, "o = v + 1.0")
    tmp = state.add_access("tmp")
    state.add_edge(state.add_read("A"), None, tasklet, "v", Memlet("A[0]"))
    state.add_edge(tasklet, "o", tmp, None, Memlet("tmp[0]"))
    copy(state, tmp, state.add_write("A"), "0", "2", names)

    ClosedFormSubstitution().apply_pass(sdfg, {})
    a = np.array([5.0, 0.0, 0.0, 0.0])
    sdfg(A=a)

    np.testing.assert_array_equal(a, [5.0, 0.0, 6.0, 0.0])


@pytest.mark.parametrize("names", NAMES)
def test_induction_substitution_reads_the_element_the_staging_copy_reads(names):
    """``A[0] = A[3] + 1`` through a staged scalar is no accumulation."""
    sdfg = SDFG("iv_staged")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    loop = one_loop(sdfg, "3")
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("inc", {"v"}, {"o"}, "o = v + 1.0")
    tmp = state.add_access("tmp")
    copy(state, state.add_read("A"), tmp, "3", "0", names)
    state.add_edge(tmp, None, tasklet, "v", Memlet("tmp[0]"))
    state.add_edge(tasklet, "o", state.add_write("A"), None, Memlet("A[0]"))

    ClosedFormSubstitution().apply_pass(sdfg, {})
    a = np.array([0.0, 0.0, 0.0, 5.0])
    sdfg(A=a)

    np.testing.assert_array_equal(a, [6.0, 0.0, 0.0, 5.0])


@pytest.mark.parametrize("names", NAMES)
def test_scatter_index_found_behind_a_copy_store(names):
    """``out[idx[i]] = tmp`` written as a copy scatters through ``idx``."""
    sdfg = SDFG("scatter_copy")
    sdfg.add_array("idx", ["N"], dace.int32)
    sdfg.add_array("out", ["N"], dace.float64)
    sdfg.add_transient("tmp", [1, 1], dace.float64)
    sdfg.add_symbol("s", dace.int32)
    loop = one_loop(sdfg)
    head = loop.add_state("head", is_start_block=True)
    body = loop.add_state("body")
    loop.add_edge(head, body, dace.InterstateEdge(assignments={"s": "idx[i]"}))
    copy(body, body.add_read("tmp"), body.add_write("out"), "0, 0", "s", names)

    found = guarded_scatter._scatter_idx_targets_for_loop(loop, sdfg)

    assert found == {"idx": ({"out"}, None)}


@pytest.mark.parametrize("names", NAMES)
def test_scatter_own_slot_reads_compare_the_written_slot(names):
    """A store to ``out[0]`` beside a read of ``out[s]`` is not one slot."""
    sdfg = SDFG("own_slot")
    sdfg.add_array("out", ["N"], dace.float64)
    sdfg.add_transient("tmp", ["N"], dace.float64)
    sdfg.add_scalar("x", dace.float64)
    sdfg.add_symbol("s", dace.int32)
    loop = one_loop(sdfg)
    state = loop.add_state("body", is_start_block=True)
    copy(state, state.add_read("tmp"), state.add_write("out"), "s", "0", names)
    tasklet = state.add_tasklet("use", {"v"}, {"o"}, "o = v")
    state.add_edge(state.add_read("out"), None, tasklet, "v", Memlet("out[s]"))
    state.add_edge(tasklet, "o", state.add_write("x"), None, Memlet("x[0]"))

    assert guarded_scatter.own_slot_reads(loop, sdfg, {"out"}, {}) == frozenset()


@pytest.mark.parametrize("names", NAMES)
def test_widening_folds_the_copied_private_element(names):
    """``priv[3] -> oc[0]`` folds ``priv[3]`` into ``oc[0]``."""
    sdfg = SDFG("copyback")
    sdfg.add_transient("priv", [4], dace.float64)
    sdfg.add_array("oc", [1], dace.float64)
    state = sdfg.add_state()
    edge = copy(state, state.add_access("priv"), state.add_access("oc"), "3", "0", names)

    WidenAccesses(widths=(4,))._rewrite_copyback_to_fold(state, edge, "oc", "__in1 + __in2")

    (tasklet,) = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    reads = {e.dst_conn: (e.data.data, str(e.data.subset)) for e in state.in_edges(tasklet)}
    assert reads == {"__in1": ("oc", "0"), "__in2": ("priv", "3")}
    assert [str(e.data.subset) for e in state.out_edges(tasklet)] == ["0"]


@pytest.mark.parametrize("names", NAMES)
def test_reroll_keeps_both_ends_of_the_copy_behind_a_collapsed_merge(names):
    """``tmp = max(L[1]); C[2] = tmp`` collapses to the copy ``L[1] -> C[2]``."""
    sdfg = SDFG("collapse")
    sdfg.add_array("L", [2], dace.float64)
    sdfg.add_array("C", [4], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state()
    merge = state.add_tasklet("merge", {"a"}, {"o"}, "o = a")
    tmp = state.add_access("tmp")
    state.add_edge(state.add_read("L"), None, merge, "a", Memlet("L[1]"))
    state.add_edge(merge, "o", tmp, None, Memlet("tmp[0]"))
    copy(state, tmp, state.add_write("C"), "0", "2", names)

    RerollUnrolledLoops()._collapse_merge_tree(state, OrderedSet([merge]))
    sdfg.validate()
    c = np.zeros(4)
    sdfg(L=np.array([3.0, 8.0]), C=c)

    np.testing.assert_array_equal(c, [0.0, 0.0, 8.0, 0.0])


@pytest.mark.parametrize("names", NAMES)
def test_loop_to_reduce_sees_the_element_a_staging_copy_reads(names):
    sdfg = SDFG("staged_sum")
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    loop = one_loop(sdfg)
    state = loop.add_state("body", is_start_block=True)
    tmp = state.add_access("tmp")
    copy(state, state.add_read("A"), tmp, "i", "0", names)
    tasklet = state.add_tasklet("add", {"a", "b"}, {"o"}, "o = a + b")
    state.add_edge(state.add_read("acc"), None, tasklet, "a", Memlet("acc[0]"))
    state.add_edge(tmp, None, tasklet, "b", Memlet("tmp[0]"))
    state.add_edge(tasklet, "o", state.add_write("acc"), None, Memlet("acc[0]"))

    assert LoopToReduce().apply_pass(sdfg, {})
    acc = np.array([1.0])
    sdfg(A=np.arange(5.0), acc=acc, N=5)

    assert acc[0] == 11


@pytest.mark.parametrize("names", NAMES)
def test_loop_to_reduce_keeps_a_scan_output_written_by_a_copy(names):
    """The running sum stored to ``T[i]`` is a scan output, no pure reduction."""
    sdfg = SDFG("running_sum")
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    sdfg.add_array("C", ["N"], dace.float64)
    sdfg.add_transient("T", ["N"], dace.float64)
    loop = one_loop(sdfg)
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("add", {"a", "b"}, {"o"}, "o = a + b")
    total = state.add_access("acc")
    state.add_edge(state.add_read("acc"), None, tasklet, "a", Memlet("acc[0]"))
    state.add_edge(state.add_read("A"), None, tasklet, "b", Memlet("A[i]"))
    state.add_edge(tasklet, "o", total, None, Memlet("acc[0]"))
    copy(state, total, state.add_write("T"), "0", "i", names)
    last = sdfg.add_state_after(loop, "out")
    last.add_nedge(last.add_read("T"), last.add_write("C"), Memlet("T[0:N]"))

    LoopToReduce().apply_pass(sdfg, {})
    c, acc = np.zeros(5), np.array([0.0])
    sdfg(A=np.arange(5.0), acc=acc, C=c, N=5)

    np.testing.assert_array_equal(c, np.cumsum(np.arange(5.0)))


@pytest.mark.parametrize("names", NAMES)
def test_value_walk_reads_the_carrier_through_a_staging_copy(names):
    """``out[i] = out[i - 1] + 1`` with the carry staged into a scalar."""
    sdfg = SDFG("staged_carry")
    sdfg.add_array("out", ["N"], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    tmp = state.add_access("tmp")
    copy(state, state.add_read("out"), tmp, "i - 1", "0", names)
    tasklet = state.add_tasklet("inc", {"v"}, {"o"}, "o = v + 1.0")
    state.add_edge(tmp, None, tasklet, "v", Memlet("tmp[0]"))
    write = state.add_edge(tasklet, "o", state.add_write("out"), None, Memlet("out[i]"))

    walked = recurrence.value_walk(state, sdfg, write, "out", "i", dace.symbolic.symbol("i"))

    _, _, _, carries, _ = walked
    assert [str(k) for k in carries] == ["-1"]


@pytest.mark.parametrize("names", NAMES)
def test_scan_gather_and_write_read_the_array_end_of_a_copy(names):
    sdfg = SDFG("scan_ends")
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("out", ["N"], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state()
    staged = state.add_access("tmp")
    gather = copy(state, state.add_read("A"), staged, "i + 1", "0", names)
    tasklet = state.add_tasklet("id", {"v"}, {"o"}, "o = v")
    feed = state.add_edge(staged, None, tasklet, "v", Memlet("tmp[0]"))
    result = state.add_access("tmp")
    state.add_edge(tasklet, "o", result, None, Memlet("tmp[0]"))
    store = copy(state, result, state.add_write("out"), "0", "i + 2", names)

    assert loop_to_scan._resolve_per_iter_gather(state, feed, sdfg, "i")[:3] == ("A", 0, 1)
    assert loop_to_scan._resolve_per_iter_write(state, state.out_edges(result)[0], sdfg, "i")[:3] == ("out", 0, 2)


@pytest.mark.parametrize("names", NAMES)
def test_scan_hold_branch_is_read_through_a_staged_copy(names):
    """``out[i] = out[i - 1]`` staged through a scalar holds the carry."""
    sdfg = SDFG("hold")
    sdfg.add_array("out", ["N"], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state()
    tmp = state.add_access("tmp")
    write = state.add_write("out")
    copy(state, state.add_read("out"), tmp, "i - 1", "0", names)
    copy(state, tmp, write, "0", "i", names)
    info = SimpleNamespace(
        out_name="out", scan_axis=0, coef=1, k_r=dace.symbolic.pystr_to_symbolic("i - 1"), other_indices=()
    )

    assert lift_scans._writes_only_the_carry_slot(state, write, info, "i")


@pytest.mark.parametrize("names", NAMES)
def test_point_accesses_name_each_end_of_a_copy(names):
    sdfg = SDFG("points")
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N", 2], dace.float64)
    loop = one_loop(sdfg)
    state = loop.add_state("body", is_start_block=True)
    copy(state, state.add_read("A"), state.add_write("B"), "i + 1", "i, 1", names)

    reads, writes = LoopPeelingPass.point_accesses(loop)

    assert [str(s) for s in reads["A"].values()] == ["i + 1"]
    assert [str(s) for s in writes["B"].values()] == ["i, 1"]


@pytest.mark.parametrize("names", NAMES)
def test_map_lowering_sees_the_indirect_index_of_an_accumulating_copy(names):
    """``hist[s] (+)= x`` is data dependent whichever end the copy names."""
    inner = SDFG("inner")
    inner.add_scalar("x", dace.float64)
    inner.add_array("hist", [8], dace.float64)
    inner.add_array("idx", [8], dace.int32)
    inner.add_symbol("i", dace.int32)
    inner.add_symbol("s", dace.int32)
    head = inner.add_state(is_start_block=True)
    body = inner.add_state_after(head, assignments={"s": "idx[i]"})
    copy(body, body.add_read("x"), body.add_write("hist"), "0", "s", names, wcr="lambda a, b: a + b")
    sdfg = SDFG("outer")
    for name, desc in inner.arrays.items():
        sdfg.add_datadesc(name, desc.clone())
    state = sdfg.add_state()
    entry, exit = state.add_map("m", {"i": "0:8"})
    nest = state.add_nested_sdfg(inner, {"x", "idx"}, {"hist"}, {"i": "i"})
    for name in ("x", "idx"):
        state.add_memlet_path(state.add_read(name), entry, nest, dst_conn=name, memlet=Memlet(f"{name}[0]"))
    state.add_memlet_path(nest, exit, state.add_write("hist"), src_conn="hist", memlet=Memlet("hist[0:8]"))

    assert _map_body_has_data_dependent_wcr(state, entry)


@pytest.mark.parametrize("names", NAMES)
def test_scan_body_match_reads_the_array_end_of_a_staged_carry(names):
    """``a[i, j] = a[i - 1, j]`` through a scalar, then ``a[i, j] += x[i, j]``, over a vector axis ``j``."""
    sdfg = SDFG("composite")
    sdfg.add_array("a", ["N", "M"], dace.float64)
    sdfg.add_array("x", ["N", "M"], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    lanes = LoopRegion("lanes", "j < M", "j", "j = 0", "j = j + 1")
    loop.add_node(lanes, is_start_block=True)
    carry = lanes.add_state("carry", is_start_block=True)
    tmp = carry.add_access("tmp")
    copy(carry, carry.add_read("a"), tmp, "i - 1, j", "0", names)
    copy(carry, tmp, carry.add_write("a"), "0", "i, j", names)
    add = lanes.add_state_after(carry, "add")
    tasklet = add.add_tasklet("add", {"u", "v"}, {"o"}, "o = u + v")
    add.add_edge(add.add_read("a"), None, tasklet, "u", Memlet("a[i, j]"))
    add.add_edge(add.add_read("x"), None, tasklet, "v", Memlet("x[i, j]"))
    add.add_edge(tasklet, "o", add.add_write("a"), None, Memlet("a[i, j]"))

    assert loop_to_scan._match_composite_body(loop, sdfg) is not None


@pytest.mark.parametrize("names", NAMES)
def test_carriers_stored_through_a_staged_copy_are_sliced(names):
    """Two prefix sums in one loop, the first stored as a copy of a staged scalar."""
    sdfg = SDFG("two_carriers")
    for name in ("p", "q", "x"):
        sdfg.add_array(name, ["N"], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    stored = state.add_access("p")
    for out, carrier, operand, index in (("tmp", "p", "x", "i"), ("q", "q", "p", "i - 1")):
        tasklet = state.add_tasklet(f"sum_{carrier}", {"u", "v"}, {"o"}, "o = u + v")
        state.add_edge(state.add_read(carrier), None, tasklet, "u", Memlet(f"{carrier}[i - 1]"))
        state.add_edge(state.add_read(operand), None, tasklet, "v", Memlet(f"{operand}[{index}]"))
        target = state.add_access(out)
        state.add_edge(tasklet, "o", target, None, Memlet(f"{out}[0]" if out == "tmp" else f"{out}[i]"))
        if out == "tmp":
            copy(state, target, stored, "0", "i", names)

    slices = lift_scans.carrier_slices(loop, sdfg)

    assert slices is not None and [name for name, _ in slices] == ["p", "q"]


@pytest.mark.parametrize("names", NAMES)
def test_contraction_sees_the_other_read_behind_a_copy(names):
    """``tmp = y`` reads the output, whichever end the copy names."""
    sdfg = SDFG("other_read")
    sdfg.add_array("y", [4], dace.float64)
    sdfg.add_transient("tmp", [4], dace.float64)
    state = sdfg.add_state()
    copy(state, state.add_read("y"), state.add_write("tmp"), "0:4", "0:4", names)
    output = state.add_write("y")

    assert lift_contractions.touched_elsewhere(sdfg, state, output, subsets.Range([(0, 3, 1)]))


def folded_through_a_buffer(names: str, index: str, ranges: dict[str, str], size: int):
    """``T[i] = A[..]; S[index] += T[i]`` in a map over ``ranges``, the fold a copy into the map exit."""
    sdfg = SDFG("fold")
    sdfg.add_array("A", [1 << 18] + [4] * (len(ranges) - 1), dace.int64)
    sdfg.add_array("S", [size], dace.int64)
    sdfg.add_transient("T", [1 << 18], dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("fold_map", ranges, schedule=dace.ScheduleType.CPU_Multicore)
    tasklet = state.add_tasklet("load", {"a"}, {"o"}, "o = a")
    buffered = state.add_access("T")
    read = ", ".join(ranges)
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="a", memlet=Memlet(f"A[{read}]"))
    state.add_edge(tasklet, "o", buffered, None, Memlet("T[i]"))
    wcr = "lambda x, y: x + y"
    named, here, there = ("T", "i", index) if names == "source" else ("S", index, "i")
    exit_.add_in_connector("IN_S")
    exit_.add_out_connector("OUT_S")
    state.add_edge(buffered, None, exit_, "IN_S", Memlet(data=named, subset=here, other_subset=there, wcr=wcr))
    state.add_edge(exit_, "OUT_S", state.add_write("S"), None, Memlet(f"S[0:{size}]", wcr=wcr))
    for edge in state.edges():
        edge.data.try_initialize(sdfg, state, edge)
    return sdfg, state, entry


@pytest.mark.parametrize("names", NAMES)
def test_reduction_axes_are_those_of_the_output(names):
    """``S[j] += T[i]`` reduces over ``i``, whichever end the copy names."""
    _, state, entry = folded_through_a_buffer(names, "j", {"i": "0:4", "j": "0:4"}, 4)

    assert reduction_output_params(state, entry) == {"j"}


@pytest.mark.parametrize("names", NAMES)
def test_owner_threads_need_an_owned_output(names):
    """``S[i % 2]`` has many writers per element, although the buffer it is folded from has one."""
    _, state, entry = folded_through_a_buffer(names, "i % 2", {"i": "0:4", "j": "0:4"}, 2)

    assert owner_axes(state, entry) is None


@pytest.mark.parametrize("marker", ["owned", "tile", "stripes"])
@pytest.mark.parametrize("names", NAMES)
def test_shared_folds_stay_atomic(names, marker):
    """``S[i % 2] += T[i]`` over a parallel ``i`` needs atomics, whichever end the copy names."""
    ranges = {"i": f"0:{1 << 18}"} if marker != "stripes" else {"i": f"0:{1 << 18}", "j": "0:1"}
    sdfg, state, entry = folded_through_a_buffer(names, "i % 2", ranges, 2)
    if marker == "owned":
        mark_owned_folds_nonatomic(state, entry)
    elif marker == "tile":
        mark_tile_owned_folds(SimpleNamespace(state=state), SimpleNamespace(nested=None, owner=entry, param="i"), {"S"})
    else:
        SupplyNumThreads().apply_pass(sdfg, {})  # the stripe width divides by the thread count
        stripe_inside_reduced_axes(state, entry, {"i"}, ["i"])

    assert not [edge for edge in state.edges() if edge.data.wcr_nonatomic]
    s = np.zeros(2, np.int64)
    sdfg(A=np.ones([1 << 18] + [4] * (len(ranges) - 1), np.int64), S=s)
    np.testing.assert_array_equal(s, [1 << 17, 1 << 17])


if __name__ == "__main__":
    for case in [f for name, f in list(globals().items()) if name.startswith("test_")]:
        for names in NAMES:
            if case is test_shared_folds_stay_atomic:
                for marker in ("owned", "tile", "stripes"):
                    case(names, marker)
            else:
                case(names)
