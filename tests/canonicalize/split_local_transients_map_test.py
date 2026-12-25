# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :class:`SplitLocalTransients`: a map-local scratch shared by name across states is split per scope."""

import re

import numpy as np

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.split_local_transients import SplitLocalTransients

N = 1000


def _two_branch_sdfg(read_before_write: bool = False) -> dace.SDFG:
    """``if flag: B = 2 * A + 1 else: B = 3 * A + 1``, each branch a parallel map through the scratch ``t``."""
    sdfg = dace.SDFG("shared_scratch" + ("_rbw" if read_before_write else ""))
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    init = sdfg.add_state("init", is_start_block=True)
    for k, (cond, factor) in enumerate((("flag != 0", 2.0), ("flag == 0", 3.0))):
        st = sdfg.add_state(f"branch{k}")
        sdfg.add_edge(init, st, dace.InterstateEdge(cond))
        me, mx = st.add_map(f"m{k}", {"i": f"0:{N}"}, schedule=dtypes.ScheduleType.CPU_Multicore)
        t = st.add_access("t")
        first = st.add_tasklet(f"scale{k}", {"x"}, {"y"}, f"y = {factor} * x")
        second = st.add_tasklet(f"shift{k}", {"y"}, {"z"}, "z = y + 1.0")
        st.add_memlet_path(st.add_read("A"), me, first, dst_conn="x", memlet=dace.Memlet("A[i]"))
        if read_before_write:
            # ``t`` is read (the value an earlier map left) before this scope writes it
            st.add_edge(me, None, t, None, dace.Memlet())
            st.add_edge(t, None, second, "y", dace.Memlet("t[0]"))
            sink = st.add_access("t")
            st.add_edge(first, "y", sink, None, dace.Memlet("t[0]"))
            st.add_edge(sink, None, mx, None, dace.Memlet())
        else:
            st.add_edge(first, "y", t, None, dace.Memlet("t[0]"))
            st.add_edge(t, None, second, "y", dace.Memlet("t[0]"))
        st.add_memlet_path(second, mx, st.add_write("B"), src_conn="z", memlet=dace.Memlet("B[i]"))
    return sdfg


def _scratch_names(sdfg: dace.SDFG) -> set[str]:
    return {n.data for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.AccessNode) and n.data.startswith("t")}


def test_shared_scratch_is_split_per_map_and_allocated_inside_it():
    sdfg = _two_branch_sdfg()
    sdfg.validate()
    assert SplitLocalTransients().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert len(_scratch_names(sdfg)) == 2
    code = sdfg.generate_code()[0].clean_code
    # Each instance is declared inside its parallel loop, not once for the function; the declaration may be its first
    # write (``const double t = ...``, the ``late_fused`` declaration placement)
    body = code[code.index("#pragma omp parallel for") :]
    for name in _scratch_names(sdfg):
        assert re.search(rf"\bdouble {name}\b(\s*;|\s*=|\[1\])", body), body
    A = np.random.default_rng(3).random(N)
    for flag, factor in ((1, 2.0), (0, 3.0)):
        B = np.zeros(N)
        sdfg(A=A, B=B, flag=flag)
        np.testing.assert_allclose(B, factor * A + 1.0)


def test_a_scratch_read_before_its_write_in_a_scope_is_kept():
    sdfg = _two_branch_sdfg(read_before_write=True)
    assert SplitLocalTransients().apply_pass(sdfg, {}) is None
    assert _scratch_names(sdfg) == {"t"}


def test_a_scratch_a_scope_only_accumulates_into_is_kept():
    # Reproducer: written_before_read counted a WCR write as covering the read, so the accumulating scope got a fresh
    # scratch and summed onto an uninitialized value; privatize's overwrites_first already excludes WCR writes
    sdfg = _two_branch_sdfg()
    accumulating = next(st for st in sdfg.states() if st.label == "branch1")
    write = next(e for e in accumulating.edges() if isinstance(e.dst, nodes.AccessNode) and e.dst.data == "t")
    write.data.wcr = "lambda a, b: a + b"
    assert SplitLocalTransients().apply_pass(sdfg, {}) is None
    assert _scratch_names(sdfg) == {"t"}


def wcr_scope_sdfg() -> dace.SDFG:
    """Seed ``t`` in one map scope, then accumulate into it with a WCR, read it, and overwrite it in the next."""
    sdfg = dace.SDFG("wcr_first_write_read_after")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    seed_state = sdfg.add_state("seed", is_start_block=True)
    entry, exit_ = seed_state.add_map("seed_map", {"i": "0:1"}, schedule=dtypes.ScheduleType.Sequential)
    seed = seed_state.add_tasklet("seed_t", {}, {"y": None}, "y = 5.0")
    t = seed_state.add_access("t")
    seed_state.add_nedge(entry, seed, dace.Memlet())
    seed_state.add_edge(seed, "y", t, None, dace.Memlet("t[0]"))
    copy = seed_state.add_tasklet("copy_seed", {"x": None}, {"z": None}, "z = x")
    seed_state.add_edge(t, None, copy, "x", dace.Memlet("t[0]"))
    seed_state.add_memlet_path(copy, exit_, seed_state.add_write("C"), src_conn="z", memlet=dace.Memlet("C[i]"))
    acc_state = sdfg.add_state_after(seed_state, "accumulate")
    entry, exit_ = acc_state.add_map("acc_map", {"i": "0:1"}, schedule=dtypes.ScheduleType.Sequential)
    acc = acc_state.add_tasklet("accumulate", {"x": None}, {"y": None}, "y = x")
    t_acc = acc_state.add_access("t")
    acc_state.add_memlet_path(acc_state.add_read("A"), entry, acc, dst_conn="x", memlet=dace.Memlet("A[i]"))
    acc_state.add_edge(acc, "y", t_acc, None, dace.Memlet("t[0]", wcr="lambda a, b: a + b"))
    read = acc_state.add_tasklet("read_t", {"x": None}, {"z": None}, "z = x + 1.0")
    acc_state.add_edge(t_acc, None, read, "x", dace.Memlet("t[0]"))
    acc_state.add_memlet_path(read, exit_, acc_state.add_write("B"), src_conn="z", memlet=dace.Memlet("B[i]"))
    clear = acc_state.add_tasklet("clear", {}, {"y": None}, "y = 0.0")
    t_clear = acc_state.add_access("t")
    acc_state.add_nedge(read, clear, dace.Memlet())
    acc_state.add_edge(clear, "y", t_clear, None, dace.Memlet("t[0]"))
    acc_state.add_edge(t_clear, None, exit_, None, dace.Memlet())
    return sdfg


# Reproducer: written_before_read let the WCR write establish reachability to the read and the later plain write cover
# it, so the accumulating map scope got a fresh uninitialized scratch: B[0] was 2 instead of 5 + 1 + 1.
def test_a_wcr_read_before_a_later_plain_overwrite_keeps_the_shared_scratch():
    sdfg = wcr_scope_sdfg()
    split = SplitLocalTransients().apply_pass(sdfg, {})
    B, C = np.zeros(1), np.zeros(1)
    sdfg(A=np.ones(1), B=B, C=C)
    assert np.allclose(C, [5.0]) and np.allclose(B, [7.0]), (B, C)
    assert split is None
    assert set(sdfg.arrays) == {"A", "B", "C", "t"}


def test_a_dynamic_write_before_a_read_and_a_later_plain_overwrite_keeps_the_shared_scratch():
    # Reproducer: written_before_read let a dynamic write establish reachability to the read and the later plain write
    # cover it; a dynamic write may not happen, so the scope keeps the shared scratch.
    sdfg = wcr_scope_sdfg()
    write = next(e for st in sdfg.states() for e in st.edges() if e.data.wcr is not None)
    write.data.wcr = None
    write.data.dynamic = True
    assert SplitLocalTransients().apply_pass(sdfg, {}) is None
    assert _scratch_names(sdfg) == {"t"}


def test_a_scratch_read_beyond_what_its_scope_writes_is_kept():
    """The second map writes ``t[0]`` but reads ``t[i]``, which the first map left."""
    sdfg = dace.SDFG("shared_scratch_partial")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    entry, exit_node = first.add_map("fill", {"i": f"0:{N}"}, schedule=dtypes.ScheduleType.Sequential)
    fill = first.add_tasklet("fill", {"x": None}, {"y": None}, "y = x")
    first.add_memlet_path(first.add_read("A"), entry, fill, dst_conn="x", memlet=dace.Memlet("A[i]"))
    t = first.add_access("t")
    first.add_edge(fill, "y", t, None, dace.Memlet("t[i]"))
    first.add_edge(t, None, exit_node, None, dace.Memlet())
    second = sdfg.add_state_after(first, "second")
    entry, exit_node = second.add_map("use", {"i": f"0:{N}"}, schedule=dtypes.ScheduleType.Sequential)
    seed = second.add_tasklet("seed", {}, {"y": None}, "y = 1.0")
    second.add_nedge(entry, seed, dace.Memlet())
    t = second.add_access("t")
    second.add_edge(seed, "y", t, None, dace.Memlet("t[0]"))
    use = second.add_tasklet("use", {"x": None}, {"z": None}, "z = x")
    second.add_edge(t, None, use, "x", dace.Memlet("t[i]"))
    second.add_memlet_path(use, exit_node, second.add_write("B"), src_conn="z", memlet=dace.Memlet("B[i]"))
    assert SplitLocalTransients().apply_pass(sdfg, {}) is None


def nested_scratch_sdfg(name: str, reads_first: bool) -> dace.SDFG:
    """``if flag: B = 2 * A else: B = 3 * A``, each branch a parallel map whose nested SDFG takes and returns the scratch
    ``t``. It writes ``t`` and then reads it, or with ``reads_first`` the other way around."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    init = sdfg.add_state("init", is_start_block=True)
    for branch, condition, factor in (("yes", "flag != 0", 2.0), ("no", "flag == 0", 3.0)):
        body = dace.SDFG(f"body_{branch}")
        body.add_symbol("i", dace.int64)
        body.add_array("A", [N], dace.float64)
        body.add_array("B", [N], dace.float64)
        body.add_scalar("t", dace.float64)
        inner = body.add_state(is_start_block=True)
        scale = inner.add_tasklet("scale", {"x"}, {"y"}, f"y = {factor} * x")
        inner.add_edge(inner.add_read("A"), None, scale, "x", dace.Memlet("A[i]"))
        written = inner.add_access("t")
        inner.add_edge(scale, "y", written, None, dace.Memlet("t[0]"))
        read = inner.add_read("t") if reads_first else written
        inner.add_nedge(read, inner.add_write("B"), dace.Memlet(data="B", subset="i", other_subset="0"))
        state = sdfg.add_state(branch)
        sdfg.add_edge(init, state, dace.InterstateEdge(condition))
        entry, exit_node = state.add_map(f"map_{branch}", {"i": f"0:{N}"}, schedule=dtypes.ScheduleType.CPU_Multicore)
        nested = state.add_nested_sdfg(body, {"A", "t"}, {"B", "t"}, {"i": "i"})
        before, after = state.add_access("t"), state.add_access("t")
        state.add_nedge(entry, before, dace.Memlet())
        state.add_edge(before, None, nested, "t", dace.Memlet("t[0]", dynamic=True))
        state.add_edge(nested, "t", after, None, dace.Memlet("t[0]", dynamic=True))
        state.add_nedge(after, exit_node, dace.Memlet())
        state.add_memlet_path(state.add_read("A"), entry, nested, dst_conn="A", memlet=dace.Memlet(f"A[0:{N}]"))
        state.add_memlet_path(nested, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet(f"B[0:{N}]"))
    return sdfg


# Reproducer: CloudSC ``pcovptot_slice``, one buffer for all threads of two maps, which the vectorizer could not widen
def test_a_scratch_a_nested_body_writes_before_it_reads_is_split_per_map():
    """The connector passes the scratch in, but the body never reads the value it had."""
    sdfg = nested_scratch_sdfg("nested_scratch", reads_first=False)
    assert SplitLocalTransients().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    outer = {n.data for state in sdfg.states() for n in state.data_nodes() if n.data.startswith("t")}
    assert len(outer) == 2
    A = np.random.default_rng(3).random(N)
    for flag, factor in ((1, 2.0), (0, 3.0)):
        B = np.zeros(N)
        sdfg(A=A, B=B, flag=flag)
        np.testing.assert_array_equal(B, factor * A)


def test_a_scratch_a_nested_body_reads_before_it_writes_is_kept():
    sdfg = nested_scratch_sdfg("nested_scratch_read_first", reads_first=True)
    assert SplitLocalTransients().apply_pass(sdfg, {}) is None


def view_in_each_branch_sdfg() -> dace.SDFG:
    """``if flag: B[i] = 2 * A[i] + 1 else: B[i] = 3 * A[i] + 1``, each branch a map that writes the scratch ``t`` and
    reads it through a view ``w`` of the view ``v``."""
    sdfg = dace.SDFG("viewed_shared_scratch")
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("t", [2, 2], dace.float64)
    sdfg.add_view("v", [4], dace.float64)
    sdfg.add_view("w", [4], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    for k, (cond, factor) in enumerate((("flag != 0", 2.0), ("flag == 0", 3.0))):
        st = sdfg.add_state(f"branch{k}")
        sdfg.add_edge(init, st, dace.InterstateEdge(cond))
        me, mx = st.add_map(f"m{k}", {"i": f"0:{N}"}, schedule=dtypes.ScheduleType.CPU_Multicore)
        t, v, w = (st.add_access(name) for name in "tvw")
        fill = st.add_tasklet(
            f"fill{k}", {"x"}, {"y"}, "\n".join(f"y[{e // 2}, {e % 2}] = {factor} * x" for e in range(4))
        )
        read = st.add_tasklet(f"read{k}", {"y"}, {"z"}, "z = y + 1.0")
        st.add_memlet_path(st.add_read("A"), me, fill, dst_conn="x", memlet=dace.Memlet("A[i]"))
        st.add_edge(fill, "y", t, None, dace.Memlet("t[0:2, 0:2]"))
        st.add_edge(t, None, v, "views", dace.Memlet("t[0:2, 0:2]"))
        st.add_edge(v, None, w, "views", dace.Memlet("v[0:4]"))
        st.add_edge(w, None, read, "y", dace.Memlet("w[3]"))
        st.add_memlet_path(read, mx, st.add_write("B"), src_conn="z", memlet=dace.Memlet("B[i]"))
    return sdfg


# Reproducer: conv2d_sub_sub_mish on one thread. The scope that folds into the target itself got its own scratch, but
# kept the view names of the other scope, and its matrix product read that scope's scratch, which nothing had filled
def test_the_views_of_a_split_scratch_are_split_with_it():
    sdfg = view_in_each_branch_sdfg()
    sdfg.validate()
    assert SplitLocalTransients().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    first, second = (
        {node.data for node in state.data_nodes()} - {"A", "B"} for state in sdfg.states() if state.label != "init"
    )
    assert len(first) == len(second) == 3
    assert not first & second
    A = np.random.default_rng(3).random(N)
    for flag, factor in ((1, 2.0), (0, 3.0)):
        B = np.zeros(N)
        sdfg(A=A, B=B, flag=flag)
        np.testing.assert_allclose(B, factor * A + 1.0)


if __name__ == "__main__":
    test_shared_scratch_is_split_per_map_and_allocated_inside_it()
    test_a_scratch_read_before_its_write_in_a_scope_is_kept()
    test_a_scratch_a_scope_only_accumulates_into_is_kept()
    test_a_wcr_read_before_a_later_plain_overwrite_keeps_the_shared_scratch()
    test_a_dynamic_write_before_a_read_and_a_later_plain_overwrite_keeps_the_shared_scratch()
    test_a_scratch_read_beyond_what_its_scope_writes_is_kept()
    test_a_scratch_a_nested_body_writes_before_it_reads_is_split_per_map()
    test_a_scratch_a_nested_body_reads_before_it_writes_is_kept()
