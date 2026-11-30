# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A map body holding a write-only scratch scalar is still inspected by the SIMD predicates."""

import numpy as np

import dace
from dace.transformation.passes.mark_simd_maps import body_wcr, map_body_is_leaf

N, M = 9, 5


def add_scratch_sink(state: dace.SDFGState, entry: dace.nodes.MapEntry) -> None:
    # A tasklet writing a transient scalar nobody reads: the body node with no out-edge
    state.sdfg.add_scalar("scratch", dace.float64, transient=True)
    scratch_tasklet = state.add_tasklet("scratch_write", {}, {"s"}, "s = 1.0")
    state.add_nedge(entry, scratch_tasklet, dace.Memlet())
    state.add_edge(scratch_tasklet, "s", state.add_access("scratch"), None, dace.Memlet("scratch[0]"))


def row_sum_with_inner_map() -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    sdfg = dace.SDFG("row_sum_inner_map_beside_scratch")
    sdfg.add_array("A", [N, M], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": f"0:{N}"})
    inner_entry, inner_exit = state.add_map("inner", {"j": f"0:{M}"}, schedule=dace.ScheduleType.Sequential)
    tasklet = state.add_tasklet("acc", {"a"}, {"b"}, "b = a")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i, j]")
    )
    state.add_memlet_path(
        tasklet,
        inner_exit,
        outer_exit,
        state.add_write("B"),
        src_conn="b",
        memlet=dace.Memlet("B[i]", wcr="lambda x, y: x + y"),
    )
    add_scratch_sink(state, outer_entry)
    return sdfg, outer_entry


def row_sum_with_nested_accumulate() -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    inner = dace.SDFG("nested_accumulate")
    inner.add_symbol("i", dace.int64)
    inner.add_array("a", [N, M], dace.float64)
    inner.add_array("b", [N], dace.float64)
    inner_state = inner.add_state()
    entry, exit_node = inner_state.add_map("j", {"j": f"0:{M}"}, schedule=dace.ScheduleType.Sequential)
    tasklet = inner_state.add_tasklet("acc", {"x"}, {"y"}, "y = x")
    inner_state.add_memlet_path(inner_state.add_read("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i, j]"))
    inner_state.add_memlet_path(
        tasklet,
        exit_node,
        inner_state.add_write("b"),
        src_conn="y",
        memlet=dace.Memlet("b[i]", wcr="lambda x, y: x + y"),
    )

    sdfg = dace.SDFG("row_sum_nested_beside_scratch")
    sdfg.add_array("A", [N, M], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": f"0:{N}"})
    nsdfg = state.add_nested_sdfg(inner, {"a"}, {"b"}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("A"), outer_entry, nsdfg, dst_conn="a", memlet=dace.Memlet(f"A[i, 0:{M}]"))
    state.add_memlet_path(nsdfg, outer_exit, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    add_scratch_sink(state, outer_entry)
    return sdfg, outer_entry


def run(sdfg: dace.SDFG) -> None:
    a = np.random.default_rng(7).random((N, M))
    b = np.zeros(N)
    sdfg(A=a, B=b)
    assert np.allclose(b, a.sum(axis=1))


def test_an_inner_map_beside_a_write_only_scalar_keeps_the_body_from_being_a_leaf():
    # Reproducer: the scratch sink emptied the reachability walk, so a body with a loop read as a leaf
    sdfg, outer_entry = row_sum_with_inner_map()
    sdfg.validate()
    assert not map_body_is_leaf(sdfg.start_state, outer_entry)
    run(sdfg)


def test_a_nested_accumulate_beside_a_write_only_scalar_is_a_body_wcr():
    # Reproducer: the scratch sink emptied the walk, so the WCR inside the nested SDFG went unseen
    sdfg, outer_entry = row_sum_with_nested_accumulate()
    sdfg.validate()
    assert body_wcr(sdfg.start_state, outer_entry)
    run(sdfg)


if __name__ == "__main__":
    test_an_inner_map_beside_a_write_only_scalar_keeps_the_body_from_being_a_leaf()
    test_a_nested_accumulate_beside_a_write_only_scalar_is_a_body_wcr()
