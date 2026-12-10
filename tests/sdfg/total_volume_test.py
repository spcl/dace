# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the static bytes-accessed analysis (``total_volume.analyze_sdfg``)."""

import sympy as sp

import dace
from dace import SDFG
from dace.sdfg.performance_evaluation.total_volume import analyze_sdfg
from dace.sdfg.state import LoopRegion

N = dace.symbol("N", dace.int64)
TSTEPS = dace.symbol("TSTEPS", dace.int64)


def make_copy_sdfg(name: str, size: int, dtype: dace.typeclass) -> SDFG:
    """An SDFG that copies array A into array B."""
    sdfg = SDFG(name)
    sdfg.add_array("A", shape=[size], dtype=dtype)
    sdfg.add_array("B", shape=[size], dtype=dtype)
    state = sdfg.add_state("s0")
    state.add_nedge(state.add_read("A"), state.add_write("B"), dace.Memlet(f"A[0:{size}]"))
    return sdfg


def test_empty_sdfg():
    sdfg = SDFG("empty")
    sdfg.add_state("s0")
    assert analyze_sdfg(sdfg) == (0, 0)


def test_copy_counts_dtype_bytes():
    """Eight float64 copied: 64 bytes each way, and float32 moves half of that."""
    assert analyze_sdfg(make_copy_sdfg("copy_f64", 8, dace.float64)) == (64, 64)
    assert analyze_sdfg(make_copy_sdfg("copy_f32", 8, dace.float32)) == (32, 32)


def test_two_states_add_up():
    sdfg = SDFG("two_copies")
    for name in "ABC":
        sdfg.add_array(name, shape=[8], dtype=dace.float64)
    s0 = sdfg.add_state("s0")
    s1 = sdfg.add_state_after(s0, "s1")
    for state, src, dst in [(s0, "A", "B"), (s1, "B", "C")]:
        state.add_nedge(state.add_read(src), state.add_write(dst), dace.Memlet(f"{src}[0:8]"))
    assert analyze_sdfg(sdfg) == (128, 128)


def test_symbolic_shape():
    sdfg = SDFG("sym_shape")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", shape=[N], dtype=dace.float64)
    sdfg.add_array("B", shape=[N], dtype=dace.float64)
    state = sdfg.add_state("s0")
    state.add_nedge(state.add_read("A"), state.add_write("B"), dace.Memlet("A[0:N]"))
    read, write = analyze_sdfg(sdfg)
    assert sp.simplify(read - 8 * N) == 0
    assert sp.simplify(write - 8 * N) == 0


def test_view_is_not_counted():
    """A -> V -> B through a view counts only A's read and B's write."""
    sdfg = SDFG("view_test")
    sdfg.add_array("A", shape=[16], dtype=dace.float64)
    sdfg.add_view("V", shape=[8], dtype=dace.float64)
    sdfg.add_array("B", shape=[8], dtype=dace.float64)
    state = sdfg.add_state("s0")
    view = state.add_access("V")
    state.add_nedge(state.add_read("A"), view, dace.Memlet("A[0:8]"))
    state.add_nedge(view, state.add_write("B"), dace.Memlet("V[0:8]"))
    assert analyze_sdfg(sdfg) == (64, 64)


def test_map_sums_over_iterations():
    sdfg = SDFG("map_test")
    sdfg.add_array("A", shape=[2, 8], dtype=dace.float64)
    sdfg.add_array("B", shape=[2, 8], dtype=dace.float64)
    state = sdfg.add_state("s0")
    entry, exit_node = state.add_map("outer", {"i": "0:2"})
    tasklet = state.add_tasklet("copy", {"inp": None}, {"out": None}, "out = inp")
    state.add_memlet_path(state.add_read("A"), entry, tasklet, memlet=dace.Memlet("A[i, 0:8]"), dst_conn="inp")
    state.add_memlet_path(tasklet, exit_node, state.add_write("B"), memlet=dace.Memlet("B[i, 0:8]"), src_conn="out")
    assert analyze_sdfg(sdfg) == (128, 128)


def test_loop_sums_over_iterations():
    sdfg = SDFG("loop_test")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", shape=[8], dtype=dace.float64)
    sdfg.add_array("B", shape=[8], dtype=dace.float64)
    loop = LoopRegion(
        "loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_nedge(body.add_read("A"), body.add_write("B"), dace.Memlet("A[0:8]"))
    read, write = analyze_sdfg(sdfg)
    assert sp.simplify(read - 64 * N) == 0
    assert sp.simplify(write - 64 * N) == 0


def test_conditional_takes_larger_branch():

    @dace.program
    def branchy(c: dace.int64, A: dace.float64[8], B: dace.float64[8]):
        if c > 0:
            B[:] = A[:]
        else:
            B[0:4] = A[0:4]

    assert analyze_sdfg(branchy.to_sdfg()) == (64, 64)


def test_jacobi_1d():

    @dace.program
    def jacobi_1d(TSTEPS: dace.int64, A: dace.float64[N], B: dace.float64[N]):
        for t in range(1, TSTEPS):
            B[1:-1] = 0.33333 * (A[:-2] + A[1:-1] + A[2:])
            A[1:-1] = 0.33333 * (B[:-2] + B[1:-1] + B[2:])

    # Per step: A and B read whole, B and A written inside, and the A update copies through the
    # heap transient A_slice[N-2] that auto_optimize keeps (one more write and read).
    read, write = analyze_sdfg(jacobi_1d.to_sdfg())
    assert sp.simplify(read - (16 * N + 8 * (N - 2)) * (TSTEPS - 1)) == 0
    assert sp.simplify(write - 24 * (N - 2) * (TSTEPS - 1)) == 0


def test_jacobi_2d():

    @dace.program
    def jacobi_2d(TSTEPS: dace.int64, A: dace.float64[N, N], B: dace.float64[N, N]):
        for t in range(1, TSTEPS):
            B[1:-1, 1:-1] = 0.2 * (A[1:-1, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:] + A[2:, 1:-1] + A[:-2, 1:-1])
            A[1:-1, 1:-1] = 0.2 * (B[1:-1, 1:-1] + B[1:-1, :-2] + B[1:-1, 2:] + B[2:, 1:-1] + B[:-2, 1:-1])

    # As in 1D, with the A_slice transient now (N-2)^2 elements.
    read, write = analyze_sdfg(jacobi_2d.to_sdfg())
    assert sp.simplify(read - (16 * N**2 + 8 * (N - 2) ** 2) * (TSTEPS - 1)) == 0
    assert sp.simplify(write - 24 * (N - 2) ** 2 * (TSTEPS - 1)) == 0


if __name__ == "__main__":
    test_empty_sdfg()
    test_copy_counts_dtype_bytes()
    test_two_states_add_up()
    test_symbolic_shape()
    test_view_is_not_counted()
    test_map_sums_over_iterations()
    test_loop_sums_over_iterations()
    test_conditional_takes_larger_branch()
    test_jacobi_1d()
    test_jacobi_2d()
