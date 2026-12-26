# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests loop overwrite elimination transformations."""

from copy import deepcopy

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopOverwriteElimination


def _test_for_unchanged_behavior(prog, num_loops, num_eliminations):
    sdfg = prog.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly one loop
    loop_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion)]
    assert len(loop_nodes) == num_loops

    # Get ground truth values if we expect eliminations
    if num_eliminations > 0:
        input_data = {}
        for argName, argType in sdfg.arglist().items():
            arr = dace.ndarray(shape=argType.shape, dtype=argType.dtype)
            arr[:] = np.random.rand(*argType.shape).astype(argType.dtype.type)
            input_data[argName] = arr
        ground_truth = deepcopy(input_data)
        sdfg(**ground_truth)

    # Apply the transformation
    sdfg.apply_transformations_repeated(LoopOverwriteElimination)
    sdfg.validate()

    # Check that the loop has been eliminated
    loop_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion)]
    assert len(loop_nodes) == num_loops - num_eliminations

    # Test if the behavior is unchanged if we expect eliminations
    if num_eliminations > 0:
        output_data = deepcopy(input_data)
        sdfg(**output_data)
        np.testing.assert_equal(output_data, ground_truth)


def test_overwrite_elimination_basic():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_basic2():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            A[i] = B[i]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_nonzero():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            A[5] = B[i]

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_reverse():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(9, -1, -1):
            A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_stride():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(0, 10, 2):
            A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_read():

    @dace.program
    def tester(A: dace.float32[10]):
        for i in range(10):
            A[0] = A[i] + 1.0

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_nested_loops():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10, 10]):
        for i in range(10):
            for j in range(10):
                A[0] = B[i, j]

    _test_for_unchanged_behavior(tester, 2, 2)


def test_overwrite_elimination_nested_loops2():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            A[0] = B[i]
            for j in range(5):
                A[j] = B[j] + 1.0

    _test_for_unchanged_behavior(tester, 2, 1)


def test_overwrite_elimination_reverse_nested():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[5, 5]):
        for i in range(4, -1, -1):
            for j in range(4, -1, -1):
                A[0] = B[i, j]

    _test_for_unchanged_behavior(tester, 2, 2)


def test_overwrite_elimination_strided_nested():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(0, 10, 2):
            for j in range(0, 10, 3):
                A[0] = B[j]

    _test_for_unchanged_behavior(tester, 2, 2)


def test_overwrite_elimination_nonlinear_access():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            idx = (i * 3) % 10
            A[0] = B[idx]

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_with_break():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            if B[i] > 0.5:
                break
            A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_with_continue():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            if B[i] < 0.3:
                continue
            else:
                A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_with_return():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            if B[i] < 0.3:
                return
            A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_step_changing():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        i = 0
        while i < 10:
            A[0] = B[i]
            if B[i] > 0.5:
                i += 2
            else:
                i += 1

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_conditional_write():

    @dace.program
    def tester(A: dace.float32[20], B: dace.float32[20]):
        for i in range(10):
            if i % 3 == 0:
                A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_multiple_writes():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10], C: dace.float32[10]):
        for i in range(10):
            A[0] = B[i]
            A[0] = C[i]

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_conditional_write2():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            if B[i] > 0.5:
                A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_read2():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(1, 10):
            A[0] = A[0] + B[i]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_read_reverse():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(9, -1, -1):
            A[0] = A[i] + B[i]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_read_crossing():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(1, 10):
            A[5] = A[i] + B[i]

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_triple_nested():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[5, 5, 5]):
        for i in range(5):
            for j in range(5):
                for k in range(5):
                    A[0] = B[i, j, k]

    _test_for_unchanged_behavior(tester, 3, 3)


def test_overwrite_elimination_triple_nested_dependency():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[5, 5, 5]):
        for i in range(5):
            for j in range(5):
                for k in range(5):
                    A[j] = B[i, j, k]

    _test_for_unchanged_behavior(tester, 3, 2)


def test_overwrite_elimination_reverse_strided():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(9, -1, -2):
            A[0] = B[i]

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_tmp():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            tmp = B[i]
            A[0] = tmp

    _test_for_unchanged_behavior(tester, 1, 1)


def test_overwrite_elimination_tmp2():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        tmp = dace.ndarray(shape=(2,), dtype=dace.float32)
        for i in range(10):
            tmp[1] = B[i]
            # Reads tmp[1] too: dead dataflow elimination drops an unread tmp[1] write before the transformation runs
            A[0] = tmp[0] + tmp[1]

    _test_for_unchanged_behavior(tester, 1, 0)


def test_overwrite_elimination_loop_dep():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            for j in range(i, 9, 1):
                A[j] = B[j]

    _test_for_unchanged_behavior(tester, 2, 0)


def test_overwrite_elimination_loop_dep2():

    @dace.program
    def tester(A: dace.float32[10], B: dace.float32[10]):
        for i in range(10):
            for j in range(i, 9, 1):
                A[0] = B[j]

    # The inner loop runs no iteration at i == 9, so neither loop may be replaced by its last iteration.
    _test_for_unchanged_behavior(tester, 2, 0)


def two_inner_loops_on_one_iterator() -> tuple[dace.SDFG, LoopRegion]:
    """Each ``i`` reads ``A[i + 15]`` where ``j <= 9``, then writes ``A[j]`` where ``j`` reaches 25."""
    sdfg = dace.SDFG("two_inner_loops")
    sdfg.add_array("A", [100], dace.float64)
    sdfg.add_array("B", [100], dace.float64)
    loop = LoopRegion("outer", "i < 5", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = LoopRegion("first", "j < 10", "j", "j = 0", "j = j + 1")
    second = LoopRegion("second", "j < 26", "j", "j = 10", "j = j + 1")
    loop.add_node(first, is_start_block=True)
    loop.add_node(second)
    loop.add_edge(first, second, dace.InterstateEdge())
    read = first.add_state("read", is_start_block=True)
    copy_tasklet = read.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    read.add_edge(read.add_read("A"), None, copy_tasklet, "a", dace.Memlet("A[i + 15]"))
    read.add_edge(copy_tasklet, "b", read.add_write("B"), None, dace.Memlet("B[j]"))
    write = second.add_state("write", is_start_block=True)
    fill = write.add_tasklet("fill", {}, {"o"}, "o = 1.0")
    write.add_edge(fill, "o", write.add_write("A"), None, dace.Memlet("A[j]"))
    return sdfg, loop


def test_a_write_in_a_sibling_loop_is_not_judged_by_the_facts_of_the_read():
    """``i = 4`` reads ``A[19]``, which ``i = 0`` wrote: the facts at the read bound the other loop's ``j`` by 9."""
    sdfg, loop = two_inner_loops_on_one_iterator()
    transformation = LoopOverwriteElimination()
    transformation.loop = loop
    assert not transformation.can_be_applied(sdfg, 0, sdfg, False)


def test_overwrite_elimination_possibly_zero_trip_loop():
    """``for i in range(N)`` may run no iteration; keeping the last one would write ``A[0]`` anyway."""
    sdfg = dace.SDFG("zero_trip")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [10], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("t", {}, {"o"}, "o = 1.0")
    body.add_edge(tasklet, "o", body.add_write("A"), None, dace.Memlet("A[0]"))
    xform = LoopOverwriteElimination()
    xform.loop = loop
    assert not xform.can_be_applied(sdfg, 0, sdfg, False)


if __name__ == "__main__":
    test_overwrite_elimination_possibly_zero_trip_loop()
    test_overwrite_elimination_basic()
    test_overwrite_elimination_basic2()
    test_overwrite_elimination_nonzero()
    test_overwrite_elimination_reverse()
    test_overwrite_elimination_read()
    test_overwrite_elimination_nested_loops()
    test_overwrite_elimination_nested_loops2()
    test_overwrite_elimination_reverse_nested()
    test_overwrite_elimination_strided_nested()
    test_overwrite_elimination_nonlinear_access()
    test_overwrite_elimination_with_break()
    test_overwrite_elimination_with_continue()
    test_overwrite_elimination_with_return()
    test_overwrite_elimination_step_changing()
    test_overwrite_elimination_conditional_write()
    test_overwrite_elimination_multiple_writes()
    test_overwrite_elimination_conditional_write2()
    test_overwrite_elimination_read2()
    test_overwrite_elimination_read_reverse()
    test_overwrite_elimination_read_crossing()
    test_overwrite_elimination_triple_nested()
    test_overwrite_elimination_triple_nested_dependency()
    test_overwrite_elimination_reverse_strided()
    test_overwrite_elimination_tmp()
    test_overwrite_elimination_tmp2()
    test_overwrite_elimination_loop_dep()
    test_overwrite_elimination_loop_dep2()
    test_a_write_in_a_sibling_loop_is_not_judged_by_the_facts_of_the_read()
