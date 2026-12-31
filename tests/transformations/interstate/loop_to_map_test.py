# Copyright 2020-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import argparse
import copy
import os
import tempfile

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap, StateFusion
from dace.transformation.interstate.loop_lifting import LoopLifting
from dace.transformation.passes.analysis import loop_analysis


def make_sdfg(with_wcr, map_in_guard, reverse_loop, use_variable, assign_after, log_path):

    sdfg = dace.SDFG(f"loop_to_map_test_{with_wcr}_{map_in_guard}_{reverse_loop}_{use_variable}_{assign_after}")
    sdfg.set_global_code("#include <fstream>\n#include <mutex>")

    init = sdfg.add_state("init")
    guard = sdfg.add_state("guard")
    body = sdfg.add_state("body")
    after = sdfg.add_state("after")
    post = sdfg.add_state("post")

    N = dace.symbol("N", dace.int32)

    if not reverse_loop:
        sdfg.add_edge(init, guard, dace.InterstateEdge(assignments={"i": "0"}))
        sdfg.add_edge(guard, body, dace.InterstateEdge(condition="i < N"))
        sdfg.add_edge(guard, after, dace.InterstateEdge(condition="i >= N"))
        sdfg.add_edge(body, guard, dace.InterstateEdge(assignments={"i": "i + 1"}))
    else:
        sdfg.add_edge(init, guard, dace.InterstateEdge(assignments={"i": "N - 1"}))
        sdfg.add_edge(guard, body, dace.InterstateEdge(condition="i >= 0"))
        sdfg.add_edge(guard, after, dace.InterstateEdge(condition="i < 0"))
        sdfg.add_edge(body, guard, dace.InterstateEdge(assignments={"i": "i - 1"}))
    sdfg.add_edge(after, post, dace.InterstateEdge(assignments={"i": "N"} if assign_after else None))

    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("C", [N], dace.float64)
    sdfg.add_array("D", [N], dace.float64)
    sdfg.add_array("E", [1], dace.uint16)

    a = body.add_read("A")
    b = body.add_read("B")
    c = body.add_write("C")
    d = body.add_write("D")

    if map_in_guard:
        guard_read = guard.add_read("C")
        guard_write = guard.add_write("C")
        guard.add_mapped_tasklet(
            "write_self",
            {"i": "0:N"},
            {"c_in": dace.Memlet("C[i]")},
            "c_out = c_in",
            {"c_out": dace.Memlet("C[i]")},
            external_edges=True,
            input_nodes={"C": guard_read},
            output_nodes={"C": guard_write},
        )

    tasklet0 = body.add_tasklet("tasklet0", {"a"}, {"c"}, "c = 1/a")
    tasklet1 = body.add_tasklet("tasklet1", {"a", "b"}, {"d"}, "d = sqrt(a**2 + b**2)")

    tasklet2 = body.add_tasklet(
        "tasklet2",
        {},
        {},
        f"""\
static std::mutex mutex;
std::unique_lock<std::mutex> lock(mutex);
std::ofstream of("{log_path}", std::ofstream::app);
of << i << "\\n";""",
        language=dace.Language.CPP,
    )

    body.add_memlet_path(a, tasklet0, dst_conn="a", memlet=dace.Memlet("A[i]"))
    body.add_memlet_path(
        tasklet0, c, src_conn="c", memlet=dace.Memlet("C[i]", wcr="lambda a, b: a + b" if with_wcr else None)
    )

    body.add_memlet_path(a, tasklet1, dst_conn="a", memlet=dace.Memlet("A[i]"))
    body.add_memlet_path(b, tasklet1, dst_conn="b", memlet=dace.Memlet("B[i]"))
    body.add_memlet_path(
        tasklet1, d, src_conn="d", memlet=dace.Memlet("D[i]", wcr="lambda a, b: a + b" if with_wcr else None)
    )

    e = post.add_write("E")
    post_tasklet = post.add_tasklet("post", {}, {"e"}, "e = i" if use_variable else "e = N")
    post.add_memlet_path(post_tasklet, e, src_conn="e", memlet=dace.Memlet("E[0]"))

    sdfg.apply_transformations_repeated([LoopLifting])

    return sdfg


def run_loop_to_map(n, *args):

    # Use mangled temporary file to avoid name clashes when run in parallel
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_path = temp_file.name

    sdfg = make_sdfg(*args, temp_path)

    if n is None:
        n = dace.int32(16)

    a = 4 * np.ones((n,), dtype=np.float64)
    b = 3 * np.ones((n,), dtype=np.float64)
    c = np.zeros((n,), dtype=np.float64)
    d = np.zeros((n,), dtype=np.float64)
    e = np.empty((1,), dtype=np.uint16)

    num_transformations = sdfg.apply_transformations(LoopToMap)

    sdfg(A=a, B=b, C=c, D=d, E=e, N=n)

    if not all(c[:] == 0.25) or not all(d[:] == 5):
        raise ValueError("Validation failed.")

    if e[0] != n:
        raise ValueError("Validation failed.")

    with open(temp_path) as f:
        numbers_written = [int(line.strip()) for line in f]
    if not all(sorted(numbers_written) == np.arange(n)):
        raise ValueError("Validation failed.")

    os.remove(temp_path)  # Clean up

    return num_transformations


def test_loop_to_map(n=None):
    # Case 0: no wcr, no dataflow in guard. Transformation should apply
    if run_loop_to_map(n, False, False, False, False, False) != 1:
        raise RuntimeError("LoopToMap was not applied.")


def test_loop_to_map_wcr(n=None):
    # Case 1: WCR on the edge. Transformation should apply
    if run_loop_to_map(n, True, False, False, False, False) != 1:
        raise RuntimeError("LoopToMap was not applied.")


def test_loop_to_map_dataflow_on_guard(n=None):
    # Case 2: there is dataflow on the guard state. Should not apply
    if run_loop_to_map(n, False, True, False, False, False) != 0:
        raise RuntimeError("LoopToMap should not have been applied.")


def test_loop_to_map_negative_step(n=None):
    # Case 3: loop order reversed. Transformation should still apply
    if run_loop_to_map(n, False, False, True, False, False) != 1:
        raise RuntimeError("LoopToMap was not applied.")


def test_loop_to_map_variable_used(n=None):
    # Case 4: the loop variable is used in a later state: should not apply
    if run_loop_to_map(n, False, False, False, True, False) != 0:
        raise RuntimeError("LoopToMap should not have been applied.")


def test_loop_to_map_variable_reassigned(n=None):
    # Case 5: the loop variable is used in a later state, but reassigned first:
    # should apply
    if run_loop_to_map(n, False, False, False, True, True) != 1:
        raise RuntimeError("LoopToMap was not applied.")


def test_output_copy():

    @dace.program
    def l2mtest_copy(A: dace.float64[20, 20]):
        for i in range(1, 20):
            A[i, :] = A[i - 1] + 5

    A = np.random.rand(20, 20)
    regression = np.copy(A)
    for i in range(1, 20):
        regression[i, :] = regression[i - 1] + 5

    sdfg = l2mtest_copy.to_sdfg()

    assert sdfg.apply_transformations(LoopToMap) == 0
    sdfg(A=A)

    assert np.allclose(A, regression)


def test_output_accumulate():

    @dace.program
    def l2mtest_accumulate(A: dace.float64[20, 20]):
        for i in range(1, 20):
            A[i, :] += A[i - 1] + 5

    A = np.random.rand(20, 20)
    regression = np.copy(A)
    for i in range(1, 20):
        regression[i, :] += regression[i - 1] + 5

    sdfg = l2mtest_accumulate.to_sdfg()

    assert sdfg.apply_transformations(LoopToMap) == 0
    sdfg(A=A)

    assert np.allclose(A, regression)


def test_specialize():
    # Test inspired by issue #909

    size = dace.symbol("size")

    @dace.program
    def is_greater(in_data: dace.float64[size], out_data: dace.bool[size]):
        tmp = np.empty(size, dtype=dace.bool)

        @dace.map
        def detect_greater(i: _[0:size]):
            inp << in_data[i]
            is_greater >> tmp[i]

            if inp > 0.5:
                is_greater = True
            else:
                is_greater = False

        # Write to memory
        for nb in range(size):
            out_data[nb] = tmp[nb]

    x = np.random.rand(8)
    y = np.empty(8, dtype=bool)
    regression = np.empty(8, dtype=bool)
    for i in range(8):
        regression[i] = x[i] > 0.5

    sdfg = is_greater.to_sdfg()
    sdfg.specialize(dict(size=8))
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1

    sdfg(x, y)

    assert np.allclose(y, regression)


def test_empty_loop():

    @dace.program
    def empty_loop():
        for i in range(10):
            pass

    sdfg = empty_loop.to_sdfg(simplify=False)
    assert sdfg.apply_transformations(LoopToMap) == 1

    sdfg.validate()

    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry):
            return

    assert False


def test_interstate_dep():

    sdfg = dace.SDFG("intestate_dep")
    sdfg.add_array("A", (10,), dtype=np.int32)
    init = sdfg.add_state("init", is_start_block=True)
    guard = sdfg.add_state("guard")
    body0 = sdfg.add_state("body0")
    body1 = sdfg.add_state("body1")
    pexit = sdfg.add_state("exit")

    sdfg.add_edge(init, guard, dace.InterstateEdge(assignments={"i": "1"}))
    sdfg.add_edge(guard, body0, dace.InterstateEdge(condition="i < 9"))
    sdfg.add_edge(body0, body1, dace.InterstateEdge(assignments={"s": "A[i-1] + A[i+1]"}))
    sdfg.add_edge(body1, guard, dace.InterstateEdge(assignments={"i": "i+1"}))
    sdfg.add_edge(guard, pexit, dace.InterstateEdge(condition="i >= 9"))

    t = body1.add_tasklet("tasklet", {}, {"__out"}, "__out = s")
    a = body1.add_access("A")
    body1.add_edge(t, "__out", a, None, dace.Memlet("A[i]"))

    ref = np.random.randint(0, 10, size=(10,), dtype=np.int32)
    val = np.copy(ref)
    sdfg.apply_transformations_repeated([LoopLifting])
    sdfg(A=ref)

    assert sdfg.apply_transformations(LoopToMap) == 0
    sdfg(A=val)

    assert np.array_equal(val, ref)


def test_need_for_tasklet():
    # Note: Since the introduction of loop regions this no longer requires a tasklet, as the nested SDFG is directly
    # equivalent to the loop region, including all direct access node to access node copy operations.
    sdfg = dace.SDFG("needs_tasklet")
    aname, _ = sdfg.add_array("A", (10,), dace.int32)
    bname, _ = sdfg.add_array("B", (10,), dace.int32)
    body = sdfg.add_state("body")
    _, _, _ = sdfg.add_loop_state_machine(None, body, None, "i", "0", "i < 10", "i + 1", None)
    anode = body.add_access(aname)
    bnode = body.add_access(bname)
    body.add_nedge(anode, bnode, dace.Memlet(data=aname, subset="i", other_subset="9 - i"))

    sdfg.apply_transformations_repeated([LoopLifting])
    sdfg.apply_transformations_repeated(LoopToMap)

    A = np.arange(10, dtype=np.int32)
    B = np.empty((10,), dtype=np.int32)
    sdfg(A=A, B=B)

    assert np.array_equal(B, np.arange(9, -1, -1, dtype=np.int32))


def test_need_for_transient():
    # Note: Since the introduction of loop regions this no longer requires a transient, as the nested SDFG is directly
    # equivalent to the loop region, including all direct access node to access node copy operations.
    sdfg = dace.SDFG("needs_transient")
    aname, _ = sdfg.add_array("A", (10, 10), dace.int32)
    bname, _ = sdfg.add_array("B", (10, 10), dace.int32)
    body = sdfg.add_state("body")
    _, _, _ = sdfg.add_loop_state_machine(None, body, None, "i", "0", "i < 10", "i + 1", None)
    anode = body.add_access(aname)
    bnode = body.add_access(bname)
    body.add_nedge(anode, bnode, dace.Memlet(data=aname, subset="0:10, i", other_subset="0:10, 9 - i"))

    sdfg.apply_transformations_repeated([LoopLifting])
    sdfg.apply_transformations_repeated(LoopToMap)

    A = np.arange(100, dtype=np.int32).reshape(10, 10).copy()
    B = np.empty((10, 10), dtype=np.int32)
    sdfg(A=A, B=B)

    for i in range(10):
        start = i * 10
        assert np.array_equal(B[i], np.arange(start + 9, start - 1, -1, dtype=np.int32))


def test_iteration_variable_used_outside():
    N = dace.symbol("N", dace.int32)

    @dace.program
    def tester(A: dace.float64[N], output: dace.float64[1]):
        i = -1

        for i in range(N):
            A[i] += 1

        if i > 10:
            output[0] = 1.0

    sdfg = tester.to_sdfg(simplify=True)
    assert sdfg.apply_transformations(LoopToMap) == 0


def test_symbol_race():

    # Adapted from npbench's crc16 test
    # https://github.com/spcl/npbench/blob/main/npbench/benchmarks/crc16/crc16_dace.py
    poly: dace.uint16 = 0x8408

    @dace.program
    def tester(data: dace.int32[20]):
        crc: dace.uint16 = 0xFFFF
        for i in range(20):
            b = data[i]
            cur_byte = 0xFF & b
            for _ in range(0, 8):
                if (crc & 0x0001) ^ (cur_byte & 0x0001):
                    crc = (crc >> 1) ^ poly
                else:
                    crc >>= 1
                cur_byte >>= 1
        crc = ~crc & 0xFFFF
        crc = (crc << 8) | ((crc >> 8) & 0xFF)

    sdfg = tester.to_sdfg(simplify=True)
    assert sdfg.apply_transformations(LoopToMap) == 0


def test_symbol_write_before_read():
    sdfg = dace.SDFG("tester")
    init = sdfg.add_state(is_start_block=True)
    body_start = sdfg.add_state()
    body = sdfg.add_state()
    body_end = sdfg.add_state()
    sdfg.add_loop_state_machine(init, body_start, None, "i", "0", "i < 20", "i + 1", loop_end_state=body_end)

    # Internal loop structure
    sdfg.add_edge(body_start, body, dace.InterstateEdge(assignments=dict(j="0")))
    sdfg.add_edge(body, body_end, dace.InterstateEdge(assignments=dict(j="j + 1")))

    sdfg.apply_transformations_repeated([LoopLifting])
    assert sdfg.apply_transformations(LoopToMap) == 1


@pytest.mark.parametrize("overwrite", (False, True))
def test_symbol_array_mix(overwrite):
    sdfg = dace.SDFG("tester")
    sdfg.add_transient("tmp", [1], dace.float64)
    sdfg.add_symbol("sym", dace.float64)
    init = sdfg.add_state(is_start_block=True)
    body_start = sdfg.add_state()
    body = sdfg.add_state()
    body_end = sdfg.add_state()
    after = sdfg.add_state()
    sdfg.add_loop_state_machine(init, body_start, after, "i", "0", "i < 20", "i + 1", loop_end_state=body_end)

    sdfg.out_edges(init)[0].data.assignments["sym"] = "0.0"

    # Internal loop structure
    t = body_start.add_tasklet("def", {}, {"o"}, "o = i")
    body_start.add_edge(t, "o", body_start.add_write("tmp"), None, dace.Memlet("tmp"))

    if overwrite:
        sdfg.add_edge(body_start, body, dace.InterstateEdge(assignments=dict(sym="tmp")))
    else:
        sdfg.add_edge(body_start, body, dace.InterstateEdge(assignments=dict(sym="sym + tmp")))
    sdfg.add_edge(body, body_end, dace.InterstateEdge(assignments=dict(sym="sym + 1.0")))

    sdfg.apply_transformations_repeated([LoopLifting])
    assert sdfg.apply_transformations(LoopToMap) == (1 if overwrite else 0)


@pytest.mark.parametrize("parallel", (False, True))
def test_symbol_array_mix_2(parallel):
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_symbol("sym", dace.float64)
    init = sdfg.add_state(is_start_block=True)
    body_start = sdfg.add_state()
    body_end = sdfg.add_state()
    after = sdfg.add_state()
    sdfg.add_loop_state_machine(init, body_start, after, "i", "1", "i < 20", "i + 1", loop_end_state=body_end)

    sdfg.out_edges(init)[0].data.assignments["sym"] = "0.0"

    # Internal loop structure
    if not parallel:
        t = body_start.add_tasklet("def", {}, {"o"}, "o = i")
        body_start.add_edge(t, "o", body_start.add_write("A"), None, dace.Memlet("A[i]"))

    sdfg.add_edge(body_start, body_end, dace.InterstateEdge(assignments=dict(sym="A[i - 1]")))
    t = body_start.add_tasklet("use", {}, {"o"}, "o = sym")
    body_start.add_edge(t, "o", body_start.add_write("B"), None, dace.Memlet("B[i]"))

    sdfg.apply_transformations_repeated([LoopLifting])
    # Both variants carry ``sym`` (read in ``B[i]`` before the body edge reassigns it
    # to ``A[i-1]``), so LoopToMap must refuse: a Map would pin ``sym`` to 0.0 and
    # compute ``B[i]=0``. The ``parallel`` variant only adds an ``A`` write.
    assert sdfg.apply_transformations(LoopToMap) == 0

    if parallel:
        # A is read-only in this arm, so pin the exact sequential semantics too: B[i] = sym-at-entry =
        # A[i-2] (B[1] = sym's 0.0 init). Guards against any future lift that zeroes the carry.
        A = np.arange(1.0, 21.0)
        B = np.full(20, -999.0)
        sdfg(A=A.copy(), B=B)
        expected = np.full(20, -999.0)
        sym = 0.0
        for i in range(1, 20):
            expected[i] = sym
            sym = A[i - 1]
        assert np.allclose(B, expected)


def only_loop(sdfg: dace.SDFG) -> LoopRegion:
    return next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion))


def test_loop2map_rejects_symbol_read_in_dataflow_before_assignment():
    """TSVC s291: ``im`` is read in ``b[im]`` before the body reassigns it, so it is loop-carried."""
    N = dace.symbol("N")

    @dace.program
    def carried(a: dace.float64[N], b: dace.float64[N]):
        im = N - 1
        for i in range(N):
            a[i] = b[i] + b[im]
            im = i

    sdfg = carried.to_sdfg(simplify=True)
    assert not LoopToMap.can_be_applied_to(sdfg, loop=only_loop(sdfg))


def test_loop2map_accepts_peeled_affine_form():
    """Peeled and induction-substituted, ``a[i] = b[i] + b[i-1]`` is affine and still accepted."""
    N = dace.symbol("N")

    @dace.program
    def peeled(a: dace.float64[N], b: dace.float64[N]):
        a[0] = b[0] + b[N - 1]
        for i in range(1, N):
            a[i] = b[i] + b[i - 1]

    sdfg = peeled.to_sdfg(simplify=True)
    assert LoopToMap.can_be_applied_to(sdfg, loop=only_loop(sdfg))


def test_loop2map_accepts_symbol_assigned_on_every_branch_before_read():
    """``k`` is assigned on both arms before ``b[k]`` reads it, so it is iteration-local."""
    N = dace.symbol("N")

    @dace.program
    def both_arms(a: dace.float64[N], b: dace.float64[N], c: dace.int64[N]):
        for i in range(N):
            if c[i] > 0:
                k = i
            else:
                k = N - 1 - i
            a[i] = b[k]

    sdfg = both_arms.to_sdfg(simplify=True)
    loop = only_loop(sdfg)
    assert "k" in {sym for e in loop.all_interstate_edges() for sym in e.data.assignments}
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)


@pytest.mark.parametrize("overwrite", (False, True))
def test_internal_symbol_used_outside(overwrite):
    sdfg = dace.SDFG("tester")
    init = sdfg.add_state(is_start_block=True)
    body_start = sdfg.add_state()
    body = sdfg.add_state()
    body_end = sdfg.add_state()
    after = sdfg.add_state()
    sdfg.add_loop_state_machine(init, body_start, after, "i", "0", "i < 20", "i + 1", loop_end_state=body_end)

    # Internal loop structure
    sdfg.add_edge(body_start, body, dace.InterstateEdge(assignments=dict(j="0")))
    sdfg.add_edge(body, body_end, dace.InterstateEdge(assignments=dict(j="j + 1")))

    # Use after
    after_1 = sdfg.add_state()
    after_1.add_tasklet("use", {}, {}, 'printf("%d\\n", j)')

    if overwrite:
        sdfg.add_edge(after, after_1, dace.InterstateEdge(assignments=dict(j="5")))
    else:
        sdfg.add_edge(after, after_1, dace.InterstateEdge())

    sdfg.apply_transformations_repeated([LoopLifting])
    assert sdfg.apply_transformations(LoopToMap) == (1 if overwrite else 0)


def test_shared_local_transient_single_state():
    """
    Array A has one element per iteration and can be allocated outside the for-loop/Map.
    """

    sdfg = dace.SDFG("shared_local_transient_single_state")
    begin = sdfg.add_state("begin", is_start_block=True)
    guard = sdfg.add_state("guard")
    body = sdfg.add_state("body")
    end = sdfg.add_state("end")

    sdfg.add_edge(begin, guard, dace.InterstateEdge(assignments={"i": 0}))
    sdfg.add_edge(guard, body, dace.InterstateEdge(condition="i < 10", assignments={"j": "i+1"}))
    sdfg.add_edge(body, guard, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(guard, end, dace.InterstateEdge(condition="i >= 10"))

    sdfg.add_array("A", (10,), dace.int32, transient=True)
    sdfg.add_array("__return", (10,), dace.int32)

    t1 = body.add_tasklet("t1", {}, {"__out"}, "__out = 5 + j")
    anode = body.add_access("A")
    t2 = body.add_tasklet("t2", {"__inp"}, {"__out"}, "__out = __inp * 2")
    bnode = body.add_access("__return")
    body.add_edge(t1, "__out", anode, None, dace.Memlet(data="A", subset="i"))
    body.add_edge(anode, None, t2, "__inp", dace.Memlet(data="A", subset="i"))
    body.add_edge(t2, "__out", bnode, None, dace.Memlet(data="__return", subset="i"))
    sdfg.apply_transformations_repeated([LoopLifting])

    sdfg.apply_transformations_repeated(LoopToMap)
    assert "A" in sdfg.arrays

    ref = (np.arange(10, dtype=np.int32) + 6) * 2
    val = sdfg()
    assert np.allclose(ref, val)


def test_thread_local_transient_single_state():
    """
    The shape of array A depends on the iteration variable and, therefore, it is thread-local.
    """

    sdfg = dace.SDFG("thread_local_transient_single_state")
    begin = sdfg.add_state("begin", is_start_block=True)
    guard = sdfg.add_state("guard")
    body = sdfg.add_state("body")
    end = sdfg.add_state("end")

    sdfg.add_symbol("i", dace.int32)
    i = dace.symbol("i", dace.int32)

    sdfg.add_edge(begin, guard, dace.InterstateEdge(assignments={"i": 0}))
    sdfg.add_edge(guard, body, dace.InterstateEdge(condition="i < 10", assignments={"j": "i+1"}))
    sdfg.add_edge(body, guard, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(guard, end, dace.InterstateEdge(condition="i >= 10"))

    sdfg.add_array("A", (i + 1,), dace.int32, transient=True)
    sdfg.add_array("__return", (10,), dace.int32)

    t1 = body.add_tasklet("t1", {}, {"__out"}, "__out = 5 + j")
    anode = body.add_access("A")
    t2 = body.add_tasklet("t2", {"__inp"}, {"__out"}, "__out = __inp * 2")
    bnode = body.add_access("__return")
    body.add_edge(t1, "__out", anode, None, dace.Memlet(data="A", subset="i"))
    body.add_edge(anode, None, t2, "__inp", dace.Memlet(data="A", subset="i"))
    body.add_edge(t2, "__out", bnode, None, dace.Memlet(data="__return", subset="i"))

    sdfg.apply_transformations_repeated([LoopLifting])
    sdfg.apply_transformations_repeated(LoopToMap)
    assert "A" not in sdfg.arrays

    ref = (np.arange(10, dtype=np.int32) + 6) * 2
    val = sdfg()
    assert np.allclose(ref, val)


def test_shared_local_transient_multi_state():
    """
    Array A has one element per iteration and can be allocated outside the for-loop/Map.
    """

    sdfg = dace.SDFG("shared_local_transient_multi_state")
    begin = sdfg.add_state("begin", is_start_block=True)
    guard = sdfg.add_state("guard")
    body0 = sdfg.add_state("body0")
    body1 = sdfg.add_state("body1")
    end = sdfg.add_state("end")

    sdfg.add_edge(begin, guard, dace.InterstateEdge(assignments={"i": 0}))
    sdfg.add_edge(guard, body0, dace.InterstateEdge(condition="i < 10"))
    sdfg.add_edge(body0, body1, dace.InterstateEdge())
    sdfg.add_edge(body1, guard, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(guard, end, dace.InterstateEdge(condition="i >= 10"))

    sdfg.add_array("A", (10,), dace.int32, transient=True)
    sdfg.add_array("__return", (10,), dace.int32)

    t1 = body0.add_tasklet("t1", {}, {"__out"}, "__out = 5 + i + 1")
    anode0 = body0.add_access("A")
    anode1 = body1.add_access("A")
    t2 = body1.add_tasklet("t2", {"__inp"}, {"__out"}, "__out = __inp * 2")
    bnode = body1.add_access("__return")
    body0.add_edge(t1, "__out", anode0, None, dace.Memlet(data="A", subset="i"))
    body1.add_edge(anode1, None, t2, "__inp", dace.Memlet(data="A", subset="i"))
    body1.add_edge(t2, "__out", bnode, None, dace.Memlet(data="__return", subset="i"))

    sdfg.apply_transformations_repeated([LoopLifting])
    sdfg.apply_transformations_repeated(LoopToMap)
    assert "A" in sdfg.arrays

    ref = (np.arange(10, dtype=np.int32) + 6) * 2
    val = sdfg()
    assert np.allclose(ref, val)


def test_thread_local_transient_multi_state():
    """
    The shape of array A depends on the iteration variable and, therefore, it is thread-local.
    """

    sdfg = dace.SDFG("thread_local_transient_multi_state")
    begin = sdfg.add_state("begin", is_start_block=True)
    guard = sdfg.add_state("guard")
    body0 = sdfg.add_state("body0")
    body1 = sdfg.add_state("body1")
    end = sdfg.add_state("end")

    sdfg.add_symbol("i", dace.int32)
    i = dace.symbol("i", dace.int32)

    sdfg.add_edge(begin, guard, dace.InterstateEdge(assignments={"i": 0}))
    sdfg.add_edge(guard, body0, dace.InterstateEdge(condition="i < 10"))
    sdfg.add_edge(body0, body1, dace.InterstateEdge())
    sdfg.add_edge(body1, guard, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(guard, end, dace.InterstateEdge(condition="i >= 10"))

    sdfg.add_array("A", (i + 1,), dace.int32, transient=True)
    sdfg.add_array("__return", (10,), dace.int32)

    t1 = body0.add_tasklet("t1", {}, {"__out"}, "__out = 5 + i + 1")
    anode0 = body0.add_access("A")
    anode1 = body1.add_access("A")
    t2 = body1.add_tasklet("t2", {"__inp"}, {"__out"}, "__out = __inp * 2")
    bnode = body1.add_access("__return")
    body0.add_edge(t1, "__out", anode0, None, dace.Memlet(data="A", subset="i"))
    body1.add_edge(anode1, None, t2, "__inp", dace.Memlet(data="A", subset="i"))
    body1.add_edge(t2, "__out", bnode, None, dace.Memlet(data="__return", subset="i"))

    sdfg.apply_transformations_repeated([LoopLifting])
    sdfg.apply_transformations_repeated(LoopToMap)
    assert "A" not in sdfg.arrays

    ref = (np.arange(10, dtype=np.int32) + 6) * 2
    val = sdfg()
    assert np.allclose(ref, val)


def test_nested_loops():

    @dace.program
    def nested_loops(A: dace.int32[10, 10, 10], l: dace.int32):
        for i in range(10):
            for j in range(10):
                for k in range(10):
                    A[i, j, l] = A[i, j, k] + A[i, j, l]

    ref = np.arange(1000, dtype=np.int32).reshape(10, 10, 10)
    nested_loops.f(ref, 5)

    sdfg = nested_loops.to_sdfg()

    def find_loop(sdfg: dace.SDFG, itervar: str) -> LoopRegion:
        for cfg in sdfg.all_control_flow_regions():
            if isinstance(cfg, LoopRegion) and cfg.loop_variable == itervar:
                return cfg

    sdfg0 = copy.deepcopy(sdfg)
    i_loop = find_loop(sdfg0, "i")
    LoopToMap.apply_to(sdfg0, loop=i_loop)
    nsdfg = next(sd for sd in sdfg0.all_sdfgs_recursive() if sd.parent is not None)
    j_loop = find_loop(nsdfg, "j")
    LoopToMap.apply_to(nsdfg, loop=j_loop)

    val = np.arange(1000, dtype=np.int32).reshape(10, 10, 10).copy()
    sdfg(A=val, l=5)

    assert np.allclose(ref, val)

    j_loop = find_loop(sdfg, "j")
    LoopToMap.apply_to(sdfg, loop=j_loop)
    # NOTE: The following fails to apply because of subset A[0:i+1], which is overapproximated.
    # i_guard, i_begin, i_exit = find_loop(sdfg, 'i')
    # LoopToMap.apply_to(sdfg, loop_guard=i_guard, loop_begin=i_begin, exit_state=i_exit)

    val = np.arange(1000, dtype=np.int32).reshape(10, 10, 10).copy()
    sdfg(A=val, l=5)

    assert np.allclose(ref, val)


def test_internal_write():

    @dace.program
    def internal_write(inp0: dace.int32[10], inp1: dace.int32[10], out: dace.int32[10]):
        tmp = np.ndarray((10,), dtype=np.int32)
        for i in range(10):
            tmp[i] = inp0[i] + 5
            out[i] = inp1[i] + tmp[i]

    sdfg = internal_write.to_sdfg(simplify=False)
    from dace.transformation.pass_pipeline import Pipeline
    from dace.transformation.passes import FuseStates

    mypass = Pipeline([FuseStates()])
    mypass.apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(LoopToMap)
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.AccessNode):
            if isinstance(node.desc(state.parent), dace.data.Scalar) and any(
                e.data.wcr is None for e in state.in_edges(node)
            ):
                continue
            assert state.scope_dict()[node] is None

    rng = np.random.default_rng(42)
    inp0 = rng.integers(0, 100, size=10, dtype=np.int32)
    inp1 = rng.integers(0, 100, size=10, dtype=np.int32)
    ref = np.empty((10,), dtype=np.int32)
    val = np.empty((10,), dtype=np.int32)

    internal_write.f(inp0, inp1, ref)
    sdfg(inp0, inp1, val)

    assert np.array_equal(val, ref)


@pytest.mark.parametrize("simplify", (False, True))
def test_rotated_loop_to_map(simplify):
    sdfg = dace.SDFG("tester")
    sdfg.add_symbol("N", dace.int32)
    N = dace.symbol("N")
    sdfg.add_array("A", [N], dace.float64)

    entry = sdfg.add_state("entry", is_start_block=True)
    guard = sdfg.add_state_after(entry, "guard")
    preheader = sdfg.add_state("preheader")
    body = sdfg.add_state("body")
    latch = sdfg.add_state("latch")
    loopexit = sdfg.add_state("loopexit")
    exitstate = sdfg.add_state("exitstate")

    sdfg.add_edge(guard, exitstate, dace.InterstateEdge("N <= 0"))
    sdfg.add_edge(guard, preheader, dace.InterstateEdge("N > 0"))
    sdfg.add_edge(preheader, body, dace.InterstateEdge(assignments=dict(i=0)))
    sdfg.add_edge(body, latch, dace.InterstateEdge(assignments=dict(i="i + 1")))
    sdfg.add_edge(latch, body, dace.InterstateEdge("i < N"))
    sdfg.add_edge(latch, loopexit, dace.InterstateEdge("i >= N"))
    sdfg.add_edge(loopexit, exitstate, dace.InterstateEdge())

    t = body.add_tasklet("addone", {"inp"}, {"out"}, "out = inp + 1")
    body.add_edge(body.add_read("A"), None, t, "inp", dace.Memlet("A[i]"))
    body.add_edge(t, "out", body.add_write("A"), None, dace.Memlet("A[i]"))
    sdfg.apply_transformations_repeated([LoopLifting])

    if simplify:
        sdfg.apply_transformations_repeated(StateFusion)

    assert sdfg.apply_transformations_repeated(LoopToMap) == 1

    a = np.random.rand(20)
    ref = a + 1
    sdfg(A=a, N=20)
    assert np.allclose(a, ref)


def test_self_loop_to_map():
    sdfg = dace.SDFG("tester")
    sdfg.add_symbol("N", dace.int32)
    N = dace.symbol("N")
    sdfg.add_array("A", [N], dace.float64)

    entry = sdfg.add_state("entry", is_start_block=True)
    body = sdfg.add_state("body")
    exitstate = sdfg.add_state("exitstate")

    sdfg.add_edge(entry, body, dace.InterstateEdge(assignments=dict(i=2)))
    sdfg.add_edge(body, body, dace.InterstateEdge("i < N", assignments=dict(i="i + 2")))
    sdfg.add_edge(body, exitstate, dace.InterstateEdge("i >= N"))

    t = body.add_tasklet("addone", {"inp"}, {"out"}, "out = inp + 1")
    body.add_edge(body.add_read("A"), None, t, "inp", dace.Memlet("A[i]"))
    body.add_edge(t, "out", body.add_write("A"), None, dace.Memlet("A[i]"))

    sdfg.apply_transformations_repeated([LoopLifting])

    assert sdfg.apply_transformations_repeated(LoopToMap) == 1

    a = np.random.rand(20)
    ref = np.copy(a)
    ref[2::2] += 1
    sdfg(A=a, N=20)
    assert np.allclose(a, ref)


def test_nested_sdfg_nested_loop():

    def tester_init(A, n):
        A[0, n] = n
        for j in range(10):
            for k in range(10):
                A[j, k] = 0

    @dace.program
    def tester(A: dace.float32[10, 10]):
        for i in range(10):
            tester_init(A, i)

    sdfg = tester.to_sdfg(simplify=False)  # Avoid inlining nested SDFG
    assert sdfg.apply_transformations_repeated(LoopToMap) == 2


def test_stride_symbol_propagated_to_nested_sdfg():
    """A ``ConditionalBlock`` guard that indexes a 2D array whose stride uses
    a free symbol ``S``. After two applications of ``LoopToMap``, both the
    level-1 and level-2 ``NestedSDFG``s must carry ``S`` in their
    ``symbol_mapping`` AND in the free-symbol set consumed by
    ``generate_nsdfg_header`` -- otherwise codegen emits a ``loop_body_*``
    function using ``S`` without declaring it. Regression for a bug observed
    on the velocity-tendencies pipeline where compile fails with
    ``'S' was not declared in this scope``.
    """
    from dace.properties import CodeBlock
    from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion

    sdfg = dace.SDFG("loop_to_map_missing_stride_symbol")
    sdfg.add_symbol("S", dace.int32)
    sdfg.add_array("A", (10, 10), dace.int32, strides=(1, dace.symbol("S")))
    sdfg.add_scalar("acc", dace.int32, transient=True)

    outer = LoopRegion("outer", condition_expr="k < 5", loop_var="k", initialize_expr="k = 0", update_expr="k = k + 1")
    sdfg.add_node(outer, is_start_block=True)

    init = outer.add_state("init", is_start_block=True)
    t0 = init.add_tasklet("t_init", {}, {"o"}, "o = 0")
    init.add_edge(t0, "o", init.add_write("acc"), None, dace.Memlet("acc[0]"))

    inner = LoopRegion("inner", condition_expr="j < 5", loop_var="j", initialize_expr="j = 0", update_expr="j = j + 1")
    outer.add_node(inner)
    outer.add_edge(init, inner, dace.InterstateEdge())

    cb = ConditionalBlock("cb")
    inner.add_node(cb, is_start_block=True)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cb.add_branch(CodeBlock("A[j, k] == 1"), branch)

    set_one = branch.add_state("set_one", is_start_block=True)
    t1 = set_one.add_tasklet("t_set", {}, {"o"}, "o = 1")
    set_one.add_edge(t1, "o", set_one.add_write("acc"), None, dace.Memlet("acc[0]"))

    sdfg.validate()
    applied = sdfg.apply_transformations_repeated(LoopToMap, permissive=True)
    assert applied == 2

    # Every ``NestedSDFG`` the pass created must have ``S`` in both its
    # ``symbol_mapping`` and its inner ``sdfg.symbols``. Otherwise the
    # stride-using subscript is emitted without the declaration.
    for node, _ in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        if any("S" in {str(s) for s in d.free_symbols} for d in node.sdfg.arrays.values()):
            assert "S" in node.symbol_mapping, node.symbol_mapping
            assert "S" in node.sdfg.symbols, sorted(node.sdfg.symbols)

    # End-to-end: the SDFG must compile cleanly. Before the fix this emits
    # ``'S' was not declared in this scope`` inside ``loop_body_*``.
    sdfg.compile()


def test_dynamic_write_slab_separated_by_iteration_var():
    """Loop whose body contains a Map that writes conditionally to a 2D
    array at ``[nproma_i, level]``: per-lane dynamic, but each outer
    iteration pins the ``level`` axis so no two iterations touch the same
    slab. Earlier LoopToMap unconditionally rejected any dynamic-volume
    write (``Dynamic memlet without WCR``); now it accepts the write when
    the destination subset passes the same ``a*i+b`` check used for
    non-dynamic writes.

    Shape is the ``_for_it_35`` level loop reduced to its essentials.
    """
    from dace import memlet as mm
    from dace.properties import CodeBlock
    from dace.sdfg.propagation import propagate_memlets_sdfg
    from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

    sdfg = dace.SDFG("for_it_35_repro")
    NLEV = dace.symbol("NLEV", dace.int32)
    NPROMA = dace.symbol("NPROMA", dace.int32)
    sdfg.add_array("src", [NPROMA, NLEV], dace.float64)
    sdfg.add_array("cfl_clipping", [NPROMA, NLEV], dace.int32)

    outer = LoopRegion(
        "level_loop",
        condition_expr="level <= NLEV - 3",
        loop_var="level",
        initialize_expr="level = 3",
        update_expr="level = level + 1",
    )
    sdfg.add_node(outer, is_start_block=True)
    body = outer.add_state("body", is_start_block=True)

    r_src = body.add_read("src")
    w_cfl = body.add_write("cfl_clipping")
    me, mx = body.add_map("nproma", {"i": "0:NPROMA"})
    me.add_in_connector("IN_src")
    me.add_out_connector("OUT_src")
    mx.add_in_connector("IN_cfl")
    mx.add_out_connector("OUT_cfl")

    # Inner conditional write wrapped in a nested SDFG (this is what makes
    # the aggregated MapExit memlet dynamic).
    nsdfg = dace.SDFG("inner")
    nsdfg.add_array("src", [1], dace.float64)
    nsdfg.add_array("cfl", [1], dace.int32)
    cb = ConditionalBlock("cb")
    nsdfg.add_node(cb, is_start_block=True)
    branch = ControlFlowRegion("branch", sdfg=nsdfg)
    cb.add_branch(CodeBlock("(1 == 1)"), branch)
    s = branch.add_state("s", is_start_block=True)
    r_in = s.add_read("src")
    w_out = s.add_write("cfl")
    tk = s.add_tasklet("cmp", {"s"}, {"o"}, "o = (s > 0.5)")
    s.add_edge(r_in, None, tk, "s", mm.Memlet("src[0]"))
    s.add_edge(tk, "o", w_out, None, mm.Memlet("cfl[0]"))

    nested = body.add_nested_sdfg(nsdfg, {"src"}, {"cfl"})
    body.add_edge(r_src, None, me, "IN_src", mm.Memlet("src[0:NPROMA, level]"))
    body.add_edge(me, "OUT_src", nested, "src", mm.Memlet("src[i, level]"))
    body.add_edge(nested, "cfl", mx, "IN_cfl", mm.Memlet("cfl_clipping[i, level]"))
    body.add_edge(mx, "OUT_cfl", w_cfl, None, mm.Memlet("cfl_clipping[0:NPROMA, level]"))

    nested.integrate_into_parent()

    sdfg.validate()
    propagate_memlets_sdfg(sdfg)

    # The aggregated MapExit memlet is dynamic (conditional write), with
    # dst_subset ``[0:NPROMA, level]``.
    found_dyn = False
    for state in sdfg.states():
        for n in state.nodes():
            if isinstance(n, nodes.MapExit):
                for e in state.out_edges(n):
                    if e.data.dynamic:
                        found_dyn = True
    assert found_dyn, "expected a dynamic memlet before LoopToMap"

    applied = sdfg.apply_transformations_repeated(LoopToMap, permissive=True)
    assert applied == 1, f"LoopToMap should lift the level loop (got {applied})"

    # No LoopRegion should remain.
    assert not any(isinstance(n, LoopRegion) for n, _ in sdfg.all_nodes_recursive())


def test_loop_to_map_with_loop_invariant_if():
    """A loop whose body is guarded by a loop-invariant condition is
    parallelizable: ``for i: if c: b[i]=a[i]+1`` -> one map, value-preserving
    for the guard taken and not-taken. (The guard becomes a per-iteration
    ``NestedSDFG``-wrapped conditional inside the map.)"""
    N = dace.symbol("N")

    @dace.program
    def loop_invariant_if(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1]):
        for i in range(N):
            if c[0] > 0:
                b[i] = a[i] + 1.0

    for cv in (1, 0):
        sdfg = loop_invariant_if.to_sdfg(simplify=True)
        assert sdfg.apply_transformations_repeated(LoopToMap) == 1
        sdfg.validate()
        assert not any(isinstance(n, LoopRegion) for n, _ in sdfg.all_nodes_recursive())
        n = 12
        a = np.random.rand(n)
        b = np.zeros(n)
        sdfg(a=a.copy(), b=b, c=np.array([cv], np.int32), N=n)
        assert np.allclose(b, a + 1.0 if cv > 0 else 0.0), f"mismatch c={cv}"


def test_loop_to_map_round_trip_through_nested_sdfg_recovers_map():
    """Parallelizing a loop-invariant-guarded loop, de-parallelizing it, then
    re-parallelizing recovers the map. The ``LoopToMap->MapToForLoop`` round-
    trip propagates a whole-array external write memlet (``b[i]`` -> ``b[0:N]``)
    on the ``NestedSDFG`` the guard forces; the write-pattern check now looks
    *past* the connector at the inner per-iteration write
    (:func:`_nested_writes_iter_indexed`), so independence is still proven."""
    from dace.transformation.dataflow.map_for_loop import MapToForLoop
    from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

    N = dace.symbol("N")

    @dace.program
    def loop_invariant_if(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1]):
        for i in range(N):
            if c[0] > 0:
                b[i] = a[i] + 1.0

    sdfg = loop_invariant_if.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1, "first LoopToMap must fire"
    PatternMatchAndApplyRepeated([MapToForLoop()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1, (
        "re-parallelize must recover the map after the round-trip"
    )


def test_symbol_mapping_applies_to_typed_inner_symbols():
    """The inner symbol keeps its declared dtype, so mapping it outward must match by name."""
    from dace.transformation.interstate.loop_to_map import _through_symbol_mapping

    inner = dace.SDFG("inner")
    inner.add_symbol("M", dace.int64)
    inner.add_array("x", [10], dace.float64)
    outer = dace.SDFG("outer")
    outer.add_symbol("K", dace.int32)
    outer.add_array("x", [10], dace.float64)
    state = outer.add_state()
    nsdfg = state.add_nested_sdfg(inner, {"x"}, set(), symbol_mapping={"M": "K + 1"})
    subset = dace.subsets.Range([(dace.symbol("M", dace.int64), dace.symbol("M", dace.int64), 1)])
    state.add_edge(state.add_read("x"), None, nsdfg, "x", dace.Memlet("x[0:10]"))
    result = _through_symbol_mapping(subset, nsdfg, "x")
    assert {str(sym) for sym in result.ndrange()[0][0].free_symbols} == {"K"}


def test_refuse_when_body_assigns_loop_range_symbol():
    """A loop whose range expression reads a symbol that the loop body
    re-assigns via an interstate-edge assignment must NOT be converted to
    a Map: the assignment would move into the new ``loop_body`` NestedSDFG
    with the body, but the Map's range stays at the outer scope -- so the
    range ends up referencing a symbol defined only inside the new NSDFG
    (``Missing symbols on nested SDFG: ['KP1']`` at validation time).

    This pattern shows up in the canonicalized cloudsc SDFG (the
    ``kfdia_plus_1_N = kfdia + 1`` interstate-edge assignment ends up
    inside a loop whose condition reads ``kfdia_plus_1_N``). The check is
    a structural-soundness gate -- a strictly additive ``return False``
    that leaves the loop as a ``LoopRegion`` (sequential codegen still
    handles it cleanly).
    """
    from dace.memlet import Memlet

    sdfg = dace.SDFG("refuse_body_assigns_loop_range_symbol")
    sdfg.add_symbol("K", dace.int32)
    sdfg.add_symbol("KP1", dace.int32)
    sdfg.add_array("a", (dace.symbol("K"),), dace.float32)

    init = sdfg.add_state("init", is_start_block=True)
    # ``KP1`` defined before the loop -- the body's interstate-edge
    # ``KP1 = K + 1`` is a redundant re-assignment that nonetheless
    # creates the bad-pattern shape.
    sdfg.add_edge(init, init, dace.InterstateEdge(assignments={}))  # placeholder no-op

    loop = LoopRegion("for_j", condition_expr="j < KP1", loop_var="j", initialize_expr="j = 0", update_expr="j = j + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"KP1": "K + 1"}))

    # Body: a single state with a write to ``a[j]``. Critically, an
    # interstate edge inside the loop reassigns ``KP1`` (loop-invariant
    # value, but structurally placed inside the loop body).
    body = loop.add_state("body", is_start_block=True)
    after = loop.add_state("after")
    loop.add_edge(body, after, dace.InterstateEdge(assignments={"KP1": "K + 1"}))
    t = body.add_tasklet("t", {}, {"o"}, "o = 1.0")
    w = body.add_write("a")
    body.add_edge(t, "o", w, None, Memlet("a[j]"))

    sdfg.validate()

    # The loop's range reads ``KP1``; the body has an interstate edge
    # assigning ``KP1``. ``LoopToMap.can_be_applied`` must refuse.
    applied = sdfg.apply_transformations_repeated(LoopToMap)
    assert applied == 0, "LoopToMap must refuse to convert a loop whose range reads a body-assigned symbol"

    # The loop remains as a LoopRegion; SDFG stays valid.
    assert any(isinstance(c, LoopRegion) for c in sdfg.all_control_flow_regions(recursive=True))
    sdfg.validate()


def test_mapped_symbol_the_child_does_not_declare():
    """A parent node maps a symbol its nested SDFG never declares -- what other passes leave behind
    (``move_loop_into_map``, ``condition_map_interchange``, ``map_fission`` and this pass all write
    ``symbol_mapping`` entries without a matching declaration).  Applying here inside that SDFG
    types the new loop body off exactly that mapping, so an undeclared entry used to raise
    ``KeyError`` instead of transforming.  Seen on QE ``vexx_bp_k_gpu`` as ``KeyError: 'jcurr'``.
    """
    inner = dace.SDFG("inner")
    inner.add_array("A", (20,), dace.float64)

    loop = LoopRegion("loop", condition_expr="i < 10", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    wt = body.add_tasklet("wt", {}, {"o"}, "o = 1.0")
    body.add_edge(wt, "o", body.add_write("A"), None, dace.Memlet("A[i]"))

    sdfg = dace.SDFG("l2m_mapped_but_undeclared")
    sdfg.add_array("A", (20,), dace.float64)
    sdfg.add_symbol("k", dace.int32)
    state = sdfg.add_state("main", is_start_block=True)
    nnode = state.add_nested_sdfg(inner, {}, {"A"})
    state.add_edge(nnode, "A", state.add_write("A"), None, dace.Memlet("A[0:20]"))
    nnode.symbol_mapping["k"] = dace.symbol("k")
    assert "k" not in inner.symbols, "the mapping entry must be the undeclared one under test"

    assert sdfg.apply_transformations_repeated(LoopToMap, permissive=True) == 1

    bodies = [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.NestedSDFG) and node.sdfg.name.startswith("loop_body")
    ]
    assert len(bodies) == 1, f"expected one lifted loop body (got {len(bodies)})"
    for node in bodies:
        undeclared = node.symbol_mapping.keys() - node.sdfg.symbols.keys() - node.in_connectors.keys()
        assert not undeclared, f"{node.sdfg.name}: mapped without a declared type: {sorted(undeclared)}"
    assert "k" not in bodies[0].symbol_mapping, "the loop body does not use k, so k is not forwarded"

    sdfg.validate()
    sdfg.compile()


def test_read_and_write_confined_to_one_iteration():
    """syrk shape: iteration ``i`` reads and writes row ``i``. The same injective index in both
    subsets confines the overlap to a single iteration, where the map body keeps program order, so
    the loop is DOALL. Without the same-iteration check the read-after-write refuses it."""

    @dace.program
    def syrk_like(C: dace.float64[20, 20], A: dace.float64[20]):
        for i in range(20):
            C[i, 0 : i + 1] += A[i]

    sdfg = syrk_like.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(LoopToMap, permissive=True) == 1

    C = np.zeros((20, 20))
    A = np.arange(20, dtype=np.float64)
    ref = np.zeros((20, 20))
    for i in range(20):
        ref[i, 0 : i + 1] += A[i]
    sdfg(C=C, A=A)
    assert np.allclose(C, ref)


def test_strided_read_and_write_never_alias():
    """Step-2 loop writing evens and reading odds: the linear-Diophantine test over the strided
    iteration counter proves the two index sets never meet, so there is no carried RAW. The
    propagate+intersect fallback ignores the stride and refuses this."""

    @dace.program
    def strided(A: dace.float64[40]):
        for i in range(2, 40, 2):
            A[i] = A[i - 1] * 2.0

    sdfg = strided.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(LoopToMap, permissive=True) == 1

    A = np.arange(40, dtype=np.float64)
    ref = A.copy()
    for i in range(2, 40, 2):
        ref[i] = ref[i - 1] * 2.0
    sdfg(A=A)
    assert np.allclose(A, ref)


def test_row_local_overlapping_columns():
    """Read and write overlap column-wise but stay on the row the iteration owns. Propagating over
    the loop makes the two sets overlap, so only the same-iteration check (identical injective index
    in the row dimension) can accept this."""

    @dace.program
    def row_local(C: dace.float64[20, 20]):
        for i in range(20):
            C[i, 1:20] = C[i, 0:19] + 1.0

    sdfg = row_local.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(LoopToMap, permissive=True) == 1

    C = np.arange(400, dtype=np.float64).reshape(20, 20).copy()
    ref = C.copy()
    for i in range(20):
        ref[i, 1:20] = ref[i, 0:19] + 1.0
    sdfg(C=C)
    assert np.allclose(C, ref)


def test_transposed_read_and_write_alias_only_in_one_iteration():
    """TSVC s114's inner shape: the iteration variable lands in a different dimension of the read
    than of the write, so no single dimension settles it. The collision system still proves an alias
    forces the two iterations to coincide (here only at ``j == 3``), which is loop-independent."""

    @dace.program
    def transposed(aa: dace.float64[20, 20], bb: dace.float64[20, 20]):
        for j in range(20):
            aa[3, j] = aa[j, 3] + bb[3, j]

    sdfg = transposed.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(LoopToMap, permissive=True) == 1

    aa = np.arange(400, dtype=np.float64).reshape(20, 20).copy()
    bb = np.ones((20, 20))
    ref = aa.copy()
    for j in range(20):
        ref[3, j] = ref[j, 3] + bb[3, j]
    sdfg(aa=aa, bb=bb)
    assert np.allclose(aa, ref)


def test_a_symbol_assigned_later_stays_out_of_the_mapping():
    """The nested SDFG a lift makes maps only the symbols it reads: a mapping entry is a read, and ``later`` is
    assigned only after the loop, so mapping it would make it a free symbol of the whole SDFG."""
    sdfg = dace.SDFG("l2m_later_symbol")
    sdfg.add_array("A", [10, 10], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_symbol("later", dace.int64)
    outer = LoopRegion("outer", "j < 10", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer, is_start_block=True)
    fill = LoopRegion("fill", "i < 10", "i", "i = 0", "i = i + 1")
    outer.add_node(fill, is_start_block=True)
    body = fill.add_state("body", is_start_block=True)
    zero = body.add_tasklet("zero", {}, {"o"}, "o = 0.0")
    body.add_edge(zero, "o", body.add_write("A"), None, dace.Memlet("A[i, j]"))
    use = sdfg.add_state("use")
    sdfg.add_edge(outer, use, dace.InterstateEdge(assignments={"later": "3"}))
    read = use.add_tasklet("read", {}, {"o"}, "o = later")
    use.add_edge(read, "o", use.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    before = {str(s) for s in sdfg.free_symbols}

    LoopToMap.apply_to(sdfg, loop=fill)

    assert not any(block is fill for block, _ in sdfg.all_nodes_recursive())
    assert {str(s) for s in sdfg.free_symbols} <= before
    sdfg.validate()


def test_transient_read_only_on_interstate_edges_of_two_loops():
    """``k = C[i % 2]`` on an interstate edge is the only read of the constant ``C`` in each of two loops, as
    graupel's unrolled species index ``iqx = Cqp_ind[...]``. Neither loop owns ``C``: mapping the first must not
    move it into its body, or the second loop reads a container its SDFG no longer has."""
    sdfg = dace.SDFG("transient_read_on_edges_of_two_loops")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("C", [2], dace.int64, transient=True)
    sdfg.add_constant("C", np.array([3, 5], dtype=np.int64), sdfg.arrays["C"])
    sdfg.add_array("A", ["N"], dace.int64)
    sdfg.add_array("B", ["N"], dace.int64)
    previous = sdfg.add_state("init", is_start_block=True)
    for out in ("A", "B"):
        loop = LoopRegion(f"loop_{out}", "i < N", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop)
        sdfg.add_edge(previous, loop, dace.InterstateEdge())
        first = loop.add_state(f"first_{out}", is_start_block=True)
        use = loop.add_state_after(first, f"use_{out}", assignments={"k": "C[i % 2]"})
        write = use.add_tasklet(f"write_{out}", {}, {"o"}, "o = k")
        use.add_edge(write, "o", use.add_write(out), None, dace.Memlet(f"{out}[i]"))
        previous = loop
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(LoopToMap) >= 1
    assert "C" in sdfg.arrays

    A, B = np.zeros(16, dtype=np.int64), np.zeros(16, dtype=np.int64)
    sdfg(A=A, B=B, N=16)
    expected = np.where(np.arange(16) % 2 == 0, 3, 5)
    assert np.array_equal(A, expected) and np.array_equal(B, expected)


def test_symbol_assigned_in_every_branch_before_its_read():
    """``if A[i] > 0.5: z = 1 else: z = A[i]; w = 2 * z; B[i] = w`` with ``z`` an interstate symbol, as CloudSC's ZFAC
    is once fissioned per loop. The edge leaving the conditional reads ``z`` after either branch assigned it, so the
    loop maps."""
    sdfg = dace.SDFG("symbol_assigned_in_every_branch")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_symbol("w", dace.float64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    cond = ConditionalBlock("pick")
    for condition, value in (("A[i] > 0.5", "1.0"), (None, "A[i]")):
        branch = ControlFlowRegion(f"branch_{len(cond.branches)}")
        first = branch.add_state(is_start_block=True)
        branch.add_state_after(first, assignments={"z": value})
        cond.add_branch(None if condition is None else dace.properties.CodeBlock(condition), branch)
    loop.add_node(cond, is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(cond, use, dace.InterstateEdge(assignments={"w": "2.0 * z"}))
    tasklet = use.add_tasklet("scale", {}, {"o"}, "o = w")
    use.add_edge(tasklet, "o", use.add_write("B"), None, dace.Memlet("B[i]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(LoopToMap) == 1

    A = np.arange(16, dtype=np.float64) / 15.0
    B = np.zeros(16)
    sdfg(A=A, B=B, N=16)
    assert np.array_equal(B, 2.0 * np.where(A > 0.5, 1.0, A))


def loop_writing_a_fixed_element_per_state(state_count: int) -> LoopRegion:
    sdfg = dace.SDFG("refusal_order")
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("for_i", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    states = [loop.add_state(f"s{k}", is_start_block=k == 0) for k in range(state_count)]
    for k, state in enumerate(states):
        sdfg.add_array(f"A{k}", (dace.symbol("N"),), dace.float64)
        tasklet = state.add_tasklet("w", {}, {"o": dace.float64}, "o = 1.0")
        state.add_edge(tasklet, "o", state.add_write(f"A{k}"), None, dace.Memlet(f"A{k}[0]"))
    for src, dst in zip(states, states[1:]):
        loop.add_edge(src, dst, dace.InterstateEdge())
    return loop


def test_refusal_reason_follows_block_order_not_memory_addresses():
    """Companion passes act on the first refusal, so every rebuild must name the first state's write."""
    keep_alive = []
    reasons = []
    for rebuild in range(12):
        keep_alive.append([object() for _ in range(rebuild * 1543)])
        loop = loop_writing_a_fixed_element_per_state(8)
        sut = LoopToMap()
        sut.loop = loop
        assert not sut.can_be_applied(loop.parent_graph, 0, loop.sdfg)
        reasons.append(sut.last_refusal.message)
    assert all(reason.startswith("write to A0 ") for reason in reasons), reasons


def invariant_temporary_sdfg(name):
    """Loop over ``r`` whose body GEMS a whole ``tmp`` buffer that no iteration reads back."""
    from dace.libraries.blas import Gemm

    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_array("B", ["N", "N"], dace.float64)
    sdfg.add_transient("tmp", ["N", "N"], dace.float64)
    body = sdfg.add_state("body")
    gemm = Gemm("gemm")
    body.add_node(gemm)
    for connector, data in (("_a", "A"), ("_b", "B")):
        body.add_edge(body.add_read(data), None, gemm, connector, dace.Memlet(f"{data}[0:N, 0:N]"))
    body.add_edge(gemm, "_c", body.add_write("tmp"), None, dace.Memlet("tmp[0:N, 0:N]"))
    loop = LoopRegion("loop", "r < N", "r", "r = 0", "r = r + 1")
    sdfg.add_node(loop, is_start_block=True)
    sdfg.remove_node(body)
    loop.add_node(body, is_start_block=True)
    sdfg.validate()
    return sdfg, loop


def test_invariant_sized_temporary_is_privatized_per_iteration():
    """An invariant-size GEMM temporary is privatized into the loop body, so the loop lifts.

    The write is not independent across iterations (every iteration writes the whole
    buffer), but no iteration ever reads it back, so privatizing it per iteration is
    sound: the lifted map carries a per-iteration copy in the loop-body nested SDFG.
    """
    sdfg, loop = invariant_temporary_sdfg("loop_invariant_library_temporary")
    xform = LoopToMap()
    xform.setup_match(sdfg, sdfg.cfg_id, -1, {LoopToMap.loop: loop}, 0, override=True)
    assert xform.can_be_applied(sdfg, 0, sdfg)
    assert sdfg.apply_transformations([LoopToMap]) == 1
    assert [c.label for c in sdfg.all_control_flow_regions(recursive=True) if isinstance(c, LoopRegion)] == []
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert len(maps) == 1 and maps[0].map.params == ["r"]
    assert dace.symbolic.equal(maps[0].map.range.num_elements(), dace.symbol("N"))
    holders = [sd for sd in sdfg.all_sdfgs_recursive() if "tmp" in sd.arrays and sd.arrays["tmp"].transient]
    assert len(holders) == 1 and "tmp" not in sdfg.arrays
    assert holders[0].arrays["tmp"].lifetime.is_automatic
    sdfg.validate()
    assert sdfg.apply_transformations([LoopToMap]) == 0


def test_shared_temporary_read_after_loop_stays_sequential():
    """A temporary read after the loop cannot be privatized, so the shared write still refuses."""
    sdfg, loop = invariant_temporary_sdfg("loop_shared_library_temporary")
    sdfg.add_array("C", ["N", "N"], dace.float64)
    tail = sdfg.add_state_after(loop, "tail")
    tail.add_edge(tail.add_read("tmp"), None, tail.add_write("C"), None, dace.Memlet("tmp[0:N, 0:N]"))
    sdfg.validate()
    xform = LoopToMap()
    xform.setup_match(sdfg, sdfg.cfg_id, -1, {LoopToMap.loop: loop}, 0, override=True)
    assert not xform.can_be_applied(sdfg, 0, sdfg)
    assert "not uniquely indexed" in xform.last_refusal.message


def test_a_symbol_the_body_assigns_in_a_branch_keeps_its_declared_type():
    """``j = 1 if i == 0 else start; A[i] = j`` with ``j`` an ``int32`` symbol: the nested body declares ``j`` as the
    parent did instead of inferring ``int64_t`` from the literal."""
    sdfg = dace.SDFG("branch_assigned_symbol_type")
    for name in ("start", "j"):
        sdfg.add_symbol(name, dace.int32)
    sdfg.add_array("A", [10], dace.float64)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    pick = ConditionalBlock("pick")
    loop.add_node(pick, is_start_block=True)
    for condition, value in (("i == 0", "1"), (None, "start")):
        branch = ControlFlowRegion(f"branch_{len(pick.branches)}")
        branch.add_state_after(branch.add_state(is_start_block=True), assignments={"j": value})
        pick.add_branch(None if condition is None else dace.properties.CodeBlock(condition), branch)
    use = loop.add_state("use")
    loop.add_edge(pick, use, dace.InterstateEdge())
    tasklet = use.add_tasklet("store", {}, {"o"}, "o = j")
    use.add_edge(tasklet, "o", use.add_write("A"), None, dace.Memlet("A[i]"))
    sdfg.validate()

    assert sdfg.apply_transformations(LoopToMap) == 1

    nested = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    assert nested.sdfg.symbols["j"] == dace.int32
    assert "int64_t j;" not in "\n".join(obj.clean_code for obj in sdfg.generate_code())
    A = np.zeros(10)
    sdfg(A=A, start=7)
    assert np.array_equal(A, np.array([1.0] + [7.0] * 9))


def nested_body_with_inner_sweep(name: str):
    sdfg = dace.SDFG(name)
    sdfg.add_array("b", [21], dace.float64)
    loop = LoopRegion("outer", "i < 9", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    inner = dace.SDFG(f"{name}_body")
    inner.add_symbol("i", dace.int32)
    inner.add_array("b", [21], dace.float64)
    sweep = LoopRegion("sweep", "j < 4", "j", "j = 0", "j = j + 1", sdfg=inner)
    inner.add_node(sweep, is_start_block=True)
    st = sweep.add_state("write", is_start_block=True)
    t = st.add_tasklet("store", {}, {"o"}, "o = i")
    st.add_edge(t, "o", st.add_write("b"), None, dace.Memlet("b[2 * i + j]"))
    body = loop.add_state("body", is_start_block=True)
    nsdfg = body.add_nested_sdfg(inner, {}, {"b": None}, symbol_mapping={"i": "i"})
    body.add_edge(nsdfg, "b", body.add_write("b"), None, dace.Memlet("b[0:21]"))
    sdfg.validate()
    return sdfg


def test_nested_write_offset_by_an_inner_iterator_keeps_the_loop():
    """``b[2 * i + j]`` written by a nested loop over ``j`` overlaps the next iteration's writes."""
    sdfg = nested_body_with_inner_sweep("nested_inner_sweep_write")
    sdfg.apply_transformations_repeated(LoopToMap)
    assert any(isinstance(n, LoopRegion) and n.label == "outer" for n in sdfg.nodes())
    b = np.zeros(21)
    sdfg(b=b)
    expected = np.zeros(21)
    for i in range(9):
        for j in range(4):
            expected[2 * i + j] = i
    assert np.allclose(b, expected)


def test_a_read_is_judged_against_the_facts_of_the_loop_not_of_the_read():
    """``B[0] = A[1]`` runs under ``i == 0`` only, while ``A[i] = i`` runs in every iteration: iteration 1 writes the
    ``A[1]`` iteration 0 reads. Under the guard's ``i == 0`` the write would look like ``A[0]`` alone and the loop
    independent."""
    sdfg = dace.SDFG("guarded_read_against_loop_writes")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    write = loop.add_state("write", is_start_block=True)
    tasklet = write.add_tasklet("store", {}, {"out"}, "out = i")
    write.add_edge(tasklet, "out", write.add_write("A"), None, dace.Memlet("A[i]"))
    guard = ConditionalBlock("guard")
    loop.add_node(guard)
    loop.add_edge(write, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("first", sdfg=sdfg)
    guard.add_branch(dace.properties.CodeBlock("i == 0"), branch)
    read = branch.add_state("read", is_start_block=True)
    copy_back = read.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    read.add_edge(read.add_read("A"), None, copy_back, "inp", dace.Memlet("A[1]"))
    read.add_edge(copy_back, "out", read.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations(LoopToMap) == 0


# Reproducer (never remove): the read and write sets counted a token, written and read at [0] every iteration, as a
# loop-carried container, which could keep LoopToMap from lifting the loop (review of #2812)
def test_a_dependency_token_in_the_body_does_not_block_the_map():
    """A token orders two tasklets within one iteration and carries no data across iterations."""
    sdfg = dace.SDFG("loop_to_map_token")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    reader = body.add_tasklet("reader", {"a"}, {"b"}, "b = a")
    writer = body.add_tasklet("writer", {}, {"o"}, "o = 42")
    body.add_edge(body.add_read("A"), None, reader, "a", dace.Memlet("A[i]"))
    body.add_edge(reader, "b", body.add_write("B"), None, dace.Memlet("B[i]"))
    body.add_edge(writer, "o", body.add_write("A"), None, dace.Memlet("A[i]"))
    body.add_order(reader, writer)

    assert sdfg.apply_transformations_repeated(LoopToMap) == 1
    a = np.arange(8, dtype=np.float64)
    b = np.zeros(8)
    sdfg(A=a, B=b)
    assert np.array_equal(b, np.arange(8)) and np.all(a == 42)


@dace.program
def scale_growing_range(A: dace.float64[40]):
    for i in range(1, 10):
        A[0:i] = A[0:i] * 2


@dace.program
def scale_sliding_window(A: dace.float64[40]):
    for i in range(10):
        A[i : i + 5] = A[i : i + 5] * 2


@dace.program
def write_sliding_window(A: dace.float64[40]):
    for i in range(10):
        A[i : i + 5] = i


@dace.program
def write_tail(A: dace.float64[40]):
    for i in range(10):
        A[i:40] = i


@dace.program
def write_diagonals(A: dace.float64[40]):
    for i in range(10):
        A[i] = i
        for j in range(1, 10):
            A[i + j] = i


@dace.program
def write_tiles(A: dace.float64[40]):
    for i in range(0, 40, 4):
        A[i : i + 4] = i


@dace.program
def write_clamped_tiles(A: dace.float64[40]):
    for i in range(0, 38, 4):
        A[i : min(i + 4, 38)] = i


@pytest.mark.parametrize(
    "program,applications",
    [
        (scale_growing_range, 0),
        (scale_sliding_window, 0),
        (write_sliding_window, 0),
        (write_tail, 0),
        (write_diagonals, 0),
        (write_tiles, 1),
        (write_clamped_tiles, 1),
    ],
)
def test_ranges_written_by_two_iterations_stay_a_loop(program, applications):
    """Reproducer: a loop maps only if its iterations write disjoint ranges."""
    sdfg = program.to_sdfg(simplify=True)
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable == "i")
    transformation = LoopToMap()
    transformation.loop = loop
    assert transformation.can_be_applied(loop.parent_graph, 0, sdfg) == bool(applications)
    sdfg.apply_transformations(LoopToMap)

    A = np.arange(40, dtype=np.float64)
    expected = A.copy()
    program.f(expected)
    sdfg(A=A)
    assert np.array_equal(A, expected)


@dace.program
def read_then_overwrite_rows(A: dace.float64[100, 10], B: dace.float64[10, 10]):
    for i in range(5):
        for j in range(10):
            B[i, j] = A[i + 15, 2]
        for j in range(10, 26):
            A[i + j, i] = 1


def test_a_write_in_a_sibling_loop_is_not_judged_by_the_facts_of_the_read():
    """``i = 2`` writes ``A[15, 2]`` at ``j = 13``, which ``i = 0`` reads: the facts at the read bound ``j`` by 9."""
    sdfg = read_then_overwrite_rows.to_sdfg(simplify=True)
    transformation = LoopToMap()
    transformation.loop = next(
        r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable == "i"
    )
    assert not transformation.can_be_applied(transformation.loop.parent_graph, 0, sdfg, False)


def test_descending_strided_loop_visits_the_same_elements():
    @dace.program
    def descending(A: dace.float64[11]):
        for i in range(10, 0, -4):
            A[i] = 1

    sdfg = descending.to_sdfg(simplify=True)
    assert sdfg.apply_transformations(LoopToMap) == 1
    A = np.zeros(11)
    sdfg(A=A)
    assert list(np.flatnonzero(A)) == [2, 6, 10]


def test_single_iteration_loop_whose_iterator_is_read_later_is_refused():
    """Reproducer: the map dropped the iterator that the exit edge reads."""
    sdfg = dace.SDFG("single_iteration_read_later")
    sdfg.add_array("A", [4], dace.int64)
    loop = LoopRegion("loop", "i < 1", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state(is_start_block=True)
    body.add_edge(body.add_tasklet("fill", {}, {"o"}, "o = 7"), "o", body.add_access("A"), None, dace.Memlet("A[i]"))
    sdfg.add_edge(loop, sdfg.add_state(), dace.InterstateEdge(assignments={"k": "i + 1"}))
    assert sdfg.apply_transformations(LoopToMap) == 0


# Reproducer (never remove): a folded division or a loop away from its bound counted as one iteration (#2673)
@pytest.mark.parametrize("start, condition", [("0", "i <= N - 2 * (N / 2)"), ("5", "i >= 0")])
def test_a_loop_that_may_run_twice_is_no_single_iteration(start, condition):
    sdfg = dace.SDFG("may_run_twice")
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("loop", condition, "i", f"i = {start}", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state(is_start_block=True)
    assert not loop_analysis.loop_provably_at_most_one_iteration(loop, sdfg.facts_at())


# Reproducer (never remove): LoopToMap judged a nested loop without the ranges of the loops around it (#2673)
def test_the_range_of_an_outer_loop_proves_a_single_inner_iteration():
    sdfg = dace.SDFG("outer_range_proves_single_iteration")
    sdfg.add_array("A", [4], dace.float64)
    outer = LoopRegion("outer", "j < 1", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "i <= j", "i", "i = 0", "i = i + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state(is_start_block=True)
    tasklet = body.add_tasklet("carry", {"x"}, {"y"}, "y = x + 1")
    body.add_edge(body.add_read("A"), None, tasklet, "x", dace.Memlet("A[0]"))
    body.add_edge(tasklet, "y", body.add_write("A"), None, dace.Memlet("A[0]"))
    assert LoopToMap.can_be_applied_to(sdfg, loop=inner)


# Reproducer (never remove): LoopToMap declared a symbol twice that the body reads and then assigns (#2673)
def test_a_symbol_read_and_assigned_in_one_iteration_is_declared_once():
    sdfg = dace.SDFG("read_then_assigned_symbol")
    sdfg.add_symbol("j", dace.int32)
    sdfg.add_symbol("start", dace.int64)
    sdfg.add_array("A", [2], dace.int64)
    loop = LoopRegion("loop", "i < 1", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(sdfg.add_state(is_start_block=True), loop, dace.InterstateEdge(assignments={"j": "start"}))
    first, second = loop.add_state(is_start_block=True), loop.add_state()
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"j": "j + 1"}))
    for index, state in enumerate((first, second)):
        tasklet = state.add_tasklet("store", {}, {"o"}, "o = j")
        state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet(f"A[{index}]"))
    assert sdfg.apply_transformations(LoopToMap) == 1
    sdfg.validate()
    A = np.zeros(2, dtype=np.int64)
    sdfg(A=A, start=7)
    assert list(A) == [7, 8]


def test_symbolic_step_of_unknown_sign_stays_a_loop():
    """LoopToMap applies only when the facts prove the sign of the step."""
    N = dace.symbol("N")
    S = dace.symbol("S")
    P = dace.symbol("P", positive=True)

    @dace.program
    def unknown_step(A: dace.float64[N]):
        for i in range(0, N, S):
            A[i] = A[i] + 1

    @dace.program
    def positive_step(A: dace.float64[N]):
        for i in range(0, N, P):
            A[i] = A[i] + 1

    assert unknown_step.to_sdfg(simplify=True).apply_transformations(LoopToMap) == 0
    assert positive_step.to_sdfg(simplify=True).apply_transformations(LoopToMap) == 1


if __name__ == "__main__":
    test_a_symbol_read_and_assigned_in_one_iteration_is_declared_once()
    test_the_range_of_an_outer_loop_proves_a_single_inner_iteration()
    test_a_loop_that_may_run_twice_is_no_single_iteration("0", "i <= N - 2 * (N / 2)")
    test_a_loop_that_may_run_twice_is_no_single_iteration("5", "i >= 0")
    test_single_iteration_loop_whose_iterator_is_read_later_is_refused()
    test_ranges_written_by_two_iterations_stay_a_loop(scale_growing_range, 0)
    test_ranges_written_by_two_iterations_stay_a_loop(scale_sliding_window, 0)
    test_ranges_written_by_two_iterations_stay_a_loop(write_sliding_window, 0)
    test_ranges_written_by_two_iterations_stay_a_loop(write_tail, 0)
    test_ranges_written_by_two_iterations_stay_a_loop(write_diagonals, 0)
    test_ranges_written_by_two_iterations_stay_a_loop(write_tiles, 1)
    test_ranges_written_by_two_iterations_stay_a_loop(write_clamped_tiles, 1)
    test_a_write_in_a_sibling_loop_is_not_judged_by_the_facts_of_the_read()
    test_descending_strided_loop_visits_the_same_elements()
    test_nested_write_offset_by_an_inner_iterator_keeps_the_loop()
    test_a_symbol_the_body_assigns_in_a_branch_keeps_its_declared_type()
    test_transient_read_only_on_interstate_edges_of_two_loops()
    test_symbol_assigned_in_every_branch_before_its_read()
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", default=16, type=int)
    args = parser.parse_args()

    n = np.int32(args.N)

    test_loop_to_map(n)
    test_loop_to_map_wcr(n)
    test_loop_to_map_dataflow_on_guard(n)
    test_loop_to_map_negative_step(n)
    test_loop_to_map_variable_used(n)
    test_loop_to_map_variable_reassigned(n)
    test_output_copy()
    test_output_accumulate()
    test_empty_loop()
    test_interstate_dep()
    test_need_for_tasklet()
    test_need_for_transient()
    test_iteration_variable_used_outside()
    test_symbol_race()
    test_symbol_write_before_read()
    test_symbol_array_mix(False)
    test_symbol_array_mix(True)
    test_symbol_array_mix_2(False)
    test_symbol_array_mix_2(True)
    test_internal_symbol_used_outside(False)
    test_internal_symbol_used_outside(True)
    test_shared_local_transient_single_state()
    test_thread_local_transient_single_state()
    test_shared_local_transient_multi_state()
    test_thread_local_transient_multi_state()
    test_nested_loops()
    test_internal_write()
    test_specialize()
    test_rotated_loop_to_map(False)
    test_rotated_loop_to_map(True)
    test_self_loop_to_map()
    test_nested_sdfg_nested_loop()
    test_stride_symbol_propagated_to_nested_sdfg()
    test_loop_to_map_with_loop_invariant_if()
    test_invariant_sized_temporary_is_privatized_per_iteration()
    test_shared_temporary_read_after_loop_stays_sequential()
    test_dynamic_write_slab_separated_by_iteration_var()
    test_refuse_when_body_assigns_loop_range_symbol()
    test_a_symbol_the_body_assigns_in_a_branch_keeps_its_declared_type()


def branchy_symbol_loop() -> dace.SDFG:
    """A loop whose body is a two-armed conditional, each arm assigning ``s`` on its own
    interstate edge and writing ``A[i]`` from it."""
    sdfg = dace.SDFG("l2m_branchy_symbol")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_symbol("s", dace.int64)
    loop = LoopRegion("loop", "i < 20", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)

    cond = ConditionalBlock("choose", sdfg=sdfg, parent=loop)
    loop.add_node(cond, is_start_block=True)
    for label, expr, condition in (("then", "i + 1", "i % 2 == 0"), ("else", "i + 2", None)):
        region = ControlFlowRegion(f"{label}_body", sdfg=sdfg)
        first = region.add_state(f"{label}_first", is_start_block=True)
        second = region.add_state(f"{label}_second")
        region.add_edge(first, second, dace.InterstateEdge(assignments={"s": expr}))
        t = second.add_tasklet(f"{label}_write", {}, {"o"}, "o = s")
        second.add_edge(t, "o", second.add_write("A"), None, dace.Memlet("A[i]"))
        cond.add_branch(dace.properties.CodeBlock(condition) if condition else None, region)

    sdfg.validate()
    return sdfg


def test_conditional_body_does_not_crash_the_match():
    """Every arm assigns ``s`` before reading it, so the loop is a Map. The branch-intersection
    bookkeeping must not raise: a raised exception is swallowed as 'does not apply', which
    silently disables LoopToMap for every loop shaped like this."""
    sdfg = branchy_symbol_loop()
    assert sdfg.apply_transformations(LoopToMap) == 1

    A = np.zeros(20)
    sdfg(A=A)
    expected = np.array([(i + 1) if i % 2 == 0 else (i + 2) for i in range(20)], dtype=np.float64)
    assert np.allclose(A, expected)
    test_refusal_reason_follows_block_order_not_memory_addresses()
    test_a_read_is_judged_against_the_facts_of_the_loop_not_of_the_read()
    test_a_dependency_token_in_the_body_does_not_block_the_map()
    test_symbolic_step_of_unknown_sign_stays_a_loop()
