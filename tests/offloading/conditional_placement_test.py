# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Every path through a conditional, and out of a loop, leaves a container where the code after it expects it.

* A conditional without ``else`` has a path that skips the arm, so the arm restores what it moved, and the copies it
  needs stay inside it, where only the path that runs the arm pays for them.
* The blocks after a conditional know the locations every arm leaves, not only the first.
* A loop body ending in a conditional copies back once per iteration, not once per branch.
* The placement visits each arm once, not once per route: 48 conditionals in a row have 2^48 routes.
"""

import sys

import numpy as np
import pytest
from shared_graphs import (
    SMALL,
    copies,
    in_a_loop,
    later_arm_writes_then_gap_then_host_read,
    loop_ending_in_branches,
    loop_then_host_read,
    offloaded,
)

import dace
from dace.sdfg.state import ConditionalBlock

N = dace.symbol("N")
IN_A_ROW = 48
STEPS = 3


def launch_128_wide(sdfg: dace.SDFG) -> dace.SDFG:
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device:
            node.map.schedule = dace.ScheduleType.GPU_Device(block_size=(128, 1, 1))
    return sdfg


@dace.program
def kernel_arm_then_host_read(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    if c > 0:
        for i in dace.map[0:N]:
            A[i] = A[i] * 2.0
    B[0] = A[0]


def test_the_copies_of_a_one_armed_conditional_stay_inside_its_arm():
    sdfg = offloaded(kernel_arm_then_host_read.to_sdfg(simplify=True))
    guard = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    ((_, arm),) = guard.branches

    assert {copy for copy in copies(sdfg) if "gpu_A" in copy} == {("A", "gpu_A", arm), ("gpu_A", "A", arm)}


# Reproducer (never remove): what only the later arm placed had no location after the branch (03eec51bdb)
def test_the_blocks_after_a_conditional_know_where_its_later_arm_left_the_data():
    sdfg = offloaded(later_arm_writes_then_gap_then_host_read())
    undeclared = {
        (state.label, node.data)
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data not in sdfg.arrays
    }
    assert not undeclared, undeclared
    read = next(state for state in sdfg.states() if state.label == "read_T")
    (read_T,) = [node for node in read.data_nodes() if node.data in ("T", "host_T")]
    assert sdfg.arrays[read_T.data].storage != dace.StorageType.GPU_Global
    assert ("T", read_T.data) in [copy[:2] for copy in copies(sdfg)], copies(sdfg)


@pytest.mark.gpu
def test_the_host_read_after_the_conditional_sees_the_device_result():
    sdfg = offloaded(later_arm_writes_then_gap_then_host_read())
    A = np.arange(1, 2 * SMALL + 1, dtype=np.float64)
    X = np.zeros(1)
    out = np.zeros(1)
    sdfg(A=A, X=X, out=out, N=2 * SMALL)
    np.testing.assert_array_equal(out, [2 * A[0]])


def loop_ending_in_branches_reference(A: np.ndarray, B: np.ndarray, c: int) -> None:
    for _ in range(4):
        B[:] = A + 1.0
        if c > 2:
            A[0] = A[0] + 1.0
        elif c > 1:
            A[1] = 2.0
        elif c > 0:
            A[2] = 3.0
        else:
            A[3] = 4.0


@dace.program
def loop_ending_in_host_branches(A: dace.float64[N], B: dace.float64[N], X: dace.float64[4], c: dace.int64):
    for k in range(4):
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
        if c > 2:
            A[0] = X[0]
        elif c > 1:
            A[1] = X[1]
        elif c > 0:
            A[2] = X[2]
        else:
            A[3] = X[3]


# Reproducer (never remove): a loop body that ends in a branch got one copy per arm (CloudSC)
def test_a_loop_ending_in_a_conditional_copies_back_to_the_device_once():
    """Every arm writes ``A`` on the host, where ``X`` stays. The first copy of ``A`` stands in front of the loop."""
    sdfg = loop_ending_in_host_branches.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False, host_data=["X"])
    copied = [copy[:2] for copy in copies(sdfg) if in_a_loop(copy.region)]
    assert [pair for pair in copied if "gpu_A" in pair] == [("A", "gpu_A")], copied


def test_a_loop_whose_branches_can_run_on_the_device_copies_nothing():
    sdfg = offloaded(loop_ending_in_branches.to_sdfg(simplify=True))
    assert not [copy for copy in copies(sdfg) if in_a_loop(copy.region)]


@pytest.mark.gpu
def test_the_loop_ending_in_a_conditional_computes_what_numpy_computes():
    compiled = launch_128_wide(offloaded(loop_ending_in_branches.to_sdfg(simplify=True))).compile()
    for c in range(4):
        A = np.arange(8, dtype=np.float64)
        B = np.zeros(8)
        want_A, want_B = A.copy(), B.copy()
        loop_ending_in_branches_reference(want_A, want_B, c)
        compiled(A=A, B=B, c=c, N=8)
        np.testing.assert_array_equal(A, want_A, err_msg=f"c = {c}")
        np.testing.assert_array_equal(B, want_B, err_msg=f"c = {c}")


@pytest.mark.gpu
def test_the_host_read_after_the_loop_sees_the_device_result():
    sdfg = launch_128_wide(offloaded(loop_then_host_read.to_sdfg(simplify=True)))
    A = np.arange(8, dtype=np.float64)
    B = np.zeros(8)
    sdfg(A=A, B=B, N=8)
    np.testing.assert_array_equal(A, np.arange(8) + 3.0)
    np.testing.assert_array_equal(B, [3.0] + [0.0] * 7)


@dace.program
def conditionals_in_a_row(A: dace.float64[N], c: dace.int64):
    for step in range(STEPS):
        for i in dace.map[0:N]:
            A[i] = A[i] * 0.5
        for j in dace.unroll(range(IN_A_ROW)):
            if c > j:
                for i in dace.map[0:N]:
                    A[i] = A[i] + 1.0
            else:
                for i in dace.map[0:N]:
                    A[i] = A[i] - 1.0


def conditionals_in_a_row_reference(A: np.ndarray, c: int) -> None:
    for step in range(STEPS):
        taken = min(max(c, 0), IN_A_ROW)
        A *= 0.5
        A += taken - (IN_A_ROW - taken)


def test_conditionals_in_a_row_are_offloaded_and_keep_the_data_on_the_device():
    """The offload finishes, every map is a kernel, and nothing crosses the bus inside the loop."""
    sdfg = offloaded(conditionals_in_a_row.to_sdfg(simplify=True))
    maps = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert len(maps) == 2 * IN_A_ROW + 1
    assert all(entry.map.schedule == dace.ScheduleType.GPU_Device for entry in maps)
    assert not any(in_a_loop(copy.region) for copy in copies(sdfg))


@pytest.mark.gpu
def test_the_offloaded_conditionals_compute_what_numpy_computes():
    compiled = launch_128_wide(offloaded(conditionals_in_a_row.to_sdfg(simplify=True))).compile()
    for c in (0, 5, IN_A_ROW + 2):
        A = np.arange(16, dtype=np.float64)
        want = A.copy()
        conditionals_in_a_row_reference(want, c)
        compiled(A=A, c=c, N=16)
        np.testing.assert_array_equal(A, want, err_msg=f"c = {c}")


if __name__ == "__main__":
    test_the_copies_of_a_one_armed_conditional_stay_inside_its_arm()
    test_the_blocks_after_a_conditional_know_where_its_later_arm_left_the_data()
    test_a_loop_ending_in_a_conditional_copies_back_to_the_device_once()
    test_a_loop_whose_branches_can_run_on_the_device_copies_nothing()
    test_conditionals_in_a_row_are_offloaded_and_keep_the_data_on_the_device()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        test_the_host_read_after_the_conditional_sees_the_device_result()
        test_the_loop_ending_in_a_conditional_computes_what_numpy_computes()
        test_the_host_read_after_the_loop_sees_the_device_result()
        test_the_offloaded_conditionals_compute_what_numpy_computes()
