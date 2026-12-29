# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Values that the offloading must carry between host and device, on emulated device memory (``device_emulation_test``)."""

import copy
import re
import tempfile

import numpy as np
import pytest
from device_emulation_test import offloaded_on_the_host

import dace
from dace import dtypes
from dace.properties import CodeBlock
from dace.sdfg import infer_types
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation.auto.data_placement import ApplyGPUStorage
from dace.transformation.interstate import StateFusion
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator
from dace.transformation.passes.offloading.offloading_helpers import callback_symbol_names, is_callback_tasklet

N = dace.symbol("N")
LENGTH = 8


def assert_same_values(sdfg: dace.SDFG, shapes: dict[str, tuple[int, ...]], device_arguments: bool, **sizes) -> None:
    """The offloaded ``sdfg`` leaves in its arguments what the original leaves there."""
    source = copy.deepcopy(sdfg)
    if device_arguments:
        ApplyGPUStorage().apply_pass(source, {})
    rng = np.random.default_rng(7)
    want = {name: rng.random(shape) for name, shape in shapes.items()}
    got = copy.deepcopy(want)
    with (
        tempfile.TemporaryDirectory() as folder,
        dace.config.set_temporary("default_build_folder", value=folder),
    ):
        sdfg.compile()(**want, **sizes)
        offloaded_on_the_host(source).compile()(**got, **sizes)
    for name in shapes:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


@dace.program
def return_after_a_host_loop(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    s = 1.0
    for i in range(N):
        s = 0.5 * s + 1.0
        A[i] = s
    if c > 0:
        return
    for i in dace.map[0:N]:
        B[i] = B[i] * 2.0


# Reproducer (never remove): an early return lost what the host wrote into a device argument, stage_on_host (cf795bd247)
def test_an_early_return_hands_back_what_the_host_wrote():
    for c in (0, 1):
        sdfg = return_after_a_host_loop.to_sdfg(simplify=True)
        assert_same_values(sdfg, {"A": (LENGTH,), "B": (LENGTH,)}, device_arguments=True, c=c, N=LENGTH)


@dace.program
def host_loop_between_two_writes(A: dace.float64[N], B: dace.float64[N], out: dace.float64[N]):
    out[:] = A + 1.0
    for i in range(4):
        out[i] = 2.0 * B[i]
    out[5:N] = 3.0 * A[5:N]


# Reproducer (never remove): the first kernel overwrites ``out``, so the pass skipped every later copy of it to the
# device and lost the writes of the host loop, eval_IR (cf795bd247)
def test_a_host_write_between_two_kernels_reaches_the_device():
    shapes = dict.fromkeys(("A", "B", "out"), (LENGTH,))
    assert_same_values(host_loop_between_two_writes.to_sdfg(simplify=True), shapes, device_arguments=False, N=LENGTH)


def branch_on_an_overwritten_array() -> dace.SDFG:
    """A kernel writes ``out[0:3]``, a branch reads ``out[5]``, and a second kernel writes all of ``out``."""
    sdfg = dace.SDFG("branch_on_an_overwritten_array")
    for name in ("A", "B", "out"):
        sdfg.add_array(name, [LENGTH], dace.float64)

    def kernel(region, label: str, stop: int, target: str) -> dace.SDFGState:
        state = region.add_state(label, is_start_block=len(region.nodes()) == 0)
        state.add_mapped_tasklet(
            label,
            {"i": f"0:{stop}"},
            {"x": dace.Memlet("A[i]")},
            "y = x + 1.0",
            {"y": dace.Memlet(f"{target}[i]")},
            external_edges=True,
        )
        return state

    part = kernel(sdfg, "part", 3, "out")
    branch = ConditionalBlock("branch")
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("out[5] > 0.0"), arm)
    sdfg.add_node(branch)
    kernel(arm, "taken", LENGTH, "B")
    sdfg.add_edge(part, branch, dace.InterstateEdge())
    sdfg.add_edge(branch, kernel(sdfg, "all_of_it", LENGTH, "out"), dace.InterstateEdge())
    return sdfg


# Reproducer (never remove): a branch condition did not count as a read, so ``out`` was not copied to the device and the
# condition read garbage from it, read_anywhere (cf795bd247)
def test_a_branch_reads_an_array_that_the_device_overwrites_later():
    shapes = dict.fromkeys(("A", "B", "out"), (LENGTH,))
    assert_same_values(branch_on_an_overwritten_array(), shapes, device_arguments=False)


def host_only(function):
    """Keeps the frontend from parsing ``function``: a call to it stays a Python callback."""
    return function


CALLED_WITH: list[float] = []


@host_only
def record(x):
    CALLED_WITH.append(float(x[1]))


@dace.program
def callback_after_a_kernel(A: dace.float64[LENGTH], B: dace.float64[LENGTH]):
    for i in dace.map[0:LENGTH]:
        B[i] = 2.0 * A[i]
    record(B)


@dace.program
def callback_in_a_loop_with_a_kernel(A: dace.float64[LENGTH], B: dace.float64[LENGTH]):
    for step in range(2):
        for i in dace.map[0:LENGTH]:
            B[i] = B[i] + A[i]
        for k in range(2):
            record(B)


# Reproducer (never remove): a Python callback that reads an array of the device was wrapped into a size-1 kernel,
# wrap_free_computation (cf795bd247)
@pytest.mark.parametrize("program", [callback_after_a_kernel, callback_in_a_loop_with_a_kernel], ids=lambda p: p.name)
@pytest.mark.parametrize("device_arguments", [False, True])
@pytest.mark.parametrize("one_state", [False, True])
def test_a_callback_runs_on_the_host_with_the_values_of_the_kernel(program, device_arguments: bool, one_state: bool):
    sdfg = program.to_sdfg(simplify=True)
    if one_state:
        sdfg.apply_transformations_repeated(StateFusion)
    source = copy.deepcopy(sdfg)
    if device_arguments:
        ApplyGPUStorage().apply_pass(source, {})
    source.apply_gpu_transformations()
    for node, state in source.all_nodes_recursive():
        if is_callback_tasklet(node, callback_symbol_names(source)):
            assert not is_devicelevel_gpu(state.sdfg, state, node), f"{node} runs in a kernel"
    CALLED_WITH.clear()
    assert_same_values(sdfg, {"A": (LENGTH,), "B": (LENGTH,)}, device_arguments, record=record)
    calls = len(CALLED_WITH) // 2
    assert calls > 0 and CALLED_WITH[:calls] == CALLED_WITH[calls:]


def reversed_through_a_block_buffer() -> dace.SDFG:
    """One block writes ``buffer[i]`` from ``private``, a value of one thread, then each thread reads ``buffer[31 - i]``."""
    sdfg = dace.SDFG("reversed_through_a_block_buffer")
    for name in ("A", "B"):
        sdfg.add_array(name, [32], dace.float64)
    sdfg.add_transient("buffer", [32], dace.float64)
    sdfg.add_transient("private", [2], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    kernel, kernel_exit = state.add_map("kernel", {"b": "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)
    fill, fill_exit = state.add_map("fill", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    read, read_exit = state.add_map("read", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    first, second, last = (state.add_tasklet(name, {"x"}, {"y"}, "y = x") for name in ("first", "second", "last"))
    private, buffer = state.add_access("private"), state.add_access("buffer")
    state.add_memlet_path(state.add_read("A"), kernel, fill, first, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_edge(first, "y", private, None, dace.Memlet("private[1]"))
    state.add_edge(private, None, second, "x", dace.Memlet("private[1]"))
    state.add_memlet_path(second, fill_exit, buffer, src_conn="y", memlet=dace.Memlet("buffer[i]"))
    state.add_memlet_path(buffer, read, last, dst_conn="x", memlet=dace.Memlet("buffer[31 - i]"))
    state.add_memlet_path(last, read_exit, kernel_exit, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    return sdfg


# Reproducer (never remove): a buffer that two thread-block maps of one kernel share became a register, so each thread had
# its own, _correct_transient_storage_locations (cf795bd247)
def test_a_buffer_that_thread_blocks_share_is_no_register():
    sdfg = reversed_through_a_block_buffer()
    sdfg.apply_gpu_transformations()
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    assert sdfg.arrays["buffer"].storage == dtypes.StorageType.GPU_Shared
    assert sdfg.arrays["private"].storage == dtypes.StorageType.Register


def column_view_on_both_sides() -> dace.SDFG:
    """A kernel, then a serial loop, read the view ``column`` of ``A[:, 1]``."""
    sdfg = dace.SDFG("column_view_on_both_sides")
    sdfg.add_array("A", [LENGTH, LENGTH], dace.float64)
    sdfg.add_view("column", [LENGTH], dace.float64, strides=[LENGTH])
    for name in ("B", "C"):
        sdfg.add_array(name, [LENGTH], dace.float64)

    def column(state: dace.SDFGState) -> dace.nodes.AccessNode:
        view = state.add_access("column")
        state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet(f"A[0:{LENGTH}, 1]"))
        return view

    kernel = sdfg.add_state("kernel", is_start_block=True)
    kernel.add_mapped_tasklet(
        "double",
        {"i": f"0:{LENGTH}"},
        {"x": dace.Memlet("column[i]")},
        "y = 2.0 * x",
        {"y": dace.Memlet("B[i]")},
        external_edges=True,
        input_nodes={"column": column(kernel)},
    )
    loop = LoopRegion("loop", f"i < {LENGTH}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(kernel, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    increment = body.add_tasklet("increment", {"x"}, {"y"}, "y = x + 1.0")
    body.add_edge(column(body), None, increment, "x", dace.Memlet("column[i]"))
    body.add_edge(increment, "y", body.add_write("C"), None, dace.Memlet("C[i]"))
    return sdfg


# Reproducer (never remove): the host copy of a view lost its strides, _register_new_copy_transient (cf795bd247)
def test_the_twin_of_a_view_keeps_its_strides():
    shapes = {"A": (LENGTH, LENGTH), "B": (LENGTH,), "C": (LENGTH,)}
    assert_same_values(column_view_on_both_sides(), shapes, device_arguments=False)


# Reproducer (never remove): the device copy of an array lost its offset, _register_new_copy_transient (cf795bd247)
def test_the_twin_of_an_array_keeps_its_offset():
    sdfg = dace.SDFG("array_that_starts_at_one")
    sdfg.add_array("A", [LENGTH], dace.float64, offset=[-1])
    sdfg.add_array("B", [LENGTH], dace.float64)
    sdfg.add_state(is_start_block=True).add_mapped_tasklet(
        "double",
        {"i": f"1:{LENGTH + 1}"},
        {"x": dace.Memlet("A[i]")},
        "y = 2.0 * x",
        {"y": dace.Memlet("B[i - 1]")},
        external_edges=True,
    )
    assert_same_values(sdfg, {"A": (LENGTH,), "B": (LENGTH,)}, device_arguments=False)


@dace.program
def adds_an_optional_array_twice(A: dace.float64[LENGTH] | None, B: dace.float64[LENGTH]):
    if A is not None:
        B[:] = B + 2 * A
    for _ in range(2):
        B[:] = B * 2
        if A is not None:
            A[:] = A + B


# Reproducer (never remove): an absent optional argument was copied to the device, also on the path without its guard
# (offload review E6)
def test_an_optional_argument_is_copied_only_if_it_is_there():
    sdfg = adds_an_optional_array_twice.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    copying = [
        state for state in sdfg.states() for edge in state.edges() if {edge.src.label, edge.dst.label} == {"A", "A_gpu"}
    ]
    assert copying
    for state in copying:
        choice = state.parent_graph.parent_graph
        assert isinstance(choice, ConditionalBlock), f"{state} copies A unasked"
        assert [condition.as_string for condition, _ in choice.branches] == ["(A is not None)"]


@pytest.mark.gpu
@pytest.mark.parametrize("present", (True, False))
def test_a_program_runs_without_its_optional_argument(present: bool):
    a = np.arange(LENGTH, dtype=np.float64) if present else None
    b = np.ones(LENGTH)
    want_a, want_b = copy.deepcopy(a), b.copy()
    adds_an_optional_array_twice.f(want_a, want_b)
    sdfg = adds_an_optional_array_twice.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    sdfg(A=a, B=b)
    assert np.array_equal(b, want_b)
    assert not present or np.array_equal(a, want_a)


def host_work_around_an_access(writes: bool) -> dace.SDFG:
    """Beside a kernel that reads ``A``, one tasklet reads ``A[0]``, then a second one reads ``A[1]``: from the value the
    first one ``writes`` there, or else only ordered after it. A last state reads ``A[1]``."""
    sdfg = dace.SDFG(f"host_work_around_an_access_{int(writes)}")
    for name in ("A", "B", "C", "D"):
        sdfg.add_array(name, [LENGTH], dace.float64)
    state = sdfg.add_state("mixed", is_start_block=True)
    source, inner = state.add_read("A"), state.add_access("A")
    double = {"x": dace.Memlet("A[i]")}, "y = 2.0 * x", {"y": dace.Memlet("B[i]")}
    state.add_mapped_tasklet("double", {"i": f"0:{LENGTH}"}, *double, external_edges=True, input_nodes={"A": source})
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = x + 1.0")
    second = state.add_tasklet("second", {"x"}, {"y"}, "y = x + 3.0")
    state.add_edge(state.add_read("A"), None, first, "x", dace.Memlet("A[0]"))
    if writes:
        state.add_edge(first, "y", inner, None, dace.Memlet("A[1]"))
    else:
        state.add_edge(first, "y", state.add_write("C"), None, dace.Memlet("C[0]"))
        state.add_nedge(first, inner, dace.Memlet())
    state.add_edge(inner, None, second, "x", dace.Memlet("A[1]"))
    state.add_edge(second, "y", state.add_write("D"), None, dace.Memlet("D[0]"))
    last = sdfg.add_state_after(state, "last")
    copy_ = last.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    last.add_edge(last.add_read("A"), None, copy_, "x", dace.Memlet("A[1]"))
    last.add_edge(copy_, "y", last.add_write("C"), None, dace.Memlet("C[1]"))
    return sdfg


# Reproducer (never remove): a size-1 kernel handed a container it only reads out through its exit, so a read-only
# argument was copied back to the host, _forward_input_only_map_data (offload-trim review, bug 2)
def test_a_size1_kernel_writes_no_container_that_it_only_reads():
    sdfg = host_work_around_an_access(writes=False)
    sdfg.apply_gpu_transformations(simplify=False)
    written = {node.data for state in sdfg.states() for node in state.data_nodes() if state.in_degree(node) > 0}
    assert "A" not in written, "the read-only A is copied back"
    assert_same_values(host_work_around_an_access(writes=False), dict.fromkeys("ABCD", (LENGTH,)), False)


def test_a_value_written_and_read_inside_a_size1_kernel_leaves_it():
    """No exit names the write, so the kernel must not take ``A`` as a constant pointer."""
    sdfg = host_work_around_an_access(writes=True)
    assert_same_values(sdfg, dict.fromkeys("ABCD", (LENGTH,)), device_arguments=False)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        sdfg.apply_gpu_transformations()
        device = "".join(unit.clean_code for unit in sdfg.generate_code() if unit.language == "cu")
    takes = [line for line in device.splitlines() if "size1_wrap" in line and re.search(r"double[^,]*\bA_gpu\b", line)]
    assert takes and not any(re.search(r"const double[^,]*\bA_gpu\b", line) for line in takes), takes


def one_arm_returns(kernel_first: bool) -> dace.SDFG:
    """One arm writes ``A`` on the host and returns, the other in a kernel, and a kernel reads ``A`` after them."""
    sdfg = dace.SDFG("one_arm_returns")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    versions = ConditionalBlock("versions")
    sdfg.add_node(versions, is_start_block=True)
    leaves, goes_on = (ControlFlowRegion(label, sdfg=sdfg) for label in ("leaves", "goes_on"))
    arms = (goes_on, leaves) if kernel_first else (leaves, goes_on)
    versions.add_branch(CodeBlock("c > 0"), arms[0])
    versions.add_branch(None, arms[1])
    write = leaves.add_state("host_write", is_start_block=True)
    five = write.add_tasklet("five", {}, {"o"}, "o = 5.0")
    write.add_edge(five, "o", write.add_write("A"), None, dace.Memlet("A[0]"))
    leave = ReturnBlock("leave")
    leaves.add_node(leave)
    leaves.add_edge(write, leave, dace.InterstateEdge())
    after = sdfg.add_state("after")
    sdfg.add_edge(versions, after, dace.InterstateEdge())
    for state, out in ((goes_on.add_state("bump", is_start_block=True), "A"), (after, "B")):
        state.add_mapped_tasklet(
            f"write_{out}",
            {"i": "0:N"},
            {"a": dace.Memlet("A[i]")},
            "o = a + 1",
            {"o": dace.Memlet(f"{out}[i]")},
            external_edges=True,
        )
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the arm that returns set where the other one leaves its data, OffloadToAccelerator: the array
# went to the host and back between two kernels, or to the device right before the return (4c93428a96)
@pytest.mark.parametrize("kernel_first", (True, False))
def test_an_arm_that_returns_does_not_place_the_data_after_the_branch(kernel_first):
    sdfg = one_arm_returns(kernel_first)
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    versions = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    arms = {arm.label: arm for _, arm in versions.branches}
    copies = {
        label: [state.label for state in arm.states() if state.label.startswith("copy")] for label, arm in arms.items()
    }
    assert copies["leaves"] == [], copies
    assert not any("to_host" in label for label in copies["goes_on"]), copies


if __name__ == "__main__":
    for kernel_first in (True, False):
        test_an_arm_that_returns_does_not_place_the_data_after_the_branch(kernel_first)
    test_an_early_return_hands_back_what_the_host_wrote()
    test_a_host_write_between_two_kernels_reaches_the_device()
    test_a_branch_reads_an_array_that_the_device_overwrites_later()
    for program in (callback_after_a_kernel, callback_in_a_loop_with_a_kernel):
        for device_arguments in (False, True):
            for one_state in (False, True):
                test_a_callback_runs_on_the_host_with_the_values_of_the_kernel(program, device_arguments, one_state)
    test_a_buffer_that_thread_blocks_share_is_no_register()
    test_the_twin_of_a_view_keeps_its_strides()
    test_the_twin_of_an_array_keeps_its_offset()
    test_an_optional_argument_is_copied_only_if_it_is_there()
    test_a_program_runs_without_its_optional_argument(True)
    test_a_program_runs_without_its_optional_argument(False)
    test_a_size1_kernel_writes_no_container_that_it_only_reads()
    test_a_value_written_and_read_inside_a_size1_kernel_leaves_it()
