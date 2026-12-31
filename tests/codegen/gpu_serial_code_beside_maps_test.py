# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Code beside the maps of a GPU kernel runs as often as the program says, and with what the maps computed."""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.lower_nested_gpu_device_maps import NestedGPUDeviceMapLowering

GLOBAL, SHARED = dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared
REGISTER = dtypes.StorageType.Register
Schedule = dtypes.ScheduleType
ROWS, SIZE, THREADS = 8, 16, 32
SUM = "lambda x, y: x + y"

Build = Callable[[dace.SDFG], None]


def kernel(name: str, build: Build, shapes: dict[str, list[int]], schedule: Schedule, param: str) -> dace.SDFG:
    """A kernel over ``param`` around a nested SDFG with the global arrays ``shapes``, which ``build`` fills."""
    sdfg, body = dace.SDFG(name), dace.SDFG("body")
    for owner in (sdfg, body):
        for array, shape in shapes.items():
            owner.add_array(array, shape, dace.int32, storage=GLOBAL)
    body.add_symbol(param, dace.int32)
    build(body)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {param: f"0:{ROWS}"}, schedule=schedule)
    call = state.add_nested_sdfg(body, dict.fromkeys(shapes), dict.fromkeys(shapes), {param: param})
    for array, shape in shapes.items():
        whole = f"{array}[{', '.join(f'0:{size}' for size in shape)}]"
        state.add_memlet_path(state.add_read(array), entry, call, dst_conn=array, memlet=dace.Memlet(whole))
        state.add_memlet_path(call, exit_node, state.add_write(array), src_conn=array, memlet=dace.Memlet(whole))
    return sdfg


def add_map(state, schedule, size, code, reads, target, wcr=None):
    state.add_mapped_tasklet(
        "inner",
        {"j": f"0:{size}"},
        {connector: dace.Memlet(memlet) for connector, memlet in reads.items()},
        code,
        {"o": dace.Memlet(target, wcr=wcr)},
        schedule=schedule,
        external_edges=True,
    )


def add_store(state, code, source, target, wcr=None):
    """A tasklet outside of maps that computes ``target`` from the element ``source``, if any."""
    tasklet = state.add_tasklet("serial", {"v": None} if source else {}, {"o": None}, code)
    if source:
        read = next((n for n in state.data_nodes() if n.data == source.split("[")[0]), None)
        state.add_edge(read or state.add_read(source.split("[")[0]), None, tasklet, "v", dace.Memlet(source))
    state.add_edge(tasklet, "o", state.add_write(target.split("[")[0]), None, dace.Memlet(target, wcr=wcr))


# Device maps nested in a GPU_Device kernel


def add_sum(body: dace.SDFG) -> dace.SDFGState:
    """``total`` is the sum of row ``i`` of ``A``."""
    body.add_scalar("total", dace.int32, storage=REGISTER, transient=True)
    clear = body.add_state("clear", is_start_block=True)
    add_store(clear, "o = 0", None, "total[0]")
    add = body.add_state_after(clear, "add")
    add_map(add, Schedule.GPU_Device, SIZE, "o = a", {"a": "A[i, j]"}, "total[0]", SUM)
    return add


def store_the_sum(body: dace.SDFG) -> None:
    add_store(body.add_state_after(add_sum(body)), "o = v", "total[0]", "S[i]")


def branch_on_the_sum(body: dace.SDFG) -> None:
    add = add_sum(body)
    branch = ConditionalBlock("branch")
    body.add_node(branch)
    body.add_edge(add, branch, dace.InterstateEdge())
    above = ControlFlowRegion("above", sdfg=body)
    branch.add_branch(CodeBlock(f"total > {SIZE}"), above)
    add_map(above.add_state(is_start_block=True), Schedule.GPU_Device, SIZE, "o = 1", {}, "B[i, j]")


def update_beside_a_map(body: dace.SDFG) -> None:
    copy = body.add_state("copy", is_start_block=True)
    add_map(copy, Schedule.GPU_Device, SIZE, "o = a", {"a": "A[i, j]"}, "B[i, j]")
    add_store(body.add_state_after(copy), "o = 1", None, "S[i]", SUM)


def store_beside_a_map(body: dace.SDFG) -> None:
    copy = body.add_state("copy", is_start_block=True)
    add_map(copy, Schedule.GPU_Device, SIZE, "o = a", {"a": "A[i, j]"}, "B[i, j]")
    add_store(body.add_state_after(copy), "o = 7", None, "S[i]")


def device_kernel(build: Build) -> dace.SDFG:
    shapes = {"A": [ROWS, SIZE], "B": [ROWS, SIZE], "S": [ROWS]}
    return kernel(build.__name__, build, shapes, Schedule.GPU_Device, "i")


def number_of_kernels(sdfg: dace.SDFG) -> int:
    return sum(
        isinstance(node, dace.nodes.MapEntry) and node.map.schedule == Schedule.GPU_Device
        for node, _ in sdfg.all_nodes_recursive()
    )


# Reproducer (never remove): one kernel ran the code beside the map in each iteration of the map, with its part of the sum
@pytest.mark.parametrize("build, kernels", ((store_the_sum, 3), (branch_on_the_sum, 3), (update_beside_a_map, 2)))
def test_a_kernel_is_split_where_code_beside_its_maps_cannot_repeat(build: Build, kernels: int) -> None:
    sdfg = device_kernel(build)
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})
    assert number_of_kernels(sdfg) == kernels


def test_a_plain_store_beside_a_map_stays_in_its_kernel() -> None:
    sdfg = device_kernel(store_beside_a_map)
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})
    assert number_of_kernels(sdfg) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("build", (store_the_sum, branch_on_the_sum, update_beside_a_map, store_beside_a_map))
def test_code_beside_nested_device_maps_computes(build: Build) -> None:
    import cupy as cp  # Only GPU tests use CuPy

    source = np.arange(ROWS)[:, None] * np.ones(SIZE, dtype=np.int32)
    A, B, S = cp.asarray(source.astype(np.int32)), cp.zeros((ROWS, SIZE), cp.int32), cp.zeros(ROWS, cp.int32)
    device_kernel(build)(A=A, B=B, S=S)
    sums = np.arange(ROWS) * SIZE
    expected = {
        store_the_sum: (np.zeros_like(source), sums),
        branch_on_the_sum: ((sums > SIZE)[:, None] * np.ones(SIZE), np.zeros(ROWS)),
        update_beside_a_map: (source, np.ones(ROWS)),
        store_beside_a_map: (source, np.full(ROWS, 7)),
    }[build]
    np.testing.assert_array_equal(B.get(), expected[0])
    np.testing.assert_array_equal(S.get(), expected[1])


# Persistent kernels, which only the legacy generator supports


def update_through(storage: dtypes.StorageType) -> Build:
    """Adds ``A[0]`` to ``count`` through memory of ``storage``."""

    def build(body: dace.SDFG) -> None:
        body.add_transient("between", [1], dace.int32, storage=storage)
        state = body.add_state(is_start_block=True)
        add_store(state, "o = v", "A[0]", "between[0]")
        add_store(state, "o = v", "between[0]", "count[0]", SUM)

    return build


def fill_own_array(size: int) -> Build:
    """Every thread reads ``own[0]``, an array of the kernel that code outside of maps fills with ``A[0]``."""

    def build(body: dace.SDFG) -> None:
        body.add_transient("own", [size], dace.int32, storage=GLOBAL)
        load = body.add_state("load", is_start_block=True)
        add_store(load, "o = v", "A[0]", "own[0]")
        add_map(body.add_state_after(load), Schedule.GPU_ThreadBlock, THREADS, "o = v", {"v": "own[0]"}, "C[j]")

    return build


def push_then_pop(body: dace.SDFG) -> None:
    # Every block of the device pushes, not one per iteration of the kernel map
    body.add_stream("Q", dace.int32, buffer_size=2**16, storage=GLOBAL, transient=True)
    push = body.add_state("push", is_start_block=True)
    add_map(push, Schedule.GPU_ThreadBlock, THREADS, "o = v", {"v": "A[j]"}, "Q[0]")
    pop = body.add_state_after(push)
    drained = dace.Memlet("Q[0]", other_subset=f"0:{THREADS}", dynamic=True)
    pop.add_nedge(pop.add_read("Q"), pop.add_write("C"), drained)


def persistent_kernel(name: str, build: Build) -> dace.SDFG:
    shapes = {"A": [THREADS], "C": [THREADS], "count": [1]}
    return kernel(name, build, shapes, Schedule.GPU_Persistent, "block")


# Reproducer (never remove): every thread, or one of each block, updated the count. One thread filled an array of which
# each thread has its own. The state of the pop emptied the queue, and one thread waited there for all others
@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only
@pytest.mark.parametrize(
    "name, build, array, expected",
    (
        ("register", update_through(REGISTER), "count", 7),
        ("shared", update_through(SHARED), "count", 7),
        ("own_array", fill_own_array(4), "C", 7),
        ("queue", push_then_pop, "C", 7),
    ),
)
def test_serial_code_of_a_persistent_kernel_computes(name: str, build: Build, array: str, expected: int) -> None:
    import cupy as cp  # Only GPU tests use CuPy

    arrays = {"A": cp.full(THREADS, 7, cp.int32), "C": cp.zeros(THREADS, cp.int32), "count": cp.zeros(1, cp.int32)}
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        sdfg = persistent_kernel(f"persistent_{name}", build)
        # Checked first: a barrier that one thread reaches makes the kernel run forever
        code = next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")
        assert code.count(".reset();") == (1 if name == "queue" else 0)
        sdfg(**arrays)
    assert (arrays[array].get() == expected).all()


# An update runs once, but each thread needs the value: no guard fits both
@pytest.mark.old_gpu_codegen_only
def test_an_update_beside_a_value_that_other_threads_need_is_refused() -> None:
    def build(body: dace.SDFG) -> None:
        update_through(REGISTER)(body)
        use = body.add_state_after(body.start_block)
        add_map(use, Schedule.GPU_ThreadBlock, THREADS, "o = v", {"v": "between[0]"}, "C[j]")

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        with pytest.raises(NotImplementedError, match="states of their own"):
            persistent_kernel("mixed_update", build).generate_code()


# The kernel cannot have one part of the array per block, as the device sets the number of blocks
@pytest.mark.old_gpu_codegen_only
def test_an_array_too_large_for_one_thread_of_a_persistent_kernel_is_refused() -> None:
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        with pytest.raises(NotImplementedError, match="number of blocks"):
            persistent_kernel("persistent_large_array", fill_own_array(64)).generate_code()


def device_map_in_a_sequential_map() -> dace.SDFG:
    """Sets ``A[k, i] = 100 * k + i`` in a persistent kernel."""
    sdfg = dace.SDFG("device_in_sequential")
    sdfg.add_array("A", [4, 100], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("kernel", {"ignore": "0:1"}, schedule=Schedule.GPU_Persistent)
    loop, loop_exit = state.add_map("loop", {"k": "0:4"}, schedule=Schedule.Sequential)
    device, device_exit = state.add_map("device", {"i": "0:100"}, schedule=Schedule.GPU_Device)
    tasklet = state.add_tasklet("number", {}, {"o": None}, "o = 100 * k + i")
    state.add_memlet_path(outer, loop, device, tasklet, memlet=dace.Memlet())
    target = dace.Memlet("A[k, i]")
    state.add_memlet_path(
        tasklet, device_exit, loop_exit, outer_exit, state.add_write("A"), src_conn="o", memlet=target
    )
    return sdfg


def test_a_device_map_in_a_sequential_map_of_a_persistent_kernel_is_lowered() -> None:
    sdfg = device_map_in_a_sequential_map()
    assert NestedGPUDeviceMapLowering().apply_pass(sdfg, {}) == 1
    assert number_of_kernels(sdfg) == 0


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only
def test_a_device_map_in_a_sequential_map_of_a_persistent_kernel_computes() -> None:
    import cupy as cp  # Only GPU tests use CuPy

    A = cp.zeros((4, 100), cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        device_map_in_a_sequential_map()(A=A)
    np.testing.assert_array_equal(A.get(), np.arange(4)[:, None] * 100 + np.arange(100))


# Reproducer (never remove): the launcher had two parameters of one name for data named like its stream
def test_data_may_be_named_gpu_stream() -> None:
    sdfg = dace.SDFG("stream_name")
    sdfg.add_array("gpu_stream", [64], dace.int32, storage=GLOBAL)
    add_map(sdfg.add_state(), Schedule.GPU_Device, 64, "o = j", {}, "gpu_stream[j]")
    code = next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")
    launcher = next(line for line in code.splitlines() if line.startswith("void __dace_runkernel_"))
    names = [parameter.split()[-1].strip("*)") for parameter in launcher[launcher.index("(") + 1 :].split(",")]
    assert "gpu_stream" in names and len(names) == len(set(names)), names


if __name__ == "__main__":
    for build in (store_the_sum, branch_on_the_sum, update_beside_a_map, store_beside_a_map):
        test_code_beside_nested_device_maps_computes(build)
    test_a_kernel_is_split_where_code_beside_its_maps_cannot_repeat(store_the_sum, 3)
    test_a_kernel_is_split_where_code_beside_its_maps_cannot_repeat(branch_on_the_sum, 3)
    test_a_kernel_is_split_where_code_beside_its_maps_cannot_repeat(update_beside_a_map, 2)
    test_a_plain_store_beside_a_map_stays_in_its_kernel()
    test_serial_code_of_a_persistent_kernel_computes("register", update_through(REGISTER), "count", 7)
    test_serial_code_of_a_persistent_kernel_computes("shared", update_through(SHARED), "count", 7)
    test_serial_code_of_a_persistent_kernel_computes("own_array", fill_own_array(4), "C", 7)
    test_an_array_too_large_for_one_thread_of_a_persistent_kernel_is_refused()
    test_serial_code_of_a_persistent_kernel_computes("queue", push_then_pop, "C", 7)
    test_an_update_beside_a_value_that_other_threads_need_is_refused()
    test_a_device_map_in_a_sequential_map_of_a_persistent_kernel_is_lowered()
    test_a_device_map_in_a_sequential_map_of_a_persistent_kernel_computes()
    test_data_may_be_named_gpu_stream()
