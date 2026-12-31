# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Code beside the maps of a GPU kernel runs as often as the program says, and with what the maps computed."""

import re
import warnings
from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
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


def copy_of_the_sum() -> dace.SDFG:
    """``S[i]`` is the sum of row ``i`` of ``A``, copied out of the kernel map from the register that the threads add to."""
    sdfg = dace.SDFG("copy_of_the_sum")
    sdfg.add_array("A", [ROWS, SIZE], dace.int32, storage=GLOBAL)
    sdfg.add_array("S", [ROWS], dace.int32, storage=GLOBAL)
    sdfg.add_scalar("total", dace.int32, storage=REGISTER, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": f"0:{ROWS}"}, schedule=Schedule.GPU_Device)
    inner, inner_exit = state.add_map("inner", {"j": f"0:{SIZE}"}, schedule=Schedule.GPU_Device)
    tasklet = state.add_tasklet("add", {"a": None}, {"o": None}, "o = a")
    total = state.add_access("total")
    state.add_memlet_path(state.add_read("A"), entry, inner, tasklet, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(tasklet, inner_exit, total, src_conn="o", memlet=dace.Memlet("total[0]", wcr=SUM))
    state.add_memlet_path(total, exit_node, state.add_write("S"), memlet=dace.Memlet("S[i]"))
    return sdfg


def pop_beside_a_map() -> dace.SDFG:
    """Each iteration of the kernel pops one element of a stream, which all threads of the map use."""

    def build(body: dace.SDFG) -> None:
        body.add_stream("Q", dace.int32, buffer_size=2**10, storage=GLOBAL)
        body.add_scalar("first", dace.int32, storage=REGISTER, transient=True)
        state = body.add_state("pop", is_start_block=True)
        add_store(state, "o = v", "Q[0]", "first[0]")
        add_map(body.add_state_after(state), Schedule.GPU_Device, SIZE, "o = v", {"v": "first[0]"}, "B[i, j]")

    sdfg = device_kernel(build)
    sdfg.add_stream("Q", dace.int32, buffer_size=2**10, storage=GLOBAL, transient=True)
    state = sdfg.nodes()[0]
    call = next(n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    entry = state.entry_node(call)
    call.add_in_connector("Q")
    state.add_memlet_path(state.add_read("Q"), entry, call, dst_conn="Q", memlet=dace.Memlet("Q[0]", dynamic=True))
    return sdfg


def read_through_a_view() -> dace.SDFG:
    """The map sets ``B`` to 1, and then ``S[i]`` is ``B[i, 0]``, read through a view of ``B``."""
    sdfg, body = dace.SDFG("read_through_a_view"), dace.SDFG("body")
    for owner in (sdfg, body):
        owner.add_array("B", [ROWS, SIZE], dace.int32, storage=GLOBAL)
        owner.add_array("S", [ROWS], dace.int32, storage=GLOBAL)
    sdfg.add_view("V", [ROWS, SIZE], dace.int32, storage=GLOBAL)
    body.add_array("V", [ROWS, SIZE], dace.int32, storage=GLOBAL)
    body.add_symbol("i", dace.int32)
    write = body.add_state("write", is_start_block=True)
    add_map(write, Schedule.GPU_Device, SIZE, "o = 1", {}, "B[i, j]")
    add_store(body.add_state_after(write), "o = v", "V[i, 0]", "S[i]")
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": f"0:{ROWS}"}, schedule=Schedule.GPU_Device)
    call = state.add_nested_sdfg(body, {"V": None}, {"B": None, "S": None}, {"i": "i"})
    whole = f"B[0:{ROWS}, 0:{SIZE}]"
    view = state.add_access("V")
    state.add_edge(state.add_read("B"), None, view, "views", dace.Memlet(whole))
    state.add_memlet_path(view, entry, call, dst_conn="V", memlet=dace.Memlet(f"V[0:{ROWS}, 0:{SIZE}]"))
    state.add_memlet_path(call, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet(whole))
    state.add_memlet_path(call, exit_node, state.add_write("S"), src_conn="S", memlet=dace.Memlet(f"S[0:{ROWS}]"))
    return sdfg


# Reproducer (never remove): a pop or a view beside a map was not seen, and the kernel merged
@pytest.mark.parametrize("build", (pop_beside_a_map, read_through_a_view))
def test_a_kernel_is_split_at_a_pop_or_a_view_beside_its_map(build) -> None:
    sdfg = build()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*stay nested")
        NestedGPUDeviceMapLowering().apply_pass(sdfg, {})
    assert number_of_kernels(sdfg) == 2


# Reproducer (never remove): a copy out of a map scope was not seen, and each thread stored its part of the sum
def test_a_copy_of_a_sum_out_of_a_kernel_is_refused() -> None:
    # MapFission cannot split a copy
    with pytest.raises(NotImplementedError, match="cannot be split"):
        NestedGPUDeviceMapLowering().apply_pass(copy_of_the_sum(), {})


@pytest.mark.gpu
def test_a_read_through_a_view_beside_a_map_computes() -> None:
    import cupy as cp  # Only GPU tests use CuPy

    B, S = cp.full((ROWS, SIZE), 5, cp.int32), cp.zeros(ROWS, cp.int32)
    read_through_a_view()(B=B, S=S)
    np.testing.assert_array_equal(S.get(), 1)
    np.testing.assert_array_equal(B.get(), 1)


def store_beside_a_map_that_may_be_empty() -> dace.SDFG:
    """Sets ``S[i] = 7`` whatever the size ``M`` of the map is."""

    def build(body: dace.SDFG) -> None:
        body.add_symbol("M", dace.int32)
        copy = body.add_state("copy", is_start_block=True)
        add_map(copy, Schedule.GPU_Device, "M", "o = 1", {}, "B[i, j]")
        add_store(body.add_state_after(copy), "o = 7", None, "S[i]")

    sdfg = device_kernel(build)
    sdfg.add_symbol("M", dace.int32)
    next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)).symbol_mapping["M"] = "M"
    return sdfg


# Reproducer (never remove): with M = 0 the merged kernel launched nothing and the store was lost
def test_a_store_beside_a_map_that_may_be_empty_gets_its_own_kernel() -> None:
    sdfg = store_beside_a_map_that_may_be_empty()
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})
    assert number_of_kernels(sdfg) == 2


@pytest.mark.gpu
def test_a_store_beside_an_empty_map_is_written() -> None:
    import cupy as cp  # Only GPU tests use CuPy

    A, B, S = cp.zeros((ROWS, SIZE), cp.int32), cp.zeros((ROWS, SIZE), cp.int32), cp.zeros(ROWS, cp.int32)
    store_beside_a_map_that_may_be_empty()(A=A, B=B, S=S, M=0)
    np.testing.assert_array_equal(S.get(), np.full(ROWS, 7))
    np.testing.assert_array_equal(B.get(), 0)


def code_beside_in_a_sequential_map(kind: str) -> dace.SDFG:
    """A persistent kernel whose sequential map holds more than one device map: ``dependent`` maps or an ``update``."""
    sdfg = dace.SDFG(f"{kind}_in_sequential")
    for array in "ABT":
        sdfg.add_array(array, [4, 100], dace.int32, storage=GLOBAL)
    sdfg.add_array("count", [4], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("kernel", {"ignore": "0:1"}, schedule=Schedule.GPU_Persistent)
    loop, loop_exit = state.add_map("loop", {"k": "0:4"}, schedule=Schedule.Sequential)
    first, first_exit = state.add_map("first", {"i": "0:100"}, schedule=Schedule.GPU_Device)
    copy = state.add_tasklet("copy", {"a": None}, {"o": None}, "o = a")
    state.add_memlet_path(state.add_read("A"), outer, loop, first, copy, dst_conn="a", memlet=dace.Memlet("A[k, i]"))
    written = dace.Memlet("T[k, i]")
    if kind == "update":
        path = (copy, first_exit, loop_exit, outer_exit, state.add_write("T"))
        state.add_memlet_path(*path, src_conn="o", memlet=written)
        count = state.add_tasklet("count", {}, {"o": None}, "o = 1")
        state.add_nedge(loop, count, dace.Memlet())
        path = (count, loop_exit, outer_exit, state.add_write("count"))
        state.add_memlet_path(*path, src_conn="o", memlet=dace.Memlet("count[k]", wcr=SUM))
    else:
        between = state.add_access("T")
        state.add_memlet_path(copy, first_exit, between, src_conn="o", memlet=written)
        second, second_exit = state.add_map("second", {"i2": "0:100"}, schedule=Schedule.GPU_Device)
        reverse = state.add_tasklet("reverse", {"a": None}, {"o": None}, "o = a")
        state.add_memlet_path(between, second, reverse, dst_conn="a", memlet=dace.Memlet("T[k, 99 - i2]"))
        path = (reverse, second_exit, loop_exit, outer_exit, state.add_write("B"))
        state.add_memlet_path(*path, src_conn="o", memlet=dace.Memlet("B[k, i2]"))
    return sdfg


def nested_sdfg_in_a_sequential_map(update: bool) -> dace.SDFG:
    """Sets ``A[k, i] = 100 * k + i`` in a device map of a nested SDFG below a sequential map, which also adds to
    ``count[k]`` with ``update``."""
    sdfg, body = dace.SDFG("nested_in_sequential"), dace.SDFG("body")
    body.add_array("A", [4, 100], dace.int32, storage=GLOBAL)
    body.add_symbol("k", dace.int32)
    state = body.add_state()
    state.add_mapped_tasklet(
        "number",
        {"i": "0:100"},
        {},
        "o = 100 * k + i",
        {"o": dace.Memlet("A[k, i]")},
        schedule=Schedule.GPU_Device,
        external_edges=True,
    )
    outputs = ["A"]
    if update:
        body.add_array("count", [4], dace.int32, storage=GLOBAL)
        add_store(state, "o = 1", None, "count[k]", SUM)
        outputs.append("count")
    for name in outputs:
        sdfg.add_datadesc(name, body.arrays[name].clone())
    top = sdfg.add_state()
    outer, outer_exit = top.add_map("kernel", {"ignore": "0:1"}, schedule=Schedule.GPU_Persistent)
    loop, loop_exit = top.add_map("loop", {"k": "0:4"}, schedule=Schedule.Sequential)
    call = top.add_nested_sdfg(body, {}, dict.fromkeys(outputs), {"k": "k"})
    top.add_memlet_path(outer, loop, call, memlet=dace.Memlet())
    for name in outputs:
        whole = "A[0:4, 0:100]" if name == "A" else "count[0:4]"
        path = (call, loop_exit, outer_exit, top.add_write(name))
        top.add_memlet_path(*path, src_conn=name, memlet=dace.Memlet(whole))
    return sdfg


# Reproducer (never remove): no barrier between dependent maps below a sequential map, and every thread ran the update
@pytest.mark.parametrize(
    "build, argument",
    (
        (code_beside_in_a_sequential_map, "dependent"),
        (code_beside_in_a_sequential_map, "update"),
        (nested_sdfg_in_a_sequential_map, True),
    ),
)
def test_code_beside_a_device_map_below_a_sequential_map_is_refused(build, argument) -> None:
    sdfg = build(argument)
    sdfg.validate()
    with pytest.raises(NotImplementedError, match="device maps nested in others"):
        NestedGPUDeviceMapLowering().apply_pass(sdfg, {})


def test_a_nested_sdfg_with_only_a_device_map_below_a_sequential_map_is_lowered() -> None:
    sdfg = nested_sdfg_in_a_sequential_map(False)
    assert NestedGPUDeviceMapLowering().apply_pass(sdfg, {}) == 1
    assert number_of_kernels(sdfg) == 0


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only
def test_a_nested_sdfg_below_a_sequential_map_computes() -> None:
    import cupy as cp  # Only GPU tests use CuPy

    A = cp.zeros((4, 100), cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        nested_sdfg_in_a_sequential_map(False)(A=A)
    np.testing.assert_array_equal(A.get(), np.arange(4)[:, None] * 100 + np.arange(100))


def add_push(state: dace.SDFGState, value: str) -> None:
    add_map(state, Schedule.GPU_ThreadBlock, THREADS, f"o = {value}", {"v": "A[j]"}, "Q[0]")


def add_pop(state: dace.SDFGState) -> None:
    drained = dace.Memlet("Q[0]", other_subset=f"0:{THREADS}", dynamic=True)
    state.add_nedge(state.add_read("Q"), state.add_write("C"), drained)


def push_twice_then_pop(body: dace.SDFG) -> None:
    body.add_stream("Q", dace.int32, buffer_size=2**16, storage=GLOBAL, transient=True)
    first = body.add_state("first", is_start_block=True)
    add_push(first, "v")
    second = body.add_state_after(first, "second")
    add_push(second, "v + 1")
    add_pop(body.add_state_after(second, "pop"))


def push_in_a_loop_then_pop(body: dace.SDFG) -> None:
    body.add_stream("Q", dace.int32, buffer_size=2**16, storage=GLOBAL, transient=True)
    loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
    body.add_node(loop, is_start_block=True)
    add_push(loop.add_state("push", is_start_block=True), "v + t")
    pop = body.add_state("pop")
    body.add_edge(loop, pop, dace.InterstateEdge())
    add_pop(pop)


def push_to_a_filled_stream() -> dace.SDFG:
    """A device kernel fills a stream of the program with ``A``, a persistent kernel pushes ``A + 1`` and pops."""
    sdfg, body = dace.SDFG("filled_stream"), dace.SDFG("body")
    for owner in (sdfg, body):
        owner.add_array("A", [THREADS], dace.int32, storage=GLOBAL)
        owner.add_array("C", [THREADS], dace.int32, storage=GLOBAL)
    sdfg.add_stream(
        "Q", dace.int32, buffer_size=2**16, storage=GLOBAL, transient=True, lifetime=dtypes.AllocationLifetime.SDFG
    )
    body.add_stream("Q", dace.int32, buffer_size=2**16, storage=GLOBAL)
    push = body.add_state("push", is_start_block=True)
    add_push(push, "v + 1")
    add_pop(body.add_state_after(push, "pop"))
    fill = sdfg.add_state("fill", is_start_block=True)
    add_map(fill, Schedule.GPU_Device, THREADS, "o = v", {"v": "A[j]"}, "Q[0]")
    state = sdfg.add_state_after(fill, "kernel")
    entry, exit_node = state.add_map("kernel", {"block": "0:8"}, schedule=Schedule.GPU_Persistent)
    call = state.add_nested_sdfg(body, {"A": None}, {"Q": None, "C": None})
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="A", memlet=dace.Memlet(f"A[0:{THREADS}]"))
    queue = dace.Memlet("Q[0]", dynamic=True)
    state.add_memlet_path(call, exit_node, state.add_write("Q"), src_conn="Q", memlet=queue)
    state.add_memlet_path(call, exit_node, state.add_write("C"), src_conn="C", memlet=dace.Memlet(f"C[0:{THREADS}]"))
    return sdfg


def stream_kernel(build) -> dace.SDFG:
    return build() if build is push_to_a_filled_stream else persistent_kernel(build.__name__, build)


STREAMS = ((push_twice_then_pop, 1), (push_in_a_loop_then_pop, 1), (push_to_a_filled_stream, 0))


# Reproducer (never remove): a stream was emptied ahead of each state that pushes, and lost what was pushed before
@pytest.mark.old_gpu_codegen_only
@pytest.mark.parametrize("build, resets", STREAMS)
def test_a_stream_is_emptied_at_most_once(build, resets: int) -> None:
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        code = next(obj.clean_code for obj in stream_kernel(build).generate_code() if obj.language == "cu")
    assert code.count(".reset();") == resets
    # Ahead of the loop, not in each of its iterations
    assert "for (int t" not in code or code.index(".reset();") < code.index("for (int t")


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only
@pytest.mark.parametrize("build, resets", STREAMS)
def test_the_first_pushed_elements_of_a_stream_are_popped_first(build, resets: int) -> None:
    import cupy as cp  # Only GPU tests use CuPy

    arrays = {"A": cp.ones(THREADS, cp.int32), "C": cp.zeros(THREADS, cp.int32)}
    if build is not push_to_a_filled_stream:
        arrays["count"] = cp.zeros(1, cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        stream_kernel(build)(**arrays)
    np.testing.assert_array_equal(arrays["C"].get(), 1)


def push_and_collect_in_a_loop(body: dace.SDFG) -> None:
    """Each of three levels pushes ``A + t`` to a stream that lies over ``C``."""
    body.add_stream("Q", dace.int32, buffer_size=THREADS * 3, storage=GLOBAL, transient=True)
    loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
    body.add_node(loop, is_start_block=True)
    push = loop.add_state("push", is_start_block=True)
    # The device pushes THREADS elements, not each block
    add_map(push, Schedule.GPU_Device, THREADS, "o = v + t", {"v": "A[j]"}, "Q[0]")
    queue = next(node for node in push.data_nodes() if node.data == "Q")
    push.add_nedge(queue, push.add_write("C"), dace.Memlet("C[0]"))


def levels_kernel(name: str) -> dace.SDFG:
    shapes = {"A": [THREADS], "C": [THREADS * 3]}
    return kernel(name, push_and_collect_in_a_loop, shapes, Schedule.GPU_Persistent, "block")


# Reproducer (never remove): nothing pops a stream over an array, so each level was written behind the one before
@pytest.mark.old_gpu_codegen_only
def test_a_collected_stream_is_emptied_in_each_iteration() -> None:
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        code = next(o.clean_code for o in levels_kernel("collect_in_a_loop").generate_code() if o.language == "cu")
    start, collected = (match.start() for match in re.finditer(re.escape(".reset();"), code))
    sync = "cooperative_groups::this_grid().sync();"
    assert start < code.index("for (int t") < code.index(".push(") < collected
    assert sync in code[code.index(".push(") : collected] and sync in code[collected:]


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only
def test_each_level_starts_at_the_front_of_the_array() -> None:
    import cupy as cp  # Only GPU tests use CuPy

    A, C = cp.ones(THREADS, cp.int32), cp.zeros(THREADS * 3, cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        levels_kernel("levels")(A=A, C=C)
    np.testing.assert_array_equal(C.get(), [3] * THREADS + [0] * THREADS * 2)


def update_and_share(update: str) -> Build:
    """An update of shared state in the same part as a register that every thread needs."""

    def build(body: dace.SDFG) -> None:
        body.add_transient("val", [1], dace.int32, storage=REGISTER)
        first = body.add_state("first", is_start_block=True)
        if update == "pop":
            body.add_stream("Q", dace.int32, buffer_size=2**10, storage=GLOBAL, transient=True)
            add_store(first, "o = v", "Q[0]", "val[0]")
        else:
            add_store(first, "o = v", "A[0]", "val[0]")
        if update == "pinned":
            body.arrays["count"].storage = dtypes.StorageType.CPU_Pinned
            body.parent_sdfg.arrays["count"].storage = dtypes.StorageType.CPU_Pinned
            add_store(first, "o = v", "val[0]", "count[0]", SUM)
        elif update == "push":
            body.add_stream("Q", dace.int32, buffer_size=2**10, storage=GLOBAL, transient=True)
            add_store(first, "o = v", "val[0]", "Q[0]")
        elif update == "own":
            body.add_transient("own", [64], dace.int32, storage=GLOBAL)
            add_store(first, "o = v", "val[0]", "own[0]", SUM)
        reads = {"v": "val[0]", "w": "own[0]"} if update == "own" else {"v": "val[0]"}
        code = "o = v + w" if update == "own" else "o = v"
        add_map(body.add_state_after(first), Schedule.GPU_ThreadBlock, THREADS, code, reads, "C[j]")

    return build


# Reproducer (never remove): every thread updated pinned memory, pushed to or popped from a stream, or added to an array
# of its block
@pytest.mark.old_gpu_codegen_only
@pytest.mark.parametrize("update", ("pinned", "push", "pop", "own"))
def test_an_update_that_must_run_once_beside_a_value_of_every_thread_is_refused(update: str) -> None:
    sdfg, body = dace.SDFG(f"mixed_{update}"), dace.SDFG("body")
    shapes = {"A": [THREADS], "C": [THREADS], "count": [1]}
    for owner in (sdfg, body):
        for array, shape in shapes.items():
            owner.add_array(array, shape, dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"block": "0:4"}, schedule=Schedule.GPU_Persistent)
    call = state.add_nested_sdfg(body, dict.fromkeys(shapes), dict.fromkeys(shapes))
    for array, shape in shapes.items():
        whole = f"{array}[0:{shape[0]}]"
        state.add_memlet_path(state.add_read(array), entry, call, dst_conn=array, memlet=dace.Memlet(whole))
        state.add_memlet_path(call, exit_node, state.add_write(array), src_conn=array, memlet=dace.Memlet(whole))
    update_and_share(update)(body)
    with pytest.raises(NotImplementedError, match="states of their own"):
        NestedGPUDeviceMapLowering().apply_pass(sdfg, {})


def register_beside_a_map() -> dace.SDFG:
    """``B[i, j]`` is ``2 * A[i]``, which the kernel keeps in a register."""
    sdfg = dace.SDFG("register_beside_a_map")
    sdfg.add_array("A", [ROWS], dace.int32, storage=GLOBAL)
    sdfg.add_array("B", [ROWS, SIZE], dace.int32, storage=GLOBAL)
    sdfg.add_scalar("twice", dace.int32, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": f"0:{ROWS}"}, schedule=Schedule.GPU_Device)
    inner, inner_exit = state.add_map("inner", {"j": f"0:{SIZE}"}, schedule=Schedule.GPU_Device)
    double = state.add_tasklet("double", {"a": None}, {"o": None}, "o = 2 * a")
    use = state.add_tasklet("use", {"a": None}, {"o": None}, "o = a")
    twice = state.add_access("twice")
    state.add_memlet_path(state.add_read("A"), entry, double, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(double, "o", twice, None, dace.Memlet("twice[0]"))
    state.add_memlet_path(twice, inner, use, dst_conn="a", memlet=dace.Memlet("twice[0]"))
    path = (use, inner_exit, exit_node, state.add_write("B"))
    state.add_memlet_path(*path, src_conn="o", memlet=dace.Memlet("B[i, j]"))
    return sdfg


def siblings_with_other_params(body: dace.SDFG) -> None:
    state = body.add_state("siblings", is_start_block=True)
    add_map(state, Schedule.GPU_Device, SIZE, "o = 1", {}, "B[i, j]")
    state.add_mapped_tasklet(
        "other",
        {"k": f"0:{SIZE}"},
        {},
        "o = 2",
        {"o": dace.Memlet("A[i, k]")},
        schedule=Schedule.GPU_Device,
        external_edges=True,
    )


# Reproducer (never remove): a register beside a map, or another name of a map parameter, launched a second kernel
@pytest.mark.parametrize("build", (register_beside_a_map, siblings_with_other_params))
def test_maps_that_can_share_their_kernel_do(build) -> None:
    sdfg = build() if build is register_beside_a_map else device_kernel(build)
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})
    assert number_of_kernels(sdfg) == 1


@pytest.mark.gpu
def test_a_register_beside_a_map_computes() -> None:
    import cupy as cp  # Only GPU tests use CuPy

    A, B = cp.arange(ROWS, dtype=cp.int32), cp.zeros((ROWS, SIZE), cp.int32)
    register_beside_a_map()(A=A, B=B)
    np.testing.assert_array_equal(B.get(), 2 * np.arange(ROWS)[:, None] * np.ones(SIZE))


@pytest.mark.gpu
def test_sibling_maps_with_other_params_compute() -> None:
    import cupy as cp  # Only GPU tests use CuPy

    A, B, S = cp.zeros((ROWS, SIZE), cp.int32), cp.zeros((ROWS, SIZE), cp.int32), cp.zeros(ROWS, cp.int32)
    device_kernel(siblings_with_other_params)(A=A, B=B, S=S)
    np.testing.assert_array_equal(A.get(), 2)
    np.testing.assert_array_equal(B.get(), 1)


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
    for build in (pop_beside_a_map, read_through_a_view):
        test_a_kernel_is_split_at_a_pop_or_a_view_beside_its_map(build)
    test_a_copy_of_a_sum_out_of_a_kernel_is_refused()
    test_a_read_through_a_view_beside_a_map_computes()
    test_a_store_beside_a_map_that_may_be_empty_gets_its_own_kernel()
    test_a_store_beside_an_empty_map_is_written()
    test_code_beside_a_device_map_below_a_sequential_map_is_refused(code_beside_in_a_sequential_map, "dependent")
    test_code_beside_a_device_map_below_a_sequential_map_is_refused(code_beside_in_a_sequential_map, "update")
    test_code_beside_a_device_map_below_a_sequential_map_is_refused(nested_sdfg_in_a_sequential_map, True)
    test_a_nested_sdfg_with_only_a_device_map_below_a_sequential_map_is_lowered()
    test_a_nested_sdfg_below_a_sequential_map_computes()
    for build, resets in STREAMS:
        test_a_stream_is_emptied_at_most_once(build, resets)
        test_the_first_pushed_elements_of_a_stream_are_popped_first(build, resets)
    test_a_collected_stream_is_emptied_in_each_iteration()
    test_each_level_starts_at_the_front_of_the_array()
    for update in ("pinned", "push", "pop", "own"):
        test_an_update_that_must_run_once_beside_a_value_of_every_thread_is_refused(update)
    for build in (register_beside_a_map, siblings_with_other_params):
        test_maps_that_can_share_their_kernel_do(build)
    test_a_register_beside_a_map_computes()
    test_sibling_maps_with_other_params_compute()
