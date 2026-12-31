# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""What the launch of a GPU kernel needs to know before the kernel runs: the range, the thread block, the grid barrier."""

import re

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from tests.utils import wire_gpu_stream

GLOBAL = dtypes.StorageType.GPU_Global
IMPLEMENTATIONS = ("old", "new")
N = dace.symbol("N", dace.int64)
K = dace.symbol("K", dace.int64)


def generated(sdfg: dace.SDFG, implementation: str) -> tuple[str, str]:
    """The host and the device code of ``sdfg``."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()
    return tuple("\n".join(obj.clean_code for obj in code if obj.title == title) for title in ("Frame", "CUDA"))


def count_up_to_element(name: str, bounds_storage: dtypes.StorageType, connector: str) -> dace.SDFG:
    """A kernel that adds 1 to ``A[j]`` for ``j`` below ``bounds[2]``, which it takes through ``connector``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [64], dace.int32, storage=GLOBAL)
    sdfg.add_array("bounds", [4], dace.int32, storage=bounds_storage)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("count", {"j": f"0:{connector}"}, schedule=dtypes.ScheduleType.GPU_Device)
    entry.add_in_connector(connector)
    state.add_edge(state.add_read("bounds"), None, entry, connector, dace.Memlet("bounds[2]"))
    tasklet = state.add_tasklet("add", {"i"}, {"o"}, "o = i + 1")
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="i", memlet=dace.Memlet("A[j]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[j]"))
    return sdfg


# Reproducer (never remove): a range connector named unlike its data was undeclared in the launcher and the kernel (#2259 review, F5)
def test_a_range_connector_is_defined_where_the_range_is_evaluated():
    sdfg = count_up_to_element("range_connector", dtypes.StorageType.CPU_Heap, "limit")
    _, device = generated(sdfg, "new")
    kernel = device[device.index("__global__") : device.index("DACE_EXPORTED void __dace_runkernel_count")]
    launcher = device[device.rindex("void __dace_runkernel_count") :]
    for function in (kernel, launcher):
        assert re.search(r"\bint limit = ", function), function
        assert "bounds[" not in function, "a kernel or its launcher reads the array instead of the value"


# Reproducer (never remove): the launch read a range element in device memory on the host (#2259 review, F6)
@pytest.mark.parametrize("connector", ("limit", "bounds"))
def test_a_range_element_in_device_memory_is_copied_to_the_host(connector):
    sdfg = count_up_to_element(f"device_range_{connector}", GLOBAL, connector)
    host, device = generated(sdfg, "new")
    copy, launch = host.index("DeviceToHost"), re.search(r"__dace_runkernel_count\w*\(__state", host).start()
    assert copy < host.index("StreamSynchronize", copy) < launch, host
    assert not re.search(r"\bbounds\b", device)


@pytest.mark.gpu
@pytest.mark.parametrize("storage", (GLOBAL, dtypes.StorageType.CPU_Heap))
def test_a_kernel_with_a_range_element_runs(storage):
    import cupy as cp  # Only GPU tests use CuPy

    sdfg = count_up_to_element(f"range_element_{storage.name}", storage, "limit")
    module = cp if storage == GLOBAL else np
    A = cp.zeros(64, dtype=cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        sdfg(A=A, bounds=module.array([1, 2, 40, 4], dtype=module.int32))
    assert np.array_equal(cp.asnumpy(A), np.arange(64) < 40)


def row_sums(name: str) -> dace.SDFG:
    """``out[i]`` is the sum of ``values[row[i]:row[i + 1]]``: a kernel over ``i`` and a thread-block map over the row."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("row", [9], dace.int32, storage=GLOBAL)
    sdfg.add_array("values", [400], dace.int64, storage=GLOBAL)
    sdfg.add_array("out", [8], dace.int64, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:8"}, schedule=dtypes.ScheduleType.GPU_Device)
    inner, inner_exit = state.add_map("entries", {"j": "begin:end"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    row = state.add_read("row")
    for connector, index in (("begin", "i"), ("end", "i + 1")):
        inner.add_in_connector(connector)
        state.add_memlet_path(row, entry, inner, dst_conn=connector, memlet=dace.Memlet(f"row[{index}]"))
    tasklet = state.add_tasklet("add", {"v"}, {"o"}, "o = v")
    state.add_memlet_path(
        state.add_read("values"), entry, inner, tasklet, dst_conn="v", memlet=dace.Memlet("values[j]")
    )
    state.add_memlet_path(
        tasklet,
        inner_exit,
        exit_node,
        state.add_write("out"),
        src_conn="o",
        memlet=dace.Memlet("out[i]", wcr="lambda a, b: a + b"),
    )
    return sdfg


# Reproducer (never remove): the launch of a kernel named the range connectors of a thread-block map as block size (#2259 review, F7)
def test_the_thread_block_of_a_data_dependent_map_has_a_size_at_launch():
    _, device = generated(row_sums("unsized_block"), "new")
    launcher = device[device.rindex("void __dace_runkernel_rows") :]
    assert "dim3(32, 1, 1)" in launcher and "begin" not in launcher, launcher


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_a_data_dependent_thread_block_map_runs(implementation):
    import cupy as cp  # Only GPU tests use CuPy

    row = np.cumsum([0, 3, 0, 150, 32, 33, 1, 64, 100]).astype(np.int32)
    values = np.arange(400, dtype=np.int64)
    out = cp.zeros(8, dtype=cp.int64)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        row_sums(f"unsized_block_{implementation}")(row=cp.asarray(row), values=cp.asarray(values), out=out)
    assert np.array_equal(cp.asnumpy(out), [values[b:e].sum() for b, e in zip(row[:-1], row[1:])])


# Reproducer (never remove): a kernel with a grid barrier was not launched cooperatively (#2259 review, F9)
@pytest.mark.parametrize(
    "scope, launch", ((SyncScope.GRID, "LaunchCooperativeKernel"), (SyncScope.BLOCK, "LaunchKernel"))
)
def test_a_kernel_with_a_grid_barrier_launches_cooperatively(scope, launch):
    _, device = generated(kernel_with_barrier(scope), "new")
    assert re.search(rf"(cuda|hip){launch}\(", device), device


# Reproducer (never remove): __restrict__ let the compiler move accesses of a written array across a warp barrier (third #2259 review, 3)
@pytest.mark.parametrize("scope", (SyncScope.WARP, SyncScope.BLOCK))
def test_an_array_that_other_threads_write_is_not_restricted(scope):
    _, device = generated(kernel_with_barrier(scope), "new")
    assert re.search(r"__global__ void[^\n]*\bint ?\* ?A\b", device), device


def kernel_with_barrier(scope: SyncScope) -> dace.SDFG:
    """A kernel that writes ``A`` after a barrier of ``scope``."""
    sdfg = dace.SDFG(f"barrier_{scope.name.lower()}")
    sdfg.add_array("A", [32], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"b": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    tasklet, block, block_exit = state.add_mapped_tasklet(
        "write", {"t": "0:32"}, {}, "o = t", {"o": dace.Memlet("A[t]")}, schedule=dtypes.ScheduleType.GPU_ThreadBlock
    )
    sync = Sync("wait", scope=scope)
    state.add_node(sync)
    state.add_nedge(entry, sync, dace.Memlet())
    state.add_nedge(sync, block, dace.Memlet())
    state.add_memlet_path(block_exit, exit_node, state.add_write("A"), src_conn="OUT_A", memlet=dace.Memlet("A[0:32]"))
    return sdfg


# Reproducer (never remove): a copy that code generation added to an SDFG with a wired stream got no stream and no wait (third #2259 review, 5)
def test_a_range_element_in_device_memory_is_read_after_the_stream_is_wired():
    sdfg = count_up_to_element("wired_before", GLOBAL, "limit")
    wire_gpu_stream(sdfg)
    host, _ = generated(sdfg, "new")
    copy = host.index("MemcpyDeviceToHost, __dace_current_stream)")
    assert host.index("StreamSynchronize(", copy) < host.rindex("__dace_runkernel_count_0"), host


def test_gpu_work_added_after_the_stream_is_wired_is_refused():
    sdfg = count_up_to_element("added_late", dtypes.StorageType.CPU_Heap, "limit")
    wire_gpu_stream(sdfg)
    late = sdfg.add_state_after(sdfg.sink_nodes()[0], "late")
    late.add_mapped_tasklet(
        "late",
        {"i": "0:64"},
        {},
        "o = 0",
        {"o": dace.Memlet("A[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    with pytest.raises(ValueError, match="after its stream was wired"):
        generated(sdfg, "new")


# Reproducer (never remove): a tasklet of block 0 also ran in the first block of every other row (second #2259 review, 17)
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_a_tasklet_of_one_block_counts_the_blocks_of_the_whole_grid(implementation):
    sdfg = dace.SDFG("one_block")
    sdfg.add_array("A", [1], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"y": "0:4", "x": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    block, block_exit = state.add_map("threads", {"t": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = 1", location={"gpu_block": 0, "gpu_thread": 0})
    state.add_nedge(entry, block, dace.Memlet())
    state.add_nedge(block, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, block_exit, exit_node, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[0]")
    )
    _, device = generated(sdfg, implementation)
    assert "if ((blockIdx.x + gridDim.x * blockIdx.y) == 0)" in device, device


# Reproducer (never remove): ``2 * (z / 1) % 4`` in place of ``2 * ((z / 1) % 4)`` for a strided fourth dimension (#2259 reuse review)
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_a_strided_fourth_dimension_of_a_thread_block_map_has_its_own_index(implementation):
    sdfg = dace.SDFG("four_dimensions")
    sdfg.add_array("A", [8, 2, 2, 2], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)
    ranges = {"a": "0:8:2", "b": "0:2", "c": "0:2", "d": "0:2"}
    block, block_exit = state.add_map("threads", ranges, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = 1")
    state.add_nedge(entry, block, dace.Memlet())
    state.add_nedge(block, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, block_exit, exit_node, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[a, b, c, d]")
    )
    _, device = generated(sdfg, implementation)
    a, b = (re.search(rf"\bint {name} = (.*threadIdx\.z.*);", device).group(1) for name in "ab")
    indices = [[eval(e.replace("threadIdx.z", "z").replace("/", "//"), {"z": z}) for e in (a, b)] for z in range(8)]
    assert indices == [[2 * (z % 4), z // 4] for z in range(8)]


# Reproducer (never remove): a kernel without arguments got an empty list of arguments, which is no valid C++ (second #2259 review, 16)
def test_a_kernel_without_arguments_has_a_valid_argument_list():
    sdfg = dace.SDFG("no_arguments")
    state = sdfg.add_state()
    entry, exit_node = state.add_map("nothing", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("use", {}, {}, "(void)i;", language=dtypes.Language.CPP, side_effects=True)
    state.add_nedge(entry, tasklet, dace.Memlet())
    state.add_nedge(tasklet, exit_node, dace.Memlet())
    _, device = generated(sdfg, "new")
    assert re.search(r"_args\[\] = \{ nullptr \};", device), device


# Reproducer (never remove): the launcher had two parameters of one name for data named like its stream (#2259 review 7)
def test_data_may_be_named_gpu_stream():
    sdfg = dace.SDFG("stream_name")
    sdfg.add_array("gpu_stream", [64], dace.float64, storage=GLOBAL)
    memlet = {"o": dace.Memlet("gpu_stream[i]")}
    sdfg.add_state().add_mapped_tasklet(
        "fill", {"i": "0:64"}, {}, "o = i", memlet, schedule=dtypes.ScheduleType.GPU_Device, external_edges=True
    )
    _, device = generated(sdfg, "new")
    parameters = re.search(r"void __dace_runkernel_fill\w*\(([^)]*)\)", device).group(1).split(",")
    names = [parameter.split()[-1].lstrip("*") for parameter in parameters]
    assert "gpu_stream" in names and len(names) == len(set(names)), names


def build_kernel_in_host_map_sdfg() -> dace.SDFG:
    """Outer ``blocks`` map stays Sequential (host); the inner ``kernel`` map is GPU_Device."""
    sdfg = dace.SDFG("kernel_in_host_map")
    sdfg.add_array("a", (K, N), dace.float64, storage=GLOBAL)
    sdfg.add_array("b", (K, N), dace.float64, storage=GLOBAL)

    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("blocks", {"ibl": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    kernel_entry, kernel_exit = state.add_map("kernel", {"jk": "0:K"}, schedule=dtypes.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("scale", {"inp": None}, {"out": None}, "out = inp * 2.0")

    state.add_memlet_path(
        state.add_read("a"), outer_entry, kernel_entry, tasklet, dst_conn="inp", memlet=dace.Memlet("a[jk, ibl]")
    )
    state.add_memlet_path(
        tasklet, kernel_exit, outer_exit, state.add_write("b"), src_conn="out", memlet=dace.Memlet("b[jk, ibl]")
    )
    return sdfg


def test_a_kernel_in_a_host_map_launches_on_the_stream_of_the_map():
    host, _ = generated(build_kernel_in_host_map_sdfg(), "new")
    launches = [line for line in host.splitlines() if re.match(r"\s*__dace_runkernel_\w+\(.*\);$", line)]
    assert launches and all("__dace_current_stream" in line and "nullptr" not in line for line in launches), launches


def dynamic_range_kernel_sdfg() -> dace.SDFG:
    """The bounds arrive through connectors named after their scalars, as the frontend emits them."""
    sdfg = dace.SDFG("dynamic_range_kernel")
    sdfg.add_scalar("kidia", dace.int32)
    sdfg.add_scalar("kfdia", dace.int32)
    sdfg.add_array("a", (N,), dace.float64, storage=GLOBAL)
    sdfg.add_array("b", (N,), dace.float64, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"jl": "kidia:kfdia + 1"}, schedule=dtypes.ScheduleType.GPU_Device)
    for bound in ("kidia", "kfdia"):
        entry.add_in_connector(bound)
        state.add_edge(state.add_read(bound), None, entry, bound, dace.Memlet(f"{bound}[0]"))
    tasklet = state.add_tasklet("scale", {"inp"}, {"out"}, "out = inp * 2.0")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="inp", memlet=dace.Memlet("a[jl]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="out", memlet=dace.Memlet("b[jl]"))
    return sdfg


@pytest.mark.gpu
def test_dynamic_range_bounds_reach_the_kernel():
    import cupy as cp  # Only GPU tests use CuPy

    sdfg = dynamic_range_kernel_sdfg()
    host_code = "\n".join(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cpp")
    self_initialized = re.search(r"^\s*int (kidia|kfdia) = \1;", host_code, re.MULTILINE)
    assert self_initialized is None, "a bound is shadowed by a self-initialized copy"

    n = 32
    a = cp.arange(n, dtype=np.float64)
    b = cp.zeros(n, dtype=np.float64)
    sdfg(a=a, b=b, kidia=np.int32(4), kfdia=np.int32(20), N=n)
    expected = np.zeros(n)
    expected[4:21] = 2.0 * np.arange(4, 21)
    assert np.array_equal(b.get(), expected)


if __name__ == "__main__":
    test_a_kernel_without_arguments_has_a_valid_argument_list()
    test_a_range_connector_is_defined_where_the_range_is_evaluated()
    for name in ("limit", "bounds"):
        test_a_range_element_in_device_memory_is_copied_to_the_host(name)
    for memory in (GLOBAL, dtypes.StorageType.CPU_Heap):
        test_a_kernel_with_a_range_element_runs(memory)
    test_the_thread_block_of_a_data_dependent_map_has_a_size_at_launch()
    for generator in IMPLEMENTATIONS:
        test_a_data_dependent_thread_block_map_runs(generator)
        test_a_strided_fourth_dimension_of_a_thread_block_map_has_its_own_index(generator)
        test_a_tasklet_of_one_block_counts_the_blocks_of_the_whole_grid(generator)
    test_a_kernel_with_a_grid_barrier_launches_cooperatively(SyncScope.GRID, "LaunchCooperativeKernel")
    test_a_kernel_with_a_grid_barrier_launches_cooperatively(SyncScope.BLOCK, "LaunchKernel")
    for barrier in (SyncScope.WARP, SyncScope.BLOCK):
        test_an_array_that_other_threads_write_is_not_restricted(barrier)
    test_a_range_element_in_device_memory_is_read_after_the_stream_is_wired()
    test_gpu_work_added_after_the_stream_is_wired_is_refused()
    test_data_may_be_named_gpu_stream()
    test_a_kernel_in_a_host_map_launches_on_the_stream_of_the_map()
    test_dynamic_range_bounds_reach_the_kernel()
