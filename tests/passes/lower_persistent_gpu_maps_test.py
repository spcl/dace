# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :class:`LowerPersistentGPUMaps`: the device maps of a persistent kernel become grid-stride loops."""

import re

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes import ComputePersistentKernelRange
from dace.libraries.standard.nodes.compute_persistent_kernel_range import sizing_code
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.properties import CodeBlock
from dace.transformation.passes.lower_persistent_gpu_maps import LowerPersistentGPUMaps

GPU_DEVICE = dace.dtypes.ScheduleType.GPU_Device
GPU_GLOBAL = dace.dtypes.StorageType.GPU_Global
K = dace.symbol("K", dtype=dace.int32)
GPU_PERSISTENT = dace.dtypes.ScheduleType.GPU_Persistent
N = dace.symbol("N", dtype=dace.int64)


def lower(sdfg: dace.SDFG) -> int | None:
    lowered = LowerPersistentGPUMaps().apply_pass(sdfg, {})
    sdfg.validate()
    return lowered


def persistent_kernel(tiled: bool, name: str) -> dace.SDFG:
    """A persistent kernel named ``name`` whose device map doubles ``A``, tiled into thread-block maps or not."""
    sdfg = dace.SDFG(f"{name}_{'tiled' if tiled else 'flat'}")
    sdfg.add_array("A", [N], dace.float64, storage=GPU_GLOBAL)
    state = sdfg.add_state()
    kernel_entry, kernel_exit = state.add_map("kernel", {"ignore": "0:1"}, schedule=GPU_PERSISTENT)
    if tiled:
        device = state.add_map("device", {"t": "0:N:32"}, schedule=GPU_DEVICE)
        block = state.add_map("block", {"i": "t:t + 32"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
        scopes = [kernel_entry, device[0], block[0]], [block[1], device[1], kernel_exit]
    else:
        device = state.add_map("device", {"i": "0:N"}, schedule=GPU_DEVICE)
        scopes = [kernel_entry, device[0]], [device[1], kernel_exit]
    tasklet = state.add_tasklet("double", {"a"}, {"b"}, "b = 2 * a")
    state.add_memlet_path(state.add_read("A"), *scopes[0], tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, *scopes[1], state.add_write("A"), src_conn="b", memlet=dace.Memlet("A[i]"))
    return sdfg


def kernel_of(sdfg: dace.SDFG) -> dace.nodes.MapEntry:
    return next(
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == GPU_PERSISTENT
    )


def strided_map(sdfg: dace.SDFG) -> dace.nodes.MapEntry:
    return next(
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and n.map.label == "device"
    )


@pytest.mark.parametrize("tiled", [False, True])
def test_a_device_map_of_a_persistent_kernel_becomes_a_grid_stride_loop(tiled: bool):
    """The device map starts at the thread (or block) and strides over the whole grid."""
    sdfg = persistent_kernel(tiled, name="grid_stride_loop")
    assert lower(sdfg) == 2, "one kernel sized and one device map lowered"
    assert lower(sdfg) is None
    loop = strided_map(sdfg)
    assert loop.map.schedule == dace.dtypes.ScheduleType.Sequential
    first, _, step = loop.map.range[0]
    blk, nblk, tid, nthr = (dace.symbolic.pystr_to_symbolic(f"__dace_{k}") for k in ("blk", "nblk", "tid", "nthr"))
    if tiled:
        # Each iteration is one tile, which the thread-block map spreads over the threads of a block
        assert (first, step) == (32 * blk, 32 * nblk)
    else:
        assert (first, step) == (blk * nthr + tid, nblk * nthr)


@dace.program
def row_sums(R: dace.int64[N + 1], A: dace.float64[K], b: dace.float64[N]):
    for ignore in dace.map[0:1]:
        for i in dace.map[0:N]:

            @dace.map(_[R[i] : R[i + 1]])
            def accumulate(j):
                a << A[j]
                out >> b(1, lambda x, y: x + y)[i]
                out = a


def test_a_thread_block_map_with_a_dynamic_range_runs_in_each_thread_of_a_thread_strided_loop():
    """Codegen runs such a thread-block map sequentially, so every thread takes its own device-map iterations."""
    sdfg = row_sums.to_sdfg()
    sdfg.apply_gpu_transformations()
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.MapEntry):
                outermost = state.entry_node(node) is None
                node.map.schedule = GPU_PERSISTENT if outermost else dace.dtypes.ScheduleType.Default
    dace.sdfg.infer_types.set_default_schedule_and_storage_types(sdfg, None)
    lower(sdfg)
    loop = next(
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry)
        and n.map.schedule == dace.dtypes.ScheduleType.Sequential
        and "i" in n.map.params
    )
    first, _, step = loop.map.range[0]
    blk, nblk, tid, nthr = (dace.symbolic.pystr_to_symbolic(f"__dace_{k}") for k in ("blk", "nblk", "tid", "nthr"))
    assert (first, step) == (blk * nthr + tid, nblk * nthr)
    tblock_maps = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.dtypes.ScheduleType.GPU_ThreadBlock
    ]
    assert not tblock_maps


def test_a_persistent_kernel_writes_global_memory_outside_its_maps_from_one_thread():
    """The old code generator guards global writes outside maps, the new one has a pass for it."""
    sdfg = persistent_kernel(tiled=False, name="global_write_outside_maps")
    sdfg.add_array("flag", [1], dace.int32, storage=GPU_GLOBAL)
    state = sdfg.start_state
    kernel = kernel_of(sdfg)
    exit_ = state.exit_node(kernel)
    tasklet = state.add_tasklet("raise_flag", {}, {"f"}, "f = 1")
    state.add_nedge(kernel, tasklet, dace.Memlet())
    state.add_memlet_path(tasklet, exit_, state.add_write("flag"), src_conn="f", memlet=dace.Memlet("flag[0]"))

    assert lower(sdfg) == 2
    code = next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")

    old = dace.Config.get("compiler", "cuda", "implementation") == "old"
    if old:
        guard = "if (blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)"
        assert code.index(guard) < code.index("f = 1;")
    else:
        # The first block runs a thread-block map of one iteration, which calls the function with the write
        write = re.search(r"DACE_DFI void (\w+)\([^)]*\) \{[^}]*f = 1;", code)
        assert re.search(
            rf"if \(+__dace_blk == 0\)+ \{{.*if \(__dace_once < 1\) \{{.*{write.group(1)}\(", code, re.DOTALL
        )
    # The old generator ends every state with a grid barrier. Nothing here reads what another block wrote.
    assert ("LaunchCooperativeKernel" in code) == old
    assert ("this_grid().sync();" in code) == old


# Reproducer (never remove): a chain of tasklets that one thread runs was refused for a missing barrier (#2259 review 4, 2)
@pytest.mark.new_gpu_codegen_only
def test_one_thread_may_read_what_it_wrote_outside_the_maps():
    sdfg = persistent_kernel(tiled=False, name="serial_chain")
    for name in ("first", "second"):
        sdfg.add_array(name, [1], dace.int32, storage=GPU_GLOBAL)
    state, kernel = sdfg.start_state, kernel_of(sdfg)
    body = dace.SDFG("chain")
    for name in ("first", "second"):
        body.add_array(name, [1], dace.int32, storage=GPU_GLOBAL)
    chain = body.add_state()
    start = chain.add_tasklet("start", {}, {"o"}, "o = 1")
    between = chain.add_access("first")
    increase = chain.add_tasklet("increase", {"i"}, {"o"}, "o = i + 1")
    chain.add_edge(start, "o", between, None, dace.Memlet("first[0]"))
    chain.add_edge(between, None, increase, "i", dace.Memlet("first[0]"))
    chain.add_edge(increase, "o", chain.add_write("second"), None, dace.Memlet("second[0]"))
    call = state.add_nested_sdfg(body, {}, {"first", "second"})
    state.add_nedge(kernel, call, dace.Memlet())
    for name in ("first", "second"):
        state.add_memlet_path(
            call, state.exit_node(kernel), state.add_write(name), src_conn=name, memlet=dace.Memlet(f"{name}[0]")
        )
    code = next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")
    assert "LaunchKernel" in code and "dim3(32, 1, 1)" in code


# Reproducer (never remove): a persistent kernel in a map of the host was not lowered (#2259 review 4, 4)
def test_a_persistent_kernel_in_a_host_map_is_lowered():
    sdfg = persistent_kernel(tiled=False, name="in_host_map")
    state, kernel = sdfg.start_state, kernel_of(sdfg)
    entry, exit_node = state.add_map("host", {"k": "0:2"}, schedule=dace.dtypes.ScheduleType.Sequential)
    for edge in state.in_edges(kernel):
        state.remove_edge(edge)
        state.add_edge_pair(entry, kernel, edge.src, edge.data, internal_connector=edge.dst_conn)
    for edge in state.out_edges(state.exit_node(kernel)):
        state.remove_edge(edge)
        state.add_edge_pair(exit_node, edge.src, edge.dst, edge.data, internal_connector=edge.src_conn)
    sdfg.validate()
    assert lower(sdfg) == 2


def fill_in_persistent_kernel(shared_size: str | None = None) -> dace.SDFG:
    """A persistent kernel that fills ``A`` with a library node, or copies ``A`` through ``shared_size`` elements of shared
    memory of each block."""
    sdfg = dace.SDFG("fill_kernel" if shared_size is None else "shared_kernel")
    body = dace.SDFG("body")
    for owner in (sdfg, body):
        owner.add_array("A", [N], dace.float64, storage=GPU_GLOBAL)
    state = body.add_state()
    if shared_size is None:
        fill = FillLibraryNode("fill", value=3)
        state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("A"), None, dace.Memlet("A[0:N]"))
    else:
        body.add_transient("S", [N], dace.float64, storage=dace.dtypes.StorageType.GPU_Shared)
        device, device_exit = state.add_map("device", {"t": "0:N:32"}, schedule=GPU_DEVICE)
        block, block_exit = state.add_map("block", {"i": "0:32"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
        put = state.add_tasklet("put", {}, {"o"}, "o = 3")
        get = state.add_tasklet("get", {"a"}, {"o"}, "o = a")
        shared = state.add_access("S")
        state.add_nedge(device, block, dace.Memlet())
        state.add_nedge(block, put, dace.Memlet())
        state.add_edge(put, "o", shared, None, dace.Memlet("S[i]"))
        state.add_edge(shared, None, get, "a", dace.Memlet("S[i]"))
        state.add_memlet_path(
            get, block_exit, device_exit, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[t + i]")
        )
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"ignore": "0:1"}, schedule=GPU_PERSISTENT)
    call = state.add_nested_sdfg(body, {}, {"A"}, {"N": "N"})
    state.add_nedge(entry, call, dace.Memlet())
    state.add_memlet_path(call, exit_node, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0:N]"))
    return sdfg


# Reproducer (never remove): the device map that a library node becomes in a kernel was not lowered (#2259 review 5, 2)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_a_library_node_in_a_persistent_kernel_strides_over_the_grid(implementation):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = next(obj.clean_code for obj in fill_in_persistent_kernel().generate_code() if obj.language == "cu")
    assert re.search(r"for \(\w+ \w+ = .*__dace_blk.*__dace_tid.*\+= \(?__dace_nblk \* __dace_nthr", code)
    assert "blockIdx.x == 0" not in code and "__dace_blk == 0" not in code, "one thread would run the loop of the grid"


# Reproducer (never remove): the function that sizes a kernel used a symbol that it did not know (#2259 review 5, 1)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_a_persistent_kernel_with_shared_memory_of_a_symbolic_size_is_sized(implementation):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "".join(obj.clean_code for obj in fill_in_persistent_kernel("N").generate_code())
    start = code.rindex("int __dace_persistent_blocks_kernel(")
    assert not re.search(r"\bN\b", code[start : code.index("\n}", start)])
    assert re.search(r"resident_blocks = __dace_persistent_blocks_kernel\(__state, .*\bN\b.*\);", code)


# Reproducer (never remove): a kernel with shared memory was sized again when it was lowered again (#2259 review 6, 7)
def test_a_kernel_with_shared_memory_is_sized_once():
    sdfg = fill_in_persistent_kernel("N")
    lower(sdfg)
    sdfg.expand_library_nodes()
    (sizing,) = (
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet) and n.label == "kernel_size"
    )
    sizing.code = CodeBlock(sizing_code("kernel", "8 * N"), dace.dtypes.Language.CPP)
    assert LowerPersistentGPUMaps().apply_pass(sdfg, {}) is None


@pytest.mark.gpu
@pytest.mark.parametrize("shared_size", (None, "N"))
def test_a_persistent_kernel_with_a_library_node_or_shared_memory_runs(shared_size):
    cupy = pytest.importorskip("cupy")
    a = cupy.zeros(1024, dtype=cupy.float64)
    fill_in_persistent_kernel(shared_size)(A=a, N=a.size)
    assert np.all(cupy.asnumpy(a) == 3)


@pytest.mark.gpu
@pytest.mark.parametrize("tiled", [False, True])
def test_the_lowered_persistent_kernel_computes_each_element_once(tiled: bool):
    cupy = pytest.importorskip("cupy")
    sdfg = persistent_kernel(tiled, name="persistent_numeric")
    # Whole tiles: the tiled map's thread-block range is not clipped at N
    a = cupy.arange(1024, dtype=cupy.float64)
    expected = 2 * cupy.asnumpy(a)
    sdfg(A=a, N=a.size)
    assert np.array_equal(cupy.asnumpy(a), expected)


def test_a_device_map_mixing_static_and_dynamic_thread_block_maps_is_refused():
    """A block-strided loop would run the dynamic thread-block map in every thread of the block."""
    sdfg = persistent_kernel(tiled=True, name="mixed_thread_block_maps")
    state = sdfg.start_state
    device = strided_map(sdfg)
    sdfg.add_array("R", [2], dace.int64, storage=GPU_GLOBAL)
    dynamic, dynamic_exit = state.add_map("dyn", {"k": "lo:hi"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
    dynamic.add_in_connector("lo")
    dynamic.add_in_connector("hi")
    reader = state.add_read("R")
    state.add_memlet_path(reader, kernel_of(sdfg), device, dynamic, dst_conn="lo", memlet=dace.Memlet("R[0]"))
    state.add_memlet_path(reader, kernel_of(sdfg), device, dynamic, dst_conn="hi", memlet=dace.Memlet("R[1]"))
    state.add_nedge(dynamic, dynamic_exit, dace.Memlet())
    state.add_nedge(dynamic_exit, state.exit_node(device), dace.Memlet())
    with pytest.raises(NotImplementedError, match="static and dynamic"):
        LowerPersistentGPUMaps().apply_pass(sdfg, {})


@pytest.mark.parametrize(
    "find, message", ((kernel_of, "more than one parameter"), (strided_map, "is not 1D")), ids=("kernel", "device_map")
)
def test_a_second_dimension_in_a_persistent_kernel_is_refused(find, message):
    sdfg = persistent_kernel(tiled=False, name="two_dimensions")
    entry = find(sdfg)
    entry.map.params = [*entry.map.params, "other"]
    entry.map.range = dace.subsets.Range([*entry.map.range, (0, 0, 1)])
    with pytest.raises(NotImplementedError, match=message):
        LowerPersistentGPUMaps().apply_pass(sdfg, {})


def test_nested_device_maps_in_a_persistent_kernel_are_refused():
    """A device map inside another device map has no grid-stride loop of its own."""
    sdfg = persistent_kernel(tiled=True, name="nested_device_maps")
    next(
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and n.map.label == "block"
    ).map.schedule = GPU_DEVICE
    with pytest.raises(NotImplementedError, match="nested in others"):
        LowerPersistentGPUMaps().apply_pass(sdfg, {})


def test_the_sizing_node_must_name_an_existing_kernel():
    """A sizing node without a kernel to size is invalid."""
    sdfg = persistent_kernel(tiled=False, name="sizing_without_kernel")
    state = sdfg.add_state_before(sdfg.start_state)
    sdfg.add_scalar("blocks", dace.int32, transient=True)
    for handle, message in [("", "no kernel_handle"), ("missing", "no kernel map is labeled missing")]:
        sizing = ComputePersistentKernelRange("size", kernel_handle=handle)
        state.add_edge(sizing, "resident_blocks", state.add_write("blocks"), None, dace.Memlet("blocks[0]"))
        with pytest.raises(dace.sdfg.InvalidSDFGError, match=message):
            sdfg.validate()
        state.remove_nodes_from(list(state.nodes()))


def map_in_a_sequential_map(name: str) -> dace.SDFG:
    """A persistent kernel that sets ``A[k, i] = 100 * k + i`` with a device map over ``i`` in a sequential map over ``k``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4, 100], dace.float64, storage=GPU_GLOBAL)
    state = sdfg.add_state()
    kernel, kernel_exit = state.add_map("kernel", {"ignore": "0:1"}, schedule=GPU_PERSISTENT)
    loop, loop_exit = state.add_map("loop", {"k": "0:4"}, schedule=dace.dtypes.ScheduleType.Sequential)
    device, device_exit = state.add_map("device", {"i": "0:100"}, schedule=GPU_DEVICE)
    tasklet = state.add_tasklet("number", {}, {"o"}, "o = 100 * k + i")
    state.add_memlet_path(kernel, loop, device, tasklet, memlet=dace.Memlet())
    state.add_memlet_path(
        tasklet, device_exit, loop_exit, kernel_exit, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[k, i]")
    )
    return sdfg


# Reproducer (never remove): the pass refused a device map in a sequential map, which main compiles (#2259 review 7)
def test_a_device_map_in_a_sequential_map_becomes_a_grid_stride_loop():
    sdfg = map_in_a_sequential_map("in_loop")
    assert lower(sdfg) == 2
    assert "__dace_nblk" in {str(symbol) for symbol in strided_map(sdfg).map.range.free_symbols}


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_a_device_map_in_a_sequential_map_runs(implementation: str):
    import cupy as cp  # Only GPU tests use CuPy

    A = cp.zeros((4, 100))
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        map_in_a_sequential_map(f"in_loop_{implementation}")(A=A)
    assert np.array_equal(A.get(), np.arange(4)[:, None] * 100 + np.arange(100))


def test_the_thread_index_is_linear_over_a_multidimensional_block():
    """Every thread of a 2D or 3D block takes its own iterations, not only the threads of its first row."""
    sdfg = persistent_kernel(tiled=False, name="linear_thread_index")
    kernel = kernel_of(sdfg).map
    kernel.schedule = kernel.schedule.replace(block_size=(16, 4, 1))
    lower(sdfg)
    code = next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")
    assert "threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)" in code
    assert "blockDim.x * blockDim.y * blockDim.z" in code


def test_a_persistent_kernel_is_sized_on_the_host_before_its_state():
    """A ComputePersistentKernelRange before the kernel's state sets the symbol the kernel ranges its blocks over."""
    sdfg = persistent_kernel(tiled=False, name="host_sizing")
    kernel_state = sdfg.start_state
    lower(sdfg)
    kernel = kernel_of(sdfg)
    assert kernel.map.range == dace.subsets.Range([(0, dace.symbol("__dace_blocks_kernel") - 1, 1)])
    (edge,) = sdfg.in_edges(kernel_state)
    (sizing,) = [n for n in edge.src.nodes() if isinstance(n, ComputePersistentKernelRange)]
    assert sizing.kernel_handle == "kernel"
    assert edge.data.assignments == {"__dace_blocks_kernel": "__dace_blocks_kernel_value"}


def test_the_persistent_grid_is_the_occupancy_share_of_the_device():
    """Codegen launches the blocks of the kernel's range and defines the occupancy query the host sizing calls."""
    sdfg = persistent_kernel(tiled=False, name="occupancy_share")
    lower(sdfg)
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "int __dace_persistent_blocks_kernel(" in code
    assert "OccupancyMaxActiveBlocksPerMultiprocessor(&dace_blocks_per_SM, kernel_" in code
    assert "resident_blocks = __dace_persistent_blocks_kernel(__state, 0);" in code
    assert "dim3(__dace_blocks_kernel, 1, 1)" in code
    assert "dace_number_blocks" not in code
    # An interstate edge defines the block count, yet the launcher takes it as an argument
    signature = re.search(r"void __dace_runkernel_kernel\w*\(([^)]*)\)", code).group(1)
    call = re.search(r"__dace_runkernel_kernel\w*\((__state[^;]*)\);", code).group(1)
    assert "int __dace_blocks_kernel" in signature and "__dace_blocks_kernel" in call


def test_two_persistent_kernels_with_one_label_get_their_own_handle_and_symbol():
    """Labels need not be unique, but a kernel's handle and its block-count symbol are."""
    sdfg = persistent_kernel(tiled=False, name="duplicate_labels")
    second = sdfg.add_state_after(sdfg.start_state)
    entry, exit_ = second.add_map("kernel", {"ignore": "0:1"}, schedule=GPU_PERSISTENT)
    second.add_nedge(entry, exit_, dace.Memlet())
    lower(sdfg)
    kernels = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == GPU_PERSISTENT
    ]
    assert sorted(k.map.label for k in kernels) == ["kernel", "kernel_0"]
    assert sorted(str(k.map.range[0][1] + 1) for k in kernels) == ["__dace_blocks_kernel", "__dace_blocks_kernel_0"]


if __name__ == "__main__":
    test_a_device_map_in_a_sequential_map_becomes_a_grid_stride_loop()
    for generator in ("old", "new"):
        test_a_device_map_in_a_sequential_map_runs(generator)
    test_a_kernel_with_shared_memory_is_sized_once()
    for tiled in [False, True]:
        test_a_device_map_of_a_persistent_kernel_becomes_a_grid_stride_loop(tiled)
    test_a_persistent_kernel_writes_global_memory_outside_its_maps_from_one_thread()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        test_one_thread_may_read_what_it_wrote_outside_the_maps()
    test_a_persistent_kernel_in_a_host_map_is_lowered()
    test_a_thread_block_map_with_a_dynamic_range_runs_in_each_thread_of_a_thread_strided_loop()
    for tiled in [False, True]:
        test_the_lowered_persistent_kernel_computes_each_element_once(tiled)
    for implementation in ("old", "new"):
        test_a_library_node_in_a_persistent_kernel_strides_over_the_grid(implementation)
        test_a_persistent_kernel_with_shared_memory_of_a_symbolic_size_is_sized(implementation)
    for shared_size in (None, "N"):
        test_a_persistent_kernel_with_a_library_node_or_shared_memory_runs(shared_size)
    test_a_device_map_mixing_static_and_dynamic_thread_block_maps_is_refused()
    test_a_second_dimension_in_a_persistent_kernel_is_refused(kernel_of, "more than one parameter")
    test_a_second_dimension_in_a_persistent_kernel_is_refused(strided_map, "is not 1D")
    test_nested_device_maps_in_a_persistent_kernel_are_refused()
    test_the_sizing_node_must_name_an_existing_kernel()
    test_the_thread_index_is_linear_over_a_multidimensional_block()
    test_a_persistent_kernel_is_sized_on_the_host_before_its_state()
    test_the_persistent_grid_is_the_occupancy_share_of_the_device()
    test_two_persistent_kernels_with_one_label_get_their_own_handle_and_symbol()
