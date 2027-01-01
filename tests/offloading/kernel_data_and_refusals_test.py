# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The twins that copies fill, constant tables, and the programs that offloading refuses."""

import ast
import sys

import numpy as np
import pytest
from shared_graphs import add_branch, add_kernel, copies, count_then_fill, cuda_backend, fill_then_maybe_a_kernel

import dace
from dace import nodes
from dace.sdfg.state import ConditionalBlock
from dace.transformation.dataflow import GPUTransformMap
from dace.transformation.passes.offloading import OffloadToGPU, PrepareForOffloading

N = dace.symbol("N")
GPU = dace.StorageType.GPU_Global


def map_schedules(sdfg: dace.SDFG) -> list[dace.ScheduleType]:
    """The schedule of every map in ``sdfg``."""
    return [n.schedule for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]


# Reproducer (never remove): the path that skips the branch did not fill the twin that the host reads next (review of
# #2553)
def test_the_path_without_a_kernel_fills_what_the_host_reads_next():
    sdfg = fill_then_maybe_a_kernel.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)
    (branch,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    blocks = list(sdfg.bfs_nodes())
    after = [block for block in blocks[blocks.index(branch) + 1 :] if isinstance(block, dace.SDFGState)]
    readers = [state for state in after if "host_T" in {node.data for node in state.source_nodes()}]
    assert readers, "the host reads T after the branch"
    # The path that skips the branch runs exactly these states.
    outside = [block for block in blocks[: blocks.index(readers[0])] if isinstance(block, dace.SDFGState)]
    assert ("T", "host_T") in [copy[:2] for state in outside for copy in copies(state)]


@pytest.mark.gpu
@pytest.mark.parametrize("c", (0, 2))
def test_a_branch_with_a_kernel_leaves_the_value_the_host_reads(c: int):
    sdfg = fill_then_maybe_a_kernel.to_sdfg(simplify=True)
    sdfg.name = f"fill_then_maybe_a_kernel_{c}"
    sdfg.apply_gpu_transformations()
    b = np.zeros(256)
    sdfg(A=np.arange(256.0) + 3, B=b, c=c)
    assert b[0] == (5.0 if c > 1 else 3.0)


# Reproducer (never remove): the pass took a partial write for a full overwrite and skipped the copy to the device. The
# memlet was too wide, or the write was diagonal
@pytest.mark.parametrize("diagonal", (True, False))
def test_a_partial_write_keeps_the_elements_it_skips(diagonal: bool):
    sdfg = dace.SDFG("partial_write")
    sdfg.add_array("A", [N, N] if diagonal else [N], dace.float64)
    sdfg.add_transient("x", [1], dace.float64)
    state = sdfg.add_state()
    write = state.add_access("A")
    entry, exit_node = state.add_map("kernel", {"i": "0:N", "k": "0:N"} if diagonal else {"i": "1:N-1"})
    one = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    x = state.add_access("x")
    state.add_nedge(entry, one, dace.Memlet())
    state.add_edge(one, "o", x, None, dace.Memlet("x[0]"))
    state.add_memlet_path(x, exit_node, write, memlet=dace.Memlet("A[i, i]" if diagonal else "A[i]"))
    (out,) = state.in_edges(write)
    out.data = dace.Memlet("A[0:N, 0:N]" if diagonal else "A[0:N]")
    sdfg.apply_gpu_transformations(simplify=False)
    assert ("A", "gpu_A") in [copy[:2] for copy in copies(sdfg)]


# Reproducer (never remove): ``if A is not None`` became ``if host_A is not None``, which is always true (review of
# #2553)
def test_a_none_test_reads_the_pointer_of_the_caller():
    sdfg = dace.SDFG("optional_on_the_device")
    sdfg.add_array("A", [256], dace.float64, storage=GPU)
    sdfg.arrays["A"].optional = True
    sdfg.add_array("B", [256], dace.float64)
    before = sdfg.add_state(is_start_block=True)
    branch, arm = add_branch(sdfg, before, "A is not None")
    add_kernel(arm.add_state(is_start_block=True), "kernel", "0:256", {"a": "A[i]"}, "o = a", {"o": "B[i]"})
    sdfg.apply_gpu_transformations(simplify=False)
    (branch,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    names = {node.id for part in branch.branches[0][0].code for node in ast.walk(part) if isinstance(node, ast.Name)}
    assert names == {"A"} and "host_A" not in sdfg.arrays
    assert map_schedules(sdfg) == [dace.ScheduleType.GPU_Device]


# Reproducer (never remove): a condition read a view that the generated code did not declare (review of #2553)
def test_a_condition_on_a_view_of_device_data_is_refused():
    sdfg = dace.SDFG("condition_on_a_view")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_view("v", [10], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "kernel", "0:256", {}, "o = 1.0", {"o": "A[i]"})
    look = sdfg.add_state_after(kernel)
    view = look.add_access("v")
    look.add_edge(look.add_read("A"), None, view, "views", dace.Memlet("A[10:20]"))
    look.add_nedge(view, look.add_write("s"), dace.Memlet("v[0]"))
    branch, arm = add_branch(sdfg, look, "v[0] > 0")
    arm.add_state(is_start_block=True)
    with pytest.raises(NotImplementedError, match="view 'v'"):
        sdfg.apply_gpu_transformations(simplify=False)


def test_the_twin_of_external_memory_is_no_external_memory():
    sdfg = dace.SDFG("external_twin")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_transient("T", [256], dace.float64, lifetime=dace.dtypes.AllocationLifetime.External)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "kernel", "0:256", {}, "o = 1.0", {"o": "T[i]"})
    host = sdfg.add_state_after(kernel)
    read = host.add_tasklet("read", {"a"}, {"o"}, "o = a")
    host.add_edge(host.add_read("T"), None, read, "a", dace.Memlet("T[0]"))
    host.add_edge(read, "o", host.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.arrays["T"].lifetime == dace.dtypes.AllocationLifetime.External
    assert sdfg.arrays["host_T"].lifetime != dace.dtypes.AllocationLifetime.External


# Reproducer (never remove): after ``simplify``, a host tasklet wrote an integer in device memory (review of #2553)
def test_an_integer_sum_that_starts_on_the_host_is_still_valid_after_simplify():
    sdfg = count_then_fill.to_sdfg()
    sdfg.apply_gpu_transformations()
    assert map_schedules(sdfg) == [dace.ScheduleType.GPU_Device] * 2
    with cuda_backend():
        assert sdfg.generate_code()


@pytest.mark.gpu
def test_an_integer_sum_that_starts_on_the_host_has_its_value():
    sdfg = count_then_fill.to_sdfg()
    sdfg.apply_gpu_transformations()
    a = np.zeros(2000)
    sdfg(A=a, B=np.ones(2000, dtype=np.int64), k=4)
    np.testing.assert_array_equal(a, np.full(2000, 2005.0))


@dace.program
def table_through_a_view(A: dace.float64[4000]):
    T = np.empty([4], dtype=np.float64)
    T[0] = 0.5
    T[1] = 1.5
    T[2] = 2.5
    T[3] = 3.5
    V = np.reshape(T, [2, 2])
    for i in dace.map[0:4000]:
        A[i] = V[i % 2, 1]


# Reproducer (never remove): a kernel read a constant table through a view and got a host pointer (review of #2553)
def test_a_table_that_a_kernel_reads_through_a_view_is_in_device_memory():
    sdfg = table_through_a_view.to_sdfg()
    sdfg.apply_gpu_transformations(simplify=False)
    assert not sdfg.constants
    descs = [node.desc(sdfg) for state in sdfg.states() for node in state.data_nodes()]
    views = [desc for desc in descs if isinstance(desc, dace.data.View)]
    assert views and all(view.storage == GPU for view in views)


def test_host_data_names_a_table_that_becomes_a_constant():
    @dace.program
    def with_a_table(A: dace.float64[4000]):
        T = np.empty([2], dtype=np.float64)
        T[0] = 0.5
        T[1] = 1.5
        for i in dace.map[0:4000]:
            A[i] = T[i % 2]

    sdfg = with_a_table.to_sdfg(simplify=True)
    assert "T" in sdfg.arrays
    sdfg.apply_gpu_transformations(simplify=False, host_data=["T"])
    assert list(sdfg.constants["const_T"]) == [0.5, 1.5]
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert maps and all(entry.schedule not in dace.dtypes.GPU_SCHEDULES for entry in maps)


def test_the_matched_map_is_the_kernel_even_if_it_is_small():
    sdfg = dace.SDFG("small_matched_map")
    sdfg.add_array("A", [20, 1000], dace.float64)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("outer", {"i": "0:20"})
    inner, inner_exit = state.add_map("inner", {"j": "0:1000"}, schedule=dace.ScheduleType.Sequential)
    one = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_nedge(outer, inner, dace.Memlet())
    state.add_nedge(inner, one, dace.Memlet())
    state.add_memlet_path(
        one, inner_exit, outer_exit, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i, j]")
    )
    assert sdfg.apply_transformations(GPUTransformMap) == 1
    schedules = {n.map.label: n.schedule for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)}
    assert schedules == {"outer": dace.ScheduleType.GPU_Device, "inner": dace.ScheduleType.Sequential}


@pytest.mark.parametrize("condition", ("(A is not None) and (A[0] > 0)", "A is not None"))
def test_a_none_test_that_needs_a_copy_of_the_data_is_refused(condition: str):
    sdfg = dace.SDFG("none_test_and_read")
    sdfg.add_array("A", [256], dace.float64, storage=GPU)
    sdfg.arrays["A"].optional = True
    sdfg.add_symbol("given", dace.bool_)
    first = sdfg.add_state(is_start_block=True)
    if condition == "A is not None":  # validation treats a test on an edge as a read
        sdfg.add_edge(first, sdfg.add_state(), dace.InterstateEdge(assignments={"given": condition}))
    else:
        branch, arm = add_branch(sdfg, first, condition)
        arm.add_state(is_start_block=True)
    with pytest.raises(NotImplementedError, match="against None"):
        sdfg.apply_gpu_transformations(simplify=False)


def test_a_consume_scope_is_refused_before_anything_changes():
    sdfg = dace.SDFG("kernel_then_consume")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_stream("S", dace.int32, transient=True)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "kernel", "0:256", {}, "o = 1.0", {"o": "A[i]"})
    state = sdfg.add_state_after(kernel)
    entry, exit_node = state.add_consume("consume", ("p", 4))
    task = state.add_tasklet("task", {"s"}, {}, "pass")
    state.add_edge(state.add_read("S"), None, entry, "IN_stream", dace.Memlet("S[0]", dynamic=True))
    state.add_edge(entry, "OUT_stream", task, "s", dace.Memlet("S[0]", dynamic=True))
    state.add_nedge(task, exit_node, dace.Memlet())
    with pytest.raises(NotImplementedError, match="consume"):
        sdfg.apply_gpu_transformations()
    assert all(
        n.schedule not in dace.dtypes.GPU_SCHEDULES
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry)
    )


def test_a_nested_sdfg_that_cannot_be_inlined_is_refused():
    inner = dace.SDFG("inner")
    inner.add_array("a", [256], dace.float64)
    add_kernel(inner.add_state(), "kernel", "0:256", {}, "o = 1.0", {"o": "a[i]"})
    sdfg = dace.SDFG("outer")
    sdfg.add_array("A", [256], dace.float64)
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {}, {"a"})
    nested.no_inline = True
    state.add_edge(nested, "a", state.add_write("A"), None, dace.Memlet("A[0:256]"))
    with pytest.raises(NotImplementedError, match="InlineSDFGs"):
        PrepareForOffloading().apply_pass(sdfg, {})


def test_offloading_without_a_prepared_state_is_refused():
    """A kernel and a host tasklet read ``A`` in one state. ``PrepareForOffloading`` would separate or join them."""
    sdfg = dace.SDFG("not_prepared")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    state = sdfg.add_state()
    add_kernel(state, "kernel", "0:256", {"a": "A[i]"}, "o = a", {"o": "B[i]"}, schedule=dace.ScheduleType.GPU_Device)
    host = state.add_tasklet("host", {"a"}, {"o"}, "o = a")
    state.add_edge(state.add_read("A"), None, host, "a", dace.Memlet("A[0]"))
    state.add_edge(host, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    with pytest.raises(RuntimeError, match="right after PrepareForOffloading"):
        OffloadToGPU().apply_pass(sdfg, {})


if __name__ == "__main__":
    test_the_path_without_a_kernel_fills_what_the_host_reads_next()
    test_a_partial_write_keeps_the_elements_it_skips(True)
    test_a_partial_write_keeps_the_elements_it_skips(False)
    test_a_none_test_reads_the_pointer_of_the_caller()
    test_a_condition_on_a_view_of_device_data_is_refused()
    test_the_twin_of_external_memory_is_no_external_memory()
    test_an_integer_sum_that_starts_on_the_host_is_still_valid_after_simplify()
    test_a_table_that_a_kernel_reads_through_a_view_is_in_device_memory()
    test_host_data_names_a_table_that_becomes_a_constant()
    test_the_matched_map_is_the_kernel_even_if_it_is_small()
    for test in ("(A is not None) and (A[0] > 0)", "A is not None"):
        test_a_none_test_that_needs_a_copy_of_the_data_is_refused(test)
    test_a_consume_scope_is_refused_before_anything_changes()
    test_offloading_without_a_prepared_state_is_refused()
    test_a_nested_sdfg_that_cannot_be_inlined_is_refused()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        for c in (0, 2):
            test_a_branch_with_a_kernel_leaves_the_value_the_host_reads(c)
        test_an_integer_sum_that_starts_on_the_host_has_its_value()
