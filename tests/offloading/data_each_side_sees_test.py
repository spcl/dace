# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Offloaded programs whose kernels or host code would read memory that nothing filled, or that others overwrite."""

import ast

import numpy as np
import pytest

import dace
from dace import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.dataflow import GPUTransformMap
from dace.transformation.passes.offloading import PrepareForOffloading

N = dace.symbol("N")
GPU = dace.StorageType.GPU_Global


def generated_code(sdfg: dace.SDFG) -> str:
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        return "\n".join(obj.clean_code for obj in sdfg.generate_code())


def state_copies(state: dace.SDFGState) -> set[tuple[str, str]]:
    return {
        (edge.src.data, edge.dst.data)
        for edge in state.edges()
        if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
    }


def copies(sdfg: dace.SDFG) -> set[tuple[str, str]]:
    return {pair for state in sdfg.states() for pair in state_copies(state)}


def two_kernels_with_a_temporary(scalar: bool, per_thread: bool = True) -> dace.SDFG:
    """``B = A + 1``, then ``A = B + 1``, each through ``tmp``, inside the map; without ``per_thread``, ``tmp[i]``."""
    sdfg = dace.SDFG(f"kernels_with_a_temporary_{int(scalar)}{int(per_thread)}")
    for name in ("A", "B"):
        sdfg.add_array(name, [256], dace.float64)
    if scalar:
        sdfg.add_scalar("tmp", dace.float64, transient=True)
    else:
        sdfg.add_transient("tmp", [2 if per_thread else 256], dace.float64)
    element = "tmp[0]" if per_thread else "tmp[i]"
    state = None
    for source, target in (("A", "B"), ("B", "A")):
        state = sdfg.add_state(is_start_block=True) if state is None else sdfg.add_state_after(state)
        entry, exit_node = state.add_map("kernel", {"i": "0:256"})
        add = state.add_tasklet("add", {"a"}, {"o"}, "o = a + 1")
        write = state.add_tasklet("write", {"a"}, {"o"}, "o = a")
        tmp = state.add_access("tmp")
        state.add_memlet_path(state.add_read(source), entry, add, dst_conn="a", memlet=dace.Memlet(f"{source}[i]"))
        state.add_edge(add, "o", tmp, None, dace.Memlet(element))
        state.add_edge(tmp, None, write, "a", dace.Memlet(element))
        state.add_memlet_path(
            write, exit_node, state.add_write(target), src_conn="o", memlet=dace.Memlet(f"{target}[i]")
        )
    return sdfg


# Reproducer (never remove): two kernels that reuse the name of a private temporary shared one buffer (review of #2553)
@pytest.mark.parametrize("scalar", (True, False))
def test_each_kernel_has_its_own_private_temporary(scalar: bool):
    sdfg = two_kernels_with_a_temporary(scalar)
    sdfg.apply_gpu_transformations(simplify=False)
    held = [node.data for state in sdfg.states() for node in state.data_nodes() if state.entry_node(node) is not None]
    assert len(held) == 2 and len(set(held)) == 2
    assert all(sdfg.arrays[name].storage != GPU for name in held)


def test_a_temporary_with_an_element_per_iteration_stays_one_array():
    sdfg = two_kernels_with_a_temporary(scalar=False, per_thread=False)
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.arrays["tmp"].storage == GPU
    assert {n.data for s in sdfg.states() for n in s.data_nodes() if s.entry_node(n) is not None} == {"tmp"}


@pytest.mark.gpu
@pytest.mark.parametrize("scalar", (True, False))
def test_kernels_with_private_temporaries_compute_their_values(scalar: bool):
    sdfg = two_kernels_with_a_temporary(scalar)
    sdfg.apply_gpu_transformations()
    a, b = np.arange(256.0), np.zeros(256)
    sdfg(A=a, B=b)
    np.testing.assert_array_equal(b, np.arange(256.0) + 1)
    np.testing.assert_array_equal(a, np.arange(256.0) + 2)


@dace.program
def fill_then_maybe_a_kernel(A: dace.float64[256], B: dace.float64[256], c: dace.int64):
    T = dace.define_local([256], dace.float64)
    T[:] = A
    if c > 1:
        for i in dace.map[0:256]:
            T[i] = T[i] + 1.0
        T[0] = 5.0
    B[0] = T[0]


# Reproducer (never remove): the path around the branch never filled the host twin that is read after it (review of #2553)
def test_the_path_without_a_kernel_fills_what_the_host_reads_next():
    sdfg = fill_then_maybe_a_kernel.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)
    (branch,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    after = [s for s in branch.parent_graph.bfs_nodes(branch) if isinstance(s, dace.SDFGState)]
    read = {n.data for s in after for n in s.data_nodes() if s.in_degree(n) == 0}
    if "host_T" in read:
        arms = [arm for _, arm in branch.branches]
        before = {pair for s in sdfg.nodes() if isinstance(s, dace.SDFGState) for pair in state_copies(s)}
        assert ("T", "host_T") in before or (
            branch.branches[-1][0] is None
            and all(any(("T", "host_T") in state_copies(s) for s in arm.all_states()) for arm in arms)
        )


@pytest.mark.gpu
@pytest.mark.parametrize("c", (0, 2))
def test_a_branch_with_a_kernel_leaves_the_value_the_host_reads(c: int):
    sdfg = fill_then_maybe_a_kernel.to_sdfg(simplify=True)
    sdfg.name = f"fill_then_maybe_a_kernel_{c}"
    sdfg.apply_gpu_transformations()
    b = np.zeros(256)
    sdfg(A=np.arange(256.0) + 3, B=b, c=c)
    assert b[0] == (5.0 if c > 1 else 3.0)


# Reproducer (never remove): a memlet wider than the writes, or a diagonal write through a transient, hid a copy-in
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
    assert ("A", "gpu_A") in copies(sdfg)


# Reproducer (never remove): ``if A is not None`` became ``if host_A is not None``, which always holds (review of #2553)
def test_a_none_test_reads_the_pointer_of_the_caller():
    sdfg = dace.SDFG("optional_on_the_device")
    sdfg.add_array("A", [256], dace.float64, storage=GPU)
    sdfg.arrays["A"].optional = True
    sdfg.add_array("B", [256], dace.float64)
    before = sdfg.add_state(is_start_block=True)
    branch = ConditionalBlock("given")
    sdfg.add_node(branch)
    sdfg.add_edge(before, branch, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(dace.properties.CodeBlock("A is not None"), arm)
    arm.add_state(is_start_block=True).add_mapped_tasklet(
        "kernel", {"i": "0:256"}, {"a": dace.Memlet("A[i]")}, "o = a", {"o": dace.Memlet("B[i]")}, external_edges=True
    )
    sdfg.apply_gpu_transformations(simplify=False)
    (branch,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    names = {node.id for part in branch.branches[0][0].code for node in ast.walk(part) if isinstance(node, ast.Name)}
    assert names == {"A"} and "host_A" not in sdfg.arrays


# Reproducer (never remove): a condition read a view that the generated code does not declare (review of #2553)
def test_a_condition_on_a_view_of_device_data_is_refused():
    sdfg = dace.SDFG("condition_on_a_view")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_view("v", [10], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    kernel = sdfg.add_state(is_start_block=True)
    kernel.add_mapped_tasklet("kernel", {"i": "0:256"}, {}, "o = 1.0", {"o": dace.Memlet("A[i]")}, external_edges=True)
    look = sdfg.add_state_after(kernel)
    view = look.add_access("v")
    look.add_edge(look.add_read("A"), None, view, "views", dace.Memlet("A[10:20]"))
    look.add_nedge(view, look.add_write("s"), dace.Memlet("v[0]"))
    branch = ConditionalBlock("positive")
    sdfg.add_node(branch)
    sdfg.add_edge(look, branch, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(dace.properties.CodeBlock("v[0] > 0"), arm)
    arm.add_state(is_start_block=True)
    with pytest.raises(NotImplementedError, match="view 'v'"):
        sdfg.apply_gpu_transformations(simplify=False)


def test_host_maps_keep_a_thread_local_array_thread_local():
    sdfg = two_kernels_with_a_temporary(scalar=False)
    sdfg.arrays["tmp"].storage = dace.StorageType.CPU_ThreadLocal
    guids = [n.guid for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    sdfg.apply_gpu_transformations(simplify=False, host_maps=guids)
    assert sdfg.arrays["tmp"].storage == dace.StorageType.CPU_ThreadLocal


def test_the_twin_of_external_memory_is_no_external_memory():
    sdfg = dace.SDFG("external_twin")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_transient("T", [256], dace.float64, lifetime=dace.dtypes.AllocationLifetime.External)
    kernel = sdfg.add_state(is_start_block=True)
    kernel.add_mapped_tasklet("kernel", {"i": "0:256"}, {}, "o = 1.0", {"o": dace.Memlet("T[i]")}, external_edges=True)
    host = sdfg.add_state_after(kernel)
    read = host.add_tasklet("read", {"a"}, {"o"}, "o = a")
    host.add_edge(host.add_read("T"), None, read, "a", dace.Memlet("T[0]"))
    host.add_edge(read, "o", host.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.arrays["T"].lifetime == dace.dtypes.AllocationLifetime.External
    assert sdfg.arrays["host_T"].lifetime != dace.dtypes.AllocationLifetime.External


@dace.program
def count_then_fill(A: dace.float64[2000], B: dace.int64[2000], k: dace.int64):
    n = k + 1
    for i in dace.map[0:2000]:
        n += B[i]
    for i in dace.map[0:2000]:
        A[i] = n


# Reproducer (never remove): simplify wrote the device twin of an integer from a host tasklet (review of #2553)
def test_an_integer_sum_that_starts_on_the_host_is_still_valid_after_simplify():
    sdfg = count_then_fill.to_sdfg()
    sdfg.apply_gpu_transformations()
    assert generated_code(sdfg)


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


# Reproducer (never remove): the kernel got a host pointer to a folded table through a view of it (review of #2553)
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

    sdfg = with_a_table.to_sdfg()
    assert "T" in sdfg.arrays
    sdfg.apply_gpu_transformations(simplify=False, host_data=["T"])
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


def test_a_consume_scope_is_refused_before_anything_changes():
    sdfg = two_kernels_with_a_temporary(scalar=True)
    sdfg.add_stream("S", dace.int32, transient=True)
    state = sdfg.add_state_after(sdfg.sink_nodes()[0])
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
    inner.add_state().add_mapped_tasklet(
        "kernel", {"i": "0:256"}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, external_edges=True
    )
    sdfg = dace.SDFG("outer")
    sdfg.add_array("A", [256], dace.float64)
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {}, {"a"})
    nested.no_inline = True
    state.add_edge(nested, "a", state.add_write("A"), None, dace.Memlet("A[0:256]"))
    with pytest.raises(NotImplementedError, match="InlineSDFGs"):
        PrepareForOffloading().apply_pass(sdfg, {})


if __name__ == "__main__":
    for scalar in (True, False):
        test_each_kernel_has_its_own_private_temporary(scalar)
        # test_kernels_with_private_temporaries_compute_their_values(scalar)  # needs a GPU
    test_a_temporary_with_an_element_per_iteration_stays_one_array()
    test_the_path_without_a_kernel_fills_what_the_host_reads_next()
    # test_a_branch_with_a_kernel_leaves_the_value_the_host_reads(0)  # needs a GPU, and (2)
    test_a_partial_write_keeps_the_elements_it_skips(True)
    test_a_partial_write_keeps_the_elements_it_skips(False)
    test_a_none_test_reads_the_pointer_of_the_caller()
    test_a_condition_on_a_view_of_device_data_is_refused()
    test_host_maps_keep_a_thread_local_array_thread_local()
    test_the_twin_of_external_memory_is_no_external_memory()
    test_an_integer_sum_that_starts_on_the_host_is_still_valid_after_simplify()
    # test_an_integer_sum_that_starts_on_the_host_has_its_value()  # needs a GPU
    test_a_table_that_a_kernel_reads_through_a_view_is_in_device_memory()
    test_host_data_names_a_table_that_becomes_a_constant()
    test_the_matched_map_is_the_kernel_even_if_it_is_small()
    test_a_consume_scope_is_refused_before_anything_changes()
    test_a_nested_sdfg_that_cannot_be_inlined_is_refused()
