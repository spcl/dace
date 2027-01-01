# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A loop of kernels keeps its arrays on the device, even with copies and single tasklets between the kernels."""

import sys

import numpy as np
import pytest
from shared_graphs import N, add_kernel, copies, cuda_backend, in_a_loop

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion


@dace.program
def copy_between_kernels(A: dace.float64[N], B: dace.float64[N], steps: dace.int64):
    tmp = np.zeros((N,), dtype=np.float64)
    for t in range(steps):
        tmp[:] = A[:]
        for k in range(3):
            tmp[1:-1] = tmp[:-2] * t + tmp[2:]
        B[:] = B + tmp


@dace.program
def boundary_between_kernels(A: dace.float64[N], B: dace.float64[N], steps: dace.int64):
    for t in range(steps):
        B[1:-1] = A[:-2] + A[2:]
        if t % 2 == 0:
            B[0] = B[1]
        A[:] = B * 0.5


@dace.program
def host_map_after_a_kernel(A: dace.float64[N], B: dace.float64[N], steps: dace.int64):
    for t in range(steps):
        for i in dace.map[0:N]:
            B[i] = B[i] + 1.0
        for i in dace.map[0:3]:
            A[i] += B[i]


@dace.program
def boundary_loop_after_kernels(A: dace.float64[N], B: dace.float64[N], steps: dace.int64):
    for t in range(steps):
        B[1:-1] = A[:-2] + A[2:]
        A[:] = B * 0.5
        for k in range(2):
            A[k * (N - 1)] = 0.0


@dace.program
def recurrence_after_a_kernel(A: dace.float64[N], B: dace.float64[N], steps: dace.int64):
    for t in range(steps):
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
        B[0] = A[0]
        for k in range(1, N):
            B[k] = B[k - 1] * 0.5


@dace.program
def kernel_of_varying_length(A: dace.float64[N], B: dace.float64[N], sizes: dace.int64[N]):
    for t in range(3):
        for i in dace.map[0 : sizes[t]]:
            B[i] = B[i] + A[i]


@dace.program
def tasklet_beside_a_host_map(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N], steps: dace.int64):
    for t in range(steps):
        for i in dace.map[0:N]:
            C[i] = C[i] + A[i]
        for i in dace.map[0:3]:
            B[i] = B[i] * 2.0
        if t % 2 == 0:
            B[1] = A[0]


PROGRAMS = (copy_between_kernels, boundary_between_kernels, boundary_loop_after_kernels)


def moved_in_loops(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    """The copies between host and device in loops. Copies of single elements do not count."""
    arrays = {name: desc for name, desc in sdfg.arrays.items() if desc.total_size != 1}
    return [
        copy[:2]
        for copy in copies(sdfg)
        if in_a_loop(copy.region)
        and copy.source in arrays
        and copy.target in arrays
        and arrays[copy.source].storage != arrays[copy.target].storage
    ]


# Reproducer (never remove): a copy or a tasklet between kernels moved whole arrays in each iteration (npbench
# cavity_flow and lu, comparison of #2553 with main)
@pytest.mark.parametrize("simplify", (True, False))
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_a_loop_of_kernels_keeps_its_arrays_on_the_device(
    program: dace.frontend.python.parser.DaceProgram, simplify: bool
):
    sdfg = program.to_sdfg(simplify=simplify)
    sdfg.apply_gpu_transformations(simplify=False)
    assert not moved_in_loops(sdfg)
    used = [node.desc(sdfg) for state in sdfg.states() if in_a_loop(state.parent_graph) for node in state.data_nodes()]
    used = [desc for desc in used if isinstance(desc, dace.data.Array) and desc.total_size != 1]
    assert used and all(desc.storage == dace.StorageType.GPU_Global for desc in used), used


# Reproducer (never remove): only one of two tasklets that use ``B`` became a kernel, so ``B`` moved twice in each
# iteration (review of #2553)
@pytest.mark.parametrize("simplify", (True, False))
def test_all_tasklets_of_a_loop_that_share_an_array_run_on_one_side(simplify: bool):
    sdfg = recurrence_after_a_kernel.to_sdfg(simplify=simplify)
    sdfg.apply_gpu_transformations(simplify=False)
    assert not moved_in_loops(sdfg)


# Reproducer (never remove): a tasklet in front of a copy stayed on the host, so each iteration moved data to the device
# (review of #2553)
def test_a_tasklet_in_front_of_a_copy_to_a_kernel_array_becomes_a_kernel():
    sdfg = dace.SDFG("tasklet_then_copy")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    loop = LoopRegion("loop", "t < 4", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    boundary = loop.add_state("boundary", is_start_block=True)
    tasklet = boundary.add_tasklet("set", {}, {"o"}, "o = t")
    boundary.add_edge(tasklet, "o", boundary.add_write("T"), None, dace.Memlet("T[0]"))
    copy = loop.add_state_after(boundary, "copy")
    copy.add_nedge(copy.add_read("T"), copy.add_write("A"), dace.Memlet("T[0:N] -> [0:N]"))
    add_kernel(loop.add_state_after(copy, "use"), "use", "0:N", {"a": "A[i]"}, "o = a + 1", {"o": "A[i]"})
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.arrays["T"].storage == dace.StorageType.GPU_Global
    assert [copy[:2] for copy in copies(sdfg) if in_a_loop(copy.region)] == [("T", "gpu_A")]


# Reproducer (never remove): the device got an array that only the host reads to launch kernels (review of #2553)
def test_an_array_that_gives_kernel_ranges_stays_on_the_host():
    sdfg = kernel_of_varying_length.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)
    assert not moved_in_loops(sdfg)
    assert "gpu_sizes" not in sdfg.arrays and "gpu_A" in sdfg.arrays


# Reproducer (never remove): a tasklet became a kernel because it reads an array that no side changes. Its output then
# moved between host and device in each iteration (review of #2553)
def test_a_tasklet_that_reads_an_unchanged_array_stays_on_the_host():
    sdfg = tasklet_beside_a_host_map.to_sdfg(simplify=True)
    maps = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    small = [entry.guid for entry in maps if entry.map.range.num_elements() == 3]
    assert small
    sdfg.apply_gpu_transformations(simplify=False, host_maps=small)
    assert not moved_in_loops(sdfg)
    assert "gpu_B" not in sdfg.arrays


# Reproducer (never remove): the pass copied a transient at the entry, before the program knows its size (review of
# #2553)
def test_a_transient_without_data_at_home_is_never_copied_from_there():
    sdfg = dace.SDFG("size_from_an_edge")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("size", [1], dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_transient("T", ["n"], dace.float64)
    loop = LoopRegion("loop", "t < 4", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop)
    start = sdfg.add_state("start", is_start_block=True)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"n": "size[0]"}))
    branch = ConditionalBlock("branch")
    loop.add_node(branch, is_start_block=True)
    later = ControlFlowRegion("later", sdfg=sdfg)
    branch.add_branch(CodeBlock("t > 0"), later)
    _, entry, _ = add_kernel(
        later.add_state("read", is_start_block=True), "host", "0:n", {"a": "T[i]"}, "o = a", {"o": "A[i]"}
    )
    add_kernel(loop.add_state_after(branch, "write"), "fill", "0:n", {}, "o = i + t", {"o": "T[i]"})
    sdfg.apply_gpu_transformations(simplify=False, host_maps=[entry.guid])
    assert {copy[:2] for copy in copies(sdfg) if "T" in copy.source + copy.target} <= {("gpu_T", "T"), ("T", "host_T")}


# Reproducer (never remove): an array that the host only read went back to the device in each iteration (comparison of
# #2553 with main)
def test_an_array_that_the_host_only_reads_does_not_return_to_the_device_in_a_loop():
    sdfg = host_map_after_a_kernel.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False, host_data=["A"])
    assert [copy[:2] for copy in copies(sdfg) if in_a_loop(copy.region)] == [("gpu_B", "B")]
    assert [copy[:2] for copy in copies(sdfg)].count(("B", "gpu_B")) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("program", (*PROGRAMS, recurrence_after_a_kernel), ids=lambda program: program.name)
def test_a_loop_of_kernels_computes_the_same_on_the_gpu(program: dace.frontend.python.parser.DaceProgram):
    results = []
    for on_gpu in (False, True):
        sdfg = program.to_sdfg()
        sdfg.name = f"{sdfg.name}_{'gpu' if on_gpu else 'cpu'}"
        if on_gpu:
            sdfg.apply_gpu_transformations()
        a, b = np.linspace(0, 1, 300), np.linspace(1, 2, 300)
        sdfg(A=a, B=b, steps=3, N=300)
        results.append((a, b))
    np.testing.assert_allclose(results[0], results[1])


# Reproducer (never remove): a scalar in host storage inside a kernel crashed code generation (comparison of #2553 with
# main)
def test_an_element_that_moves_into_a_kernel_leaves_host_memory():
    sdfg = dace.SDFG("element_in_host_memory")
    sdfg.add_array("A", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("s", dace.float64, transient=True, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    element = state.add_access("s")
    state.add_nedge(state.add_read("A"), element, dace.Memlet("A[3]"))
    add_kernel(state, "kernel", "0:N", {"a": "s[0]"}, "o = a", {"o": "B[i]"}, input_nodes={"s": element})
    sdfg.apply_gpu_transformations(simplify=False)
    with cuda_backend():
        assert sdfg.generate_code()


# Reproducer (never remove): a kernel that uses only scalars did not count as a kernel (fuzzing of #2553, seed 2190)
def test_host_code_that_shares_a_scalar_with_a_kernel_of_scalars_joins_it():
    sdfg = dace.SDFG("kernel_of_scalars")
    for name in "mt":
        sdfg.add_scalar(name, dace.float64, transient=True)
    sdfg.add_array("A", [N], dace.float64)
    fill = sdfg.add_state(is_start_block=True)
    first = fill.add_tasklet("first", {}, {"o"}, "o = 1")
    fill.add_edge(first, "o", fill.add_write("m"), None, dace.Memlet("m[0]"))
    state = sdfg.add_state_after(fill)
    host = state.add_tasklet("host", {}, {"o"}, "o = 2")
    before, after = state.add_access("t"), state.add_access("t")
    state.add_edge(host, "o", before, None, dace.Memlet("t[0]"))
    entry, exit_node = state.add_map("kernel", {"i": "0:1"})
    copy = state.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    state.add_memlet_path(state.add_read("m"), entry, copy, dst_conn="a", memlet=dace.Memlet("m[0]"))
    state.add_memlet_path(copy, exit_node, after, src_conn="o", memlet=dace.Memlet("t[0]"))
    state.add_nedge(before, entry, dace.Memlet())
    use = sdfg.add_state_after(state)
    add_kernel(use, "use", "0:N", {"a": "t[0]"}, "o = a", {"o": "A[i]"})
    sdfg.apply_gpu_transformations(simplify=False)
    assert host in state.nodes() and state.entry_node(host) is not None


if __name__ == "__main__":
    for program in PROGRAMS:
        for simplify in (True, False):
            test_a_loop_of_kernels_keeps_its_arrays_on_the_device(program, simplify)
    for simplify in (True, False):
        test_all_tasklets_of_a_loop_that_share_an_array_run_on_one_side(simplify)
    test_a_tasklet_in_front_of_a_copy_to_a_kernel_array_becomes_a_kernel()
    test_an_array_that_gives_kernel_ranges_stays_on_the_host()
    test_a_tasklet_that_reads_an_unchanged_array_stays_on_the_host()
    test_a_transient_without_data_at_home_is_never_copied_from_there()
    test_an_element_that_moves_into_a_kernel_leaves_host_memory()
    test_host_code_that_shares_a_scalar_with_a_kernel_of_scalars_joins_it()
    test_an_array_that_the_host_only_reads_does_not_return_to_the_device_in_a_loop()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        for program in (*PROGRAMS, recurrence_after_a_kernel):
            test_a_loop_of_kernels_computes_the_same_on_the_gpu(program)
