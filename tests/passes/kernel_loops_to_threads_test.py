# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""KernelLoopsToThreads: a kernel whose threads each walk a parallel loop alone gives the loop to the threads."""

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.gpu_specialization.kernel_loops_to_threads import KernelLoopsToThreads

N = dace.symbol("N", dtype=dace.int64, positive=True)
K = dace.symbol("K", dtype=dace.int64, positive=True)


def level_loop_nest(carried: bool) -> dace.SDFG:
    """``for k: acc[i] = A[k, i] (+ acc[i] if carried); B[k, i] = 2 * acc[i]``, one thread's column ``i``."""
    nest = dace.SDFG("levels")
    nest.add_array("A", [K, N], dace.float64, storage=dace.StorageType.GPU_Global)
    nest.add_array("B", [K, N], dace.float64, storage=dace.StorageType.GPU_Global)
    nest.add_array("acc", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    nest.add_symbol("i", dace.int64)
    loop = LoopRegion("levels", "k < K", "k", "k = 0", "k = k + 1")
    nest.add_node(loop, is_start_block=True)
    first = loop.add_state("accumulate", is_start_block=True)
    inputs = {"x", "y"} if carried else {"x"}
    tasklet = first.add_tasklet("set", inputs, {"z"}, "z = x + y" if carried else "z = x")
    first.add_edge(first.add_read("A"), None, tasklet, "x", dace.Memlet("A[k, i]"))
    if carried:
        first.add_edge(first.add_read("acc"), None, tasklet, "y", dace.Memlet("acc[i]"))
    first.add_edge(tasklet, "z", first.add_write("acc"), None, dace.Memlet("acc[i]"))
    second = loop.add_state_after(first, "store")
    double = second.add_tasklet("double", {"x"}, {"z"}, "z = 2 * x")
    second.add_edge(second.add_read("acc"), None, double, "x", dace.Memlet("acc[i]"))
    second.add_edge(double, "z", second.add_write("B"), None, dace.Memlet("B[k, i]"))
    return nest


def kernel_walking_levels(carried: bool) -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """A kernel over ``N`` columns whose body is the level loop, ``acc`` a transient only the kernel uses."""
    sdfg = dace.SDFG("kernel_loop_carried" if carried else "kernel_loop")
    sdfg.add_array("A", [K, N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [K, N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("acc", [N], dace.float64, transient=True, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("columns", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    inputs = {"A", "acc"} if carried else {"A"}
    call = state.add_nested_sdfg(level_loop_nest(carried), inputs, {"B", "acc"}, {"i": "i", "N": "N", "K": "K"})
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="A", memlet=dace.Memlet("A[0:K, i]"))
    if carried:
        state.add_memlet_path(state.add_read("acc"), entry, call, dst_conn="acc", memlet=dace.Memlet("acc[i]"))
    state.add_memlet_path(call, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:K, i]"))
    state.add_memlet_path(call, exit_node, state.add_write("acc"), src_conn="acc", memlet=dace.Memlet("acc[i]"))
    return sdfg, entry


def test_a_kernel_walking_independent_levels_gives_them_to_the_threads():
    """icon_velocity_tendencies: each of nproma threads walked 90 levels, its accumulator in global memory."""
    sdfg, _ = kernel_walking_levels(carried=False)
    assert KernelLoopsToThreads().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "acc" not in sdfg.arrays
    kernels = [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert len(kernels) == 1 and len(kernels[0].map.params) == 2, [k.map.params for k in kernels]
    # The column axis indexes the unit stride: it is the thread axis, innermost
    assert kernels[0].map.params[-1] == "i", kernels[0].map.params
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    private = [desc for nested in sdfg.all_sdfgs_recursive() for name, desc in nested.arrays.items() if name == "acc"]
    assert private and all(desc.storage == dace.StorageType.Register and desc.total_size == 1 for desc in private)


def test_a_value_a_condition_and_an_assignment_read_becomes_one_element_there_too():
    """cloudsc_monolith: ``if acc[i] > 0`` and ``read = acc[i]`` index the element each thread keeps in a register."""
    sdfg, _ = kernel_walking_levels(carried=False)
    [nest] = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG)]
    [loop] = nest.sdfg.nodes()
    accumulate, store = loop.nodes()
    [edge] = loop.edges_between(accumulate, store)
    nest.sdfg.add_symbol("read", dace.float64)
    edge.data.assignments["read"] = "acc[i]"
    guard = ConditionalBlock("guard", nest.sdfg, loop)
    branch = ControlFlowRegion("positive", nest.sdfg, guard)
    guard.add_branch(CodeBlock("acc[i] > 0"), branch)
    state = branch.add_state("scale", is_start_block=True)
    tasklet = state.add_tasklet("scale", {}, {"z"}, "z = read")
    state.add_edge(tasklet, "z", state.add_write("B"), None, dace.Memlet("B[k, i]"))
    loop.add_node(guard)
    loop.add_edge(store, guard, dace.InterstateEdge())
    sdfg.validate()
    assert KernelLoopsToThreads().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    reads = [
        memlet
        for nested in sdfg.all_sdfgs_recursive()
        for memlet in [
            *(m for e in nested.all_interstate_edges() for m in e.data.get_read_memlets(nested.arrays)),
            *(m for block in nested.all_control_flow_blocks() for m in block.get_meta_read_memlets()),
        ]
    ]
    assert [str(memlet) for memlet in reads] == ["acc[0]", "acc[0]"], reads


def test_a_kernel_whose_levels_carry_a_value_keeps_its_loop():
    """``acc[i] += A[k, i]``: each level reads the one before, so the loop stays in the thread."""
    sdfg, entry = kernel_walking_levels(carried=True)
    assert KernelLoopsToThreads().apply_pass(sdfg, {}) is None
    assert entry.map.params == ["i"] and "acc" in sdfg.arrays


# Reproducer (never remove): the trial copy of the kernel body lost the facts around it, so the copy rows stayed a loop in
# each thread (conv_2d on the GPU, 1.2.1 against b6e22440ae)
def test_a_loop_that_is_parallel_by_the_facts_around_the_kernel_goes_to_the_threads():
    """``A[k] = A[R]; A[N + R + k] = A[N + R - 1]`` for ``k < R``: no row is read and written only because ``N >= 1``,
    which the program declares and the nested SDFG does not."""
    nest = dace.SDFG("padding")
    for name in ("i", "N", "R"):
        nest.add_symbol(name, dace.int64)
    nest.add_array("A", ["N + 2 * R", "N"], dace.float64, storage=dace.StorageType.GPU_Global)
    loop = LoopRegion("rows", "k < R", "k", "k = 0", "k = k + 1")
    nest.add_node(loop, is_start_block=True)
    body = loop.add_state("copy_rows", is_start_block=True)
    read, write = body.add_read("A"), body.add_write("A")
    for name, source, target in (("top", "R", "k"), ("bottom", "N + R - 1", "N + R + k")):
        tasklet = body.add_tasklet(name, {"x"}, {"z"}, "z = x")
        body.add_edge(read, None, tasklet, "x", dace.Memlet(f"A[{source}, i]"))
        body.add_edge(tasklet, "z", write, None, dace.Memlet(f"A[{target}, i]"))
    sdfg = dace.SDFG("kernel_pads_rows")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_symbol("R", dace.int64)
    sdfg.add_array("A", ["N + 2 * R", "N"], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("columns", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    call = state.add_nested_sdfg(nest, {"A"}, {"A"}, {"i": "i", "N": "N", "R": "R"})
    whole = "A[0:N + 2 * R, 0:N]"
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="A", memlet=dace.Memlet(whole))
    state.add_memlet_path(call, exit_node, state.add_write("A"), src_conn="A", memlet=dace.Memlet(whole))
    sdfg.validate()
    assert KernelLoopsToThreads().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))


if __name__ == "__main__":
    test_a_kernel_walking_independent_levels_gives_them_to_the_threads()
    test_a_value_a_condition_and_an_assignment_read_becomes_one_element_there_too()
    test_a_kernel_whose_levels_carry_a_value_keeps_its_loop()
    test_a_loop_that_is_parallel_by_the_facts_around_the_kernel_goes_to_the_threads()
