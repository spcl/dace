# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the lowering of dynamic thread-block maps into thread-block maps that drive a work queue."""

import pytest

import dace
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.lower_dynamic_thread_block_maps import LowerDynamicThreadBlockMaps

H = dace.symbol("H")
W = dace.symbol("W")
nnz = dace.symbol("nnz")


def spmv_sdfg(name: str) -> dace.SDFG:
    """A CSR matrix-vector product whose row loop is a GPU kernel and whose inner map is a dynamic thread-block map."""

    @dace.program
    def spmv(
        A_row: dace.int32[H + 1],
        A_col: dace.int32[nnz],
        A_val: dace.float32[nnz],
        x: dace.float32[W],
        b: dace.float32[H],
    ):
        for i in dace.map[0:H]:
            for j in dace.map[A_row[i] : A_row[i + 1]]:
                b[i] += A_val[j] * x[A_col[j]]

    sdfg = spmv.to_sdfg(simplify=True)
    sdfg.name = name
    sdfg.apply_gpu_transformations()
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.Sequential:
            node.map.schedule = dace.ScheduleType.GPU_ThreadBlock_Dynamic
    return sdfg


def maps_of(sdfg: dace.SDFG, schedule: dace.ScheduleType) -> list[nodes.MapEntry]:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.schedule == schedule]


def test_the_kernel_gets_a_thread_block_map_and_the_dynamic_map_a_queue():
    """The kernel's threads reach the queue through an explicit thread-block map, and the dynamic map becomes rounds."""
    sdfg = spmv_sdfg("lower_dynamic_spmv")
    with dace.config.set_temporary("compiler", "cuda", "dynamic_map_block_size", value="128,1,1"):
        assert LowerDynamicThreadBlockMaps().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    assert not maps_of(sdfg, dace.ScheduleType.GPU_ThreadBlock_Dynamic)
    (thread_block,) = maps_of(sdfg, dace.ScheduleType.GPU_ThreadBlock)
    assert thread_block.map.range.num_elements() == 128
    # One round loop per phase of the queue, each with a sequential copy of the map for its batches
    rounds = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert sorted(r.label.rsplit("_", 2)[-2] for r in rounds) == ["block", "thread", "warp"]
    assert len(maps_of(sdfg, dace.ScheduleType.Sequential)) == 3
    # The barriers of the queue are Sync nodes: after opening, the election, the claim and the take of a block round
    syncs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Sync)]
    assert len(syncs) >= 4 and all(s.scope in (SyncScope.BLOCK, SyncScope.WARP) for s in syncs)
    # Out of bounds, a thread reads no bounds of its own (``A_row[i]``)
    guards = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, ConditionalBlock)]
    assert any("i <= (H - 1)" in condition.as_string for g in guards for condition, _ in g.branches if condition)


@pytest.mark.old_gpu_codegen_only  # GPU_ThreadBlock_Dynamic maps: not supported by the experimental CUDA codegen
@pytest.mark.parametrize("backend,warp_size,state", [("cuda", 32, 8192), ("hip", 64, 4)])
def test_the_queue_follows_the_warp_size(backend: str, warp_size: int, state: int):
    """Fine-grained, CUDA lists the items of each warp in shared memory; HIP's 64-wide warps shuffle instead."""
    sdfg = spmv_sdfg(f"lower_dynamic_warp_{backend}")
    with dace.config.temporary_config():
        dace.config.Config.set("compiler", "cuda", "backend", value=backend)
        dace.config.Config.set("compiler", "cuda", "dynamic_map_block_size", value="128,1,1")
        code = "\n".join(c.code for c in sdfg.generate_code())
    assert f"dace::DynamicMap<true, 128, {warp_size}, int>::block_claim(" in code
    assert f"__shared__ __align__(128) int __dace_dynmap_state[{state}];" in code
    # A warp barrier publishes the lists of the warps on CUDA
    assert ("__syncwarp();" in code) == (backend == "cuda")


@pytest.mark.parametrize("fine_grained", [False, True])
def test_a_block_barrier_follows_the_last_round(fine_grained: bool):
    """Code after the map reads what other threads wrote for its iterations, whether or not the warps list items."""
    sdfg = spmv_sdfg(f"lower_dynamic_trailing_barrier_{'fine' if fine_grained else 'coarse'}")
    with dace.config.set_temporary("compiler", "cuda", "dynamic_map_fine_grained", value=fine_grained):
        assert LowerDynamicThreadBlockMaps().apply_pass(sdfg, {}) == 1
    syncs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Sync) and n.label == "thread_rounds_sync"]
    assert [s.scope for s in syncs] == [SyncScope.BLOCK]


# Reproducer (never remove): the listed items ran in a do-while loop with a guarded batch, which nvcc did not unroll, up
# to 1.5x slower on an RTX 3090 (row-scaled CSR values of cage14, #2732)
def test_the_listed_items_run_in_a_counted_loop():
    """Fine-grained on CUDA, the last phase is a for loop over the item list with one unguarded iteration per item."""
    sdfg = spmv_sdfg("lower_dynamic_counted_items")
    with dace.config.temporary_config():
        dace.config.Config.set("compiler", "cuda", "backend", value="cuda")
        dace.config.Config.set("compiler", "cuda", "dynamic_map_fine_grained", value=True)
        assert LowerDynamicThreadBlockMaps().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    regions = sdfg.all_control_flow_regions(recursive=True)
    (loop,) = [r for r in regions if isinstance(r, LoopRegion) and r.label.endswith("_thread_rounds")]
    assert not loop.inverted
    assert loop.loop_variable and loop.init_statement and loop.update_statement
    assert not any(isinstance(block, ConditionalBlock) for block in loop.nodes())
    (batch,) = [n for s in loop.nodes() for n in s.nodes() if isinstance(n, nodes.MapEntry)]
    assert batch.map.range.num_elements() == 1


def test_the_dynamic_maps_of_a_kernel_share_one_queue_state():
    """Two dynamic maps of a kernel take turns on one shared state, so the kernel does not need twice the memory."""

    @dace.program
    def two_maps(A_row: dace.int32[H + 1], A_val: dace.float32[nnz], b: dace.float32[H], c: dace.float32[H]):
        for i in dace.map[0:H]:
            for j in dace.map[A_row[i] : A_row[i + 1]]:
                b[i] += A_val[j]
            for j in dace.map[A_row[i] : A_row[i + 1]]:
                c[i] += 2 * A_val[j]

    sdfg = two_maps.to_sdfg(simplify=True)
    sdfg.name = "lower_dynamic_two_maps"
    sdfg.apply_gpu_transformations()
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.Sequential:
            node.map.schedule = dace.ScheduleType.GPU_ThreadBlock_Dynamic
    code = "\n".join(c.code for c in sdfg.generate_code())
    assert code.count("::open(") == 2
    assert code.count("__shared__ __align__(128) int __dace_dynmap_state[") == 1


def test_the_extents_keep_their_types():
    """The nested SDFG of the queue declares the sizes of its arrays with the types around it, not the default type."""
    sdfg = spmv_sdfg("lower_dynamic_extent_types")
    for nested in sdfg.all_sdfgs_recursive():
        for name in nested.symbols.keys() & {"H", "W", "nnz"}:
            nested.set_symbol_type(name, dace.int64)
    assert LowerDynamicThreadBlockMaps().apply_pass(sdfg, {}) == 1
    sdfg.validate()


def test_what_is_ordered_after_a_dynamic_map_still_runs_after_it():
    """An empty memlet out of the map orders a write behind it; the lowering must not run that write first."""

    @dace.program
    def ordered(A_row: dace.int32[H + 1], A_val: dace.float32[nnz], b: dace.float32[H], c: dace.float32[H]):
        for i in dace.map[0:H]:
            for j in dace.map[A_row[i] : A_row[i + 1]]:
                b[i] += A_val[j]
            c[i] = 1.0

    sdfg = ordered.to_sdfg(simplify=True)
    sdfg.name = "lower_dynamic_ordered"
    sdfg.apply_gpu_transformations()
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.Sequential:
            node.map.schedule = dace.ScheduleType.GPU_ThreadBlock_Dynamic
            kernel = state.entry_node(node)
            (write,) = [n for n in state.nodes() if isinstance(n, nodes.Tasklet) and state.entry_node(n) is kernel]
            state.add_nedge(state.exit_node(node), write, dace.Memlet())
    assert LowerDynamicThreadBlockMaps().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    (threads,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG) and "_threads" in n.label]
    order = list(sdutil.dfs_topological_sort(threads.sdfg))
    queue = next(b for b in order if isinstance(b, dace.SDFGState))
    guarded = next(b for b in order if isinstance(b, ConditionalBlock))
    assert any(isinstance(n, nodes.NestedSDFG) for n in queue.nodes())
    assert order.index(queue) < order.index(guarded)


if __name__ == "__main__":
    test_the_kernel_gets_a_thread_block_map_and_the_dynamic_map_a_queue()
    test_the_queue_follows_the_warp_size("cuda", 32, 8192)
    test_the_queue_follows_the_warp_size("hip", 64, 4)
    test_a_block_barrier_follows_the_last_round(False)
    test_a_block_barrier_follows_the_last_round(True)
    test_the_listed_items_run_in_a_counted_loop()
    test_the_dynamic_maps_of_a_kernel_share_one_queue_state()
    test_the_extents_keep_their_types()
    test_what_is_ordered_after_a_dynamic_map_still_runs_after_it()
