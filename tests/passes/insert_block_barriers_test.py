# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Where :class:`InsertBlockBarriers` makes the threads of a block wait for each other."""

import networkx as nx
import pytest

import dace
from dace import dtypes
from dace.libraries.standard.nodes.sync import Sync
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.gpu_specialization.insert_block_barriers import InsertBlockBarriers

GLOBAL, SHARED = dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared
THREADS = 32


def add_block_map(state: dace.SDFGState, label: str, src: str, dst: str, inputs=None, outputs=None):
    """Every thread ``t`` of the block writes ``dst[t]`` from ``src``; returns the map's entry and exit."""
    tasklet, entry, exit_node = state.add_mapped_tasklet(
        label,
        {"t": f"0:{THREADS}"},
        {"i": dace.Memlet(src)},
        "o = i",
        {"o": dace.Memlet(dst)},
        schedule=dtypes.ScheduleType.GPU_ThreadBlock,
        input_nodes=inputs,
        output_nodes=outputs,
        external_edges=True,
    )
    return entry, exit_node


def kernel_around(name: str, inner: dace.SDFG) -> dace.SDFG:
    """One thread block that runs ``inner``, which reads and writes the global arrays ``A`` and ``B``."""
    sdfg = dace.SDFG(name)
    for array in ("A", "B"):
        sdfg.add_array(array, [THREADS], dace.int32, storage=GLOBAL)
        inner.add_array(array, [THREADS], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"b": "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)
    node = state.add_nested_sdfg(inner, {"A", "B"}, {"A", "B"})
    for array in ("A", "B"):
        whole = f"{array}[0:{THREADS}]"
        state.add_memlet_path(state.add_read(array), entry, node, dst_conn=array, memlet=dace.Memlet(whole))
        state.add_memlet_path(node, exit_node, state.add_write(array), src_conn=array, memlet=dace.Memlet(whole))
    return sdfg


def barriers(state: dace.SDFGState) -> list[Sync]:
    return [node for node in state.nodes() if isinstance(node, Sync)]


# Reproducer (never remove): a map read what another thread of the previous map had not yet written (#2259 review, F8)
def test_a_map_waits_for_the_global_memory_the_map_before_it_writes():
    sdfg = dace.SDFG("global_between_maps")
    for array in ("A", "B", "C"):
        sdfg.add_array(array, [THREADS], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"b": "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)
    between = state.add_access("B")
    first, first_exit = add_block_map(state, "first", "A[t]", "B[t]", outputs={"B": between})
    second, second_exit = add_block_map(state, "second", f"B[{THREADS - 1} - t]", "C[t]", inputs={"B": between})
    (edge,) = state.in_edges(first)
    state.remove_edge(edge)
    state.add_memlet_path(edge.src, entry, first, dst_conn=edge.dst_conn, memlet=dace.Memlet(f"A[0:{THREADS}]"))
    (edge,) = state.out_edges(second_exit)
    state.remove_edge(edge)
    state.add_memlet_path(
        second_exit, exit_node, edge.dst, src_conn=edge.src_conn, memlet=dace.Memlet(f"C[0:{THREADS}]")
    )
    sdfg.validate()

    assert InsertBlockBarriers().apply_pass(sdfg, {}) == 1
    (sync,) = barriers(state)
    assert nx.has_path(state.nx, first_exit, sync) and nx.has_path(state.nx, sync, second)


@pytest.mark.parametrize("second_reads", ("A", "B"))
def test_a_state_waits_for_the_maps_of_the_state_before_it(second_reads):
    inner = dace.SDFG("two_states")
    sdfg = kernel_around(f"states_{second_reads}", inner)
    first = inner.add_state("first", is_start_block=True)
    add_block_map(first, "first", "A[t]", "B[t]")
    second = inner.add_state_after(first, "second")
    add_block_map(second, "second", f"{second_reads}[{THREADS - 1} - t]", "A[t]")
    InsertBlockBarriers().apply_pass(sdfg, {})
    assert len(barriers(first)) == 1
    assert not barriers(second), "nothing in the kernel follows the last map"


def test_a_transition_waits_for_the_map_that_writes_what_it_reads():
    inner = dace.SDFG("map_then_transition")
    sdfg = kernel_around("transition", inner)
    state = inner.add_state("write", is_start_block=True)
    add_block_map(state, "write", "A[t]", "B[t]")
    inner.add_symbol("flag", dace.int32)
    inner.add_edge(state, inner.add_state("end"), dace.InterstateEdge(assignments={"flag": "B[0]"}))
    InsertBlockBarriers().apply_pass(sdfg, {})
    assert len(barriers(state)) == 1


# Reproducer (never remove): a thread overwrote shared memory in the next iteration before the others had read it (#2259 review, F8)
def test_a_sequential_map_waits_after_the_map_that_reads_its_shared_memory():
    inner = dace.SDFG("write_then_read")
    sdfg = kernel_around("iterations", inner)
    inner.add_transient("S", [THREADS], dace.int32, storage=SHARED)
    state = inner.add_state()
    loop, loop_exit = state.add_map("k", {"k": "0:4"}, schedule=dtypes.ScheduleType.Sequential)
    shared = state.add_access("S")
    write, _ = add_block_map(state, "write", "A[t]", "S[t]", outputs={"S": shared})
    _, read_exit = add_block_map(state, "read", f"S[{THREADS - 1} - t]", "B[t]", inputs={"S": shared})
    (edge,) = state.in_edges(write)
    state.remove_edge(edge)
    state.add_memlet_path(edge.src, loop, write, dst_conn=edge.dst_conn, memlet=dace.Memlet(f"A[0:{THREADS}]"))
    (edge,) = state.out_edges(read_exit)
    state.remove_edge(edge)
    state.add_memlet_path(read_exit, loop_exit, edge.dst, src_conn=edge.src_conn, memlet=dace.Memlet(f"B[0:{THREADS}]"))
    sdfg.validate()

    assert InsertBlockBarriers().apply_pass(sdfg, {}) == 2
    assert any(nx.has_path(state.nx, read_exit, sync) for sync in barriers(state))


def test_a_state_waits_before_it_overwrites_what_a_condition_read():
    """A thread that is late to evaluate ``B[0] < 3`` must not see the value of the next iteration."""
    inner = dace.SDFG("loop_on_data")
    sdfg = kernel_around("conditions", inner)
    loop = LoopRegion("loop", condition_expr="B[0] < 3")
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    add_block_map(body, "increase", "B[t]", "B[t]")
    InsertBlockBarriers().apply_pass(sdfg, {})
    before = [sync for sync in barriers(body) if body.in_degree(sync) == 0]
    after = [sync for sync in barriers(body) if body.in_degree(sync) > 0]
    assert len(before) == 1 and len(after) == 1


# Reproducer (never remove): a thread overwrote a global element that a late thread had yet to load (#2259 review)
def test_a_map_waits_before_it_overwrites_what_every_thread_loads():
    inner = dace.SDFG("load_then_overwrite")
    sdfg = kernel_around("load", inner)
    inner.add_scalar("first", dace.int32, storage=dtypes.StorageType.Register, transient=True)
    load = inner.add_state("load", is_start_block=True)
    load.add_nedge(load.add_read("A"), load.add_write("first"), dace.Memlet("A[0]"))
    overwrite = inner.add_state_after(load, "overwrite")
    add_block_map(overwrite, "overwrite", "first[0]", "A[t]")
    InsertBlockBarriers().apply_pass(sdfg, {})
    assert len(barriers(load)) == 1 and not barriers(overwrite)


def test_a_kernel_of_one_map_has_no_barrier():
    inner = dace.SDFG("one_map")
    sdfg = kernel_around("single", inner)
    add_block_map(inner.add_state(), "only", "A[t]", "B[t]")
    assert InsertBlockBarriers().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_a_map_waits_for_the_global_memory_the_map_before_it_writes()
    for array_name in ("A", "B"):
        test_a_state_waits_for_the_maps_of_the_state_before_it(array_name)
    test_a_transition_waits_for_the_map_that_writes_what_it_reads()
    test_a_sequential_map_waits_after_the_map_that_reads_its_shared_memory()
    test_a_state_waits_before_it_overwrites_what_a_condition_read()
    test_a_map_waits_before_it_overwrites_what_every_thread_loads()
    test_a_kernel_of_one_map_has_no_barrier()
