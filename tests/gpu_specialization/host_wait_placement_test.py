# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for host reads and writes that ran before the GPU work they depend on had finished."""

import networkx as nx

import dace
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from tests.gpu_specialization.host_wait_checker import HostWaitChecker
from tests.utils import stream_syncs, wire_gpu_stream

GLOBAL = dace.StorageType.GPU_Global
PINNED = dace.StorageType.CPU_Pinned


def schedule(sdfg: dace.SDFG) -> None:
    """Places the waits and checks on every path that no host access conflicts with queued GPU work."""
    wire_gpu_stream(sdfg)
    HostWaitChecker(sdfg)


def waits_in(loop: LoopRegion) -> bool:
    return any(stream_syncs(state) for state in loop.all_control_flow_blocks() if isinstance(state, dace.SDFGState))


def add_kernel(state: dace.SDFGState, array: str, size: int = 8, schedule=dace.ScheduleType.GPU_Device):
    _, entry, _ = state.add_mapped_tasklet(
        f"kernel_{array}",
        dict(i=f"0:{size}"),
        {},
        "a = 1",
        {"a": dace.Memlet(f"{array}[i]")},
        schedule=schedule,
        external_edges=True,
    )
    return entry


def add_host_read(state: dace.SDFGState, source: dace.nodes.AccessNode, out: str) -> dace.nodes.Tasklet:
    tasklet = state.add_tasklet("host_read", {"i"}, {"o"}, "o = i")
    state.add_edge(source, None, tasklet, "i", dace.Memlet(f"{source.data}[0]"))
    state.add_edge(tasklet, "o", state.add_write(out), None, dace.Memlet(f"{out}[0]"))
    return tasklet


def waits_before(state: dace.SDFGState, node: dace.nodes.Node) -> bool:
    return any(node in nx.descendants(state.nx, sync) for sync in stream_syncs(state))


def sync_state_between(sdfg: dace.SDFG, first: dace.SDFGState, last: dace.SDFGState) -> bool:
    pending, seen = [last], {last}
    while pending:
        for edge in sdfg.in_edges(pending.pop()):
            if edge.src is first:
                continue
            if stream_syncs(edge.src):
                return True
            if edge.src not in seen:
                seen.add(edge.src)
                pending.append(edge.src)
    return False


def test_same_state_host_read_waits_right_after_the_gpu_write():
    """Reproducer: a host read of a D2H copy waited only at the state end."""
    sdfg = dace.SDFG("same_state_host_read")
    sdfg.add_array("O", [1], dace.float64)
    sdfg.add_array("G", [8], dace.float64, storage=GLOBAL)
    sdfg.add_array("H", [8], dace.float64)
    loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("s", is_start_block=True)
    host = state.add_access("H")
    copy = CopyLibraryNode(name="d2h")
    state.add_node(copy)
    state.add_edge(state.add_access("G"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("G[0:8]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, host, None, dace.Memlet("H[0:8]"))
    reader = add_host_read(state, host, "O")

    schedule(sdfg)

    assert waits_before(state, reader)


def test_host_access_after_an_unrelated_host_state_waits():
    """Reproducer: GPU state, unrelated host state, then a host read of the GPU output had no wait."""
    sdfg = dace.SDFG("host_after_host")
    sdfg.add_array("P", [8], dace.float64, storage=PINNED)
    sdfg.add_array("X", [1], dace.float64)
    sdfg.add_array("O", [1], dace.float64)
    gpu = sdfg.add_state("gpu", is_start_block=True)
    add_kernel(gpu, "P")
    unrelated = sdfg.add_state_after(gpu, "unrelated")
    tasklet = unrelated.add_tasklet("unrelated", {}, {"o"}, "o = 1")
    unrelated.add_edge(tasklet, "o", unrelated.add_write("X"), None, dace.Memlet("X[0]"))
    reader = sdfg.add_state_after(unrelated, "reader")
    add_host_read(reader, reader.add_read("P"), "O")

    schedule(sdfg)

    assert sync_state_between(sdfg, gpu, reader)


# Reproducer (never remove): the branch of the next iteration read a flag that a kernel was still writing (#2259 review)
def test_branch_on_gpu_result_waits_every_iteration():
    sdfg = dace.SDFG("gpu_loop_branch")
    sdfg.add_array("P", [1], dace.int64, storage=PINNED)
    loop = LoopRegion("loop", "k < 5", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    branch = ConditionalBlock("branch")
    loop.add_node(branch, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("P[0] < 3"), arm)
    add_kernel(arm.add_state("body", is_start_block=True), "P", size=1)

    schedule(sdfg)

    assert waits_in(loop)


# Reproducer (never remove): the launch of the next iteration read a scalar that the GPU was still writing (#2259 review)
def test_launch_with_the_last_iterations_gpu_result_waits_every_iteration():
    sdfg = dace.SDFG("gpu_loop_launch")
    sdfg.add_array("G", [1], dace.float64, storage=GLOBAL)
    sdfg.add_scalar("s", dace.float64, storage=PINNED)
    loop = LoopRegion("loop", "k < 5", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    _, _, kernel_exit = body.add_mapped_tasklet(
        "kernel",
        {"i": "0:1"},
        {"a": dace.Memlet("s[0]")},
        "b = a + 1",
        {"b": dace.Memlet("G[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    (written,) = body.successors(kernel_exit)
    body.add_nedge(written, body.add_write("s"), dace.Memlet("G[0]"))

    schedule(sdfg)

    assert waits_in(loop)


def test_interleaved_gpu_host_gpu_state_waits_inside():
    sdfg = dace.SDFG("interleaved")
    for name in "PQ":
        sdfg.add_array(name, [8], dace.float64, storage=PINNED)
    state = sdfg.add_state("s")
    first = state.add_access("P")
    state.add_mapped_tasklet(
        "k1",
        dict(i="0:8"),
        {},
        "a = 1",
        {"a": dace.Memlet("P[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        output_nodes={"P": first},
        external_edges=True,
    )
    host = state.add_tasklet("host", {"i"}, {"o"}, "o = i")
    state.add_edge(first, None, host, "i", dace.Memlet("P[0]"))
    second = state.add_access("Q")
    state.add_edge(host, "o", second, None, dace.Memlet("Q[0]"))
    state.add_mapped_tasklet(
        "k2",
        dict(i="0:8"),
        {"a": dace.Memlet("Q[i]")},
        "b = a",
        {"b": dace.Memlet("P[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        input_nodes={"Q": second},
        external_edges=True,
    )

    schedule(sdfg)

    assert waits_before(state, host)
    assert len(stream_syncs(state)) == 1


def test_early_return_block_after_gpu_work_syncs_before_returning():
    """An early ``ReturnBlock`` inside a conditional after GPU work must synchronize before returning."""
    sdfg = dace.SDFG("early_return_sync")
    sdfg.add_array("out", [4], dace.float64, storage=PINNED)
    sdfg.add_scalar("early", dace.int32)
    gpu_state = sdfg.add_state("gpu_write", is_start_block=True)
    gpu_state.add_mapped_tasklet(
        "k",
        {"i": "0:4"},
        {},
        "o = i",
        {"o": dace.Memlet("out[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    cond = dace.sdfg.state.ConditionalBlock("if_ret")
    sdfg.add_node(cond)
    sdfg.add_edge(gpu_state, cond, dace.InterstateEdge())
    arm = dace.sdfg.state.ControlFlowRegion("arm_ret", sdfg)
    ret = dace.sdfg.state.ReturnBlock("ret")
    arm.add_node(ret, is_start_block=True)
    cond.add_branch(dace.properties.CodeBlock("early != 0"), arm)
    sdfg.add_state_after(cond, "after")

    schedule(sdfg)
    syncs_in_arm = [b for b in arm.nodes() if isinstance(b, dace.SDFGState) and stream_syncs(b)]
    assert len(syncs_in_arm) == 1 and arm.start_block is syncs_in_arm[0]
    assert list(arm.successors(syncs_in_arm[0])) == [ret]


def test_conditional_continue_in_gpu_loop_syncs_before_retesting_condition():
    """A ``ContinueBlock`` inside a conditional in a GPU loop whose condition reads GPU output must sync first."""
    sdfg = dace.SDFG("cond_continue_sync")
    sdfg.add_array("flag", [1], dace.int32, storage=PINNED)
    sdfg.add_scalar("skip", dace.int32)
    loop = dace.sdfg.state.LoopRegion("lp", "flag[0] > 0")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("gpu_body", is_start_block=True)
    body.add_mapped_tasklet(
        "k",
        {"j": "0:1"},
        {},
        "o = 0",
        {"o": dace.Memlet("flag[j]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    cond = dace.sdfg.state.ConditionalBlock("if_cont")
    loop.add_node(cond)
    loop.add_edge(body, cond, dace.InterstateEdge())
    arm = dace.sdfg.state.ControlFlowRegion("arm", sdfg)
    cont = dace.sdfg.state.ContinueBlock("cont")
    arm.add_node(cont, is_start_block=True)
    cond.add_branch(dace.properties.CodeBlock("skip != 0"), arm)

    schedule(sdfg)
    syncs_in_arm = [b for b in arm.nodes() if isinstance(b, dace.SDFGState) and stream_syncs(b)]
    assert len(syncs_in_arm) == 1 and arm.start_block is syncs_in_arm[0]
    assert list(arm.successors(syncs_in_arm[0])) == [cont]


def test_consecutive_host_reads_of_gpu_output_sync_only_once():
    """Two consecutive host reads after one GPU write need only a single sync before the first read."""
    sdfg = dace.SDFG("single_sync_two_reads")
    sdfg.add_array("h", [4], dace.float64, storage=PINNED)
    sdfg.add_array("o1", [4], dace.float64)
    sdfg.add_array("o2", [4], dace.float64)
    s0 = sdfg.add_state("gpu_write", is_start_block=True)
    s0.add_mapped_tasklet(
        "k",
        {"i": "0:4"},
        {},
        "o = i",
        {"o": dace.Memlet("h[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    s1 = sdfg.add_state_after(s0, "cpu_read1")
    s1.add_mapped_tasklet(
        "r1", {"i": "0:4"}, {"x": dace.Memlet("h[i]")}, "o = x + 1", {"o": dace.Memlet("o1[i]")}, external_edges=True
    )
    s2 = sdfg.add_state_after(s1, "cpu_read2")
    s2.add_mapped_tasklet(
        "r2", {"i": "0:4"}, {"x": dace.Memlet("h[i]")}, "o = x + 2", {"o": dace.Memlet("o2[i]")}, external_edges=True
    )

    schedule(sdfg)
    sync_blocks = [b for b in sdfg.nodes() if isinstance(b, dace.SDFGState) and stream_syncs(b)]
    assert len(sync_blocks) == 1
    assert list(sdfg.predecessors(sync_blocks[0])) == [s0] and list(sdfg.successors(sync_blocks[0])) == [s1]


def test_pure_cpu_sdfg_does_not_allocate_zero_length_gpu_streams():
    """A pure-CPU SDFG has zero GPU streams and must not allocate a zero-length ``gpu_streams`` array."""
    sdfg = dace.SDFG("pure_cpu_no_streams")
    sdfg.add_array("A", [4], dace.float64)
    s = sdfg.add_state("s", is_start_block=True)
    s.add_mapped_tasklet(
        "t", {"i": "0:4"}, {"x": dace.Memlet("A[i]")}, "o = x + 1", {"o": dace.Memlet("A[i]")}, external_edges=True
    )

    schedule(sdfg)
    assert "gpu_streams" not in sdfg.arrays


if __name__ == "__main__":
    test_same_state_host_read_waits_right_after_the_gpu_write()
    test_host_access_after_an_unrelated_host_state_waits()
    test_branch_on_gpu_result_waits_every_iteration()
    test_launch_with_the_last_iterations_gpu_result_waits_every_iteration()
    test_interleaved_gpu_host_gpu_state_waits_inside()
    test_early_return_block_after_gpu_work_syncs_before_returning()
    test_conditional_continue_in_gpu_loop_syncs_before_retesting_condition()
    test_consecutive_host_reads_of_gpu_output_sync_only_once()
    test_pure_cpu_sdfg_does_not_allocate_zero_length_gpu_streams()
