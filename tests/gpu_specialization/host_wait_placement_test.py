# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for host reads and writes that ran before the GPU work they depend on had finished."""

import networkx as nx
import pytest

import dace
from dace.libraries.blas import Gemm
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ContinueBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_pipeline import GPUStreamPipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    AutoGPUStreamScheduler,
    PerComponentGPUStreamScheduler,
)
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring, allocate_stream_array
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import STREAM_CONNECTOR
from dace.transformation.passes.gpu_specialization.split_state_by_gpu_class import SplitStateByGPUClass
from tests.gpu_specialization.host_wait_checker import HostWaitChecker
from tests.utils import stream_syncs

GLOBAL = dace.StorageType.GPU_Global
PINNED = dace.StorageType.CPU_Pinned


def schedule(sdfg: dace.SDFG, strategy) -> None:
    """Places the waits and checks on every path that no host access conflicts with queued GPU work."""
    Pipeline([strategy, GPUStreamWiring(strategy)]).apply_pass(sdfg, {})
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


@pytest.mark.parametrize("through_copy", [True, False])
def test_same_state_host_read_waits_right_after_the_gpu_write(through_copy: bool):
    """Reproducer: a host read of a D2H copy or of a kernel's pinned output waited only at the state end."""
    sdfg = dace.SDFG(f"same_state_host_read_{through_copy}")
    sdfg.add_array("O", [1], dace.float64)
    loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("s", is_start_block=True)
    if through_copy:
        sdfg.add_array("G", [8], dace.float64, storage=GLOBAL)
        sdfg.add_array("H", [8], dace.float64)
        host = state.add_access("H")
        copy = CopyLibraryNode(name="d2h")
        state.add_node(copy)
        state.add_edge(state.add_access("G"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("G[0:8]"))
        state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, host, None, dace.Memlet("H[0:8]"))
    else:
        sdfg.add_array("H", [8], dace.float64, storage=PINNED)
        host = state.add_access("H")
        state.add_mapped_tasklet(
            "kernel",
            dict(i="0:8"),
            {},
            "a = 1",
            {"a": dace.Memlet("H[i]")},
            schedule=dace.ScheduleType.GPU_Device,
            output_nodes={"H": host},
            external_edges=True,
        )
    reader = add_host_read(state, host, "O")

    schedule(sdfg, PerComponentGPUStreamScheduler())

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

    schedule(sdfg, AutoGPUStreamScheduler())

    assert sync_state_between(sdfg, gpu, reader)


def test_gpu_loop_condition_waits_every_iteration():
    """Reproducer: a GPU loop whose condition reads GPU results never waited inside the loop."""
    sdfg = dace.SDFG("gpu_loop_condition")
    sdfg.add_array("P", [1], dace.int64, storage=PINNED)
    loop = LoopRegion("loop", condition_expr="P[0] < 5")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    add_kernel(body, "P", size=1)

    schedule(sdfg, AutoGPUStreamScheduler())

    assert any(stream_syncs(state) for state in loop.nodes() if state is not body)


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

    schedule(sdfg, AutoGPUStreamScheduler())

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

    schedule(sdfg, AutoGPUStreamScheduler())

    assert waits_in(loop)


def add_pinned_kernel(state: dace.SDFGState, value: str = "7.0") -> None:
    state.add_mapped_tasklet(
        "kernel",
        {"i": "0:64"},
        {},
        f"a = {value}",
        {"a": dace.Memlet("P[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )


def jump_in_gpu_loop(jump: str) -> tuple[dace.SDFG, LoopRegion]:
    """A loop over a kernel on pinned memory with a conditional ``jump``: a continue behind the kernel with a host read
    behind it, or a return ahead of the kernel."""
    sdfg = dace.SDFG(f"gpu_loop_{jump}")
    sdfg.add_array("P", [64], dace.float64, storage=PINNED)
    sdfg.add_array("out", [1], dace.float64)
    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=jump == "continue")
    add_pinned_kernel(body)
    branch = ConditionalBlock("branch")
    loop.add_node(branch, is_start_block=jump == "return")
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("k == 2"), arm)
    if jump == "return":
        arm.add_node(ReturnBlock("leave"), is_start_block=True)
        loop.add_edge(branch, body, dace.InterstateEdge())
    else:
        arm.add_node(ContinueBlock("leave"), is_start_block=True)
        loop.add_edge(body, branch, dace.InterstateEdge())
        host = loop.add_state_after(branch, "host")
        host.add_nedge(host.add_read("P"), host.add_write("out"), dace.Memlet("P[1]"))
    return sdfg, loop


# Reproducer (never remove): a continue in the last iteration, and a return behind an earlier one, left a kernel running
@pytest.mark.parametrize("jump", ["continue", "return"])
def test_a_jump_out_of_a_gpu_loop_waits(jump: str) -> None:
    sdfg, loop = jump_in_gpu_loop(jump)
    if jump == "continue":
        after = sdfg.add_state_after(loop, "after")
        after.add_nedge(after.add_read("P"), after.add_write("out"), dace.Memlet("P[1]"))

    schedule(sdfg, AutoGPUStreamScheduler())

    (arm,) = [r for r in sdfg.all_control_flow_regions(recursive=True) if r.label == "arm"]
    assert jump == "continue" or waits_in(arm)


# Reproducer (never remove): the range of a host map read a pinned array that a kernel was still writing
def test_a_host_map_range_the_gpu_wrote_waits() -> None:
    sdfg = dace.SDFG("gpu_written_range")
    sdfg.add_array("P", [64], dace.int64, storage=PINNED)
    sdfg.add_array("G", [64], dace.float64, storage=GLOBAL)
    first = sdfg.add_state("first", is_start_block=True)
    add_pinned_kernel(first, "8")
    second = sdfg.add_state_after(first, "second")
    entry, exit_node = second.add_map("outer", {"j": "0:n"}, schedule=dace.ScheduleType.Sequential)
    entry.add_in_connector("n")
    second.add_edge(second.add_read("P"), None, entry, "n", dace.Memlet("P[0]"))
    kernel, kernel_exit = second.add_map("kernel", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    one = second.add_tasklet("one", {}, {"b": None}, "b = 1")
    second.add_nedge(entry, kernel, dace.Memlet())
    second.add_nedge(kernel, one, dace.Memlet())
    second.add_memlet_path(
        one, kernel_exit, exit_node, second.add_write("G"), src_conn="b", memlet=dace.Memlet("G[j * 8 + i]")
    )

    schedule(sdfg, AutoGPUStreamScheduler())

    assert sync_state_between(sdfg, first, second)


def set_reference(state: dace.SDFGState) -> None:
    reference = state.add_access("R")
    reference.add_in_connector("set")
    state.add_edge(state.add_read("P"), None, reference, "set", dace.Memlet("P[0:64]"))


# Reproducer (never remove): a kernel and a later access named one pinned array through a Reference, and nothing waited
@pytest.mark.parametrize("case", ["host_reads_reference", "kernel_writes_reference", "kernel_writes_reference_at_exit"])
def test_a_reference_names_what_a_kernel_wrote(case: str) -> None:
    sdfg = dace.SDFG(case)
    sdfg.add_array("P", [64], dace.float64, storage=PINNED)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_reference("R", [64], dace.float64, storage=PINNED)
    first = sdfg.add_state("first", is_start_block=True)
    set_reference(first)
    kernel = sdfg.add_state_after(first, "kernel_state")
    written, read = ("P", "R") if case == "host_reads_reference" else ("R", "P")
    add_kernel(kernel, written, 64)
    if case != "kernel_writes_reference_at_exit":
        after = sdfg.add_state_after(kernel, "after")
        after.add_nedge(after.add_read(read), after.add_write("out"), dace.Memlet(f"{read}[1]"))

    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        schedule(sdfg, AutoGPUStreamScheduler())

    if case != "kernel_writes_reference_at_exit":
        assert sync_state_between(sdfg, kernel, after)
    else:
        assert any(stream_syncs(state) for state in sdfg.states())


def host_map_with_pinned_scratch(host_side: str) -> dace.SDFG:
    """A host map whose iterations share a pinned array: the host fills it for a kernel, or reads what a kernel wrote."""
    sdfg = dace.SDFG(f"host_map_{host_side}")
    sdfg.add_array("G", [4, 8], dace.float64, storage=GLOBAL)
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_array("tmp", [8], dace.float64, storage=PINNED, transient=True, lifetime=dace.AllocationLifetime.SDFG)
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("outer", {"j": "0:4"}, schedule=dace.ScheduleType.Sequential)
    kernel, kernel_exit = state.add_map("kernel", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    scratch = state.add_access("tmp")
    if host_side == "writes":
        fill = state.add_tasklet("fill", {}, {"o": None}, "for q in range(8):\n    o[q] = j")
        state.add_nedge(entry, fill, dace.Memlet())
        state.add_edge(fill, "o", scratch, None, dace.Memlet("tmp[0:8]"))
        copy = state.add_tasklet("copy", {"a": None}, {"b": None}, "b = a")
        state.add_memlet_path(scratch, kernel, copy, dst_conn="a", memlet=dace.Memlet("tmp[i]"))
        state.add_memlet_path(
            copy, kernel_exit, exit_node, state.add_write("G"), src_conn="b", memlet=dace.Memlet("G[j, i]")
        )
    else:
        one = state.add_tasklet("one", {}, {"b": None}, "b = 1")
        state.add_nedge(entry, kernel, dace.Memlet())
        state.add_nedge(kernel, one, dace.Memlet())
        state.add_memlet_path(one, kernel_exit, scratch, src_conn="b", memlet=dace.Memlet("tmp[i]"))
        read = state.add_tasklet("read", {"a": None}, {"o": None}, "o = a")
        state.add_edge(scratch, None, read, "a", dace.Memlet("tmp[0]"))
        state.add_memlet_path(read, exit_node, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[j]"))
    return sdfg


# Reproducer (never remove): an iteration of a host map overwrote a pinned array that the kernel of the one before
# was still reading; the only wait was behind the map
@pytest.mark.parametrize("strategy", [AutoGPUStreamScheduler, PerComponentGPUStreamScheduler])
@pytest.mark.parametrize("host_side", ["writes", "reads"])
def test_a_host_map_waits_for_its_kernel_in_every_iteration(host_side: str, strategy: type) -> None:
    sdfg = host_map_with_pinned_scratch(host_side)

    schedule(sdfg, strategy())

    sdfg.validate()


# Reproducer (never remove): the wait must not serialize iterations that share no host memory with their kernels
def test_a_host_map_without_shared_host_memory_does_not_wait_inside() -> None:
    sdfg = dace.SDFG("host_map_device_only")
    sdfg.add_array("G", [4, 8], dace.float64, storage=GLOBAL)
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("outer", {"j": "0:4"}, schedule=dace.ScheduleType.Sequential)
    kernel, kernel_exit = state.add_map("kernel", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    one = state.add_tasklet("one", {}, {"b": None}, "b = 1")
    state.add_nedge(entry, kernel, dace.Memlet())
    state.add_nedge(kernel, one, dace.Memlet())
    state.add_memlet_path(
        one, kernel_exit, exit_node, state.add_write("G"), src_conn="b", memlet=dace.Memlet("G[j, i]")
    )

    schedule(sdfg, AutoGPUStreamScheduler())

    scopes = state.scope_dict()
    assert all(scopes[sync] is None for sync in stream_syncs(state))


# Reproducer (never remove): the scheduler looked for launches in a break and crashed (jfnk_bratu)
def test_gpu_results_ahead_of_a_break_are_scheduled():
    sdfg = dace.SDFG("gpu_result_break")
    sdfg.add_array("G", [1], dace.float64, storage=GLOBAL)
    sdfg.add_scalar("s", dace.float64, storage=PINNED)
    loop = LoopRegion("loop", "k < 5", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_nedge(body.add_read("G"), body.add_write("s"), dace.Memlet("G[0]"))
    loop.add_edge(body, loop.add_break("leave"), dace.InterstateEdge())

    schedule(sdfg, AutoGPUStreamScheduler())

    sdfg.validate()


# Reproducer (never remove): a kernel was launched with a scalar that the copy of an earlier state was still writing
@pytest.mark.parametrize("storage", [PINNED, dace.StorageType.CPU_Heap])
def test_launch_with_the_gpu_result_of_an_earlier_state_waits(storage: dace.StorageType):
    sdfg = dace.SDFG(f"launch_after_copy_{storage.name}")
    sdfg.add_array("G", [1], dace.float64, storage=GLOBAL)
    sdfg.add_array("H", [1], dace.float64, storage=GLOBAL)
    sdfg.add_scalar("s", dace.float64, storage=storage, transient=True)
    copy = sdfg.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("G"), copy.add_write("s"), dace.Memlet("G[0]"))
    launch = sdfg.add_state_after(copy, "launch")
    launch.add_mapped_tasklet(
        "kernel",
        {"i": "0:1"},
        {"a": dace.Memlet("s[0]")},
        "b = a + 1",
        {"b": dace.Memlet("H[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )

    schedule(sdfg, AutoGPUStreamScheduler())

    assert sync_state_between(sdfg, copy, launch)


# Reproducer (never remove): cuBLAS was called with a coefficient that the copy of an earlier state was still writing
@pytest.mark.parametrize("storage", [PINNED, dace.StorageType.CPU_Heap])
def test_a_library_call_with_the_gpu_result_of_an_earlier_state_waits(storage: dace.StorageType):
    sdfg = dace.SDFG(f"gemm_after_copy_{storage.name}")
    sdfg.add_array("G", [1], dace.float64, storage=GLOBAL)
    for name in "ABC":
        sdfg.add_array(name, [8, 8], dace.float64, storage=GLOBAL)
    sdfg.add_scalar("alpha", dace.float64, storage=storage, transient=True)
    copy = sdfg.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("G"), copy.add_write("alpha"), dace.Memlet("G[0]"))
    call = sdfg.add_state_after(copy, "call")
    gemm = Gemm("gemm", beta=0.0)
    gemm.add_in_connector("_alpha")
    call.add_node(gemm)
    for name, connector in (("A", "_a"), ("B", "_b")):
        call.add_edge(call.add_read(name), None, gemm, connector, dace.Memlet(f"{name}[0:8, 0:8]"))
    call.add_edge(call.add_read("alpha"), None, gemm, "_alpha", dace.Memlet("alpha[0]"))
    call.add_edge(gemm, "_c", call.add_write("C"), None, dace.Memlet("C[0:8, 0:8]"))

    schedule(sdfg, AutoGPUStreamScheduler())

    assert sync_state_between(sdfg, copy, call)


def test_two_nested_sdfgs_in_one_sequential_map_share_the_stream_edge():
    """Reproducer: each nested SDFG added its own stream edge into the map, which fails validation."""
    outer = dace.SDFG("two_nested")
    for name in "ABCD":
        outer.add_array(name, [4], dace.float64, storage=GLOBAL)
    state = outer.add_state("s")
    entry, exit_ = state.add_map("m", dict(i="0:4"), schedule=dace.ScheduleType.Sequential)
    for src, dst in (("A", "B"), ("C", "D")):
        inner = dace.SDFG(f"inner_{src}")
        inner.add_array("x", [4], dace.float64, storage=GLOBAL)
        inner.add_array("y", [4], dace.float64, storage=GLOBAL)
        inner.add_state("k").add_mapped_tasklet(
            "k",
            dict(j="0:1"),
            {"a": dace.Memlet("x[j]")},
            "b = a",
            {"b": dace.Memlet("y[j]")},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
        )
        node = state.add_nested_sdfg(inner, {"x"}, {"y"})
        state.add_memlet_path(state.add_read(src), entry, node, dst_conn="x", memlet=dace.Memlet(f"{src}[0:4]"))
        state.add_memlet_path(node, exit_, state.add_write(dst), src_conn="y", memlet=dace.Memlet(f"{dst}[0:4]"))

    allocate_stream_array(outer, 1)

    outer.validate()
    assert len([e for e in state.in_edges(entry) if e.dst_conn == f"IN_{STREAM_CONNECTOR}"]) == 1


def test_exit_waits_for_a_loop_writing_host_output_with_synchronize_on_exit_off():
    """Reproducer: only a sink state, not a sink loop, counted as writing host-visible output."""
    sdfg = dace.SDFG("loop_host_output")
    sdfg.add_array("P", [8], dace.float64, storage=PINNED)
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    add_kernel(loop.add_state("body", is_start_block=True), "P")

    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        schedule(sdfg, AutoGPUStreamScheduler())

    assert any(stream_syncs(state) for state in sdfg.nodes() if isinstance(state, dace.SDFGState))


def test_auto_puts_a_persistent_kernel_on_stream_zero():
    sdfg = dace.SDFG("auto_persistent")
    sdfg.add_array("G", [8], dace.float64, storage=GLOBAL)
    entry = add_kernel(sdfg.add_state("s"), "G", schedule=dace.ScheduleType.GPU_Persistent)

    schedule(sdfg, AutoGPUStreamScheduler())

    assert entry.gpu_stream_id == 0
    assert STREAM_CONNECTOR in entry.in_connectors


def test_interleaved_gpu_host_gpu_state_is_not_split():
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

    assert SplitStateByGPUClass().apply_pass(sdfg, {}) is None
    assert sdfg.number_of_nodes() == 1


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

    GPUStreamPipeline(AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    HostWaitChecker(sdfg)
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

    GPUStreamPipeline(AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    HostWaitChecker(sdfg)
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

    GPUStreamPipeline(AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    HostWaitChecker(sdfg)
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

    GPUStreamPipeline(AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    HostWaitChecker(sdfg)
    assert "gpu_streams" not in sdfg.arrays


if __name__ == "__main__":
    for jump in ("continue", "return"):
        test_a_jump_out_of_a_gpu_loop_waits(jump)
    test_a_host_map_range_the_gpu_wrote_waits()
    for case in ("host_reads_reference", "kernel_writes_reference", "kernel_writes_reference_at_exit"):
        test_a_reference_names_what_a_kernel_wrote(case)
    for host_side in ("writes", "reads"):
        for strategy in (AutoGPUStreamScheduler, PerComponentGPUStreamScheduler):
            test_a_host_map_waits_for_its_kernel_in_every_iteration(host_side, strategy)
    test_a_host_map_without_shared_host_memory_does_not_wait_inside()
    test_gpu_results_ahead_of_a_break_are_scheduled()
    test_launch_with_the_last_iterations_gpu_result_waits_every_iteration()
    for storage in [PINNED, dace.StorageType.CPU_Heap]:
        test_launch_with_the_gpu_result_of_an_earlier_state_waits(storage)
    test_branch_on_gpu_result_waits_every_iteration()
    test_same_state_host_read_waits_right_after_the_gpu_write(True)
    test_same_state_host_read_waits_right_after_the_gpu_write(False)
    test_host_access_after_an_unrelated_host_state_waits()
    test_gpu_loop_condition_waits_every_iteration()
    test_two_nested_sdfgs_in_one_sequential_map_share_the_stream_edge()
    test_exit_waits_for_a_loop_writing_host_output_with_synchronize_on_exit_off()
    test_auto_puts_a_persistent_kernel_on_stream_zero()
    test_interleaved_gpu_host_gpu_state_is_not_split()
    test_early_return_block_after_gpu_work_syncs_before_returning()
    test_conditional_continue_in_gpu_loop_syncs_before_retesting_condition()
    test_consecutive_host_reads_of_gpu_output_sync_only_once()
    test_pure_cpu_sdfg_does_not_allocate_zero_length_gpu_streams()
