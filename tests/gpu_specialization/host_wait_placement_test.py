# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for host reads and writes that ran before the GPU work they depend on had finished."""

import networkx as nx
import pytest

import dace
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.sdfg.state import LoopRegion
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    AutoGPUStreamScheduler,
    PerComponentGPUStreamScheduler,
    allocate_stream_array,
)
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import STREAM_CONNECTOR
from dace.transformation.passes.gpu_specialization.split_state_by_gpu_class import SplitStateByGPUClass
from tests.utils import stream_syncs

GLOBAL = dace.StorageType.GPU_Global
PINNED = dace.StorageType.CPU_Pinned


def schedule(sdfg: dace.SDFG, strategy) -> None:
    Pipeline([strategy, GPUStreamWiring(strategy)]).apply_pass(sdfg, {})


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
    state = sdfg.add_state("s")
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


if __name__ == "__main__":
    test_same_state_host_read_waits_right_after_the_gpu_write(True)
    test_same_state_host_read_waits_right_after_the_gpu_write(False)
    test_host_access_after_an_unrelated_host_state_waits()
    test_gpu_loop_condition_waits_every_iteration()
    test_two_nested_sdfgs_in_one_sequential_map_share_the_stream_edge()
    test_exit_waits_for_a_loop_writing_host_output_with_synchronize_on_exit_off()
    test_auto_puts_a_persistent_kernel_on_stream_zero()
    test_interleaved_gpu_host_gpu_state_is_not_split()
