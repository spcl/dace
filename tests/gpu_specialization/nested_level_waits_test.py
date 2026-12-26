# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the host waits around and in a nested SDFG that holds host and GPU states.

All GPU work runs on stream 0, in order, so a wait is needed only before the host reads or writes what the queued work
uses. A missing wait is a race that a run may hide, so the tests look for the wait itself.
"""

import pytest

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.gpu_specialization.gpu_stream_pipeline import GPUStreamPipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import AutoGPUStreamScheduler
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import NodeKind, classify_state_top_level
from tests.utils import stream_syncs

#: ``g``, ``f`` in GPU memory, ``h``, ``r`` on the heap, ``p`` pinned: a kernel reads and writes it where it is
STORAGES = {
    "g": dace.StorageType.GPU_Global,
    "f": dace.StorageType.GPU_Global,
    "h": dace.StorageType.CPU_Heap,
    "r": dace.StorageType.CPU_Heap,
    "p": dace.StorageType.CPU_Pinned,
}


def level(name: str, *transients: str, arrays: str = "gfhrp") -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for array in arrays:
        sdfg.add_array(array, [16], dace.float64, storage=STORAGES[array], transient=array in transients)
    return sdfg


def compute(region: ControlFlowRegion, label: str, read: str | None, write: str, after=None) -> dace.SDFGState:
    """A state storing ``read + 1`` in ``write``: a kernel where the label says so, else a loop of the host."""
    state = region.add_state(label) if after is None else region.add_state_after(after, label)
    schedule = dace.ScheduleType.GPU_Device if label.startswith("kernel") else dace.ScheduleType.Sequential
    inputs = {"a": dace.Memlet(f"{read}[i]")} if read else {}
    code = "b = a + 1" if read else "b = i"
    outputs = {"b": dace.Memlet(f"{write}[i]")}
    state.add_mapped_tasklet(label, {"i": "0:16"}, inputs, code, outputs, schedule=schedule, external_edges=True)
    return state


def copy(region: ControlFlowRegion, read: str, write: str, after=None) -> dace.SDFGState:
    state = region.add_state("copy") if after is None else region.add_state_after(after, "copy")
    state.add_nedge(state.add_read(read), state.add_write(write), dace.Memlet(f"{read}[0:16]"))
    return state


def call(inner: dace.SDFG, reads: str, writes: str, in_map: bool = False) -> tuple[dace.SDFG, dace.SDFGState]:
    """An SDFG that calls ``inner`` with its own arrays, in every step of a host map if ``in_map``."""
    for name in [name for name, desc in inner.arrays.items() if not desc.transient and name not in reads + writes]:
        inner.remove_data(name)
    outer = level(f"{inner.name}_caller")
    state = outer.add_state("call")
    node = state.add_nested_sdfg(inner, dict.fromkeys(reads), dict.fromkeys(writes), symbol_mapping={})
    scopes = state.add_map("steps", {"k": "0:4"}, schedule=dace.ScheduleType.Sequential) if in_map else None
    if in_map and not reads:
        state.add_nedge(scopes[0], node, dace.Memlet())
    for conn in reads:
        path = [state.add_read(conn), *(scopes[:1] if scopes else ()), node]
        state.add_memlet_path(*path, dst_conn=conn, memlet=dace.Memlet(f"{conn}[0:16]"))
    for conn in writes:
        path = [node, *(scopes[1:] if scopes else ()), state.add_write(conn)]
        state.add_memlet_path(*path, src_conn=conn, memlet=dace.Memlet(f"{conn}[0:16]"))
    return outer, state


def schedule(outer: dace.SDFG) -> None:
    """Schedules without the wait at the end of the program, unless the caller's own arrays need it."""
    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        GPUStreamPipeline(AutoGPUStreamScheduler()).apply_pass(outer, {})
    outer.validate()


def waits(sdfg: dace.SDFG) -> list[tuple[str | None, str | None]]:
    """The labels of the blocks before and after each wait of ``sdfg``."""
    found = []
    for state in sdfg.states():
        if stream_syncs(state):
            region = state.parent_graph
            before = [e.src.label for e in region.in_edges(state)] or [None]
            after = [e.dst.label for e in region.out_edges(state)] or [None]
            found.append((before[0], after[0]))
    return found


def test_kernels_and_copies_in_order_need_no_wait() -> None:
    inner = level("in_order")
    first = compute(inner, "kernel_0", "g", "f")
    second = compute(inner, "kernel_1", "f", "g", after=first)
    host = compute(inner, "host", None, "r", after=second)
    compute(inner, "kernel_2", "g", "f", after=host)
    outer, _ = call(inner, "gf", "gfr")
    schedule(outer)
    # The caller waits once, for its own array ``r``
    assert waits(inner) == [] and waits(outer) == [("call", None)]


def test_the_host_reads_a_copy_of_device_data() -> None:
    inner = level("host_read", "h")
    compute(inner, "host", "h", "r", after=copy(inner, "g", "h", after=compute(inner, "kernel", "f", "g")))
    outer, _ = call(inner, "f", "gr")
    schedule(outer)
    assert ("copy", "host") in waits(inner)


def test_the_host_reads_pinned_memory_a_kernel_wrote() -> None:
    inner = level("host_reads_pinned")
    compute(inner, "host", "p", "r", after=compute(inner, "kernel", "g", "p"))
    outer, _ = call(inner, "g", "pr")
    schedule(outer)
    assert waits(inner) == [("kernel", "host")]


@pytest.mark.parametrize("pending", ["kernel", "copy"])
def test_the_host_overwrites_what_pending_work_reads(pending: str) -> None:
    inner = level(f"host_write_{pending}")
    queued = compute(inner, "kernel", "p", "g") if pending == "kernel" else copy(inner, "p", "g")
    compute(inner, "host", None, "p", after=queued)
    outer, _ = call(inner, "p", "gp")
    schedule(outer)
    assert waits(inner) == [(pending, "host")]


def test_a_callback_without_a_stream_reads_device_data() -> None:
    """A library that runs on a stream of its own is host work to the schedule."""
    inner = level("callback")
    state = inner.add_state_after(compute(inner, "kernel", "f", "g"), "host")
    library = state.add_tasklet("library", {"a"}, {}, "library(a);", language=dace.Language.CPP, side_effects=True)
    state.add_edge(state.add_read("g"), None, library, "a", dace.Memlet("g[0:16]"))
    outer, _ = call(inner, "f", "g")
    schedule(outer)
    assert waits(inner) == [("kernel", "host")]


def test_a_branch_depends_on_device_data() -> None:
    inner = level("branch", "h")
    branch = ConditionalBlock("branch")
    inner.add_node(branch)
    body = ControlFlowRegion("body", sdfg=inner)
    compute(body, "kernel_1", "f", "g")
    branch.add_branch(dace.properties.CodeBlock("h[0] > 0"), body)
    inner.add_edge(copy(inner, "f", "h"), branch, dace.InterstateEdge())
    outer, _ = call(inner, "f", "g")
    schedule(outer)
    assert ("copy", "branch") in waits(inner)


def test_an_assignment_between_states_reads_device_data() -> None:
    inner = level("assignment", "h")
    inner.add_symbol("s", dace.float64)
    queued = copy(inner, "f", "h")
    inner.add_edge(queued, compute(inner, "kernel", "f", "g"), dace.InterstateEdge(assignments={"s": "h[0]"}))
    outer, _ = call(inner, "f", "g")
    schedule(outer)
    assert ("copy", "kernel") in waits(inner)


def test_a_loop_depends_on_device_data() -> None:
    inner = level("loop", "h")
    loop = LoopRegion("loop", "h[0] > 0")
    inner.add_node(loop)
    inner.add_edge(copy(inner, "f", "h"), loop, dace.InterstateEdge())
    copy(loop, "g", "h", after=compute(loop, "kernel", "f", "g"))
    outer, _ = call(inner, "f", "g")
    schedule(outer)
    assert {("copy", "loop"), ("copy", None)} <= set(waits(inner))


@pytest.mark.parametrize("access", ["reads", "overwrites"])
def test_the_callers_host_work_follows_the_level(access: str) -> None:
    inner = level(f"caller_{access}")
    host = compute(inner, "host", None, "r")
    kernel = ("g", "p") if access == "reads" else ("p", "g")
    compute(inner, "kernel", *kernel, after=host)
    outer, state = call(inner, kernel[0], kernel[1] + "r")
    compute(outer, "host", *(("p", "h") if access == "reads" else (None, "p")), after=state)
    schedule(outer)
    assert waits(inner) == [] and waits(outer) == [("call", "host")]


@pytest.mark.parametrize("access", ["reads", "overwrites", "decides_by"])
def test_the_levels_host_work_follows_the_callers_kernel(access: str) -> None:
    inner = level(f"callee_{access}")
    kernel = ("p", "g") if access == "overwrites" else ("g", "p")
    if access == "decides_by":
        first, last = inner.add_state("host"), inner.add_state("last")
        inner.add_edge(first, last, dace.InterstateEdge(assignments={"s": "p[0]"}))
    else:
        first = compute(inner, "host", *(("p", "r") if access == "reads" else (None, "p")))
    compute(inner, "kernel_1", "g", "f", after=None if access != "decides_by" else last)
    if access != "decides_by":
        inner.add_edge(first, next(s for s in inner.states() if s.label == "kernel_1"), dace.InterstateEdge())
    reads, writes = {"reads": ("pg", "rf"), "overwrites": ("g", "pf"), "decides_by": ("pg", "f")}[access]
    outer, state = call(inner, reads, writes)
    queued = outer.add_state_before(state, "queued", is_start_block=True)
    outer.remove_node(queued)
    queued = compute(outer, "kernel_0", *kernel)
    outer.add_edge(queued, state, dace.InterstateEdge())
    outer.start_block = outer.node_id(queued)
    schedule(outer)
    assert ("kernel_0", "call") in waits(outer)


def test_the_next_step_of_a_host_map_overwrites_what_the_kernel_reads() -> None:
    inner = level("map_step")
    compute(inner, "kernel", "p", "g", after=compute(inner, "host", None, "p"))
    outer, _ = call(inner, "", "pg", in_map=True)
    schedule(outer)
    assert waits(inner) == [("kernel", None)]


def test_the_level_frees_host_memory_a_kernel_uses() -> None:
    inner = level("frees", "p")
    compute(inner, "kernel", "p", "g", after=compute(inner, "host", None, "p"))
    outer, _ = call(inner, "", "g")
    schedule(outer)
    assert waits(inner) == [("kernel", None)]


def test_a_level_that_keeps_its_host_memory_does_not_wait_at_its_end() -> None:
    inner = level("keeps", "p")
    inner.arrays["p"].lifetime = dace.AllocationLifetime.Persistent
    compute(inner, "kernel", "p", "g", after=compute(inner, "host", None, "p"))
    outer, _ = call(inner, "", "g")
    schedule(outer)
    assert waits(inner) == []


def test_host_memory_freed_inside_the_level_waits_after_each_state() -> None:
    inner = level("frees_early", "p")
    inner.arrays["p"].lifetime = dace.AllocationLifetime.State
    compute(inner, "kernel", "p", "g", after=compute(inner, "host", None, "r"))
    _, state = call(inner, "", "gr")
    assert classify_state_top_level(state) == NodeKind.MIXED


def test_two_nodes_of_one_state_wait_after_each_state() -> None:
    """No edge leads from a kernel of the state to the host work inside the level beside it."""
    inner = level("beside")
    compute(inner, "kernel", "p", "g", after=compute(inner, "host", None, "p"))
    outer, state = call(inner, "", "pg")
    entry, exit_node = state.add_map("early", {"i": "0:16"}, schedule=dace.ScheduleType.GPU_Device)
    early = state.add_tasklet("early", {"a"}, {"b"}, "b = a")
    result = state.add_access("f")
    state.add_memlet_path(state.add_read("p"), entry, early, dst_conn="a", memlet=dace.Memlet("p[i]"))
    state.add_memlet_path(early, exit_node, result, src_conn="b", memlet=dace.Memlet("f[i]"))
    [node] = [n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    state.add_nedge(result, node, dace.Memlet())
    assert classify_state_top_level(state) == NodeKind.MIXED


def test_two_names_of_one_array_wait_after_each_state() -> None:
    inner = level("two_names")
    compute(inner, "host", "h", "r", after=compute(inner, "kernel", "g", "p"))
    outer, state = call(inner, "gh", "pr")
    [node] = [n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    # The level's ``h`` is the caller's ``p``, which its kernel writes
    [edge] = [e for e in state.in_edges(node) if e.dst_conn == "h"]
    edge.src.data = "p"
    edge.data = dace.Memlet("p[0:16]")
    inner.arrays["h"].storage = dace.StorageType.CPU_Pinned
    assert classify_state_top_level(state) == NodeKind.MIXED


if __name__ == "__main__":
    pytest.main([__file__])
