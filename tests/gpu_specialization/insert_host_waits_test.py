# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``InsertHostWaits``: no host access conflicts with queued GPU work, and the host waits rarely."""

import random

import pytest

import dace
from dace import dtypes
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.properties import CodeBlock
from dace.sdfg.state import BreakBlock, ConditionalBlock, ContinueBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from tests.gpu_specialization.host_wait_checker import HostWaitChecker
from tests.utils import generated, stream_syncs, stream_waits, wire_gpu_stream

GLOBAL = dace.StorageType.GPU_Global
PINNED = dace.StorageType.CPU_Pinned


def place_waits(sdfg: dace.SDFG) -> int:
    wire_gpu_stream(sdfg)
    sdfg.validate()
    HostWaitChecker(sdfg)
    return len(stream_waits(sdfg))


def program(name: str, host: str = "", pinned: str = "", device: str = "") -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for names, storage in ((host, dace.StorageType.CPU_Heap), (pinned, PINNED), (device, GLOBAL)):
        for array in names:
            sdfg.add_array(array, [8], dace.float64, storage=storage)
    return sdfg


def run(state: dace.SDFGState, schedule: dtypes.ScheduleType, source, target: str) -> dace.nodes.AccessNode:
    entry, exit_node = state.add_map(f"to_{target}", {"i": "0:8"}, schedule=schedule)
    tasklet = state.add_tasklet("add", {"a"}, {"b"}, "b = a + 1")
    source = state.add_access(source) if isinstance(source, str) else source
    written = state.add_access(target)
    state.add_memlet_path(source, entry, tasklet, dst_conn="a", memlet=dace.Memlet(f"{source.data}[i]"))
    state.add_memlet_path(tasklet, exit_node, written, src_conn="b", memlet=dace.Memlet(f"{target}[i]"))
    return written


def kernel(state: dace.SDFGState, source, target: str) -> dace.nodes.AccessNode:
    return run(state, dtypes.ScheduleType.GPU_Device, source, target)


def on_host(state: dace.SDFGState, source, target: str) -> dace.nodes.AccessNode:
    return run(state, dtypes.ScheduleType.Sequential, source, target)


def aware_call(state: dace.SDFGState, source, target: str) -> dace.nodes.AccessNode:
    """A host call with pointers and the stream. The call may access data itself and queue work."""
    code = "o[0] = call(a, __dace_current_stream);"
    call = state.add_tasklet("call", {"a"}, {"o"}, code, language=dtypes.Language.CPP, side_effects=True)
    call.in_connectors["a"] = call.out_connectors["o"] = dace.pointer(dace.float64)
    source = state.add_access(source) if isinstance(source, str) else source
    written = state.add_access(target)
    state.add_edge(source, None, call, "a", dace.Memlet(f"{source.data}[0:8]"))
    state.add_edge(call, "o", written, None, dace.Memlet(f"{target}[0:8]"))
    return written


# Reproducer (never remove): a host call read an array before a queued copy ended (third #2259 review, 1)
@pytest.mark.parametrize("writes", (False, True))
def test_a_host_call_that_takes_the_stream_waits_for_its_operands(writes):
    sdfg = program("aware_call", pinned="PQR")
    first, second = sdfg.add_state("first"), sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge())
    if writes:
        kernel(first, "P", "Q")
        aware_call(second, "R", "P")
    else:
        kernel(first, "Q", "P")
        aware_call(second, "P", "R")
    place_waits(sdfg)
    assert stream_syncs(next(iter(sdfg.successors(first))))


# Reproducer (never remove): the host computed an offset before a queued copy ended (third #2259 review, 2)
@pytest.mark.parametrize("launch", (on_host, kernel))
def test_the_host_waits_for_an_offset(launch):
    sdfg = program("offset", pinned="QR")
    sdfg.add_scalar("offset", dace.int64, storage=PINNED)
    sdfg.add_array("G", [16], dace.float64, storage=GLOBAL if launch is kernel else PINNED)
    first, second = sdfg.add_state("first"), sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge())
    first.add_mapped_tasklet(
        "to_offset",
        {"i": "0:1"},
        {},
        "o = 3",
        {"o": dace.Memlet("offset[0]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    written = launch(second, "G", "R")
    (entry,) = (node for node in second.nodes() if isinstance(node, dace.nodes.MapEntry))
    for edge in (*second.in_edges(entry), *second.out_edges(entry)):
        edge.data.subset.offset(dace.subsets.Range([(-dace.symbolic.symbol("offset"),) * 2 + (1,)]), True)
    assert written.data == "R"
    place_waits(sdfg)
    assert stream_syncs(next(iter(sdfg.successors(first))))


# Reproducer (never remove): the host computed nested SDFG arguments before a kernel ended (#2259 reuse review)
@pytest.mark.parametrize("argument", ("offset", "symbol"))
def test_the_host_waits_for_the_arguments_of_a_nested_sdfg(argument):
    sdfg = program(f"nested_{argument}", host="A")
    sdfg.add_scalar("chosen", dace.int64, storage=PINNED)
    first, second = sdfg.add_state("first"), sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge())
    first.add_mapped_tasklet(
        "choose",
        {"i": "0:1"},
        {},
        "o = 3",
        {"o": dace.Memlet("chosen[0]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    inner = dace.SDFG("inner")
    inner.add_array("a", [8], dace.float64, storage=dace.StorageType.CPU_Heap)
    inner.add_symbol("n", dace.int64)
    body = inner.add_state()
    body.add_edge(body.add_tasklet("set", {}, {"o"}, "o = n"), "o", body.add_write("a"), None, dace.Memlet("a[0]"))
    call = second.add_nested_sdfg(inner, {}, {"a"}, {"n": "chosen" if argument == "symbol" else "3"})
    offset = "chosen" if argument == "offset" else "0"
    second.add_edge(call, "a", second.add_write("A"), None, dace.Memlet(f"A[{offset}]"))
    place_waits(sdfg)
    assert stream_syncs(next(iter(sdfg.successors(first))))


# Reproducer (never remove): the host read the value of a fill before a kernel ended (#2259 review 8, A1)
@pytest.mark.parametrize("implementation", ("CUDA", "Auto"))
def test_the_host_waits_for_the_value_of_a_fill(implementation):
    sdfg = dace.SDFG("fill_value")
    sdfg.add_array("value", [1], dace.float32, storage=PINNED)
    sdfg.add_array("G", [8], dace.float32, storage=GLOBAL)
    first = sdfg.add_state()
    first.add_mapped_tasklet(
        "set_value",
        {"i": "0:1"},
        {},
        "o = 3",
        {"o": dace.Memlet("value[0]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    second = sdfg.add_state_after(first)
    fill = FillLibraryNode("fill")
    fill.implementation = implementation
    second.add_edge(second.add_read("value"), None, fill, fill.VALUE_CONNECTOR_NAME, dace.Memlet("value[0]"))
    second.add_edge(fill, fill.OUTPUT_CONNECTOR_NAME, second.add_write("G"), None, dace.Memlet("G[0:8]"))
    code = program_code(sdfg)
    launch = code.index("__dace_runkernel_set_value")
    assert launch < code.index("StreamSynchronize(", launch) < code.index("_fill_val = ")


# Reproducer (never remove): a copy with the Auto implementation waited twice per iteration (#2259 review 8, A2)
@pytest.mark.parametrize("host", ({"host": "H"}, {"pinned": "H"}))
def test_a_copy_to_the_host_in_a_loop_waits_once_after_the_loop(host):
    sdfg = program("copy_in_loop", **host)
    for array in "AB":
        sdfg.add_array(array, [8], dace.float64, storage=GLOBAL)
    loop = LoopRegion("loop", "t < 100", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    state.add_nedge(kernel(state, "A", "B"), state.add_write("H"), dace.Memlet("B[0:8]"))
    code = program_code(sdfg)
    assert code.count("StreamSynchronize(") == 1
    assert code.index("MemcpyAsync(") < code.index("StreamSynchronize(")


def test_the_host_waits_only_in_the_branch_that_reads():
    sdfg = program("read_sometimes", pinned="PQ", host="H")
    loop = LoopRegion("loop", "t < 100", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    write = loop.add_state(is_start_block=True)
    kernel(write, "P", "Q")
    branch = ConditionalBlock("branch")
    loop.add_node(branch)
    loop.add_edge(write, branch, dace.InterstateEdge())
    sometimes = ControlFlowRegion("sometimes", sdfg=sdfg)
    branch.add_branch(CodeBlock("t % 10 == 0"), sometimes)
    on_host(sometimes.add_state(is_start_block=True), "Q", "H")
    place_waits(sdfg)
    outside = [block for block in loop.nodes() if isinstance(block, dace.SDFGState)]
    assert not any(stream_syncs(state) for state in outside)
    assert any(stream_syncs(state) for state in sometimes.nodes())


def program_code(sdfg: dace.SDFG) -> str:
    frame, _ = generated(sdfg, "new")
    return frame[frame.index("_internal(") : frame.rindex("__dace_init_")]


def test_the_checker_finds_a_missing_wait():
    sdfg = program("missing_wait", pinned="PQR")
    state = sdfg.add_state()
    on_host(state, kernel(state, "P", "Q"), "R")
    assert place_waits(sdfg) == 1
    (wait,) = [sync for state in sdfg.states() for sync in stream_syncs(state)]
    state.remove_node(wait)
    with pytest.raises(AssertionError, match="without a wait"):
        HostWaitChecker(sdfg)


def test_kernels_in_host_maps_wait_once_at_the_end():
    """Three dependent kernels in host maps. The stream orders the kernels."""
    sdfg = program("blocks", device="GHIJ")
    previous = None
    for source, target in ("GH", "HI", "IJ"):
        state = sdfg.add_state(f"to_{target}")
        blocks, blocks_exit = state.add_map("blocks", {"b": "0:4"}, schedule=dtypes.ScheduleType.Sequential)
        entry, exit_node = state.add_map("kernel", {"i": "0:8"}, schedule=dtypes.ScheduleType.GPU_Device)
        tasklet = state.add_tasklet("add", {"a"}, {"b"}, "b = a + 1")
        path = (state.add_read(source), blocks, entry, tasklet)
        state.add_memlet_path(*path, dst_conn="a", memlet=dace.Memlet(f"{source}[i]"))
        path = (tasklet, exit_node, blocks_exit, state.add_write(target))
        state.add_memlet_path(*path, src_conn="b", memlet=dace.Memlet(f"{target}[i]"))
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        previous = state
    assert place_waits(sdfg) == 1
    assert stream_syncs(sdfg.sink_nodes()[0])


@pytest.mark.parametrize("read_on_edge", (True, False))
def test_a_wait_before_two_edges_keeps_their_conditions(read_on_edge):
    """A wait for the conditions precedes both edges. A wait for one target sits on its edge only."""
    sdfg = program("two_edges", host="A", pinned="PQ")
    sdfg.add_symbol("n", dace.int64)
    start, reads, other = sdfg.add_state("start"), sdfg.add_state("reads"), sdfg.add_state("other")
    condition = "P[0] > 0" if read_on_edge else "n > 0"
    sdfg.add_edge(start, reads, dace.InterstateEdge(condition))
    sdfg.add_edge(start, other, dace.InterstateEdge(f"not ({condition})"))
    kernel(start, "Q", "P")
    on_host(reads, "P", "A")
    on_host(other, "A", "A")
    place_waits(sdfg)
    if read_on_edge:
        (wait,) = sdfg.successors(start)
        assert stream_syncs(wait) and not any(edge.data.is_unconditional() for edge in sdfg.out_edges(wait))
    else:
        assert not any(edge.data.is_unconditional() for edge in sdfg.out_edges(start))
        assert other in sdfg.successors(start) and reads not in sdfg.successors(start)


def test_the_host_memory_of_a_state_is_freed_after_the_copy_from_it():
    sdfg = program("freed_after_state", host="A", device="G")
    sdfg.add_transient("staging", [8], dace.float64, storage=PINNED)
    state = sdfg.add_state()
    staging = on_host(state, "A", "staging")
    copy = CopyLibraryNode("upload")
    state.add_edge(staging, None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("staging[0:8]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_access("G"), None, dace.Memlet("G[0:8]"))
    assert place_waits(sdfg) == 1
    assert len(stream_syncs(state)) == 1


@pytest.mark.parametrize("wcr", ("lambda a, b: a + b", None))
def test_a_copy_without_a_node_waits(wcr):
    sdfg = program("reduction_edge", pinned="PQ")
    sdfg.add_array("A", [8], dace.float64 if wcr else dace.float32)
    first, second = sdfg.add_state("first"), sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge())
    kernel(first, "Q", "P")
    second.add_nedge(second.add_access("P"), second.add_access("A"), dace.Memlet("P[0:8]", wcr=wcr))
    place_waits(sdfg)
    assert stream_syncs(next(iter(sdfg.successors(first))))


def test_the_host_waits_for_a_kernel_through_a_view():
    sdfg = program("through_a_view", host="A", pinned="PQ")
    sdfg.add_view("V", [8], dace.float64, storage=PINNED)
    first, second = sdfg.add_state("first"), sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge())
    kernel(first, "Q", "P")
    view = second.add_access("V")
    second.add_edge(second.add_access("P"), None, view, "views", dace.Memlet("P[0:8]"))
    on_host(second, view, "A")
    place_waits(sdfg)
    assert stream_syncs(next(iter(sdfg.successors(first))))


def test_the_next_iteration_of_a_host_map_waits():
    """An iteration copies from pinned memory that the next iteration overwrites."""
    sdfg = program("host_map", device="G")
    sdfg.add_transient("staging", [8], dace.float64, storage=PINNED)
    state = sdfg.add_state()
    scope, scope_exit = state.add_map("blocks", {"b": "0:4"}, schedule=dtypes.ScheduleType.Sequential)
    fill, staging = state.add_tasklet("fill", {}, {"o"}, "o = b"), state.add_access("staging")
    state.add_nedge(scope, fill, dace.Memlet())
    state.add_edge(fill, "o", staging, None, dace.Memlet("staging[0]"))
    copy = CopyLibraryNode("upload")
    state.add_edge(staging, None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("staging[0:8]"))
    state.add_memlet_path(
        copy,
        scope_exit,
        state.add_access("G"),
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.Memlet("G[0:8]"),
    )
    assert place_waits(sdfg) == 1
    (wait,) = stream_syncs(state)
    assert state.entry_node(wait) is scope


def random_region(rng: random.Random, sdfg: dace.SDFG, region: ControlFlowRegion, depth: int, in_loop: bool) -> None:
    """Random blocks: kernels and host maps on ``P``, ``Q``, ``R``, branches, loops, and jumps."""
    previous = None
    for index in range(rng.randint(1, 4)):
        kind = rng.choice(("state", "state", "loop", "branch", "nested")) if depth < 3 else "state"
        label = f"{kind}_{depth}_{index}"
        condition = f"{rng.choice('PQR')}[0] < 3" if rng.random() < 0.4 else "n < 3"
        if kind == "loop":
            counted = condition == "n < 3"
            block = LoopRegion(label, condition, *(("n", "n = 0", "n = n + 1") if counted else ()))
            region.add_node(block, ensure_unique_name=True)
            random_region(rng, sdfg, block, depth + 1, True)
        elif kind == "branch":
            block = ConditionalBlock(label)
            region.add_node(block, ensure_unique_name=True)
            for arm_condition in (CodeBlock(condition), None)[: rng.randint(1, 2)]:
                arm = ControlFlowRegion(f"{label}_arm", sdfg=sdfg)
                block.add_branch(arm_condition, arm)
                random_region(rng, sdfg, arm, depth + 1, in_loop)
                jump = rng.choice((None, None, ReturnBlock) + ((BreakBlock, ContinueBlock) if in_loop else ()))
                if jump is not None:
                    end = jump(f"{label}_jump")
                    (last,) = arm.sink_nodes()
                    arm.add_node(end, ensure_unique_name=True)
                    arm.add_edge(last, end, dace.InterstateEdge())
        else:
            block = region.add_state(label)
            if kind == "nested":
                inner = program(f"inner_{label}", pinned="PQR")
                inner.add_symbol("n", dace.int64)
                random_region(rng, inner, inner, depth + 1, False)
                node = block.add_nested_sdfg(inner, set("PQR"), set("PQR"), {"n": "n"})
                for array in "PQR":
                    memlet = f"{array}[0:8]"
                    block.add_edge(block.add_access(array), None, node, array, dace.Memlet(memlet))
                    block.add_edge(node, array, block.add_access(array), None, dace.Memlet(memlet))
            else:
                last = rng.choice("PQR")
                for _ in range(rng.randint(1, 3)):
                    last = rng.choice((kernel, on_host, aware_call))(block, last, rng.choice("PQR"))
        if previous is not None:
            names = rng.choice(({}, {}, {"n": f"{rng.choice('PQR')}[1]"}))
            region.add_edge(previous, block, dace.InterstateEdge(assignments=names))
        previous = block


# Reproducer (never remove): a hand-written stream wait without a stream hid a missing host wait (#2259 review 9)
def test_a_hand_written_wait_for_no_stream_does_not_count():
    sdfg = program("bare_wait", host="H", pinned="P", device="A")
    first, second, third = (sdfg.add_state(label) for label in ("first", "second", "third"))
    sdfg.add_edge(first, second, dace.InterstateEdge())
    sdfg.add_edge(second, third, dace.InterstateEdge())
    kernel(first, "A", "P")
    second.add_node(Sync("manual", scope=SyncScope.STREAM))
    on_host(third, "P", "H")
    place_waits(sdfg)  # The checker fails if the host reads P too early


@pytest.mark.parametrize("seed", range(40))
def test_random_programs_have_no_conflict(seed):
    sdfg = program(f"random_{seed}", pinned="PQR")
    sdfg.add_symbol("n", dace.int64)
    random_region(random.Random(seed), sdfg, sdfg, 0, False)
    place_waits(sdfg)


if __name__ == "__main__":
    for chosen in ("CUDA", "Auto"):
        test_the_host_waits_for_the_value_of_a_fill(chosen)
    for memory in ({"host": "H"}, {"pinned": "H"}):
        test_a_copy_to_the_host_in_a_loop_waits_once_after_the_loop(memory)
    test_the_host_waits_only_in_the_branch_that_reads()
    for written in (False, True):
        test_a_host_call_that_takes_the_stream_waits_for_its_operands(written)
    for run_offset in (on_host, kernel):
        test_the_host_waits_for_an_offset(run_offset)
    for passed in ("offset", "symbol"):
        test_the_host_waits_for_the_arguments_of_a_nested_sdfg(passed)
    test_the_checker_finds_a_missing_wait()
    test_kernels_in_host_maps_wait_once_at_the_end()
    test_a_wait_before_two_edges_keeps_their_conditions(True)
    test_a_wait_before_two_edges_keeps_their_conditions(False)
    test_the_host_memory_of_a_state_is_freed_after_the_copy_from_it()
    test_a_copy_without_a_node_waits("lambda a, b: a + b")
    test_a_copy_without_a_node_waits(None)
    test_the_host_waits_for_a_kernel_through_a_view()
    test_the_next_iteration_of_a_host_map_waits()
    test_a_hand_written_wait_for_no_stream_does_not_count()
    for number in range(40):
        test_random_programs_have_no_conflict(number)
