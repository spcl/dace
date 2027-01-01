# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
""":class:`InsertKernelBarriers` leaves no race between the threads and adds no extra barrier."""

import random
from collections.abc import Callable

import pytest

import dace
from dace import dtypes, nodes
from dace.libraries.standard.environments.cuda import BlockBarrier
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.gpu_specialization.insert_kernel_barriers import InsertKernelBarriers
from dace.transformation.passes.gpu_strided_maps import LowerStridedGPUMaps
from dace.transformation.passes.lower_persistent_gpu_maps import LowerPersistentGPUMaps
from tests.passes.kernel_race_checker import races

GLOBAL, SHARED = dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared
REGISTER = dtypes.StorageType.Register
THREADS = 4
SUM = "lambda a, b: a + b"
Schedule = dtypes.ScheduleType


def kernel(name: str, build: Callable[[dace.SDFG], None], schedule: Schedule = Schedule.GPU_Device) -> dace.SDFG:
    """Threads run the nested SDFG of ``build`` with global ``A``-``C``, shared ``R``-``T``, and register ``v``."""
    sdfg, inner = dace.SDFG(name), dace.SDFG(f"{name}_body")
    for array in "ABC":
        sdfg.add_array(array, [THREADS], dace.int32, storage=GLOBAL)
        inner.add_array(array, [THREADS], dace.int32, storage=GLOBAL)
    for array in "RST":
        inner.add_transient(array, [THREADS], dace.int32, storage=SHARED)
    inner.add_scalar("v", dace.int32, storage=REGISTER, transient=True)
    build(inner)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"b": "0:2"}, schedule=schedule)
    node = state.add_nested_sdfg(inner, set("ABC"), set("ABC"))
    for array in "ABC":
        whole = f"{array}[0:{THREADS}]"
        state.add_memlet_path(state.add_read(array), entry, node, dst_conn=array, memlet=dace.Memlet(whole))
        state.add_memlet_path(node, exit_node, state.add_write(array), src_conn=array, memlet=dace.Memlet(whole))
    return sdfg


def block_map(state: dace.SDFGState, source: str, target: str, wcr: str | None = None) -> nodes.MapEntry:
    _, entry, _ = state.add_mapped_tasklet(
        f"{source[0]}_to_{target[0]}",
        {"t": f"0:{THREADS}"},
        {"i": dace.Memlet(source)},
        "o = i",
        {"o": dace.Memlet(target, wcr=wcr)},
        schedule=Schedule.GPU_ThreadBlock,
        external_edges=True,
    )
    return entry


def copy(state: dace.SDFGState, source: str, target: str) -> nodes.Tasklet:
    tasklet = state.add_tasklet(
        f"copy_{source}_to_{target}",
        {"i": dace.pointer(dace.int32)},
        {"o": dace.pointer(dace.int32)},
        "copy(i, o);",
        language=dtypes.Language.CPP,
    )
    state.add_edge(state.add_read(source), None, tasklet, "i", dace.Memlet(f"{source}[0:{THREADS}]"))
    state.add_edge(tasklet, "o", state.add_write(target), None, dace.Memlet(f"{target}[0:{THREADS}]"))
    return tasklet


def assign(state: dace.SDFGState, source: str, target: str, **kwargs) -> nodes.Tasklet:
    tasklet = state.add_tasklet("assign", {"i"}, {"o"}, "o = i", **kwargs)
    state.add_edge(state.add_read(source.split("[")[0]), None, tasklet, "i", dace.Memlet(source))
    state.add_edge(tasklet, "o", state.add_write(target.split("[")[0]), None, dace.Memlet(target))
    return tasklet


def barriers(sdfg: dace.SDFG) -> list[SyncScope]:
    return [node.scope for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Sync)]


def synchronize(sdfg: dace.SDFG, races_before: set[str] | None = None) -> list[SyncScope]:
    """Runs the pass, checks that no race remains, and returns the barriers."""
    if races_before is not None:
        assert races(sdfg) == races_before
    InsertKernelBarriers().apply_pass(sdfg, {})
    sdfg.validate()
    assert not races(sdfg)
    return barriers(sdfg)


# Reproducer (never remove): each copy to shared memory got its own barrier
def test_one_barrier_after_several_copies_to_shared_memory():
    def build(inner):
        state = inner.add_state()
        tasklet, entry, _ = state.add_mapped_tasklet(
            "use",
            {"t": f"0:{THREADS}"},
            {f"from_{array}": dace.Memlet(f"{array}[{THREADS - 1} - t]") for array in "RST"},
            "o = from_R + from_S + from_T",
            {"o": dace.Memlet("A[t]")},
            schedule=Schedule.GPU_ThreadBlock,
            external_edges=True,
        )
        for edge in state.in_edges(entry):
            writer = copy(state, "B", edge.data.data)
            (written,) = state.successors(writer)
            state.add_edge(written, None, entry, edge.dst_conn, edge.data)
            state.remove_node(edge.src)

    assert synchronize(kernel("three_copies", build), set("RST")) == [SyncScope.BLOCK]


# Reproducer (never remove): a map read values that other threads of the last map had not written (#2259 review, F8)
def test_a_map_waits_for_the_global_memory_the_map_before_it_writes():
    def build(inner):
        state = inner.add_state()
        write = block_map(state, "A[t]", "B[t]")
        read = block_map(state, f"B[{THREADS - 1} - t]", "C[t]")
        (written,) = state.successors(state.exit_node(write))
        (edge,) = state.in_edges(read)
        state.add_edge(written, None, read, edge.dst_conn, edge.data)
        state.remove_node(edge.src)

    assert synchronize(kernel("global_between_maps", build), {"B"}) == [SyncScope.BLOCK]


# Reproducer (never remove): a thread overwrote a global value before a late thread loaded it (#2259 review)
def test_a_map_waits_before_it_overwrites_what_every_thread_loads():
    def build(inner):
        load = inner.add_state("load", is_start_block=True)
        load.add_nedge(load.add_read("A"), load.add_write("v"), dace.Memlet("A[0]"))
        block_map(inner.add_state_after(load, "overwrite"), "v[0]", "A[t]")

    assert synchronize(kernel("load_then_overwrite", build)) == [SyncScope.BLOCK]


# Reproducer (never remove): threads popped from a queue before other threads had pushed (#2259 review 7)
@pytest.mark.parametrize("schedule, scope", ((Schedule.GPU_Device, "BLOCK"), (Schedule.GPU_Persistent, "GRID")))
@pytest.mark.parametrize("pops_in_a_map", (False, True))
def test_a_pop_waits_for_the_pushes_before_it(pops_in_a_map, schedule, scope):
    def build(inner):
        inner.add_stream("Q", dace.int32, buffer_size=64, storage=GLOBAL, transient=True)
        push = inner.add_state("push", is_start_block=True)
        block_map(push, "A[t]", "Q[0]")
        pop = inner.add_state_after(push, "pop")
        if pops_in_a_map:
            block_map(pop, "Q[0]", "C[t]")
        else:
            drained = dace.Memlet("Q[0]", other_subset=f"0:{THREADS}", dynamic=True)
            pop.add_nedge(pop.add_read("Q"), pop.add_write("C"), drained)

    sdfg = kernel(f"queue_{pops_in_a_map}_{scope}", build, schedule=schedule)
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert [s.name for s in barriers(sdfg)] == [scope]


# Reproducer (never remove): a counted pop ran before the pushes (#2259 review 8, B1)
@pytest.mark.parametrize("schedule, scope", ((Schedule.GPU_Device, "BLOCK"), (Schedule.GPU_Persistent, "GRID")))
def test_a_pop_that_counts_waits_for_the_pushes_before_it(schedule, scope):
    def build(inner):
        inner.add_stream("Q", dace.int32, buffer_size=64, storage=GLOBAL, transient=True)
        inner.add_scalar("count", dace.int32, storage=REGISTER, transient=True)
        push = inner.add_state("push", is_start_block=True)
        block_map(push, "A[t]", "Q[0]")
        pop = inner.add_state_after(push, "pop")
        queue = pop.add_read("Q")
        queue.add_out_connector(dace.data.Stream.NUM_POPPED_CONNECTOR)
        pop.add_nedge(queue, pop.add_write("v"), dace.Memlet("Q[0]", other_subset="0", dynamic=True))
        counted = dace.Memlet("count[0]")
        pop.add_edge(queue, dace.data.Stream.NUM_POPPED_CONNECTOR, pop.add_write("count"), None, counted)

    sdfg = kernel(f"counting_pop_{scope}", build, schedule=schedule)
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert [s.name for s in barriers(sdfg)] == [scope]


# Reproducer (never remove): a thread cleared shared memory that other threads still read (#2259 review 8, B2)
def test_shared_memory_is_cleared_after_the_last_iteration_has_read_it():
    def build(inner):
        loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
        inner.add_node(loop, is_start_block=True)
        state = loop.add_state(is_start_block=True)
        block_map(state, "A[t]", "S[t]", SUM)
        (total,) = (node for node in state.data_nodes() if node.data == "S")
        total.setzero = True
        reader = block_map(state, f"S[{THREADS - 1} - t]", "B[t]", SUM)
        (edge,) = (e for e in state.in_edges(reader) if e.src is not total)
        state.add_edge(total, None, reader, edge.dst_conn, edge.data)
        state.remove_node(edge.src)

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        code = "".join(obj.clean_code for obj in kernel("cleared", build).generate_code() if obj.title == "CUDA")
    before_reset = code[code.index("for (k = 0") : code.index("::Reset(")]
    assert "__syncthreads();" in before_reset


# Reproducer (never remove): the pass refused a kernel with several arrays in dynamic shared memory (#2259 review 8, B3)
@pytest.mark.parametrize("dynamic", (False, True))
def test_arrays_in_dynamic_shared_memory_are_apart(dynamic):
    def writes(state):
        for array in "RST":
            state.sdfg.arrays[array].storage = dtypes.StorageType.GPU_Shared(dynamic=dynamic)
        block_map(state, "A[t]", "R[t]")
        block_map(state, "B[t]", "T[t]")

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        diverging_branch(writes, f"apart_{dynamic}").generate_code()


def test_copies_without_a_use_need_no_barrier():
    def build(inner):
        state = inner.add_state()
        for array in "RST":
            copy(state, "B", array)

    assert synchronize(kernel("unused_copies", build)) == []


# Reproducer (never remove): swapped parameters of a later map hid a read from other threads (#2259 review 9)
@pytest.mark.parametrize("params", (("i", "j"), ("j", "i")))
def test_one_parameter_name_for_two_dimensions_proves_no_thread(params):
    def build(inner):
        inner.add_transient("W", [THREADS, THREADS], dace.int32, storage=SHARED)
        inner.add_transient("X", [THREADS, THREADS], dace.int32, storage=SHARED)
        state = inner.add_state()
        written = state.add_access("W")
        for order, source, target in ((("i", "j"), "A[i]", written), (params, "W[i, j]", state.add_access("X"))):
            ranges = dict.fromkeys(order, f"0:{THREADS}")
            entry, exit_node = state.add_map("block", ranges, schedule=Schedule.GPU_ThreadBlock)
            tasklet = state.add_tasklet("use", {"a"}, {"o"}, "o = a")
            read = written if source.startswith("W") else state.add_read("A")
            state.add_memlet_path(read, entry, tasklet, dst_conn="a", memlet=dace.Memlet(source))
            state.add_memlet_path(tasklet, exit_node, target, src_conn="o", memlet=dace.Memlet(f"{target.data}[i, j]"))

    sdfg = kernel(f"axes_{params[0]}", build)
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert barriers(sdfg) == ([] if params == ("i", "j") else [SyncScope.BLOCK])


@pytest.mark.parametrize("index, count", (("t", 0), (f"{THREADS - 1} - t", 1)))
@pytest.mark.parametrize("array", "SB")
def test_a_map_waits_only_for_elements_of_other_threads(array, index, count):
    def build(inner):
        state = inner.add_state("write", is_start_block=True)
        block_map(state, "A[t]", f"{array}[t]")
        block_map(inner.add_state_after(state, "read"), f"{array}[{index}]", "C[t]")

    assert len(synchronize(kernel(f"two_maps_{array}_{count}", build))) == count


@pytest.mark.parametrize("name, second", (("shifted", (1, 3, 1)), ("shorter", (0, 1, 1)), ("reversed", (3, 0, -1))))
def test_maps_of_different_ranges_do_not_prove_the_same_thread(name, second):
    def build(inner):
        state = inner.add_state("write", is_start_block=True)
        block_map(state, "A[t]", "S[t]")
        entry = block_map(inner.add_state_after(state, "read"), "S[t]", "B[t]")
        entry.map.range = dace.subsets.Range([second])

    sdfg = kernel(f"ranges_{name}", build)
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert barriers(sdfg) == [SyncScope.BLOCK]


# Reproducer (never remove): the next iteration overwrote shared memory before all threads read it (#2259 review, F8)
@pytest.mark.parametrize("loop", ("region", "map"))
def test_the_next_iteration_waits_for_the_readers_of_the_last(loop):
    def fill(state, scope=None):
        write = block_map(state, "A[t]", "S[t]")
        read = block_map(state, f"S[{THREADS - 1} - t]", "B[t]")
        state.add_nedge(state.exit_node(write), read, dace.Memlet())
        return write, read

    def build(inner):
        if loop == "region":
            region = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
            inner.add_node(region, is_start_block=True)
            fill(region.add_state(is_start_block=True))
            return
        state = inner.add_state()
        entry, exit_node = state.add_map("k", {"k": "0:3"}, schedule=Schedule.Sequential)
        for block in fill(state):
            for edge in [e for e in state.in_edges(block) if not e.data.is_empty()]:
                state.add_edge(entry, None, edge.src, None, dace.Memlet())
            for edge in state.out_edges(state.exit_node(block)):
                if not edge.data.is_empty():
                    state.add_edge(edge.dst, None, exit_node, None, dace.Memlet())

    assert synchronize(kernel(f"iterations_{loop}", build), {"S"}) == [SyncScope.BLOCK] * 2


# Reproducer (never remove): a reused buffer waited for the readers of its first use
def test_a_buffer_is_reused_after_its_readers():
    def build(inner):
        state = inner.add_state(is_start_block=True)
        copy(state, "A", "S")
        for index, (source, target) in enumerate((("S", "B"), ("A", "S"), ("S", "C"))):
            state = inner.add_state_after(state, f"copy_{index}")
            copy(state, source, target)

    # The pass does not know how copies split the elements
    sdfg = kernel("reuse", build)
    assert synchronize(sdfg) == [SyncScope.BLOCK] * 3


# Reproducer (never remove): a condition on values of other threads ran without the needed barriers
@pytest.mark.parametrize("shape", ("transition", "branch", "loop"))
def test_conditions_and_the_writes_around_them_wait_for_each_other(shape):
    def build(inner):
        first = inner.add_state("first", is_start_block=True)
        block_map(first, "A[t]", "S[t]")
        if shape == "transition":
            inner.add_symbol("flag", dace.int32)
            last = inner.add_state("last")
            inner.add_edge(first, last, dace.InterstateEdge(assignments={"flag": "S[0]"}))
        elif shape == "branch":
            block = ConditionalBlock("branch")
            inner.add_node(block)
            inner.add_edge(first, block, dace.InterstateEdge())
            arm = ControlFlowRegion("arm", sdfg=inner)
            block.add_branch(CodeBlock("S[0] > 0"), arm)
            last = arm.add_state("last", is_start_block=True)
        else:
            block = LoopRegion("loop", "S[0] > 0")
            inner.add_node(block)
            inner.add_edge(first, block, dace.InterstateEdge())
            last = block.add_state("last", is_start_block=True)
        block_map(last, "B[t]", "S[t]")

    sdfg = kernel(f"condition_{shape}", build)
    assert races(sdfg) == {"S"}
    assert len(synchronize(sdfg)) == (3 if shape == "loop" else 2)


def test_atomic_updates_wait_only_before_a_plain_read():
    def build(inner):
        state = inner.add_state(is_start_block=True)
        block_map(state, "A[t]", "S[0]", wcr=SUM)
        state = inner.add_state_after(state, "more")
        block_map(state, "B[t]", "S[0]", wcr=SUM)
        assign(inner.add_state_after(state, "read"), "S[0]", "v[0]")

    assert synchronize(kernel("atomics", build), {"S"}) == [SyncScope.BLOCK]


@pytest.mark.parametrize("scope, count", ((SyncScope.BLOCK, 1), (SyncScope.GRID, 1), (SyncScope.WARP, 2)))
def test_a_barrier_that_is_there_counts_and_stays(scope, count):
    def build(inner):
        write = inner.add_state(is_start_block=True)
        block_map(write, "A[t]", "S[t]")
        wait = inner.add_state_after(write, "wait")
        wait.add_node(Sync("wait", scope=scope))
        assign(inner.add_state_after(wait, "read"), "S[0]", "v[0]")

    assert len(synchronize(kernel(f"present_{scope.value}", build))) == count


def test_a_barrier_inside_of_a_tasklet_counts():
    def build(inner):
        state = inner.add_state(is_start_block=True)
        block_map(state, "A[t]", "S[t]")
        state = inner.add_state_after(state, "collective")
        collective = state.add_tasklet(
            "collective", {}, {}, "reduce_block();", language=dtypes.Language.CPP, side_effects=True
        )
        collective.environments = {BlockBarrier.full_class_path()}
        assign(inner.add_state_after(state, "read"), "S[0]", "v[0]")

    sdfg = kernel("hidden", build)
    assert InsertKernelBarriers().apply_pass(sdfg, {}) is None


# Reproducer (never remove): threads popped different elements but the pass assumed the same (#2259, consume scopes)
@pytest.mark.parametrize("chunk", ("v", "R"))
def test_only_a_pop_of_the_whole_block_gives_all_threads_the_same_count(chunk):
    """A barrier may sit in a branch on the count only if the block popped together."""

    def build(inner):
        inner.add_stream("queue", dace.int32, buffer_size=64, storage=GLOBAL, transient=True)
        inner.add_scalar("count", dace.int32, storage=REGISTER, transient=True)
        pop = inner.add_state(is_start_block=True)
        queue = pop.add_read("queue")
        queue.add_out_connector(dace.data.Stream.NUM_POPPED_CONNECTOR)
        size = 1 if chunk == "v" else THREADS
        pop.add_nedge(queue, pop.add_write(chunk), dace.Memlet("queue[0]", other_subset=f"0:{size}", dynamic=True))
        pop.add_edge(
            queue, dace.data.Stream.NUM_POPPED_CONNECTOR, pop.add_write("count"), None, dace.Memlet("count[0]")
        )
        block = ConditionalBlock("has_work")
        inner.add_node(block)
        inner.add_edge(pop, block, dace.InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=inner)
        block.add_branch(CodeBlock("count > 0"), arm)
        write = arm.add_state("write", is_start_block=True)
        block_map(write, "A[t]", "S[t]")
        block_map(arm.add_state_after(write, "read"), f"S[{THREADS - 1} - t]", "B[t]")

    sdfg = kernel(f"pop_{chunk}", build)
    if chunk == "v":
        with pytest.raises(ValueError, match="differ in the condition of has_work"):
            InsertKernelBarriers().apply_pass(sdfg, {})
        return
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert barriers(sdfg) == [SyncScope.BLOCK]


# Reproducer (never remove): threads read different values from a shared element that a C++ tasklet wrote
# (#2259, breadth-first search in a persistent kernel)
def test_all_threads_read_the_same_from_an_element_of_shared_memory():
    def build(inner):
        write = inner.add_state(is_start_block=True)
        block_map(write, "A[t]", "S[t]")
        for tasklet in [node for node in write.nodes() if isinstance(node, dace.nodes.Tasklet)]:
            tasklet.code = CodeBlock(tasklet.code.as_string + ";", dtypes.Language.CPP)
        read = inner.add_state_after(write, "read")
        assign(read, "S[0]", "v[0]")
        block = ConditionalBlock("has_work")
        inner.add_node(block)
        inner.add_edge(read, block, dace.InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=inner)
        block.add_branch(CodeBlock("v > 0"), arm)
        again = arm.add_state("again", is_start_block=True)
        block_map(again, "A[t]", "S[t]")
        block_map(arm.add_state_after(again, "use"), f"S[{THREADS - 1} - t]", "B[t]")

    sdfg = kernel("agree", build)
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert barriers(sdfg) == [SyncScope.BLOCK] * 3


def diverging_branch(accesses: Callable[[dace.SDFGState], None], label: str) -> dace.SDFG:
    """Writes ``S``, runs ``accesses`` in thread 0 only, and reads ``S`` again."""

    def build(inner):
        first = inner.add_state(is_start_block=True)
        block_map(first, "A[t]", "S[t]")
        tasklet = first.add_tasklet("number", {}, {"o"}, "o = threadIdx.x;", language=dtypes.Language.CPP)
        first.add_edge(tasklet, "o", first.add_write("v"), None, dace.Memlet("v[0]"))
        block = ConditionalBlock("only_one")
        inner.add_node(block)
        inner.add_edge(first, block, dace.InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=inner)
        block.add_branch(CodeBlock("v == 0"), arm)
        accesses(arm.add_state("masked", is_start_block=True))
        last = inner.add_state("last")
        inner.add_edge(block, last, dace.InterstateEdge())
        block_map(last, f"S[{THREADS - 1} - t]", "B[t]")

    return kernel(f"diverging_{label}", build)


def test_the_barriers_of_a_branch_that_threads_decide_differently_are_around_it():
    sdfg = diverging_branch(lambda state: assign(state, "A[0]", "S[1]"), "around")
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert barriers(sdfg) == [SyncScope.BLOCK] * 2
    arm = next(state for state in sdfg.all_control_flow_blocks(recursive=True) if state.label == "masked")
    assert not any(isinstance(node, Sync) for node in arm.nodes())


def test_a_barrier_that_not_all_threads_reach_is_an_error():
    def accesses(state):
        write = block_map(state, "A[t]", "T[t]")
        read = block_map(state, f"T[{THREADS - 1} - t]", "C[t]")
        state.add_nedge(state.exit_node(write), read, dace.Memlet())

    with pytest.raises(ValueError, match="T_to_C.*differ in the condition of only_one"):
        InsertKernelBarriers().apply_pass(diverging_branch(accesses, "inside"), {})


# Reproducer (never remove): code generation expanded barriers before the pass counted them (#2259)
@pytest.mark.new_gpu_codegen_only
def test_code_generation_keeps_the_barriers_that_the_author_of_a_kernel_placed():
    def accesses(state):
        write = block_map(state, "A[t]", "T[t]")
        read = block_map(state, f"T[{THREADS - 1} - t]", "C[t]")
        wait = Sync("wait", scope=SyncScope.BLOCK)
        state.add_node(wait)
        state.add_nedge(state.exit_node(write), wait, dace.Memlet())
        state.add_nedge(wait, read, dace.Memlet())

    code = "\n".join(obj.clean_code for obj in diverging_branch(accesses, "by_hand").generate_code())
    assert "__syncthreads();" in code


def test_the_blocks_of_a_persistent_kernel_wait_for_each_other_only_for_global_memory():
    def build(inner):
        state = inner.add_state(is_start_block=True)
        block_map(state, "A[t]", "S[t]")
        state = inner.add_state_after(state, "to_global")
        block_map(state, f"S[{THREADS - 1} - t]", "B[t]")
        block_map(inner.add_state_after(state, "from_global"), "B[t]", "C[t]")

    sdfg = kernel("persistent", build, Schedule.GPU_Persistent)
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert sorted(scope.value for scope in barriers(sdfg)) == ["block", "grid"]


@pytest.mark.parametrize("present", (False, True))
def test_the_grid_waits_between_nested_device_maps(present):
    sdfg = dace.SDFG(f"nested_device_{present}")
    for array in "ABC":
        sdfg.add_array(array, [16], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"b": "0:1"}, schedule=Schedule.GPU_Device)
    between = state.add_access("B")
    for source, target in (("A", "B"), ("B", "C")):
        inner, inner_exit = state.add_map(f"to_{target}", {"i": "0:16"}, schedule=Schedule.GPU_Device)
        tasklet = state.add_tasklet("move", {"i_in"}, {"o"}, "o = i_in")
        read = [state.add_read("A"), entry] if source == "A" else [between]
        write = [exit_node, state.add_write("C")] if target == "C" else [between]
        state.add_memlet_path(*read, inner, tasklet, dst_conn="i_in", memlet=dace.Memlet(f"{source}[15 - i]"))
        state.add_memlet_path(tasklet, inner_exit, *write, src_conn="o", memlet=dace.Memlet(f"{target}[i]"))
        if present and target == "B":
            sync = Sync("present", scope=SyncScope.GRID)
            state.add_nedge(between, sync, dace.Memlet())
        elif present:
            state.add_nedge(sync, inner, dace.Memlet())
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert barriers(sdfg) == [SyncScope.GRID]


WARP_MAPS = (
    (64, 64, "w * 32 + 31 - t % 32", "warp"),
    (64, 64, "63 - t", "block"),
    (40, 40, "39 - t", "warp"),  # Only one warp runs the maps
    (40, 64, "39 - t", None),
)


@pytest.mark.parametrize("threads, block_size, index, scope", WARP_MAPS)
def test_a_warp_map_waits_for_its_warp_or_the_block(threads, block_size, index, scope):
    sdfg = dace.SDFG(f"warps_{threads}_{scope}")
    sdfg.add_array("A", [threads], dace.int32, storage=GLOBAL)
    sdfg.add_transient("S", [2, threads], dace.int32, storage=SHARED)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"b": "0:2"}, schedule=Schedule.GPU_Device)
    entry.map.schedule = entry.map.schedule.replace(block_size=(block_size, 1, 1))
    block, block_exit = state.add_map("threads", {"t": f"0:{threads}"}, schedule=Schedule.GPU_ThreadBlock)
    previous = None
    state.add_nedge(entry, block, dace.Memlet())
    row = "w" if scope == "warp" else "0"
    for label, connectors, element in (
        ("write", ((), ("o",)), f"S[{row}, t]"),
        ("read", (("i",), ()), f"S[{row}, {index}]"),
    ):
        warp, warp_exit = state.add_map(label, {"w": f"0:{threads // 32}"}, schedule=Schedule.GPU_Warp)
        tasklet = state.add_tasklet(label, *map(set, connectors), "o = t" if label == "write" else "x = i")
        state.add_nedge(block if previous is None else previous, warp, dace.Memlet())
        if label == "write":
            state.add_nedge(warp, tasklet, dace.Memlet())
            shared = state.add_access("S")
            state.add_memlet_path(tasklet, warp_exit, shared, src_conn="o", memlet=dace.Memlet(element))
        else:
            state.add_memlet_path(shared, warp, tasklet, dst_conn="i", memlet=dace.Memlet(element))
            state.add_nedge(tasklet, warp_exit, dace.Memlet())
        previous = warp_exit
    state.add_nedge(previous, block_exit, dace.Memlet())
    state.add_nedge(block_exit, exit_node, dace.Memlet())
    if scope is None:
        with pytest.raises(ValueError, match="write.*the range of threads"):
            InsertKernelBarriers().apply_pass(sdfg, {})
        return
    assert races(sdfg, threads=threads, seeds=1) == {"S"}
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert [s.value for s in barriers(sdfg)] == [scope]
    assert not races(sdfg, threads=threads, seeds=1)


class RandomBody:
    """A random kernel body without barriers. No part has a race of its own."""

    def __init__(self, seed: int):
        self.random = random.Random(seed)
        self.sdfg = kernel(f"random_{seed}", lambda inner: self.region(inner, 2))

    def unit(self, state: dace.SDFGState) -> tuple[nodes.Node, nodes.Node]:
        choose = self.random.choice
        source, target = self.random.sample("ABCRST", 2)
        kind = choose(("map", "map", "map", "update", "copy", "load", "single"))
        if kind in ("map", "update"):
            index, other = choose(("t", f"{THREADS - 1} - t")), choose(("t", f"{THREADS - 1} - t"))
            update = kind == "update"
            entry = block_map(
                state, f"{source}[{index}]", f"{target}[{0 if update else other}]", SUM if update else None
            )
            return entry, state.exit_node(entry)
        if kind == "copy":
            node = copy(state, source, target)
        elif kind == "load":
            node = assign(state, f"{source}[{choose(range(THREADS))}]", "v[0]")
        else:
            thread = {"gpu_thread": choose(range(THREADS))}
            node = assign(state, "v[0]", f"{target}[{choose(range(THREADS))}]", location=thread)
        return node, node

    def state(self, region) -> dace.SDFGState:
        state = region.add_state()
        last = None
        for _ in range(self.random.randint(1, 4)):
            first, end = self.unit(state)
            if last is not None:
                state.add_nedge(last, first, dace.Memlet())
            last = end
        return state

    def region(self, region, depth: int) -> None:
        sdfg = region.sdfg if region.sdfg is not None else region
        previous = None
        for index in range(self.random.randint(1, 4)):
            kind = self.random.choice(("state", "state", "loop", "branch")) if depth else "state"
            if kind == "state":
                block = self.state(region)
            elif kind == "loop":
                name = f"k{len(sdfg.symbols)}_{depth}{index}"
                block = LoopRegion(f"loop_{name}", f"{name} < 2", name, f"{name} = 0", f"{name} = {name} + 1")
                region.add_node(block, ensure_unique_name=True)
                self.region(block, depth - 1)
            else:
                block = ConditionalBlock("branch")
                region.add_node(block, ensure_unique_name=True)
                for condition in (f"{self.random.choice('ABCRST')}[0] > 0", None)[: self.random.randint(1, 2)]:
                    arm = ControlFlowRegion("arm", sdfg=sdfg)
                    block.add_branch(CodeBlock(condition) if condition else None, arm)
                    self.region(arm, depth - 1)
            if previous is None:
                region.start_block = region.node_id(block)
            else:
                region.add_edge(previous, block, dace.InterstateEdge())
            previous = block


@pytest.mark.parametrize("seed", range(60))
def test_random_kernels_have_no_race(seed):
    sdfg = RandomBody(seed).sdfg
    synchronize(sdfg)
    assert InsertKernelBarriers().apply_pass(sdfg, {}) is None, "the barriers that are there must be enough"


# Reproducer (never remove): the grid hung in a branch that only some blocks take (#2259 review 5, 1)
def test_blocks_do_not_agree_on_their_shared_memory():
    def build(inner):
        write = inner.add_state(is_start_block=True)
        block_map(write, "A[t]", "S[t]")
        block = ConditionalBlock("has_work")
        inner.add_node(block)
        inner.add_edge(write, block, dace.InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=inner)
        block.add_branch(CodeBlock("S[0] > 0"), arm)
        state = arm.add_state("write", is_start_block=True)
        block_map(state, "S[t]", "B[t]")
        block_map(arm.add_state_after(state, "read"), f"B[{THREADS - 1} - t]", "C[t]")

    with pytest.raises(ValueError, match="needs a barrier of the grid.*differ in the condition of has_work"):
        InsertKernelBarriers().apply_pass(kernel("disagree", build, Schedule.GPU_Persistent), {})


# Reproducer (never remove): a nested SDFG whose threads take different transitions was refused (#2259 review 11)
def test_a_barrier_goes_before_a_nested_sdfg_whose_threads_part_ways():
    def build(inner: dace.SDFG) -> None:
        inner.add_symbol("d", dace.int32)
        write = inner.add_state(is_start_block=True)
        block_map(write, "A[t]", "S[t]")
        assign(write, "A[0]", "v[0]", location={"gpu_thread": 0})
        child = dace.SDFG("child")
        child.add_array("S", [THREADS], dace.int32, storage=SHARED)
        child.add_array("C", [THREADS], dace.int32, storage=GLOBAL)
        child.add_symbol("d", dace.int32)
        first, read = child.add_state(is_start_block=True), child.add_state()
        assign(read, "S[3]", "C[0]")
        child.add_edge(first, read, dace.InterstateEdge("d < 2"))
        state = inner.add_state_after(write)
        inner.out_edges(write)[0].data.assignments = {"d": "v"}
        call = state.add_nested_sdfg(child, {"S"}, {"C"}, {"d": "d"})
        state.add_edge(state.add_read("S"), None, call, "S", dace.Memlet(f"S[0:{THREADS}]"))
        state.add_edge(call, "C", state.add_write("C"), None, dace.Memlet(f"C[0:{THREADS}]"))

    sdfg = kernel("parting_nested_sdfg", build)
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert barriers(sdfg) == [SyncScope.BLOCK]


def two_maps_per_device_iteration(name: str, schedule: Schedule, persistent: bool) -> dace.SDFG:
    """A device map whose iterations each run two thread-block maps. The second reads what other threads wrote."""
    sdfg = dace.SDFG(name)
    for array in "ABC":
        sdfg.add_array(array, [8, THREADS], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    entries, exits = [], []
    if persistent:
        entry, exit_node = state.add_map("kernel", {"b": "0:1"}, schedule=Schedule.GPU_Persistent)
        entries, exits = [entry], [exit_node]
    entry, exit_node = state.add_map("device", {"i": "0:8"}, schedule=schedule)
    entries, exits = [*entries, entry], [exit_node, *exits]
    between = state.add_access("B")
    for source, element, target in (("A", "t", "B"), ("B", f"{THREADS - 1} - t", "C")):
        block, block_exit = state.add_map(f"to_{target}", {"t": f"0:{THREADS}"}, schedule=Schedule.GPU_ThreadBlock)
        tasklet = state.add_tasklet("move", {"i_in"}, {"o"}, "o = i_in")
        read = [state.add_read("A"), *entries] if source == "A" else [between]
        write = [*exits, state.add_write("C")] if target == "C" else [between]
        state.add_memlet_path(*read, block, tasklet, dst_conn="i_in", memlet=dace.Memlet(f"{source}[i, {element}]"))
        state.add_memlet_path(tasklet, block_exit, *write, src_conn="o", memlet=dace.Memlet(f"{target}[i, t]"))
    return sdfg


# Reproducer (never remove): the blocks of a grid-strided or persistent kernel got no barrier (#2259 review 12)
@pytest.mark.parametrize("persistent", (False, True))
def test_a_block_waits_between_the_thread_block_maps_of_a_grid_stride_loop(persistent):
    schedule = Schedule.GPU_Device if persistent else Schedule.GPU_Device(grid_strided=True)
    sdfg = two_maps_per_device_iteration(f"grid_stride_{persistent}", schedule, persistent)
    if not persistent:
        LowerStridedGPUMaps().apply_pass(sdfg, {})  # Wraps the device map in a persistent kernel
    LowerPersistentGPUMaps().apply_pass(sdfg, {})
    InsertKernelBarriers().apply_pass(sdfg, {})
    sdfg.validate()
    second, state = next(
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.label == "to_C"
    )
    assert [n.scope for n in state.predecessors(second) if isinstance(n, Sync)] == [SyncScope.BLOCK]
    assert SyncScope.GRID not in barriers(sdfg)


# Reproducer (never remove): an access through a Reference with default storage got no barrier (#2259 review 12)
@pytest.mark.parametrize("target", "SC")
def test_a_map_waits_for_what_the_map_before_it_writes_through_a_reference(target):
    def build(inner):
        inner.add_reference("r", [THREADS], dace.int32)
        point = inner.add_state("point", is_start_block=True)
        whole = dace.Memlet(f"{target}[0:{THREADS}]")
        point.add_edge(point.add_access(target), None, point.add_access("r"), "set", whole)
        write = inner.add_state_after(point, "write")
        block_map(write, "A[t]", "r[t]")
        block_map(inner.add_state_after(write, "read"), f"{target}[{THREADS - 1} - t]", "B[t]")

    sdfg = kernel(f"reference_to_{target}", build)
    InsertKernelBarriers().apply_pass(sdfg, {})
    assert barriers(sdfg) == [SyncScope.BLOCK]


if __name__ == "__main__":
    for is_persistent in (False, True):
        test_a_block_waits_between_the_thread_block_maps_of_a_grid_stride_loop(is_persistent)
    for referenced in "SC":
        test_a_map_waits_for_what_the_map_before_it_writes_through_a_reference(referenced)
    test_a_barrier_goes_before_a_nested_sdfg_whose_threads_part_ways()
    test_a_pop_that_counts_waits_for_the_pushes_before_it(Schedule.GPU_Device, "BLOCK")
    test_a_pop_that_counts_waits_for_the_pushes_before_it(Schedule.GPU_Persistent, "GRID")
    test_shared_memory_is_cleared_after_the_last_iteration_has_read_it()
    for is_dynamic in (False, True):
        test_arrays_in_dynamic_shared_memory_are_apart(is_dynamic)
    for in_a_map in (False, True):
        test_a_pop_waits_for_the_pushes_before_it(in_a_map, Schedule.GPU_Device, "BLOCK")
        test_a_pop_waits_for_the_pushes_before_it(in_a_map, Schedule.GPU_Persistent, "GRID")
    test_blocks_do_not_agree_on_their_shared_memory()
    test_one_barrier_after_several_copies_to_shared_memory()
    test_a_map_waits_for_the_global_memory_the_map_before_it_writes()
    test_a_map_waits_before_it_overwrites_what_every_thread_loads()
    test_copies_without_a_use_need_no_barrier()
    test_all_threads_read_the_same_from_an_element_of_shared_memory()
    for order in (("i", "j"), ("j", "i")):
        test_one_parameter_name_for_two_dimensions_proves_no_thread(order)
    for memory in "SB":
        test_a_map_waits_only_for_elements_of_other_threads(memory, "t", 0)
        test_a_map_waits_only_for_elements_of_other_threads(memory, f"{THREADS - 1} - t", 1)
    for other_range in (("shifted", (1, 3, 1)), ("shorter", (0, 1, 1)), ("reversed", (3, 0, -1))):
        test_maps_of_different_ranges_do_not_prove_the_same_thread(*other_range)
    for repetition in ("region", "map"):
        test_the_next_iteration_waits_for_the_readers_of_the_last(repetition)
    test_a_buffer_is_reused_after_its_readers()
    for form in ("transition", "branch", "loop"):
        test_conditions_and_the_writes_around_them_wait_for_each_other(form)
    test_atomic_updates_wait_only_before_a_plain_read()
    for barrier, number in ((SyncScope.BLOCK, 1), (SyncScope.GRID, 1), (SyncScope.WARP, 2)):
        test_a_barrier_that_is_there_counts_and_stays(barrier, number)
    test_a_barrier_inside_of_a_tasklet_counts()
    for popped in "vR":
        test_only_a_pop_of_the_whole_block_gives_all_threads_the_same_count(popped)
    test_the_barriers_of_a_branch_that_threads_decide_differently_are_around_it()
    test_a_barrier_that_not_all_threads_reach_is_an_error()
    test_code_generation_keeps_the_barriers_that_the_author_of_a_kernel_placed()
    test_the_blocks_of_a_persistent_kernel_wait_for_each_other_only_for_global_memory()
    for is_there in (False, True):
        test_the_grid_waits_between_nested_device_maps(is_there)
    for example in WARP_MAPS:
        test_a_warp_map_waits_for_its_warp_or_the_block(*example)
    for number in range(60):
        test_random_kernels_have_no_race(number)
