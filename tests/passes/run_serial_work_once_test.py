# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``RunSerialWorkOnce``: which parts of a persistent kernel one thread runs, and which streams start empty."""

from collections.abc import Callable

import pytest

import dace
from dace import dtypes
from dace.transformation.passes.gpu_specialization.run_serial_work_once import RunSerialWorkOnce

GLOBAL = dtypes.StorageType.GPU_Global
SHARED = dtypes.StorageType.GPU_Shared
THREADS = 32


def persistent_kernel(name: str, build: Callable[[dace.SDFG], None]) -> dace.SDFG:
    """A persistent kernel around a nested SDFG with the global arrays ``A`` and ``count``, which ``build`` fills."""
    sdfg, body = dace.SDFG(name), dace.SDFG("body")
    for owner in (sdfg, body):
        owner.add_array("A", [THREADS], dace.int32, storage=GLOBAL)
        owner.add_array("count", [1], dace.int32, storage=GLOBAL)
    build(body)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"block": "0:4"}, schedule=dtypes.ScheduleType.GPU_Persistent)
    call = state.add_nested_sdfg(body, {"A", "count"}, {"A", "count"})
    for array, size in (("A", THREADS), ("count", 1)):
        whole = f"{array}[0:{size}]"
        state.add_memlet_path(state.add_read(array), entry, call, dst_conn=array, memlet=dace.Memlet(whole))
        state.add_memlet_path(call, exit_node, state.add_write(array), src_conn=array, memlet=dace.Memlet(whole))
    return sdfg


def threads_map(state: dace.SDFGState, size: int, code: str, inputs: dict, output: str) -> None:
    state.add_mapped_tasklet(
        f"over_{size}",
        {"t": f"0:{size}"},
        {name: dace.Memlet(memlet) for name, memlet in inputs.items()},
        code,
        {"o": dace.Memlet(output)},
        schedule=dtypes.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
        input_nodes={node.data: node for node in state.data_nodes()},
    )


def increase(state: dace.SDFGState) -> None:
    tasklet = state.add_tasklet("increase", {"i"}, {"o"}, "o = i + 1")
    state.add_edge(state.add_read("count"), None, tasklet, "i", dace.Memlet("count[0]"))
    state.add_edge(tasklet, "o", state.add_write("count"), None, dace.Memlet("count[0]"))


def runs_once(sdfg: dace.SDFG, label: str) -> bool:
    """Whether one thread runs the tasklet ``label``: a map of one iteration surrounds it or its nested SDFG."""
    (state, node) = next((s, n) for n, s in sdfg.all_nodes_recursive() if n.label == label)
    while node is not None:
        scope = state.entry_node(node)
        if scope is not None and scope.map.params == ["__dace_once"]:
            return True
        node, state = scope or state.sdfg.parent_nsdfg_node, state if scope is not None else state.sdfg.parent
    return False


# Reproducer (never remove): every thread increased a counter that a map of the same state reads (#2259 review 5, 8)
def test_a_tasklet_beside_a_map_of_its_state_runs_once():
    def build(body):
        state = body.add_state()
        increase(state)
        entry, exit_node = state.add_map("use", {"t": f"0:{THREADS}"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
        use = state.add_tasklet("use", {"i"}, {"o"}, "o = i")
        written = next(node for node in state.data_nodes() if state.in_degree(node) == 1)
        state.add_memlet_path(written, entry, use, dst_conn="i", memlet=dace.Memlet("count[0]"))
        state.add_memlet_path(use, exit_node, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[t]"))

    sdfg = persistent_kernel("beside_a_map", build)
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert runs_once(sdfg, "increase") and not runs_once(sdfg, "use")


# Reproducer (never remove): every thread ran a sequential map in a nested SDFG (#2259 review 7, 2)
@pytest.mark.parametrize("implementation, guard", (("old", "blockIdx.x == 0"), ("new", "__dace_blk == 0")))
def test_a_nested_sequential_map_runs_once(implementation: str, guard: str):
    def build(body):
        inner = dace.SDFG("inner")
        inner.add_array("A", [THREADS], dace.int32, storage=GLOBAL)
        inner.add_state().add_mapped_tasklet(
            "increase_all",
            {"k": f"0:{THREADS}"},
            {"i": dace.Memlet("A[k]")},
            "o = i + 1",
            {"o": dace.Memlet("A[k]")},
            schedule=dtypes.ScheduleType.Sequential,
            external_edges=True,
        )
        state = body.add_state()
        call = state.add_nested_sdfg(inner, {"A"}, {"A"})
        state.add_edge(state.add_read("A"), None, call, "A", dace.Memlet(f"A[0:{THREADS}]"))
        state.add_edge(call, "A", state.add_write("A"), None, dace.Memlet(f"A[0:{THREADS}]"))

    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        objects = persistent_kernel("nested_sequential_map", build).generate_code()
    assert guard in next(obj.clean_code for obj in objects if obj.language == "cu")


# Reproducer (never remove): a serial part fixed the block size of a kernel whose maps have several (#2259 review 5, 9)
def test_the_maps_of_a_kernel_still_decide_its_block_size():
    def build(body):
        first = body.add_state(is_start_block=True)
        threads_map(first, THREADS, "o = 1", {}, "A[t]")
        second = body.add_state_after(first)
        increase(second)
        threads_map(body.add_state_after(second), THREADS // 2, "o = 2", {}, "A[t]")

    sdfg = persistent_kernel("two_sizes", build)
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) == 1
    (kernel,) = (n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and n.label == "kernel")
    assert kernel.map.schedule.block_size is None


# Reproducer (never remove): the elements that a state pushed were lost before the state that takes them (#2259 review 5, 7)
def test_a_stream_keeps_the_elements_of_an_earlier_state():
    def build(body):
        body.add_stream("queue", dace.int32, buffer_size=64, storage=GLOBAL, transient=True)
        body.add_transient("chunk", [THREADS], dace.int32, storage=SHARED)
        seed = body.add_state("seed", is_start_block=True)
        threads_map(seed, THREADS, "o = t", {}, "queue[0]")
        take = body.add_state_after(seed, "take")
        chunk = dace.Memlet("queue[0]", other_subset=f"0:{THREADS}", dynamic=True)
        take.add_nedge(take.add_read("queue"), take.add_write("chunk"), chunk)

    sdfg = persistent_kernel("seeded", build)
    RunSerialWorkOnce().apply_pass(sdfg, {})
    labels = [s.label for nested in sdfg.all_sdfgs_recursive() for s in nested.states() if "reset" in s.label]
    assert labels == ["reset_streams_of_seed"]


def copy_state(body: dace.SDFG, before: dace.SDFGState | None, source: str, target: str) -> dace.SDFGState:
    state = body.add_state(is_start_block=True) if before is None else body.add_state_after(before)
    copied = dace.Memlet(f"{source}[0:{THREADS}] -> [0:{THREADS}]")
    state.add_nedge(state.add_read(source), state.add_write(target), copied)
    return state


def reverse_through_shared_memory(body: dace.SDFG) -> None:
    body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
    load = copy_state(body, None, "A", "S")
    threads_map(body.add_state_after(load), THREADS, "o = i", {"i": f"S[{THREADS - 1} - t]"}, "A[t]")


# Reproducer (never remove): one thread ran a copy with a barrier in it, which the others then missed (#2259 review 5, 5).
# Then one thread ran a copy of which each thread does a part (merge of #2870)
def test_a_copy_to_shared_memory_in_a_persistent_kernel_runs_in_all_threads():
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        objects = persistent_kernel("copy_in", reverse_through_shared_memory).generate_code()
    code = next(obj.clean_code for obj in objects if obj.language == "cu")
    assert "GlobalToShared1D<" in code and "__dace_once" not in code and "__syncthreads" not in code
    # The other blocks still read ``A``, so the barrier behind the copy is one of the grid
    assert "this_grid().sync();" in code


def fill_through_shared_memory(body: dace.SDFG) -> None:
    body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
    fill = body.add_state(is_start_block=True)
    threads_map(fill, THREADS, f"o = {THREADS - 1} - t", {}, "S[t]")
    copy_state(body, fill, "S", "A")


# Reproducer (never remove): the copy moved one element, because one thread ran its part (merge of #2870)
@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ("old", "new"))
@pytest.mark.parametrize("build", (reverse_through_shared_memory, fill_through_shared_memory))
def test_a_copy_of_shared_memory_in_a_persistent_kernel_is_complete(build, implementation):
    import cupy as cp  # Only GPU tests use CuPy

    A = cp.arange(THREADS, dtype=cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        persistent_kernel(f"{build.__name__}_{implementation}", build)(A=A, count=cp.zeros(1, dtype=cp.int32))
    assert A.get().tolist() == list(range(THREADS))[::-1]


# Reproducer (never remove): the copy out of shared memory left the threads of all but one element out (merge of #2870)
@pytest.mark.parametrize("implementation, guard", (("old", "if (blockIdx.x == 0) {"), ("new", "__dace_blk == 0")))
def test_a_copy_out_of_shared_memory_runs_in_all_threads_of_one_block(implementation, guard):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        objects = persistent_kernel("copy_out", fill_through_shared_memory).generate_code()
    code = next(obj.clean_code for obj in objects if obj.language == "cu")
    assert "SharedToGlobal1D<" in code and "__dace_once" not in code and guard in code


def test_serial_code_behind_a_shared_copy_runs_once_or_is_refused():
    def build(body):
        body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
        state = copy_state(body, None, "A", "S")
        tasklet = state.add_tasklet("first", {"i"}, {"o"}, "o = i")
        (shared,) = (node for node in state.data_nodes() if node.data == "S")
        state.add_edge(shared, None, tasklet, "i", dace.Memlet("S[0]"))
        state.add_edge(tasklet, "o", state.add_write("count"), None, dace.Memlet("count[0]"))

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="old"):
        with pytest.raises(NotImplementedError, match="states of their own"):
            persistent_kernel("mixed", build).generate_code()
    sdfg = persistent_kernel("mixed", build)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        code = next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")
    assert code.count("int __dace_once =") == 1 and code.index("GlobalToShared1D<") >= 0


def update_through(storage: dtypes.StorageType, size: int = 1, read_again: bool = False) -> Callable[[dace.SDFG], None]:
    """Adds ``A[0]`` to ``count`` through memory of ``storage``, which a map reads as well with ``read_again``."""

    def build(body: dace.SDFG) -> None:
        body.add_transient("between", [size], dace.int32, storage=storage)
        state = body.add_state(is_start_block=True)
        load, add = (state.add_tasklet(name, {"i"}, {"o"}, "o = i") for name in ("load", "add"))
        between = state.add_access("between")
        state.add_edge(state.add_read("A"), None, load, "i", dace.Memlet("A[0]"))
        state.add_edge(load, "o", between, None, dace.Memlet("between[0]"))
        state.add_edge(between, None, add, "i", dace.Memlet("between[0]"))
        state.add_edge(add, "o", state.add_write("count"), None, dace.Memlet("count[0]", wcr="lambda a, b: a + b"))
        if read_again:
            threads_map(body.add_state_after(state), THREADS, "o = i", {"i": "between[0]"}, "A[t]")

    return build


# Reproducer (never remove): each thread, or one of each block, added to the global memory (#2259 review 7)
@pytest.mark.parametrize("storage", (dtypes.StorageType.Register, SHARED))
def test_an_update_through_memory_of_its_own_runs_once(storage):
    sdfg = persistent_kernel("update", update_through(storage))
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) == 1
    assert runs_once(sdfg, "add")
    assert any("__dace_blk == 0" in str(c) for r in sdfg.all_control_flow_regions(recursive=True) for c in guards(r))


@pytest.mark.parametrize("storage", (dtypes.StorageType.Register, SHARED))
def test_an_update_beside_a_value_that_other_threads_need_is_refused(storage):
    with pytest.raises(NotImplementedError, match="states of their own"):
        RunSerialWorkOnce().apply_pass(persistent_kernel("both", update_through(storage, read_again=True)), {})


# Reproducer (never remove): one thread of the grid wrote an array of which each thread or block has its own (#2259 review 7)
@pytest.mark.parametrize("size, is_guarded", ((4, False), (64, True)))
def test_an_array_of_the_kernel_is_written_for_each_thread_or_block(size, is_guarded):
    def build(body):
        body.add_transient("own", [size], dace.int32, storage=GLOBAL)
        state = body.add_state(is_start_block=True)
        load = state.add_tasklet("load", {"i"}, {"o"}, "o = i")
        state.add_edge(state.add_read("A"), None, load, "i", dace.Memlet("A[0]"))
        state.add_edge(load, "o", state.add_write("own"), None, dace.Memlet("own[0]"))
        threads_map(body.add_state_after(state), THREADS, "o = i", {"i": "own[0]"}, "A[t]")

    sdfg = persistent_kernel("own_array", build)
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) == (1 if is_guarded else None)
    assert runs_once(sdfg, "load") == is_guarded
    assert not any("__dace_blk" in str(c) for r in sdfg.all_control_flow_regions(recursive=True) for c in guards(r))


# Reproducer (never remove): every thread of the grid ran an update without a tasklet beside a map (#2259 review 7)
def test_an_update_without_a_tasklet_beside_a_map_runs_once():
    sdfg = persistent_kernel("update_beside_map", update_beside_map)
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) == 1
    assert runs_once(sdfg, "update_count")


def update_beside_map(body: dace.SDFG) -> None:
    """Sets ``A[t] = t + 5`` and adds ``A[0]`` to ``count``, in one state."""
    state = body.add_state()
    threads_map(state, THREADS, "o = t + 5", {}, "A[t]")
    (filled,) = state.data_nodes()
    update = dace.Memlet("count[0]", other_subset="0", wcr="lambda a, b: a + b")
    state.add_nedge(filled, state.add_write("count"), update)


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
@pytest.mark.parametrize(
    "build, expected",
    (
        (update_through(dtypes.StorageType.Register), 7),
        (update_through(SHARED), 7),
        (update_beside_map, 5),
    ),
)
def test_an_update_of_global_memory_happens_once(build, expected):
    import cupy as cp  # Only GPU tests use CuPy

    A, count = cp.full(THREADS, 7, dtype=cp.int32), cp.zeros(1, dtype=cp.int32)
    persistent_kernel("update_once", build)(A=A, count=count)
    assert count.get()[0] == expected


# Reproducer (never remove): guarding a pop took the queue away from its count, and the pass crashed (#2259 review 8, B4)
def test_a_counted_pop_into_shared_memory_is_refused():
    def build(body):
        body.add_stream("queue", dace.int32, buffer_size=64, storage=GLOBAL, transient=True)
        body.add_transient("chunk", [THREADS], dace.int32, storage=SHARED)
        body.add_scalar("popped", dace.int32, storage=dtypes.StorageType.Register, transient=True)
        push = body.add_state(is_start_block=True)
        threads_map(push, THREADS, "o = t", {}, "queue[0]")
        take = body.add_state_after(push)
        queue, count = take.add_read("queue"), dace.data.Stream.NUM_POPPED_CONNECTOR
        queue.add_out_connector(count)
        chunk = dace.Memlet("queue[0]", other_subset=f"0:{THREADS}", dynamic=True)
        take.add_nedge(queue, take.add_write("chunk"), chunk)
        take.add_edge(queue, count, take.add_write("popped"), None, dace.Memlet("popped[0]"))

    with pytest.raises(NotImplementedError, match="counts what it pops"):
        RunSerialWorkOnce().apply_pass(persistent_kernel("counted", build), {})


def guards(region) -> list:
    """The conditions of ``region``, if it is a branch."""
    is_branch = isinstance(region, dace.sdfg.state.ConditionalBlock)
    return [condition.as_string for condition, _ in region.branches if condition is not None] if is_branch else []


if __name__ == "__main__":
    test_a_counted_pop_into_shared_memory_is_refused()
    for memory in (dtypes.StorageType.Register, SHARED):
        test_an_update_through_memory_of_its_own_runs_once(memory)
        test_an_update_beside_a_value_that_other_threads_need_is_refused(memory)
        test_an_update_of_global_memory_happens_once(update_through(memory), 7)
    test_an_update_of_global_memory_happens_once(update_beside_map, 5)
    test_an_array_of_the_kernel_is_written_for_each_thread_or_block(4, False)
    test_an_array_of_the_kernel_is_written_for_each_thread_or_block(64, True)
    test_an_update_without_a_tasklet_beside_a_map_runs_once()
    test_a_tasklet_beside_a_map_of_its_state_runs_once()
    test_a_nested_sequential_map_runs_once("old", "blockIdx.x == 0")
    test_a_nested_sequential_map_runs_once("new", "__dace_blk == 0")
    test_the_maps_of_a_kernel_still_decide_its_block_size()
    test_a_stream_keeps_the_elements_of_an_earlier_state()
    test_a_copy_to_shared_memory_in_a_persistent_kernel_runs_in_all_threads()
    for generator in ("old", "new"):
        test_a_copy_of_shared_memory_in_a_persistent_kernel_is_complete(reverse_through_shared_memory, generator)
        test_a_copy_of_shared_memory_in_a_persistent_kernel_is_complete(fill_through_shared_memory, generator)
    test_a_copy_out_of_shared_memory_runs_in_all_threads_of_one_block("old", "if (blockIdx.x == 0) {")
    test_a_copy_out_of_shared_memory_runs_in_all_threads_of_one_block("new", "__dace_blk == 0")
    test_serial_code_behind_a_shared_copy_runs_once_or_is_refused()
