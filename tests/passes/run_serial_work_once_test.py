# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``RunSerialWorkOnce``: which parts of a persistent kernel one thread runs, and which queues start empty."""

from collections.abc import Callable

import pytest

import dace
from dace import dtypes
from dace.transformation.passes.gpu_specialization.run_serial_work_once import RunSerialWorkOnce
from dace.transformation.passes.lower_persistent_gpu_maps import LowerPersistentGPUMaps
from tests.utils import generated

GLOBAL = dtypes.StorageType.GPU_Global
SHARED = dtypes.StorageType.GPU_Shared
THREADS = 32


def persistent_kernel(name: str, build: Callable[[dace.SDFG], None]) -> dace.SDFG:
    """A persistent kernel around a nested SDFG with global ``A`` and ``count``, which ``build`` fills."""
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
    (state, node) = next((s, n) for n, s in sdfg.all_nodes_recursive() if n.label == label)
    while node is not None:
        scope = state.entry_node(node)
        if scope is not None and scope.map.params == ["__dace_once"]:
            return True
        node, state = scope or state.sdfg.parent_nsdfg_node, state if scope is not None else state.sdfg.parent
    return False


# Reproducer (never remove): each thread increased a counter that a map reads (#2259 review 5, 8)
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


# Reproducer (never remove): each thread ran a sequential map in a nested SDFG (#2259 review 7, 2)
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

    assert guard in generated(persistent_kernel("nested_sequential_map", build), implementation)[1]


# Reproducer (never remove): a serial part fixed the block size of a kernel with several maps (#2259 review 5, 9)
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


def push(body: dace.SDFG, before=None, collect: bool = False) -> dace.SDFGState:
    """Each thread pushes its number, and ``collect`` moves the queue into ``A``."""
    state = body.add_state(is_start_block=True) if before is None else body.add_state_after(before)
    threads_map(state, THREADS, "o = t", {}, "queue[0]")
    if collect:
        queue = next(node for node in state.data_nodes() if node.data == "queue")
        state.add_nedge(queue, state.add_write("A"), dace.Memlet(f"A[0:{THREADS}]", dynamic=True))
    return state


def pop_into(body: dace.SDFG, before: dace.SDFGState, target: str) -> None:
    state = body.add_state_after(before)
    chunk = dace.Memlet("queue[0]", other_subset=f"0:{THREADS}", dynamic=True)
    state.add_nedge(state.add_read("queue"), state.add_write(target), chunk)


def add_queue(body: dace.SDFG) -> None:
    body.add_stream("queue", dace.int32, buffer_size=2**16, storage=GLOBAL, transient=True)


def push_twice(body: dace.SDFG) -> None:
    add_queue(body)
    pop_into(body, push(body, push(body)), "A")


def push_and_collect(body: dace.SDFG) -> None:
    add_queue(body)
    push(body, collect=True)


def push_below(body: dace.SDFG) -> None:
    inner = dace.SDFG("inner")
    inner.add_array("A", [THREADS], dace.int32, storage=GLOBAL)
    push_twice(inner)
    state = body.add_state()
    call = state.add_nested_sdfg(inner, {}, {"A"})
    state.add_edge(call, "A", state.add_write("A"), None, dace.Memlet(f"A[0:{THREADS}]"))


# Reproducer (never remove): a queue lost the elements of earlier states and loop iterations
# (#2259 review 5, 7 and review 8)
@pytest.mark.parametrize("build, resets", ((push_twice, 0), (push_and_collect, 1), (push_below, 1)))
def test_a_stream_is_emptied_only_where_its_elements_are_gone(build, resets):
    sdfg = persistent_kernel(build.__name__, build)
    RunSerialWorkOnce().apply_pass(sdfg, {})
    tasklets = [node.label for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.Tasklet)]
    assert tasklets.count("reset_queue") == resets


# Reproducer (never remove): code of one thread got the queue as a pointer to its elements (#2259 review 8)
def test_a_pop_outside_of_maps_names_the_queue():
    _, code = generated(persistent_kernel("pop_once", push_twice), "new")
    assert "GPUQueue<int>& queue" in code and "int* queue" not in code


def below_sequential_map(nested: bool) -> dace.SDFG:
    """A sequential map over ``k`` holds a device map and an update of ``count``."""
    sdfg = dace.SDFG(f"below_sequential_{nested}")
    sdfg.add_array("A", [4, 100], dace.int32, storage=GLOBAL)
    sdfg.add_array("count", [4], dace.int32, storage=GLOBAL)
    state = sdfg.add_state()
    scopes = [
        state.add_map("kernel", {"block": "0:4"}, schedule=dtypes.ScheduleType.GPU_Persistent),
        state.add_map("loop", {"k": "0:4"}, schedule=dtypes.ScheduleType.Sequential),
    ]
    entries, exits = [entry for entry, _ in scopes], [exit_node for _, exit_node in reversed(scopes)]
    targets = {"A": dace.Memlet("A[k, i]"), "count": dace.Memlet("count[k]", wcr="lambda x, y: x + y")}
    inside = state
    if nested:
        body = dace.SDFG("body")
        for name in targets:
            body.add_array(name, sdfg.arrays[name].shape, dace.int32, storage=GLOBAL)
        body.add_symbol("k", dace.int32)
        inside = body.add_state()
        call = state.add_nested_sdfg(body, {}, set(targets), {"k": "k"})
        state.add_memlet_path(*entries, call, memlet=dace.Memlet())
        for name in targets:
            whole = dace.Memlet.from_array(name, sdfg.arrays[name])
            state.add_memlet_path(call, *exits, state.add_write(name), src_conn=name, memlet=whole)
        entries, exits = [], []
    device, device_exit = inside.add_map("device", {"i": "0:100"}, schedule=dtypes.ScheduleType.GPU_Device)
    number = inside.add_tasklet("number", {}, {"o"}, "o = 100 * k + i")
    inside.add_memlet_path(*entries, device, number, memlet=dace.Memlet())
    inside.add_memlet_path(number, device_exit, *exits, inside.add_write("A"), src_conn="o", memlet=targets["A"])
    update = inside.add_tasklet("update", {}, {"o"}, "o = 1")
    if entries:
        inside.add_nedge(entries[-1], update, dace.Memlet())
    inside.add_memlet_path(update, *exits, inside.add_write("count"), src_conn="o", memlet=targets["count"])
    return sdfg


# Reproducer (never remove): each thread ran the update beside a device map in a sequential map (#2259 review 8)
@pytest.mark.parametrize("nested", (False, True))
def test_an_update_below_a_sequential_map_runs_once(nested):
    sdfg = below_sequential_map(nested)
    LowerPersistentGPUMaps().apply_pass(sdfg, {})
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert runs_once(sdfg, "update") and not runs_once(sdfg, "number")


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
@pytest.mark.parametrize("nested", (False, True))
def test_an_update_below_a_sequential_map_computes(nested):
    import cupy as cp

    A, count = cp.zeros((4, 100), cp.int32), cp.zeros(4, cp.int32)
    below_sequential_map(nested)(A=A, count=count)
    assert (A.get().ravel() % 100 == list(range(100)) * 4).all() and (count.get() == 1).all()


# Reproducer (never remove): each thread updated pinned memory, and all threads need the new value (#2259 review 8)
def test_an_update_of_pinned_memory_beside_a_value_of_every_thread_is_refused():
    def build(body):
        for owner in (body, body.parent_sdfg):
            if owner is not None:
                owner.arrays["count"].storage = dtypes.StorageType.CPU_Pinned
        body.add_scalar("value", dace.int32, storage=dtypes.StorageType.Register, transient=True)
        first = body.add_state(is_start_block=True)
        load = first.add_tasklet("load", {"i"}, {"o"}, "o = i")
        first.add_edge(first.add_read("A"), None, load, "i", dace.Memlet("A[0]"))
        value = first.add_access("value")
        first.add_edge(load, "o", value, None, dace.Memlet("value[0]"))
        add = first.add_tasklet("add", {"i"}, {"o"}, "o = i")
        first.add_edge(value, None, add, "i", dace.Memlet("value[0]"))
        first.add_edge(add, "o", first.add_write("count"), None, dace.Memlet("count[0]", wcr="lambda x, y: x + y"))
        threads_map(body.add_state_after(first), THREADS, "o = i", {"i": "value[0]"}, "A[t]")

    with pytest.raises(NotImplementedError, match="states of their own"):
        RunSerialWorkOnce().apply_pass(persistent_kernel("pinned", build), {})


def copy_state(body: dace.SDFG, before: dace.SDFGState | None, source: str, target: str) -> dace.SDFGState:
    state = body.add_state(is_start_block=True) if before is None else body.add_state_after(before)
    copied = dace.Memlet(f"{source}[0:{THREADS}] -> [0:{THREADS}]")
    state.add_nedge(state.add_read(source), state.add_write(target), copied)
    return state


def reverse_through_shared_memory(body: dace.SDFG) -> None:
    body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
    load = copy_state(body, None, "A", "S")
    threads_map(body.add_state_after(load), THREADS, "o = i", {"i": f"S[{THREADS - 1} - t]"}, "A[t]")


# Reproducer (never remove): one thread ran a copy with a barrier, and the other threads missed it (#2259 review 5, 5).
# Then one thread ran only its share of a copy (merge of #2870)
def test_a_copy_to_shared_memory_in_a_persistent_kernel_runs_in_all_threads():
    _, code = generated(persistent_kernel("copy_in", reverse_through_shared_memory), "new")
    assert "GlobalToShared1D<" in code and "__dace_once" not in code and "__syncthreads" not in code
    # The other blocks still read ``A``, so the grid waits after the copy
    assert "this_grid().sync();" in code


def fill_through_shared_memory(body: dace.SDFG) -> None:
    body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
    fill = body.add_state(is_start_block=True)
    threads_map(fill, THREADS, f"o = {THREADS - 1} - t", {}, "S[t]")
    copy_state(body, fill, "S", "A")


# Reproducer (never remove): a copy moved only one element (merge of #2870)
@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ("old", "new"))
@pytest.mark.parametrize("build", (reverse_through_shared_memory, fill_through_shared_memory))
def test_a_copy_of_shared_memory_in_a_persistent_kernel_is_complete(build, implementation):
    import cupy as cp

    A = cp.arange(THREADS, dtype=cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        persistent_kernel(f"{build.__name__}_{implementation}", build)(A=A, count=cp.zeros(1, dtype=cp.int32))
    assert A.get().tolist() == list(range(THREADS))[::-1]


# Reproducer (never remove): a copy out of shared memory moved only one element (merge of #2870)
@pytest.mark.parametrize("implementation, guard", (("old", "if (blockIdx.x == 0) {"), ("new", "__dace_blk == 0")))
def test_a_copy_out_of_shared_memory_runs_in_all_threads_of_one_block(implementation, guard):
    _, code = generated(persistent_kernel("copy_out", fill_through_shared_memory), implementation)
    assert "SharedToGlobal1D<" in code and "__dace_once" not in code and guard in code


def test_serial_code_behind_a_shared_copy_runs_once_or_is_refused():
    def build(body):
        body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
        state = copy_state(body, None, "A", "S")
        tasklet = state.add_tasklet("first", {"i"}, {"o"}, "o = i")
        (shared,) = (node for node in state.data_nodes() if node.data == "S")
        state.add_edge(shared, None, tasklet, "i", dace.Memlet("S[0]"))
        state.add_edge(tasklet, "o", state.add_write("count"), None, dace.Memlet("count[0]"))

    with pytest.raises(NotImplementedError, match="states of their own"):
        generated(persistent_kernel("mixed", build), "old")
    _, code = generated(persistent_kernel("mixed", build), "new")
    assert code.count("int __dace_once =") == 1 and "GlobalToShared1D<" in code
    sdfg = persistent_kernel("mixed", build)
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) == 1
    assert runs_once(sdfg, "first")


def update_through(storage: dtypes.StorageType, size: int = 1, read_again: bool = False) -> Callable[[dace.SDFG], None]:
    """Adds ``A[0]`` to ``count`` through memory of ``storage``. ``read_again`` adds a map that reads that memory."""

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


# Reproducer (never remove): each thread or each block added to the global memory (#2259 review 7)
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


# Reproducer (never remove): one thread wrote an array that each thread or block has its own copy of (#2259 review 7)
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


# Reproducer (never remove): each thread ran an update without a tasklet beside a map (#2259 review 7)
def test_an_update_without_a_tasklet_beside_a_map_runs_once():
    sdfg = persistent_kernel("update_beside_map", update_beside_map)
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) == 1
    assert runs_once(sdfg, "update_count")


def update_beside_map(body: dace.SDFG) -> None:
    state = body.add_state()
    threads_map(state, THREADS, "o = t + 5", {}, "A[t]")
    (filled,) = state.data_nodes()
    update = dace.Memlet("count[0]", other_subset="0", wcr="lambda a, b: a + b")
    state.add_nedge(filled, state.add_write("count"), update)


def add_sum(sdfg: dace.SDFG, schedule: dtypes.ScheduleType) -> None:
    sdfg.add_state_after(sdfg.sink_nodes()[0]).add_mapped_tasklet(
        "sum", {"i": f"0:{THREADS}"}, {"x": dace.Memlet("A[i]")}, "o = x",
        {"o": dace.Memlet("part[0]", wcr="lambda a, b: a + b")}, schedule=schedule, external_edges=True,
    )  # fmt: skip


def sum_into_shared_memory(
    update: bool = True,
    schedule: dtypes.ScheduleType = dtypes.ScheduleType.GPU_Device,
    nested: bool = False,
    copy: bool = False,
    scaled: bool = False,
) -> Callable[[dace.SDFG], None]:
    """Sums ``A`` into shared memory with a map of ``schedule``, then adds (``update``) or writes the sum to ``count``.

    ``nested`` puts the map into a nested SDFG. ``copy`` adds the sum with a copy in place of a tasklet.
    ``scaled`` makes the tasklet multiply the sum by ``A[0]``.
    """

    def build(body: dace.SDFG) -> None:
        body.add_transient("part", [1], dace.int32, storage=SHARED)
        zero = body.add_state(is_start_block=True)
        zero.add_edge(
            zero.add_tasklet("zero", {}, {"o"}, "o = 0"), "o", zero.add_write("part"), None, dace.Memlet("part[0]")
        )
        if nested:
            inner = dace.SDFG("summing")
            inner.add_array("A", [THREADS], dace.int32, storage=GLOBAL)
            inner.add_array("part", [1], dace.int32, storage=SHARED)
            inner.add_state()
            add_sum(inner, schedule)
            state = body.add_state_after(zero)
            call = state.add_nested_sdfg(inner, {"A"}, {"part"})
            state.add_edge(state.add_read("A"), None, call, "A", dace.Memlet(f"A[0:{THREADS}]"))
            state.add_edge(call, "part", state.add_write("part"), None, dace.Memlet("part[0]"))
        else:
            add_sum(body, schedule)
        combine = body.add_state_after(body.sink_nodes()[0])
        wcr = "lambda a, b: a + b" if update else None
        if copy:
            combine.add_nedge(
                combine.add_read("part"), combine.add_write("count"), dace.Memlet("count[0]", other_subset="0", wcr=wcr)
            )
            return
        tasklet = combine.add_tasklet("combine", {"i"}, {"o"}, "o = i")
        combine.add_edge(combine.add_read("part"), None, tasklet, "i", dace.Memlet("part[0]"))
        if scaled:
            tasklet.add_in_connector("s")
            tasklet.code = dace.properties.CodeBlock("o = i * s")
            combine.add_edge(combine.add_read("A"), None, tasklet, "s", dace.Memlet("A[0]"))
        combine.add_edge(tasklet, "o", combine.add_write("count"), None, dace.Memlet("count[0]", wcr=wcr))

    return build


# Reproducer (never remove): only the first block added its part of a sum over the grid. A sum over the threads of
# each block is complete in every block, so only the first block adds it (#2259 review 9, 10)
@pytest.mark.parametrize(
    "shape, every_block",
    (
        ({}, True),
        ({"copy": True}, True),
        ({"nested": True}, True),
        ({"schedule": dtypes.ScheduleType.GPU_ThreadBlock}, False),
    ),
)
def test_every_block_adds_its_part_of_a_sum_into_shared_memory(shape, every_block):
    sdfg = persistent_kernel("parts", sum_into_shared_memory(**shape))
    LowerPersistentGPUMaps().apply_pass(sdfg, {})
    RunSerialWorkOnce().apply_pass(sdfg, {})
    sdfg.validate()
    conditions = [str(c) for r in sdfg.all_control_flow_regions(recursive=True) for c in guards(r)]
    assert any("__dace_blk == 0" in condition for condition in conditions) != every_block


# Reproducer (never remove): the pass took a global input of the combine step for a write and refused it
# (#2259 review 13)
def test_a_combine_that_reads_global_memory_runs_in_one_thread_of_each_block():
    sdfg = persistent_kernel("scaled_parts", sum_into_shared_memory(scaled=True))
    LowerPersistentGPUMaps().apply_pass(sdfg, {})
    RunSerialWorkOnce().apply_pass(sdfg, {})
    sdfg.validate()
    assert runs_once(sdfg, "combine")
    assert not any(
        "__dace_blk == 0" in str(c) for r in sdfg.all_control_flow_regions(recursive=True) for c in guards(r)
    )


def test_a_plain_write_of_the_part_of_a_block_to_global_memory_is_refused():
    sdfg = persistent_kernel("part_written", sum_into_shared_memory(update=False))
    LowerPersistentGPUMaps().apply_pass(sdfg, {})
    with pytest.raises(NotImplementedError, match="each block holds only its part"):
        RunSerialWorkOnce().apply_pass(sdfg, {})


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
@pytest.mark.parametrize(
    "build, expected",
    (
        (update_through(dtypes.StorageType.Register), 7),
        (update_through(SHARED), 7),
        (update_beside_map, 5),
        (sum_into_shared_memory(), 7 * THREADS),
    ),
)
def test_an_update_of_global_memory_happens_once(build, expected):
    import cupy as cp

    A, count = cp.full(THREADS, 7, dtype=cp.int32), cp.zeros(1, dtype=cp.int32)
    persistent_kernel("update_once", build)(A=A, count=count)
    assert count.get()[0] == expected


# Reproducer (never remove): the pass crashed on a counted pop into shared memory (#2259 review 8, B4)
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


# Reproducer (never remove): all threads of a block updated a large register array (#2259 review 12)
def test_an_update_of_a_large_register_array_runs_once_per_block():
    def build(body):
        body.add_array("t", [1000], dace.int32, storage=dtypes.StorageType.Register, transient=True)
        first = body.add_state(is_start_block=True)
        zero = first.add_tasklet("zero", {}, {"o"}, "o = 0")
        first.add_edge(zero, "o", first.add_write("t"), None, dace.Memlet("t[0]"))
        second = body.add_state_after(first)
        update = second.add_tasklet("update", {"i"}, {"o"}, "o = i + 1")
        second.add_edge(second.add_read("t"), None, update, "i", dace.Memlet("t[0]"))
        second.add_edge(update, "o", second.add_write("t"), None, dace.Memlet("t[0]"))
        third = body.add_state_after(second)
        third.add_read("t")
        threads_map(third, THREADS, "o = v", {"v": "t[0]"}, "A[t]")

    sdfg = persistent_kernel("large_register_array", build)
    RunSerialWorkOnce().apply_pass(sdfg, {})
    sdfg.validate()
    assert runs_once(sdfg, "update")


# Reproducer (never remove): one thread of each block set a large register reference, which stayed unset
# (#2259 review 13)
def test_each_thread_sets_its_register_reference():
    def build(body):
        body.add_transient("large", [1000], dace.int32, storage=SHARED)
        body.add_reference("r", [1000], dace.int32, storage=dtypes.StorageType.Register)
        first = body.add_state(is_start_block=True)
        first.add_edge(first.add_read("large"), None, first.add_write("r"), "set", dace.Memlet("large[0:1000]"))
        threads_map(body.add_state_after(first), THREADS, "o = i", {"i": "r[t]"}, "A[t]")

    sdfg = persistent_kernel("register_reference", build)
    assert RunSerialWorkOnce().apply_pass(sdfg, {}) is None
    sdfg.validate()


def guards(region) -> list:
    is_branch = isinstance(region, dace.sdfg.state.ConditionalBlock)
    return [condition.as_string for condition, _ in region.branches if condition is not None] if is_branch else []


if __name__ == "__main__":
    test_a_counted_pop_into_shared_memory_is_refused()
    test_an_update_of_a_large_register_array_runs_once_per_block()
    test_each_thread_sets_its_register_reference()
    test_a_combine_that_reads_global_memory_runs_in_one_thread_of_each_block()
    for memory in (dtypes.StorageType.Register, SHARED):
        test_an_update_through_memory_of_its_own_runs_once(memory)
        test_an_update_beside_a_value_that_other_threads_need_is_refused(memory)
        test_an_update_of_global_memory_happens_once(update_through(memory), 7)
    test_an_update_of_global_memory_happens_once(update_beside_map, 5)
    test_an_update_of_global_memory_happens_once(sum_into_shared_memory(), 7 * THREADS)
    for shape in ({}, {"copy": True}, {"nested": True}):
        test_every_block_adds_its_part_of_a_sum_into_shared_memory(shape, True)
    test_every_block_adds_its_part_of_a_sum_into_shared_memory({"schedule": dtypes.ScheduleType.GPU_ThreadBlock}, False)
    test_a_plain_write_of_the_part_of_a_block_to_global_memory_is_refused()
    test_an_array_of_the_kernel_is_written_for_each_thread_or_block(4, False)
    test_an_array_of_the_kernel_is_written_for_each_thread_or_block(64, True)
    test_an_update_without_a_tasklet_beside_a_map_runs_once()
    test_a_tasklet_beside_a_map_of_its_state_runs_once()
    test_a_nested_sequential_map_runs_once("old", "blockIdx.x == 0")
    test_a_nested_sequential_map_runs_once("new", "__dace_blk == 0")
    test_the_maps_of_a_kernel_still_decide_its_block_size()
    for queue_user, number in ((push_twice, 0), (push_and_collect, 1), (push_below, 1)):
        test_a_stream_is_emptied_only_where_its_elements_are_gone(queue_user, number)
    test_a_pop_outside_of_maps_names_the_queue()
    for in_nested_sdfg in (False, True):
        test_an_update_below_a_sequential_map_runs_once(in_nested_sdfg)
        test_an_update_below_a_sequential_map_computes(in_nested_sdfg)
    test_an_update_of_pinned_memory_beside_a_value_of_every_thread_is_refused()
    test_a_copy_to_shared_memory_in_a_persistent_kernel_runs_in_all_threads()
    for generator in ("old", "new"):
        test_a_copy_of_shared_memory_in_a_persistent_kernel_is_complete(reverse_through_shared_memory, generator)
        test_a_copy_of_shared_memory_in_a_persistent_kernel_is_complete(fill_through_shared_memory, generator)
    test_a_copy_out_of_shared_memory_runs_in_all_threads_of_one_block("old", "if (blockIdx.x == 0) {")
    test_a_copy_out_of_shared_memory_runs_in_all_threads_of_one_block("new", "__dace_blk == 0")
    test_serial_code_behind_a_shared_copy_runs_once_or_is_refused()
