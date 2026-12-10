# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Sync placement of ``AutoGPUStreamScheduler`` after a host state that follows queued GPU work."""

import pytest

import dace
from tests.utils import GPUStreamPipeline, stream_syncs


def _build_simple_three_state_sdfg() -> dace.SDFG:
    """Simpler ``cpu_pre -> gpu_mid -> cpu_post`` SDFG; ``gpu_mid`` wraps the GPU kernel
    in a NestedSDFG so the outer state has no GPU-Device map of its own."""
    sdfg = dace.SDFG("three_state_cpu_gpu_cpu")
    sdfg.add_array("A", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("host_in", [1], dace.float32)
    sdfg.add_array("host_out", [1], dace.float32)

    cpu_pre = sdfg.add_state("cpu_pre", is_start_block=True)
    t_pre = cpu_pre.add_tasklet(
        "host_init", {}, {"__out": dace.pointer(dace.float32)}, "__out = 1.0f;", language=dace.Language.CPP
    )
    cpu_pre.add_edge(t_pre, "__out", cpu_pre.add_write("host_in"), None, dace.Memlet("host_in[0]"))

    gpu_mid = sdfg.add_state("gpu_mid")
    inner = dace.SDFG("inner_kernel_build_simple_three_state_sdfg")
    inner.add_array("a_in", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    inner.add_array("b_out", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    inner_st = inner.add_state("inner_state")
    me, mx = inner_st.add_map("gpu_map", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    kt = inner_st.add_tasklet("mul2", {"_a": dace.float32}, {"_b": dace.float32}, "_b = _a * 2.0")
    inner_st.add_memlet_path(inner_st.add_read("a_in"), me, kt, dst_conn="_a", memlet=dace.Memlet("a_in[i]"))
    inner_st.add_memlet_path(kt, mx, inner_st.add_write("b_out"), src_conn="_b", memlet=dace.Memlet("b_out[i]"))
    nsdfg_node = gpu_mid.add_nested_sdfg(inner, {"a_in": None}, {"b_out": None}, {})
    gpu_mid.add_edge(gpu_mid.add_read("A"), None, nsdfg_node, "a_in", dace.Memlet("A[0:16]"))
    gpu_mid.add_edge(nsdfg_node, "b_out", gpu_mid.add_write("B"), None, dace.Memlet("B[0:16]"))

    cpu_post = sdfg.add_state("cpu_post")
    t_post = cpu_post.add_tasklet(
        "host_fin", {}, {"__out": dace.pointer(dace.float32)}, "__out = 9.0f;", language=dace.Language.CPP
    )
    cpu_post.add_edge(t_post, "__out", cpu_post.add_write("host_out"), None, dace.Memlet("host_out[0]"))

    sdfg.add_edge(cpu_pre, gpu_mid, dace.InterstateEdge())
    sdfg.add_edge(gpu_mid, cpu_post, dace.InterstateEdge())
    return sdfg


def _build_failed_validation_shape() -> dace.SDFG:
    """``cpu_pre -> gpu_kernel_state -> cpu_post``; ``gpu_kernel_state`` carries a
    ``GPU_Device`` map containing a ``GPU_ThreadBlock`` map and a ``NestedSDFG``."""
    sdfg = dace.SDFG("failed_validation_shape")
    sdfg.add_array("A", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("host_in", [1], dace.float32)
    sdfg.add_array("host_out", [1], dace.float32)

    # State 1 (CPU): host init.
    cpu_pre = sdfg.add_state("cpu_pre", is_start_block=True)
    t_pre = cpu_pre.add_tasklet(
        "host_init", {}, {"__out": dace.pointer(dace.float32)}, "__out = 1.0f;", language=dace.Language.CPP
    )
    cpu_pre.add_edge(t_pre, "__out", cpu_pre.add_write("host_in"), None, dace.Memlet("host_in[0]"))

    # State 2 (GPU): a GPU_Device map with a thread block map and a NestedSDFG inside.
    gpu_state = sdfg.add_state("gpu_kernel_state")
    a_read = gpu_state.add_read("A")
    b_write = gpu_state.add_write("B")
    dev_me, dev_mx = gpu_state.add_map(
        "gpu_device_map", dict(blockIdx_x="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device
    )
    blk_me, blk_mx = gpu_state.add_map(
        "gpu_threadblock_map", dict(threadIdx_x="0:16"), schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock
    )

    # NestedSDFG INSIDE the GPU_Device + GPU_ThreadBlock scope -- this is the structure that
    # the broken pipeline used to splice a sync state into.
    inner = dace.SDFG("per_thread_body")
    inner.add_symbol("threadIdx_x", dace.int64)
    inner.add_array("a_lane", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    inner.add_array("b_lane", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    inner_st = inner.add_state("s")
    in_t = inner_st.add_tasklet("mul2", {"_a": dace.float32}, {"_b": dace.float32}, "_b = _a * 2.0")
    inner_st.add_edge(inner_st.add_read("a_lane"), None, in_t, "_a", dace.Memlet("a_lane[threadIdx_x]"))
    inner_st.add_edge(in_t, "_b", inner_st.add_write("b_lane"), None, dace.Memlet("b_lane[threadIdx_x]"))
    nsdfg_node = gpu_state.add_nested_sdfg(inner, {"a_lane": None}, {"b_lane": None}, {"threadIdx_x": "threadIdx_x"})

    # Wire the memlet path: A -> Device map -> ThreadBlock map -> NSDFG -> ThreadBlock map -> Device map -> B.
    gpu_state.add_memlet_path(
        a_read, dev_me, blk_me, nsdfg_node, dst_conn="a_lane", memlet=dace.Memlet("A[threadIdx_x]")
    )
    gpu_state.add_memlet_path(
        nsdfg_node, blk_mx, dev_mx, b_write, src_conn="b_lane", memlet=dace.Memlet("B[threadIdx_x]")
    )

    # State 3 (CPU): host finalize.
    cpu_post = sdfg.add_state("cpu_post")
    t_post = cpu_post.add_tasklet(
        "host_fin", {}, {"__out": dace.pointer(dace.float32)}, "__out = 9.0f;", language=dace.Language.CPP
    )
    cpu_post.add_edge(t_post, "__out", cpu_post.add_write("host_out"), None, dace.Memlet("host_out[0]"))

    sdfg.add_edge(cpu_pre, gpu_state, dace.InterstateEdge())
    sdfg.add_edge(gpu_state, cpu_post, dace.InterstateEdge())
    return sdfg


def test_sync_at_root_with_nsdfg_inside_gpu_device_map():
    """Sync must be placed at the ROOT, after the host sink ``cpu_post`` (which neither reads GPU
    output nor writes GPU input, so the exit is the only point that needs the stream drained), not
    inside the NestedSDFG that lives inside the ``GPU_Device`` map.

    This is the exact failure mode ``failed_validation.sdfg`` exhibited under the old
    recursive walk: the sync got placed inside the NSDFG body, planting a ``gpu_streams[0]``
    memlet in a sub-SDFG that has no inner ``gpu_streams`` array."""
    sdfg = _build_failed_validation_shape()
    GPUStreamPipeline().apply_pass(sdfg, {})

    # Root SDFG: original three states + one spliced sync state.
    sync_states_at_root = [s for s in sdfg.states() if stream_syncs(s)]
    assert len(sync_states_at_root) == 1, (
        f"Expected exactly one sync state at root; got {[s.label for s in sync_states_at_root]}"
    )
    sync_state = sync_states_at_root[0]
    assert sync_state.label.startswith("__gpu_sync_after_"), sync_state.label

    # The sync state is the program's exit, right after cpu_post.
    successors_of_sync = {e.dst.label for e in sdfg.out_edges(sync_state)}
    predecessors_of_sync = {e.src.label for e in sdfg.in_edges(sync_state)}
    assert predecessors_of_sync == {"cpu_post"}, predecessors_of_sync
    assert successors_of_sync == set(), successors_of_sync

    # No sync tasklets inside the NestedSDFG (or any other inner SDFG).
    inner_syncs = []
    for inner in sdfg.all_sdfgs_recursive():
        if inner is sdfg:
            continue
        inner_syncs.extend(f"{inner.name}::{s.label}" for s in inner.states() if stream_syncs(s))
    assert not inner_syncs, f"Expected no sync tasklets inside any nested SDFG; found syncs in: {inner_syncs}"

    sdfg.validate()


def host_after_copy_in(host_writes: str) -> dace.SDFG:
    """``copy_in`` queues ``A -> A_gpu`` and a kernel on the stream; the host state after it writes ``host_writes``."""
    sdfg = dace.SDFG(f"host_writes_{host_writes}_after_copy_in")
    sdfg.add_array("A", [16], dace.float32)
    sdfg.add_array("other", [16], dace.float32)
    sdfg.add_array("A_gpu", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global, transient=True)
    sdfg.add_array("out", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    copy_in = sdfg.add_state("copy_in", is_start_block=True)
    a_gpu = copy_in.add_access("A_gpu")
    copy_in.add_nedge(copy_in.add_read("A"), a_gpu, dace.Memlet("A[0:16]"))
    me, mx = copy_in.add_map("kernel", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    kt = copy_in.add_tasklet("twice", {"a"}, {"b"}, "b = 2 * a")
    copy_in.add_memlet_path(a_gpu, me, kt, dst_conn="a", memlet=dace.Memlet("A_gpu[i]"))
    copy_in.add_memlet_path(kt, mx, copy_in.add_write("out"), src_conn="b", memlet=dace.Memlet("out[i]"))
    host = sdfg.add_state_after(copy_in, "host")
    overwrite = host.add_tasklet("overwrite", {}, {"o"}, "o = 0")
    host.add_edge(overwrite, "o", host.add_write(host_writes), None, dace.Memlet(f"{host_writes}[0]"))
    return sdfg


def sync_neighbours(sdfg: dace.SDFG):
    (sync_state,) = [s for s in sdfg.states() if stream_syncs(s)]
    return ({e.src.label for e in sdfg.in_edges(sync_state)}, {e.dst.label for e in sdfg.out_edges(sync_state)})


def test_a_host_write_to_an_array_the_queued_copy_reads_waits_for_the_stream():
    """The host must not overwrite ``A`` while the asynchronous copy-in may still be reading it."""
    sdfg = host_after_copy_in("A")
    GPUStreamPipeline().apply_pass(sdfg, {})
    assert sync_neighbours(sdfg) == ({"copy_in"}, {"host"})
    sdfg.validate()


def test_a_host_state_without_a_hazard_leaves_the_sync_to_the_exit():
    sdfg = host_after_copy_in("other")
    GPUStreamPipeline().apply_pass(sdfg, {})
    assert sync_neighbours(sdfg) == ({"host"}, set())
    sdfg.validate()


def test_a_pure_gpu_successor_behind_an_independent_host_state_does_not_wait():
    sdfg = host_after_copy_in("other")
    sdfg.add_array("result", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    host = next(state for state in sdfg.states() if state.label == "host")
    consumer = sdfg.add_state_after(host, "consumer")
    entry, exit_node = consumer.add_map("consumer_map", {"i": "0:16"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = consumer.add_tasklet("consume", {"value"}, {"o"}, "o = value + 1")
    consumer.add_memlet_path(consumer.add_read("out"), entry, tasklet, dst_conn="value", memlet=dace.Memlet("out[i]"))
    consumer.add_memlet_path(
        tasklet, exit_node, consumer.add_write("result"), src_conn="o", memlet=dace.Memlet("result[i]")
    )

    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        GPUStreamPipeline().apply_pass(sdfg, {})
    assert not [state for state in sdfg.states() if stream_syncs(state)]
    sdfg.validate()


def test_consecutive_host_readers_share_one_stream_wait():
    sdfg = dace.SDFG("consecutive_host_readers")
    sdfg.add_array("device", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("value", [1], dace.float32, transient=True)
    sdfg.add_array("first_result", [1], dace.float32)
    sdfg.add_array("second_result", [1], dace.float32)
    copy = sdfg.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("device"), copy.add_write("value"), dace.Memlet("device[0]"))
    previous = copy
    for label, result in (("first_reader", "first_result"), ("second_reader", "second_result")):
        reader = sdfg.add_state_after(previous, label)
        tasklet = reader.add_tasklet("read", {"v"}, {"result"}, "result = v")
        reader.add_edge(reader.add_read("value"), None, tasklet, "v", dace.Memlet("value[0]"))
        reader.add_edge(tasklet, "result", reader.add_write(result), None, dace.Memlet(f"{result}[0]"))
        previous = reader

    GPUStreamPipeline().apply_pass(sdfg, {})
    (wait,) = [state for state in sdfg.states() if stream_syncs(state)]
    assert sdfg.in_edges(wait)[0].src is copy
    assert sdfg.out_edges(wait)[0].dst.label == "first_reader"
    sdfg.validate()


def host_branch_on_a_copied_back_scalar() -> dace.SDFG:
    """A loop whose body queues a kernel and copies its scalar result back, then branches on it on the host.

    The branch runs host code, so the loop is MIXED at the root: the copy's host destination is GPU output only
    from inside the loop.
    """
    sdfg = dace.SDFG("host_branch_on_a_copied_back_scalar")
    sdfg.add_array("A", [16], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("norm", [1], dace.float64, storage=dace.dtypes.StorageType.GPU_Global, transient=True)
    sdfg.add_array("norm_host", [1], dace.float64, transient=True)
    sdfg.add_array("hits", [1], dace.float64)
    loop = dace.sdfg.state.LoopRegion("loop", "it < 4", "it", "it = 0", "it = it + 1")
    sdfg.add_node(loop, is_start_block=True)
    kernel = loop.add_state("kernel", is_start_block=True)
    me, mx = kernel.add_map("first", dict(i="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    take = kernel.add_tasklet("take", {"a"}, {"b"}, "b = a")
    kernel.add_memlet_path(kernel.add_read("A"), me, take, dst_conn="a", memlet=dace.Memlet("A[i]"))
    norm = kernel.add_access("norm")
    kernel.add_memlet_path(take, mx, norm, src_conn="b", memlet=dace.Memlet("norm[i]"))
    kernel.add_nedge(norm, kernel.add_write("norm_host"), dace.Memlet("norm[0]"))
    branch = dace.sdfg.state.ConditionalBlock("branch")
    loop.add_node(branch)
    loop.add_edge(kernel, branch, dace.InterstateEdge())
    body = dace.sdfg.state.ControlFlowRegion("small", sdfg=sdfg, parent=branch)
    count = body.add_state("count", is_start_block=True)
    bump = count.add_tasklet("bump", {}, {"o"}, "o = 1")
    count.add_edge(bump, "o", count.add_write("hits"), None, dace.Memlet("hits[0]"))
    branch.add_branch(dace.properties.CodeBlock("norm_host[0] < 1.0"), body)
    return sdfg


def test_a_host_branch_on_a_scalar_copied_back_inside_a_mixed_loop_waits_for_the_stream():
    """The branch condition reads ``norm_host`` on the host: the asynchronous copy filling it must have finished."""
    sdfg = host_branch_on_a_copied_back_scalar()
    GPUStreamPipeline().apply_pass(sdfg, {})
    (sync_state,) = [s for s in sdfg.states() if stream_syncs(s)]
    region = sync_state.parent_graph
    assert {e.src.label for e in region.in_edges(sync_state)} == {"kernel"}
    assert {e.dst.label for e in region.out_edges(sync_state)} == {"branch"}
    sdfg.validate()


def test_a_mixed_loop_with_a_later_unsynchronized_gpu_sink_keeps_its_exit_wait():
    sdfg = host_branch_on_a_copied_back_scalar()
    loop = sdfg.start_block
    branch = next(block for block in loop.nodes() if block.label == "branch")
    tail = loop.add_state_after(branch, "tail")
    entry, exit_node = tail.add_map("tail_map", {"i": "0:1"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = tail.add_tasklet("tail_body", {"a"}, {"b"}, "b = a")
    tail.add_memlet_path(tail.add_read("A"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    tail.add_memlet_path(tasklet, exit_node, tail.add_write("norm"), src_conn="b", memlet=dace.Memlet("norm[i]"))

    GPUStreamPipeline().apply_pass(sdfg, {})
    sync_states = [state for state in sdfg.states() if stream_syncs(state)]
    assert len(sync_states) == 2
    internal = next(state for state in sync_states if state.parent_graph is loop)
    assert loop.in_edges(internal)[0].src.label == "kernel"
    assert loop.out_edges(internal)[0].dst is branch
    external = next(state for state in sync_states if state.parent_graph is sdfg)
    assert sdfg.in_edges(external)[0].src is loop
    assert sdfg.out_degree(external) == 0
    sdfg.validate()


def test_a_fully_synchronized_nested_region_does_not_need_an_outer_exit_wait():
    sdfg = host_branch_on_a_copied_back_scalar()
    inner_loop = sdfg.start_block
    sdfg.remove_node(inner_loop)
    outer_loop = dace.sdfg.state.LoopRegion("outer_loop", "j < 1", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer_loop, is_start_block=True)
    outer_loop.add_node(inner_loop, is_start_block=True)

    GPUStreamPipeline().apply_pass(sdfg, {})
    (wait,) = [state for state in sdfg.states() if stream_syncs(state)]
    assert wait.parent_graph is inner_loop
    sdfg.validate()


@pytest.mark.parametrize("exit_kind", ["break", "continue", "return"])
def test_gpu_work_before_a_special_exit_is_synchronized_on_its_edge(exit_kind: str):
    sdfg = dace.SDFG(f"gpu_before_{exit_kind}")
    sdfg.add_array("A", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    loop = dace.sdfg.state.LoopRegion("loop", "i < 2", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    kernel = loop.add_state("kernel", is_start_block=True)
    entry, exit_node = kernel.add_map("kernel_map", {"k": "0:1"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = kernel.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    kernel.add_memlet_path(kernel.add_read("A"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[k]"))
    kernel.add_memlet_path(tasklet, exit_node, kernel.add_write("B"), src_conn="b", memlet=dace.Memlet("B[k]"))
    exit_type = {
        "break": dace.sdfg.state.BreakBlock,
        "continue": dace.sdfg.state.ContinueBlock,
        "return": dace.sdfg.state.ReturnBlock,
    }[exit_kind]
    special_exit = exit_type(exit_kind)
    loop.add_node(special_exit)
    loop.add_edge(kernel, special_exit, dace.InterstateEdge())

    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        GPUStreamPipeline().apply_pass(sdfg, {})
    (wait,) = [state for state in sdfg.states() if stream_syncs(state)]
    assert wait.parent_graph is loop
    assert loop.in_edges(wait)[0].src is kernel
    assert loop.out_edges(wait)[0].dst is special_exit
    sdfg.validate()


@pytest.mark.parametrize("fallback", ["unconditional", "conditional"])
def test_a_conditional_special_exit_preserves_the_normal_branch_priority(fallback: str):
    sdfg = dace.SDFG(f"conditional_return_{fallback}")
    sdfg.add_array("take", [1], dace.int32)
    sdfg.add_array("device", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("value", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("other", [1], dace.float32)
    copy = sdfg.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("device"), copy.add_write("value"), dace.Memlet("device[0]"))
    special_exit = dace.sdfg.state.ReturnBlock("return")
    sdfg.add_node(special_exit)
    normal = sdfg.add_state("normal")
    tasklet = normal.add_tasklet("host", {}, {"out"}, "out = 1")
    normal.add_edge(tasklet, "out", normal.add_write("other"), None, dace.Memlet("other[0]"))
    sdfg.add_edge(copy, special_exit, dace.InterstateEdge("take[0] != 0"))
    condition = {"unconditional": "1", "conditional": "take[0] == 0"}[fallback]
    sdfg.add_edge(copy, normal, dace.InterstateEdge(condition))

    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        GPUStreamPipeline().apply_pass(sdfg, {})
    (wait,) = [state for state in sdfg.states() if stream_syncs(state)]
    assert [edge.dst for edge in sdfg.out_edges(copy)] == [wait, normal]
    assert not sdfg.out_edges(copy)[0].data.is_unconditional()
    assert sdfg.out_edges(copy)[1].data.is_unconditional() == (fallback == "unconditional")
    assert sdfg.out_edges(wait)[0].dst is special_exit
    assert sdfg.out_edges(wait)[0].data.is_unconditional()
    sdfg.validate()


def test_a_host_read_wait_before_a_conditional_return_is_not_duplicated():
    sdfg = dace.SDFG("host_read_before_conditional_return")
    sdfg.add_array("device", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("value", [1], dace.float32, transient=True)
    sdfg.add_array("other", [1], dace.float32)
    copy = sdfg.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("device"), copy.add_write("value"), dace.Memlet("device[0]"))
    special_exit = dace.sdfg.state.ReturnBlock("return")
    sdfg.add_node(special_exit)
    normal = sdfg.add_state("normal")
    tasklet = normal.add_tasklet("host", {}, {"out"}, "out = 1")
    normal.add_edge(tasklet, "out", normal.add_write("other"), None, dace.Memlet("other[0]"))
    sdfg.add_edge(copy, special_exit, dace.InterstateEdge("value[0] > 0"))
    sdfg.add_edge(copy, normal, dace.InterstateEdge("value[0] <= 0"))

    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        GPUStreamPipeline().apply_pass(sdfg, {})
    (wait,) = [state for state in sdfg.states() if stream_syncs(state)]
    assert [edge.dst for edge in sdfg.out_edges(copy)] == [wait]
    assert sdfg.out_edges(copy)[0].data.is_unconditional()
    assert [edge.dst for edge in sdfg.out_edges(wait)] == [special_exit, normal]
    assert all(not edge.data.is_unconditional() for edge in sdfg.out_edges(wait))
    sdfg.validate()


def test_a_conditional_special_exit_does_not_get_consecutive_exit_waits():
    sdfg = dace.SDFG("conditional_return_and_implicit_exit")
    sdfg.add_array("take", [1], dace.int32)
    sdfg.add_array("device", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("value", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    copy = sdfg.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("device"), copy.add_write("value"), dace.Memlet("device[0]"))
    special_exit = dace.sdfg.state.ReturnBlock("return")
    sdfg.add_node(special_exit)
    sdfg.add_edge(copy, special_exit, dace.InterstateEdge("take[0] != 0"))

    GPUStreamPipeline().apply_pass(sdfg, {})
    waits = [state for state in sdfg.states() if stream_syncs(state)]
    assert len(waits) == 2
    taken_wait = next(state for state in waits if not sdfg.in_edges(state)[0].data.is_unconditional())
    implicit_wait = next(state for state in waits if sdfg.in_edges(state)[0].data.is_unconditional())
    assert sdfg.in_edges(taken_wait)[0].src is copy
    assert sdfg.in_edges(implicit_wait)[0].src is copy
    assert sdfg.out_edges(taken_wait)[0].dst is special_exit
    assert sdfg.out_degree(implicit_wait) == 0
    sdfg.validate()


def test_an_untaken_conditional_exit_has_an_explicit_stream_wait():
    sdfg = dace.SDFG("untaken_conditional_exit")
    sdfg.add_array("take", [1], dace.int32)
    sdfg.add_array("device", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("result", [1], dace.float32)
    sdfg.add_array("other", [1], dace.float32)
    copy = sdfg.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("device"), copy.add_write("result"), dace.Memlet("device[0]"))
    host = sdfg.add_state("independent_host")
    tasklet = host.add_tasklet("host", {}, {"out"}, "out = 1")
    host.add_edge(tasklet, "out", host.add_write("other"), None, dace.Memlet("other[0]"))
    sdfg.add_edge(copy, host, dace.InterstateEdge("take[0] != 0"))

    GPUStreamPipeline().apply_pass(sdfg, {})
    waits = [state for state in sdfg.states() if stream_syncs(state)]
    assert len(waits) == 2
    implicit_wait = next(state for state in waits if sdfg.in_edges(state)[0].src is copy)
    taken_wait = next(state for state in waits if sdfg.in_edges(state)[0].src is host)
    assert sdfg.out_degree(implicit_wait) == 0
    assert sdfg.out_degree(taken_wait) == 0
    taken_edge = next(edge for edge in sdfg.out_edges(copy) if edge.dst is host)
    implicit_edge = next(edge for edge in sdfg.out_edges(copy) if edge.dst is implicit_wait)
    assert not taken_edge.data.is_unconditional()
    assert implicit_edge.data.is_unconditional()
    sdfg.validate()


def test_a_parent_edge_wait_seals_pending_work_in_a_nested_region():
    sdfg = dace.SDFG("parent_edge_seals_nested_gpu_work")
    sdfg.add_array("device", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("value", [1], dace.float32, transient=True)
    sdfg.add_array("result", [1], dace.float32)
    outer = dace.sdfg.state.LoopRegion("outer", "j < 1", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = dace.sdfg.state.LoopRegion("inner", "i < 1", "i", "i = 0", "i = i + 1")
    outer.add_node(inner, is_start_block=True)
    copy = inner.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("device"), copy.add_write("value"), dace.Memlet("device[0]"))
    reader = outer.add_state_after(inner, "reader")
    tasklet = reader.add_tasklet("read", {"v"}, {"out"}, "out = v")
    reader.add_edge(reader.add_read("value"), None, tasklet, "v", dace.Memlet("value[0]"))
    reader.add_edge(tasklet, "out", reader.add_write("result"), None, dace.Memlet("result[0]"))

    GPUStreamPipeline().apply_pass(sdfg, {})
    (wait,) = [state for state in sdfg.states() if stream_syncs(state)]
    assert wait.parent_graph is outer
    assert outer.in_edges(wait)[0].src is inner
    assert outer.out_edges(wait)[0].dst is reader
    sdfg.validate()


def test_a_root_edge_wait_seals_a_pure_gpu_parent_region():
    sdfg = dace.SDFG("root_edge_seals_pure_gpu_parent")
    sdfg.add_array("device", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("value", [1], dace.float32, transient=True)
    sdfg.add_array("result", [1], dace.float32)
    inner = dace.sdfg.state.LoopRegion("inner", "i < 1", "i", "i = 0", "i = i + 1")
    sdfg.add_node(inner, is_start_block=True)
    copy = inner.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("device"), copy.add_write("value"), dace.Memlet("device[0]"))
    reader = sdfg.add_state_after(inner, "reader")
    tasklet = reader.add_tasklet("read", {"v"}, {"out"}, "out = v")
    reader.add_edge(reader.add_read("value"), None, tasklet, "v", dace.Memlet("value[0]"))
    reader.add_edge(tasklet, "out", reader.add_write("result"), None, dace.Memlet("result[0]"))

    GPUStreamPipeline().apply_pass(sdfg, {})
    (wait,) = [state for state in sdfg.states() if stream_syncs(state)]
    assert wait.parent_graph is sdfg
    assert sdfg.in_edges(wait)[0].src is inner
    assert sdfg.out_edges(wait)[0].dst is reader
    sdfg.validate()


def test_a_downstream_root_exit_wait_seals_a_pure_gpu_parent_region():
    sdfg = dace.SDFG("downstream_root_exit_seals_pure_gpu_parent")
    sdfg.add_array("device", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("value", [1], dace.float32, transient=True)
    inner = dace.sdfg.state.LoopRegion("inner", "i < 1", "i", "i = 0", "i = i + 1")
    sdfg.add_node(inner, is_start_block=True)
    copy = inner.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("device"), copy.add_write("value"), dace.Memlet("device[0]"))
    host_sink = sdfg.add_state_after(inner, "independent_host_sink")

    GPUStreamPipeline().apply_pass(sdfg, {})
    (wait,) = [state for state in sdfg.states() if stream_syncs(state)]
    assert wait.parent_graph is sdfg
    assert sdfg.in_edges(wait)[0].src is host_sink
    assert sdfg.out_degree(wait) == 0
    sdfg.validate()


if __name__ == "__main__":
    test_sync_at_root_with_nsdfg_inside_gpu_device_map()
    test_a_host_write_to_an_array_the_queued_copy_reads_waits_for_the_stream()
    test_a_host_state_without_a_hazard_leaves_the_sync_to_the_exit()
    test_a_pure_gpu_successor_behind_an_independent_host_state_does_not_wait()
    test_consecutive_host_readers_share_one_stream_wait()
    test_a_host_branch_on_a_scalar_copied_back_inside_a_mixed_loop_waits_for_the_stream()
    test_a_mixed_loop_with_a_later_unsynchronized_gpu_sink_keeps_its_exit_wait()
    test_a_fully_synchronized_nested_region_does_not_need_an_outer_exit_wait()
    test_gpu_work_before_a_special_exit_is_synchronized_on_its_edge("break")
    test_gpu_work_before_a_special_exit_is_synchronized_on_its_edge("continue")
    test_gpu_work_before_a_special_exit_is_synchronized_on_its_edge("return")
    test_a_conditional_special_exit_preserves_the_normal_branch_priority("unconditional")
    test_a_conditional_special_exit_preserves_the_normal_branch_priority("conditional")
    test_a_host_read_wait_before_a_conditional_return_is_not_duplicated()
    test_a_conditional_special_exit_does_not_get_consecutive_exit_waits()
    test_an_untaken_conditional_exit_has_an_explicit_stream_wait()
    test_a_parent_edge_wait_seals_pending_work_in_a_nested_region()
    test_a_root_edge_wait_seals_a_pure_gpu_parent_region()
    test_a_downstream_root_exit_wait_seals_a_pure_gpu_parent_region()
