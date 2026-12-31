# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared-memory write detection of :class:`DefaultSharedMemorySync`."""

import pytest

import dace
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.shared_memory_synchronization import DefaultSharedMemorySync, is_shared_memory_write


def loopregion_with_shared_write(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_array("s", [1], dace.float64, dace.StorageType.GPU_Shared, transient=True)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    t = body.add_tasklet("w", {}, {"_o": None}, "_o = 0")
    s = body.add_access("s")
    body.add_edge(t, "_o", s, None, dace.Memlet("s[0]"))
    return sdfg


def test_writes_to_smem_inside_loopregion_detects_write():
    """The in-edges queried are those of the write's own state, not of the enclosing loop region."""
    sdfg = loopregion_with_shared_write("smem_loopregion")
    assert DefaultSharedMemorySync().writes_to_smem_inside_loopregion(sdfg) is True


def test_writes_to_smem_inside_loopregion_absent():
    sdfg = dace.SDFG("no_smem_loop")
    sdfg.add_array("s", [1], dace.float64, dace.StorageType.GPU_Shared, transient=True)
    state = sdfg.add_state()
    t = state.add_tasklet("w", {}, {"_o": None}, "_o = 0")
    s = state.add_access("s")
    state.add_edge(t, "_o", s, None, dace.Memlet("s[0]"))
    assert DefaultSharedMemorySync().writes_to_smem_inside_loopregion(sdfg) is False


def test_is_shared_memory_write_predicate():
    sdfg = dace.SDFG("pred")
    sdfg.add_array("s", [1], dace.float64, dace.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("g", [1], dace.float64, dace.StorageType.GPU_Global, transient=True)
    state = sdfg.add_state()
    t = state.add_tasklet("w", {}, {"_o": None}, "_o = 0")
    s = state.add_access("s")
    state.add_edge(t, "_o", s, None, dace.Memlet("s[0]"))
    g = state.add_access("g")  # GPU_Global, no write edge
    s_read = state.add_access("s")  # GPU_Shared, but no incoming edge

    assert is_shared_memory_write(s, state) is True
    assert is_shared_memory_write(g, state) is False  # wrong storage
    assert is_shared_memory_write(s_read, state) is False  # no write edge
    assert is_shared_memory_write(t, state) is False  # not an AccessNode


def test_a_thread_block_map_writing_shared_memory_is_followed_by_a_block_sync():
    sdfg = dace.SDFG("smem_tb_write")
    sdfg.add_array("s", [32], dace.float64, dace.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    kentry, kexit = state.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    tentry, texit = state.add_map("block", {"t": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    w = state.add_tasklet("w", {}, {"_o"}, "_o = t")
    s, c = state.add_access("s"), state.add_tasklet("c", {"_i"}, {"_o"}, "_o = _i")
    g = state.add_write("g")
    state.add_nedge(kentry, tentry, dace.Memlet())
    state.add_nedge(tentry, w, dace.Memlet())
    state.add_memlet_path(w, texit, s, src_conn="_o", memlet=dace.Memlet("s[t]"))
    state.add_edge(s, None, c, "_i", dace.Memlet("s[0]"))
    state.add_memlet_path(c, kexit, g, src_conn="_o", memlet=dace.Memlet("g[0]"))
    DefaultSharedMemorySync().apply_pass(sdfg, {})

    syncs = [n for n in state.nodes() if isinstance(n, Sync)]
    assert len(syncs) == 1 and syncs[0].scope == SyncScope.BLOCK
    assert [e.src for e in state.in_edges(syncs[0])] == [texit]
    assert s in state.successors(syncs[0])


def lanes_publishing_global_memory(force: bool) -> dace.SDFG:
    """One block whose lanes fill a global buffer that the next statement reads whole, as a block lowering does."""
    sdfg = dace.SDFG(f"lanes_publish_{force}")
    sdfg.add_array("buf", [32], dace.float64, dace.StorageType.GPU_Global, transient=True)
    sdfg.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    kentry, kexit = state.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    tentry, texit = state.add_map("lanes", {"t": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    tentry.map.schedule = tentry.map.schedule.replace(force_syncthreads=force)
    w = state.add_tasklet("w", {}, {"_o"}, "_o = t")
    buf, c = state.add_access("buf"), state.add_tasklet("c", {"_i"}, {"_o"}, "_o = _i")
    state.add_nedge(kentry, tentry, dace.Memlet())
    state.add_nedge(tentry, w, dace.Memlet())
    state.add_memlet_path(w, texit, buf, src_conn="_o", memlet=dace.Memlet("buf[t]"))
    state.add_edge(buf, None, c, "_i", dace.Memlet("buf[31]"))
    state.add_memlet_path(c, kexit, state.add_write("g"), src_conn="_o", memlet=dace.Memlet("g[0]"))
    return sdfg


def test_a_thread_block_map_that_forces_a_barrier_is_followed_by_a_block_sync():
    """The lane that reads ``buf[31]`` must wait for the lane that wrote it, though ``buf`` is global memory."""
    sdfg = lanes_publishing_global_memory(force=True)
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    state = sdfg.start_state
    syncs = [n for n in state.nodes() if isinstance(n, Sync)]
    assert len(syncs) == 1 and syncs[0].scope == SyncScope.BLOCK
    assert [e.src.map.label for e in state.in_edges(syncs[0])] == ["lanes"]


def test_a_thread_block_map_publishing_global_memory_gets_a_barrier_unasked():
    # Reproducer: CTA-first; lanes write global memory another lane reads next, so the barrier needs no request
    sdfg = lanes_publishing_global_memory(force=False)
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    state = sdfg.start_state
    syncs = [n for n in state.nodes() if isinstance(n, Sync)]
    assert len(syncs) == 1 and [e.src.map.label for e in state.in_edges(syncs[0])] == ["lanes"]


def test_a_thread_block_map_writing_global_memory_nothing_reads_gets_no_barrier():
    """A barrier costs the whole block: lanes whose writes only leave the kernel need none."""
    sdfg = dace.SDFG("lanes_leave")
    sdfg.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    kentry, kexit = state.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    tentry, texit = state.add_map("lanes", {"t": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    w = state.add_tasklet("w", {}, {"_o"}, "_o = t")
    state.add_nedge(kentry, tentry, dace.Memlet())
    state.add_nedge(tentry, w, dace.Memlet())
    state.add_memlet_path(w, texit, kexit, state.add_write("g"), src_conn="_o", memlet=dace.Memlet("g[t]"))
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert not any(isinstance(n, Sync) for n in state.nodes())


def test_a_kernel_that_reads_what_an_earlier_kernel_wrote_puts_no_barrier_into_that_one():
    """The second launch starts after every lane of the first has finished: a barrier at the end of the first orders
    nothing, and it costs the whole block (CloudSC's flux kernel: 7.8 against 4.6 ms on an RTX 3090)."""
    sdfg = dace.SDFG("write_then_read_kernels")
    sdfg.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    sdfg.add_array("h", [32], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    passed = state.add_access("g")
    for label, code, inputs, target in (("first", "_o = t", None, passed), ("second", "_o = _i", passed, "h")):
        kentry, kexit = state.add_map(label, {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
        tentry, texit = state.add_map(f"{label}_lanes", {"t": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
        work = state.add_tasklet(label, {"_i"} if inputs else {}, {"_o"}, code)
        if inputs:
            state.add_memlet_path(inputs, kentry, tentry, work, dst_conn="_i", memlet=dace.Memlet("g[t]"))
            target = state.add_write(target)
        else:
            state.add_nedge(kentry, tentry, dace.Memlet())
            state.add_nedge(tentry, work, dace.Memlet())
        out = dace.Memlet(data=target.data, subset="t")
        state.add_memlet_path(work, texit, kexit, target, src_conn="_o", memlet=out)
    sdfg.validate()
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert not any(isinstance(n, Sync) for n in state.nodes())


def lanes_in_loop_writing_an_unread_global() -> dace.SDFG:
    """A kernel loop whose thread-block map writes a global array that nothing in the kernel reads afterwards."""
    sdfg = dace.SDFG("lanes_in_loop_unread")
    sdfg.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    inner = dace.SDFG("loop_kernel")
    inner.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    loop = LoopRegion("step", "i < 4", "i", "i = 0", "i = i + 1")
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tentry, texit = body.add_map("lanes", {"t": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    w = body.add_tasklet("w", {}, {"_o"}, "_o = t")
    body.add_nedge(tentry, w, dace.Memlet())
    body.add_memlet_path(w, texit, body.add_write("g"), src_conn="_o", memlet=dace.Memlet("g[t]"))
    state = sdfg.add_state()
    kentry, kexit = state.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    nested = state.add_nested_sdfg(inner, {}, {"g"}, symbol_mapping={})
    state.add_nedge(kentry, nested, dace.Memlet())
    state.add_memlet_path(nested, kexit, state.add_write("g"), src_conn="g", memlet=dace.Memlet("g[0:32]"))
    return sdfg


def test_a_thread_block_map_in_a_loop_writing_an_unread_global_gets_no_barrier():
    # Reproducer: TMA multiple buffering; the lowered loop's slot barriers already order its iterations
    sdfg = lanes_in_loop_writing_an_unread_global()
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert not any(isinstance(n, Sync) for n, _ in sdfg.all_nodes_recursive())


def test_a_loop_whose_only_reader_copies_the_published_global_keeps_the_barrier():
    # Reproducer: a copy between access nodes reads the published global on other threads, so the loop's next
    # iteration may not overwrite it before every lane has written
    sdfg = lanes_in_loop_writing_an_unread_global()
    (inner,) = [n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    inner.add_array("h", [32], dace.float64, dace.StorageType.GPU_Global)
    (loop,) = [r for r in inner.all_control_flow_regions() if isinstance(r, LoopRegion)]
    (body,) = loop.nodes()
    copy = loop.add_state_after(body, "copy")
    copy.add_nedge(copy.add_read("g"), copy.add_write("h"), dace.Memlet("g[0:32]"))
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert any(isinstance(n, Sync) for n, _ in sdfg.all_nodes_recursive())


def lanes_in_nested_sdfg_writing(name: str) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.NestedSDFG]:
    """A kernel state whose nested SDFG holds a top-level thread-block map writing ``g``, which the outer SDFG
    names ``go``: the kernel's own SDFG sees the array under another name."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("go", [32], dace.float64, dace.StorageType.GPU_Global)
    sdfg.add_array("h", [32], dace.float64, dace.StorageType.GPU_Global)
    inner = dace.SDFG(f"{name}_lanes")
    inner.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    body = inner.add_state("body", is_start_block=True)
    tentry, texit = body.add_map("lanes", {"t": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    w = body.add_tasklet("w", {}, {"_o"}, "_o = t")
    body.add_nedge(tentry, w, dace.Memlet())
    body.add_memlet_path(w, texit, body.add_write("g"), src_conn="_o", memlet=dace.Memlet("g[t]"))
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {}, {"g"}, symbol_mapping={})
    return sdfg, state, nested


def test_a_reader_after_the_nested_sdfg_keeps_the_barrier():
    # Reproducer: the writer sits at the top of a nested SDFG and a later node of the kernel reads the array under
    # its outer name, so another lane reads before every lane has written
    sdfg, state, nested = lanes_in_nested_sdfg_writing("reader_after_nested")
    kentry, kexit = state.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    go = state.add_access("go")
    r = state.add_tasklet("r", {"_i"}, {"_o"}, "_o = _i")
    state.add_nedge(kentry, nested, dace.Memlet())
    state.add_edge(nested, "g", go, None, dace.Memlet("go[0:32]"))
    state.add_edge(go, None, r, "_i", dace.Memlet("go[31]"))
    state.add_memlet_path(r, kexit, state.add_write("h"), src_conn="_o", memlet=dace.Memlet("h[0]"))
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert any(isinstance(n, Sync) for n, _ in sdfg.all_nodes_recursive())


def test_a_reader_in_an_outer_sequential_map_keeps_the_barrier():
    # Reproducer: the writer's nested SDFG runs in a sequential map of the outer SDFG, whose other work reads the
    # array under its outer name, so the next step may overwrite it while lanes still read it
    sdfg, state, nested = lanes_in_nested_sdfg_writing("reader_in_outer_loop")
    kentry, kexit = state.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    sentry, sexit = state.add_map("steps", {"i": "0:4"}, schedule=dace.ScheduleType.Sequential)
    r = state.add_tasklet("r", {"_i"}, {"_o"}, "_o = _i")
    state.add_nedge(kentry, sentry, dace.Memlet())
    state.add_nedge(sentry, nested, dace.Memlet())
    state.add_memlet_path(state.add_read("go"), kentry, sentry, r, dst_conn="_i", memlet=dace.Memlet("go[31]"))
    state.add_memlet_path(nested, sexit, kexit, state.add_write("go"), src_conn="g", memlet=dace.Memlet("go[0:32]"))
    state.add_memlet_path(r, sexit, kexit, state.add_write("h"), src_conn="_o", memlet=dace.Memlet("h[i]"))
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert any(isinstance(n, Sync) for n, _ in sdfg.all_nodes_recursive())


def test_a_reader_in_a_later_state_inside_the_kernel_keeps_the_barrier():
    # Reproducer: v120 review of the nested-SDFG walk. The writer's nested SDFG sits in a plain map of a middle
    # SDFG that itself runs inside the kernel; a later state of the middle SDFG reads the array, still in the kernel
    middle, state, nested = lanes_in_nested_sdfg_writing("reader_in_later_state")
    sentry, sexit = state.add_map("steps", {"i": "0:1"}, schedule=dace.ScheduleType.Default)
    state.add_nedge(sentry, nested, dace.Memlet())
    state.add_memlet_path(nested, sexit, state.add_write("go"), src_conn="g", memlet=dace.Memlet("go[0:32]"))
    later = middle.add_state_after(state, "later")
    r = later.add_tasklet("r", {"_i"}, {"_o"}, "_o = _i")
    later.add_edge(later.add_read("go"), None, r, "_i", dace.Memlet("go[31]"))
    later.add_edge(r, "_o", later.add_write("h"), None, dace.Memlet("h[0]"))
    sdfg = dace.SDFG("reader_in_later_state_kernel")
    sdfg.add_array("go", [32], dace.float64, dace.StorageType.GPU_Global)
    sdfg.add_array("h", [32], dace.float64, dace.StorageType.GPU_Global)
    outer = sdfg.add_state()
    kentry, kexit = outer.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    node = outer.add_nested_sdfg(middle, {"go"}, {"go", "h"}, symbol_mapping={})
    outer.add_memlet_path(outer.add_read("go"), kentry, node, dst_conn="go", memlet=dace.Memlet("go[0:32]"))
    for name in ("go", "h"):
        outer.add_memlet_path(node, kexit, outer.add_write(name), src_conn=name, memlet=dace.Memlet(f"{name}[0:32]"))
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert any(isinstance(n, Sync) for n, _ in sdfg.all_nodes_recursive())


def lanes_publishing_then(name: str, read_by_condition: bool) -> dace.SDFG:
    """A kernel whose lanes write ``g``, which only the control flow after them reads."""
    inner = dace.SDFG(name)
    for array in ("g", "h"):
        inner.add_array(array, [32], dace.float64, dace.StorageType.GPU_Global)
    inner.add_symbol("s", dace.float64)
    state = inner.add_state()
    state.add_mapped_tasklet(
        "lanes",
        {"t": "0:32"},
        {},
        "_o = t",
        {"_o": dace.Memlet("g[t]")},
        schedule=dace.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
    )
    if read_by_condition:
        branch = ConditionalBlock("branch")
        inner.add_node(branch)
        inner.add_edge(state, branch, dace.InterstateEdge())
        body = ControlFlowRegion("body", sdfg=inner)
        branch.add_branch(CodeBlock("g[31] > 0"), body)
        later, value = body.add_state(is_start_block=True), "1.0"
    else:
        later, value = inner.add_state_after(state, "later", assignments={"s": "g[31]"}), "s"
    w = later.add_tasklet("w", {}, {"_o"}, f"_o = {value}")
    later.add_edge(w, "_o", later.add_write("h"), None, dace.Memlet("h[0]"))
    sdfg = dace.SDFG(name + "_kernel")
    outer = sdfg.add_state()
    entry, exit_ = outer.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    node = outer.add_nested_sdfg(inner, {}, {"g", "h"}, symbol_mapping={})
    outer.add_nedge(entry, node, dace.Memlet())
    for array in ("g", "h"):
        sdfg.add_array(array, [32], dace.float64, dace.StorageType.GPU_Global)
        outer.add_memlet_path(node, exit_, outer.add_write(array), src_conn=array, memlet=dace.Memlet(f"{array}[0:32]"))
    return sdfg


def test_an_interstate_edge_reading_the_published_array_keeps_the_barrier():
    sdfg = lanes_publishing_then("read_on_an_interstate_edge", read_by_condition=False)
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert _sync_tasklets(sdfg) == 1


def test_a_branch_condition_reading_the_published_array_keeps_the_barrier():
    sdfg = lanes_publishing_then("read_in_a_branch_condition", read_by_condition=True)
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert _sync_tasklets(sdfg) == 1


def _kernel_writing_shared(name: str, inputs: set, outputs: set, out_conn: str) -> tuple[dace.SDFG, dace.SDFGState]:
    """A kernel whose tasklet (with the given connectors) writes shared memory ``s`` read by a later tasklet."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("s", [32], dace.uint64, dace.StorageType.GPU_Shared, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("kernel", {"i": "0:4"}, schedule=dace.ScheduleType.GPU_Device)
    writer = state.add_tasklet("writer", inputs, outputs, "")
    state.add_nedge(entry, writer, dace.Memlet())
    s = state.add_access("s")
    state.add_edge(writer, out_conn, s, None, dace.Memlet("s[0:32]"))
    reader = state.add_tasklet("reader", {"_i"}, {}, "")
    state.add_edge(s, None, reader, "_i", dace.Memlet("s[0]"))
    state.add_nedge(reader, exit_, dace.Memlet())
    # The pass only reads the writer's connector names, so its inputs stay unconnected
    return sdfg, state


def _sync_tasklets(sdfg: dace.SDFG) -> int:
    return sum(isinstance(n, Sync) and n.scope == SyncScope.BLOCK for n, _ in sdfg.all_nodes_recursive())


def lanes_staging_in_a_loop(read: str, extra: str = "") -> tuple[dace.SDFG, dace.SDFG]:
    """A kernel loop whose first lanes fill shared memory ``s`` and whose second lanes read ``s[read]`` into global
    memory, so only the next iteration's fill follows the reads. ``extra`` adds a barrier ``after`` the readers, or in
    a state of its own ``before`` the fill, always or in a ``branch``."""
    inner = dace.SDFG("staged_loop")
    inner.add_array("s", [33], dace.float64, dace.StorageType.GPU_Shared, transient=True)
    inner.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    loop = LoopRegion("step", "i < 4", "i", "i = 0", "i = i + 1")
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    fill_entry, fill_exit = body.add_map("fill", {"t": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    fill = body.add_tasklet("fill", {}, {"_o"}, "_o = t")
    body.add_nedge(fill_entry, fill, dace.Memlet())
    s = body.add_access("s")
    body.add_memlet_path(fill, fill_exit, s, src_conn="_o", memlet=dace.Memlet("s[t]"))
    use_entry, use_exit = body.add_map("use", {"u": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    use = body.add_tasklet("use", {"_i"}, {"_o"}, "_o = _i")
    body.add_memlet_path(s, use_entry, use, dst_conn="_i", memlet=dace.Memlet(f"s[{read}]"))
    g = body.add_write("g")
    body.add_memlet_path(use, use_exit, g, src_conn="_o", memlet=dace.Memlet("g[u]"))
    if extra in ("before", "branch"):
        region = loop
        if extra == "branch":
            choice = ConditionalBlock("sometimes")
            loop.add_node(choice, is_start_block=True)
            loop.add_edge(choice, body, dace.InterstateEdge())
            region = ControlFlowRegion("arm", sdfg=inner)
            choice.add_branch(CodeBlock("i > 2"), region)
            head = region.add_state("head", is_start_block=True)
        else:
            head = loop.add_state_before(body, "head", is_start_block=True)
        head.add_node(Sync("before_fill", scope=SyncScope.BLOCK))
    if extra == "after":
        sync = Sync("after_use", scope=SyncScope.BLOCK)
        body.add_node(sync)
        body.add_nedge(use_exit, sync, dace.Memlet())
        body.add_nedge(sync, g, dace.Memlet())
    sdfg = dace.SDFG("staged_kernel")
    sdfg.add_array("g", [32], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    kentry, kexit = state.add_map("kernel", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    nested = state.add_nested_sdfg(inner, {}, {"g"}, symbol_mapping={})
    state.add_nedge(kentry, nested, dace.Memlet())
    state.add_memlet_path(nested, kexit, state.add_write("g"), src_conn="g", memlet=dace.Memlet("g[0:32]"))
    return sdfg, inner


def barriers_after(sdfg: dace.SDFG) -> list[str]:
    """The maps a barrier follows."""
    return sorted(
        edge.src.map.label
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, Sync)
        for edge in state.in_edges(node)
        if isinstance(edge.src, dace.nodes.MapExit)
    )


# Reproducer (never remove): the next iteration of a kernel loop overwrote shared memory that slower threads were still
# reading (gpu-codegen review F8, cf795bd247)
@pytest.mark.parametrize("extra", ("", "branch"), ids=("none", "barrier in a branch"))
def test_lanes_reading_what_the_next_iteration_overwrites_are_followed_by_a_barrier(extra):
    sdfg, _ = lanes_staging_in_a_loop("u + 1", extra)
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert barriers_after(sdfg) == ["fill", "use"]


@pytest.mark.parametrize(
    "read, extra, barriers",
    (("u", "", ["fill"]), ("u + 1", "after", ["fill", "use"]), ("u + 1", "before", ["fill"])),
    ids=("own element", "barrier follows", "barrier starts the body"),
)
def test_no_second_barrier_for_lanes_that_need_none(read, extra, barriers):
    """Each thread overwrites only what it read itself, or a barrier already separates the reads from the next fill."""
    sdfg, _ = lanes_staging_in_a_loop(read, extra)
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert barriers_after(sdfg) == barriers


def test_plain_collaborative_write_is_synchronized():
    sdfg, _ = _kernel_writing_shared("smem_plain_write", {}, {"_o"}, "_o")
    DefaultSharedMemorySync().apply_pass(sdfg, None)
    assert _sync_tasklets(sdfg) == 1


def test_memory_engine_load_is_not_synchronized():
    """A TMA load (with a ``_tma_bar`` input) completes on its mbarrier: no ``__syncthreads()`` after it."""
    sdfg = _kernel_writing_shared(
        "smem_tma_write", {"_tma_bar"}, {CopyLibraryNode.OUTPUT_CONNECTOR_NAME}, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    )[0]
    DefaultSharedMemorySync().apply_pass(sdfg, None)
    assert _sync_tasklets(sdfg) == 0


def test_mbarrier_initialization_is_not_synchronized():
    """Initializing or invalidating mbarriers (a ``_tma_bar_out`` output) synchronizes itself."""
    sdfg, _ = _kernel_writing_shared("smem_mbarrier_init", {}, {"_tma_bar_out"}, "_tma_bar_out")
    DefaultSharedMemorySync().apply_pass(sdfg, None)
    assert _sync_tasklets(sdfg) == 0


def cleared_in_a_loop(reader: str) -> dace.SDFG:
    """A kernel whose loop sums ``A`` into the zeroed shared array ``S``, then copies ``S`` to ``B``: its threads together
    (``copy``), or each the last element alone (``tasklet``)."""
    sdfg, body = dace.SDFG(f"cleared_in_a_loop_{reader}"), dace.SDFG("body")
    for owner in (sdfg, body):
        for name in "AB":
            owner.add_array(name, [32], dace.int32, storage=dace.StorageType.GPU_Global)
    body.add_transient("S", [32], dace.int32, storage=dace.StorageType.GPU_Shared)
    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    body.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    total = state.add_access("S")
    total.setzero = True
    state.add_mapped_tasklet(
        "sum",
        {"t": "0:32"},
        {"a": dace.Memlet("A[t]")},
        "s = a",
        {"s": dace.Memlet("S[t]", wcr="lambda x, y: x + y")},
        schedule=dace.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
        output_nodes={"S": total},
    )
    if reader == "copy":
        state.add_nedge(total, state.add_write("B"), dace.Memlet("S[0:32]", other_subset="0:32"))
    else:
        last = state.add_tasklet("last", {"s"}, {"b"}, "b = s")
        state.add_edge(total, None, last, "s", dace.Memlet("S[31]"))
        state.add_edge(last, "b", state.add_write("B"), None, dace.Memlet("B[31]"))
    outer = sdfg.add_state()
    entry, exit_node = outer.add_map("kernel", {"block": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    call = outer.add_nested_sdfg(body, {"A"}, {"B"})
    outer.add_memlet_path(outer.add_read("A"), entry, call, dst_conn="A", memlet=dace.Memlet("A[0:32]"))
    outer.add_memlet_path(call, exit_node, outer.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:32]"))
    return sdfg


# Reproducer (never remove): the next iteration cleared shared memory that other threads still read (spcl/dace#2259,
# 3d8f519134)
@pytest.mark.parametrize("reader", ("copy", "tasklet"))
def test_shared_memory_is_cleared_after_every_thread_has_read_it(reader):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        code = "".join(obj.clean_code for obj in cleared_in_a_loop(reader).generate_code() if obj.language == "cu")
    assert "__syncthreads();" in code[code.index("for (int k") : code.index("::Reset(")]


@pytest.mark.gpu
@pytest.mark.parametrize("reader", ("copy", "tasklet"))
def test_a_loop_over_cleared_shared_memory_computes(reader):
    import cupy as cp  # Only GPU tests use CuPy

    A, B = cp.arange(32, dtype=cp.int32), cp.zeros(32, cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        cleared_in_a_loop(reader)(A=A, B=B)
    assert (B.get() == A.get()).all() if reader == "copy" else B.get()[31] == 31


def rewritten_in_a_loop(reader: str, own: bool = False) -> dace.SDFG:
    """A kernel whose loop fills the shared array ``S`` with ``A + k``, then adds it into ``B``: each thread the last
    element (``tasklet``), in a branch that only one thread takes (``guarded``), or a copy of the whole block (``copy``,
    which overwrites ``B``). With ``own``, lanes read their own element of ``S`` and nothing else does."""
    sdfg, body = dace.SDFG(f"rewritten_in_a_loop_{reader}_{own}"), dace.SDFG("body")
    for owner in (sdfg, body):
        for name in "AB":
            owner.add_array(name, [32], dace.int32, storage=dace.StorageType.GPU_Global)
    body.add_transient("S", [32], dace.int32, storage=dace.StorageType.GPU_Shared)
    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    body.add_node(loop, is_start_block=True)
    fill = loop.add_state(is_start_block=True)
    filled = fill.add_access("S")
    fill.add_mapped_tasklet(
        "fill",
        {"t": "0:32"},
        {"a": dace.Memlet("A[t]")},
        "s = a + k",
        {"s": dace.Memlet("S[t]")},
        schedule=dace.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
        output_nodes={"S": filled},
    )
    use = loop.add_state_after(fill)
    if reader == "guarded":
        branch = ConditionalBlock("one_thread")
        loop.add_node(branch)
        loop.add_edge(use, branch, dace.InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=body)
        branch.add_branch(CodeBlock("thread == 0"), arm)
        use = arm.add_state(is_start_block=True)
        body.add_symbol("thread", dace.int32)
    if own:
        use.add_mapped_tasklet(
            "use",
            {"t": "0:32"},
            {"s": dace.Memlet("S[t]")},
            "b = s",
            {"b": dace.Memlet("B[t]")},
            schedule=dace.ScheduleType.GPU_ThreadBlock,
            external_edges=True,
        )
    elif reader == "copy":
        use.add_nedge(use.add_read("S"), use.add_write("B"), dace.Memlet("S[0:32]", other_subset="0:32"))
    else:
        last = use.add_tasklet("last", {"s"}, {"b"}, "b = s")
        use.add_edge(use.add_read("S"), None, last, "s", dace.Memlet("S[31]"))
        use.add_edge(last, "b", use.add_write("B"), None, dace.Memlet("B[31]", wcr="lambda x, y: x + y"))
    outer = sdfg.add_state()
    entry, exit_node = outer.add_map("kernel", {"block": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    mapping = {"thread": "block"} if reader == "guarded" else {}
    call = outer.add_nested_sdfg(body, {"A"}, {"B"}, mapping)
    outer.add_memlet_path(outer.add_read("A"), entry, call, dst_conn="A", memlet=dace.Memlet("A[0:32]"))
    outer.add_memlet_path(call, exit_node, outer.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:32]"))
    return sdfg


def barrier_neighbors(sdfg: dace.SDFG) -> list[tuple[str, str, str]]:
    """Each barrier: the region around it and what it is between."""
    found = []
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, Sync):
            names = [
                sorted(n.map.label if isinstance(n, dace.nodes.EntryNode) else n.label for n in side)
                for side in (state.predecessors(node), state.successors(node))
            ]
            found.append((state.parent_graph.label, str(names[0]), str(names[1])))
    return found


# Reproducer (never remove): a loop overwrote shared memory that a copy or a tasklet outside of maps still read, with no
# barrier (dace-extended 1.2.1)
@pytest.mark.parametrize("reader", ("copy", "tasklet", "guarded"))
def test_shared_memory_read_outside_of_maps_is_rewritten_after_a_barrier(reader):
    sdfg = rewritten_in_a_loop(reader)
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    sdfg.validate()
    # One barrier after the fill, and one before it: in the loop, never in the branch of one thread
    found = barrier_neighbors(sdfg)
    assert sorted((region, after) for region, _, after in found) == [("loop", "['S']"), ("loop", "['fill_map']")]


def test_no_barrier_before_a_write_for_lanes_that_read_their_own_element():
    sdfg = rewritten_in_a_loop("tasklet", own=True)
    DefaultSharedMemorySync().apply_pass(sdfg, {})
    assert [after for _, _, after in barrier_neighbors(sdfg)] == ["['S']"]


@pytest.mark.gpu
@pytest.mark.parametrize("reader", ("copy", "tasklet"))
def test_a_loop_that_rewrites_shared_memory_computes(reader):
    import cupy as cp  # Only GPU tests use CuPy

    A, B = cp.arange(32, dtype=cp.int32), cp.zeros(32, cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        rewritten_in_a_loop(reader)(A=A, B=B)
    if reader == "copy":
        assert (B.get() == A.get() + 2).all()
    else:
        assert B.get()[31] % (31 * 3 + 3) == 0 and B.get()[31] > 0


if __name__ == "__main__":
    test_writes_to_smem_inside_loopregion_detects_write()
    test_writes_to_smem_inside_loopregion_absent()
    test_is_shared_memory_write_predicate()
    test_a_thread_block_map_writing_shared_memory_is_followed_by_a_block_sync()
    test_a_thread_block_map_that_forces_a_barrier_is_followed_by_a_block_sync()
    test_a_thread_block_map_publishing_global_memory_gets_a_barrier_unasked()
    test_a_thread_block_map_writing_global_memory_nothing_reads_gets_no_barrier()
    test_a_thread_block_map_in_a_loop_writing_an_unread_global_gets_no_barrier()
    test_a_loop_whose_only_reader_copies_the_published_global_keeps_the_barrier()
    test_a_reader_after_the_nested_sdfg_keeps_the_barrier()
    test_a_reader_in_an_outer_sequential_map_keeps_the_barrier()
    test_a_reader_in_a_later_state_inside_the_kernel_keeps_the_barrier()
    test_an_interstate_edge_reading_the_published_array_keeps_the_barrier()
    test_a_branch_condition_reading_the_published_array_keeps_the_barrier()
    for extra in ("", "branch"):
        test_lanes_reading_what_the_next_iteration_overwrites_are_followed_by_a_barrier(extra)
    test_no_second_barrier_for_lanes_that_need_none("u", "", ["fill"])
    test_no_second_barrier_for_lanes_that_need_none("u + 1", "after", ["fill", "use"])
    test_no_second_barrier_for_lanes_that_need_none("u + 1", "before", ["fill"])
    test_plain_collaborative_write_is_synchronized()
    test_memory_engine_load_is_not_synchronized()
    test_mbarrier_initialization_is_not_synchronized()
    for how in ("copy", "tasklet"):
        test_shared_memory_is_cleared_after_every_thread_has_read_it(how)
        test_a_loop_over_cleared_shared_memory_computes(how)
    for how in ("copy", "tasklet", "guarded"):
        test_shared_memory_read_outside_of_maps_is_rewritten_after_a_barrier(how)
    test_no_barrier_before_a_write_for_lanes_that_read_their_own_element()
    for how in ("copy", "tasklet"):
        test_a_loop_that_rewrites_shared_memory_computes(how)
