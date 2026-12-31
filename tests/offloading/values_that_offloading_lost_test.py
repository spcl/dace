# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Values that a kernel or host code computed and that offloading dropped. All found by fuzzing the offloading."""

import pytest

import dace
from dace import nodes
from dace.dtypes import AllocationLifetime
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.constant_tables import literal_fills

GPU = dace.StorageType.GPU_Global


def copies(sdfg: dace.SDFG) -> set[tuple[str, str]]:
    return {
        (edge.src.data, edge.dst.data)
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
    }


# Reproducer (never remove): one popped element counted as a full overwrite of A[0:N] (regression after 1.2.1)
def test_a_stream_popped_into_an_array_keeps_what_the_kernel_wrote():
    sdfg = dace.SDFG("stream_pop")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_stream("S", dace.float64, transient=True, buffer_size=16)
    kernel = sdfg.add_state(is_start_block=True)
    kernel.add_mapped_tasklet(
        "copy", {"i": "0:256"}, {"b": dace.Memlet("B[i]")}, "o = b", {"o": dace.Memlet("A[i]")}, external_edges=True
    )
    host = sdfg.add_state_after(kernel)
    push, stream = host.add_tasklet("push", {}, {"o"}, "o = 5"), host.add_access("S")
    host.add_edge(push, "o", stream, None, dace.Memlet("S[0]"))
    host.add_nedge(stream, host.add_write("A"), dace.Memlet("A[0:256]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert ("A_gpu", "A") in copies(sdfg)


# Reproducer (never remove): all threads wrote one ``q`` in device memory (in 1.2.1 too)
def test_a_private_scalar_that_host_code_names_too_stays_private():
    sdfg = dace.SDFG("private_and_reused")
    for name in "ABC":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_scalar("q", dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("kernel", {"i": "0:256"})
    add, double = (
        state.add_tasklet("add", {"x"}, {"o"}, "o = x + 1"),
        state.add_tasklet("double", {"x"}, {"o"}, "o = 2 * x"),
    )
    private = state.add_access("q")
    state.add_memlet_path(state.add_read("A"), entry, add, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_edge(add, "o", private, None, dace.Memlet("q[0]"))
    state.add_edge(private, None, double, "x", dace.Memlet("q[0]"))
    state.add_memlet_path(double, exit_node, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(state, loop, dace.InterstateEdge())
    host = loop.add_state(is_start_block=True)
    read, write = host.add_tasklet("read", {"x"}, {"o"}, "o = x"), host.add_tasklet("write", {"x"}, {"o"}, "o = x")
    shared = host.add_access("q")
    host.add_edge(host.add_read("C"), None, read, "x", dace.Memlet("C[0]"))
    host.add_edge(read, "o", shared, None, dace.Memlet("q[0]"))
    host.add_edge(shared, None, write, "x", dace.Memlet("q[0]"))
    host.add_edge(write, "o", host.add_write("C"), None, dace.Memlet("C[1]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.arrays[private.data].storage != GPU


# Reproducer (never remove): the loop became a nested SDFG that takes ``q``, so ``q`` was no private name (seed 1329)
def test_a_private_scalar_that_a_serial_loop_names_too_stays_private():
    sdfg = dace.SDFG("private_and_in_a_serial_loop")
    for name in "ABC":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_scalar("q", dace.float64, transient=True)
    outer, serial = (
        LoopRegion("outer", "t < 9", "t", "t = 0", "t = t + 1"),
        LoopRegion("serial", "k < 3", "k", "k = 0", "k = k + 1"),
    )
    sdfg.add_node(outer, is_start_block=True)
    beside = outer.add_state(is_start_block=True)
    beside.add_mapped_tasklet("one", {"i": "0:256"}, {}, "o = 1", {"o": dace.Memlet("C[i]")}, external_edges=True)
    outer.add_node(serial)
    outer.add_edge(beside, serial, dace.InterstateEdge())
    kernel = sdfg.add_state_after(outer)
    entry, exit_node = kernel.add_map("kernel", {"i": "0:256"})
    for state, target, scope in (
        (serial.add_state(is_start_block=True), "C[k]", ()),
        (kernel, "B[i]", (entry, exit_node)),
    ):
        load, store = (
            state.add_tasklet("load", {"x"}, {"o"}, "o = x"),
            state.add_tasklet("store", {"x"}, {"o"}, "o = x"),
        )
        q, element = state.add_access("q"), "A[i]" if scope else "A[k]"
        state.add_memlet_path(state.add_read("A"), *scope[:1], load, dst_conn="x", memlet=dace.Memlet(element))
        state.add_edge(load, "o", q, None, dace.Memlet("q[0]"))
        state.add_edge(q, None, store, "x", dace.Memlet("q[0]"))
        state.add_memlet_path(store, *scope[1:], state.add_write(target[0]), src_conn="o", memlet=dace.Memlet(target))
    sdfg.apply_gpu_transformations(simplify=False)
    (state,) = [state for state in sdfg.states() if entry in state.nodes()]
    (private,) = [node for node in state.scope_children()[entry] if isinstance(node, nodes.AccessNode)]
    assert sdfg.arrays[private.data].storage != GPU


# Reproducer (never remove): the kernel added to a device copy that nothing filled (in 1.2.1 too)
def test_a_kernel_that_adds_to_a_scalar_argument_starts_from_its_value():
    sdfg = dace.SDFG("scalar_argument")
    sdfg.add_symbol("c", dace.int64)
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_scalar("s", dace.float64)
    before, branch = sdfg.add_state(is_start_block=True), ConditionalBlock("branch")
    sdfg.add_node(branch)
    sdfg.add_edge(before, branch, dace.InterstateEdge())
    host_arm, kernel_arm = ControlFlowRegion("host_arm", sdfg=sdfg), ControlFlowRegion("kernel_arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("c > 0"), host_arm)
    branch.add_branch(None, kernel_arm)
    host = host_arm.add_state(is_start_block=True)
    host.add_edge(host.add_tasklet("two", {}, {"o"}, "o = 2"), "o", host.add_write("s"), None, dace.Memlet("s[0]"))
    kernel_arm.add_state(is_start_block=True).add_mapped_tasklet(
        "sum",
        {"i": "0:256"},
        {"a": dace.Memlet("A[i]")},
        "o = a",
        {"o": dace.Memlet("s[0]", wcr="lambda x, y: x + y")},
        external_edges=True,
    )
    after = sdfg.add_state()
    sdfg.add_edge(branch, after, dace.InterstateEdge())
    after.add_nedge(after.add_read("s"), after.add_write("B"), dace.Memlet("s[0]"))
    sdfg.apply_gpu_transformations(simplify=False)
    made = copies(sdfg)
    (added_to,) = {
        node.data
        for state in kernel_arm.all_control_flow_blocks()
        if isinstance(state, dace.SDFGState)
        for node in state.data_nodes()
        if any(edge.data.wcr is not None for edge in state.in_edges(node))
    }
    # Every container on the way from the argument to the sum is filled
    reached, grown = {"s"}, True
    while grown:
        new = {target for source, target in made if source in reached} - reached
        reached, grown = reached | new, bool(new)
    assert added_to in reached


def external_table(kernel: bool) -> dace.SDFG:
    sdfg = dace.SDFG(f"external_{int(kernel)}")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_transient("T", [2], dace.float64, lifetime=AllocationLifetime.External)
    if kernel:
        sdfg.add_state(is_start_block=True).add_mapped_tasklet(
            "fill", {"i": "0:2"}, {"a": dace.Memlet("A[i]")}, "o = a", {"o": dace.Memlet("T[i]")}, external_edges=True
        )
    state = sdfg.add_state(is_start_block=not kernel) if not kernel else sdfg.add_state_after(sdfg.start_block)
    table = state.add_write("T")
    for index in range(1 if kernel else 2):
        store = state.add_tasklet(f"store_{index}", {}, {"o"}, f"o = {index}.5")
        state.add_edge(store, "o", table, None, dace.Memlet(f"T[{index}]"))
    return sdfg


# Reproducer (never remove): the caller's memory was never written (in 1.2.1 too)
def test_a_table_in_memory_of_the_caller_is_no_constant():
    assert not literal_fills(external_table(kernel=False))


# Reproducer (never remove): the last write of the host stayed in the copy (in 1.2.1 too)
def test_external_memory_gets_the_last_write_of_the_host():
    sdfg = external_table(kernel=True)
    sdfg.apply_gpu_transformations(simplify=False)
    (last,) = sdfg.sink_nodes()
    assert "T" in {node.data for node in last.data_nodes() if last.in_degree(node)}


# Reproducer (never remove): KeyError, the split for the range of ``second`` moved ``first`` into another state (seed 64)
def test_a_kernel_that_an_earlier_split_moved_is_still_found():
    sdfg = dace.SDFG("range_from_a_kernel")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_array("m", [2], dace.int64)
    sdfg.add_transient("n", [2], dace.int64)
    state = sdfg.add_state()
    values, size = state.add_read("B"), state.add_access("n")  # ``second`` is found first
    entry, exit_node = state.add_map("second", {"i": "0:end"})
    entry.add_in_connector("end")
    copy = state.add_tasklet("copy", {"b"}, {"o"}, "o = b")
    state.add_edge(size, None, entry, "end", dace.Memlet("n[1]"))
    state.add_memlet_path(values, entry, copy, dst_conn="b", memlet=dace.Memlet("B[i]"))
    state.add_memlet_path(copy, exit_node, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    state.add_mapped_tasklet(
        "first",
        {"i": "0:2"},
        {"a": dace.Memlet("m[i]")},
        "o = a",
        {"o": dace.Memlet("n[i]")},
        output_nodes={"n": size},
        external_edges=True,
    )
    sdfg.apply_gpu_transformations(simplify=False)
    assert ("n", "n_host") in copies(sdfg)


# Reproducer (never remove): arms that use it on different sides first, so it counted as empty (seeds 1085 and 1136)
def test_a_persistent_array_that_an_arm_writes_in_part_is_copied_in():
    sdfg = dace.SDFG("persistent_in_two_arms")
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_transient("P", [256], dace.float64, lifetime=AllocationLifetime.Persistent)
    before = sdfg.add_state(is_start_block=True)
    branch = ConditionalBlock("arms")
    sdfg.add_node(branch)
    sdfg.add_edge(before, branch, dace.InterstateEdge())
    host_arm, kernel_arm = ControlFlowRegion("host", sdfg=sdfg), ControlFlowRegion("kernel", sdfg=sdfg)
    branch.add_branch(CodeBlock("c > 0"), host_arm)
    branch.add_branch(None, kernel_arm)
    host = host_arm.add_state(is_start_block=True)
    read = host.add_tasklet("read", {"p"}, {"o"}, "o = p")
    host.add_edge(host.add_read("P"), None, read, "p", dace.Memlet("P[0]"))
    host.add_edge(read, "o", host.add_write("A"), None, dace.Memlet("A[0]"))
    kernel_arm.add_state(is_start_block=True).add_mapped_tasklet(
        "part", {"i": "0:255"}, {}, "o = 1", {"o": dace.Memlet("P[i]")}, external_edges=True
    )
    sdfg.apply_gpu_transformations(simplify=False)
    assert {("P", "P_gpu"), ("P_gpu", "P")} <= copies(sdfg)


# Reproducer (never remove): ValueError, ``L`` was made a scalar before the kernel that writes it existed (fuzzing)
def test_a_host_value_that_a_later_round_writes_on_the_device_is_an_array_again():
    sdfg = dace.SDFG("host_value_then_device_value")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_transient("L", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_symbol("z", dace.float64)
    start = sdfg.add_state(is_start_block=True)
    for name in ("L", "s"):
        one = start.add_tasklet(f"one_{name}", {}, {"o"}, "o = 1")
        start.add_edge(one, "o", start.add_write(name), None, dace.Memlet(f"{name}[0]"))
    state = sdfg.add_state_after(start, assignments={"z": "L[0]"})
    total = state.add_access("s")
    state.add_mapped_tasklet(
        "sum",
        {"i": "0:256"},
        {"a": dace.Memlet("A[i]")},
        "o = a",
        {"o": dace.Memlet("s[0]", wcr="lambda x, y: x + y")},
        output_nodes={"s": total},
        external_edges=True,
    )
    add = state.add_tasklet("add", {"a"}, {"o"}, "o = a + z")
    state.add_edge(total, None, add, "a", dace.Memlet("s[0]"))
    state.add_edge(add, "o", state.add_write("L"), None, dace.Memlet("L[0]"))
    end = sdfg.add_state_after(state)
    end.add_nedge(end.add_read("L"), end.add_write("B"), dace.Memlet("L[0]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert all(isinstance(sdfg.arrays[name], dace.data.Array) for name in ("L", "s"))


# Reproducer (never remove): the error did not say what to change (fuzzing), and the change it names has to work
@pytest.mark.parametrize("in_a_tasklet", [False, True])
def test_a_copy_that_adds_the_value_of_a_kernel_is_refused_with_advice(in_a_tasklet):
    sdfg = dace.SDFG("add_a_maximum")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    start = sdfg.add_state(is_start_block=True)
    start.add_edge(start.add_tasklet("zero", {}, {"o"}, "o = 0"), "o", start.add_write("s"), None, dace.Memlet("s[0]"))
    kernel = sdfg.add_state_after(start)
    kernel.add_mapped_tasklet(
        "maximum",
        {"i": "0:256"},
        {"a": dace.Memlet("A[i]")},
        "o = a",
        {"o": dace.Memlet("s[0]", wcr="lambda x, y: max(x, y)")},
        external_edges=True,
    )
    state = sdfg.add_state_after(kernel)
    value, result = state.add_read("s"), state.add_write("B")
    if in_a_tasklet:
        add = state.add_tasklet("add", {"a"}, {"o"}, "o = a")
        state.add_edge(value, None, add, "a", dace.Memlet("s[0]"))
        state.add_edge(add, "o", result, None, dace.Memlet("B[1]", wcr="lambda x, y: x + y"))
        sdfg.apply_gpu_transformations(simplify=False)
    else:
        state.add_nedge(value, result, dace.Memlet("s[0] -> [1]", wcr="lambda x, y: x + y"))
        with pytest.raises(ValueError, match="add it in a tasklet instead"):
            sdfg.apply_gpu_transformations(simplify=False)


def structure_read_by_a_map() -> dace.SDFG:
    sdfg = dace.SDFG("structure_in_a_map")
    sdfg.add_array("B", [256], dace.float64)
    sdfg.add_datadesc("s", dace.data.Structure({"values": dace.float64[256]}, name="Values"))
    sdfg.add_view("v", [256], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("v")
    state.add_edge(state.add_read("s"), None, view, "views", dace.Memlet("s.values[0:256]"))
    state.add_mapped_tasklet(
        "read",
        {"i": "0:256"},
        {"x": dace.Memlet("v[i]")},
        "o = x",
        {"o": dace.Memlet("B[i]")},
        input_nodes={"v": view},
        external_edges=True,
    )
    return sdfg


# Reproducer (never remove): the kernel got ``&s->values[0]``, a pointer into host memory (in 1.2.1 too)
def test_a_structure_of_the_host_in_a_kernel_is_refused():
    with pytest.raises(NotImplementedError, match="'s', a structure in host memory"):
        structure_read_by_a_map().apply_gpu_transformations(simplify=False)


def test_a_structure_that_no_kernel_uses_is_no_reason_to_refuse():
    sdfg = structure_read_by_a_map()
    sdfg.add_state_after(sdfg.start_state).add_mapped_tasklet(
        "kernel", {"i": "0:256"}, {}, "o = 1", {"o": dace.Memlet("B[i]")}, external_edges=True
    )
    (read,) = [
        node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry) and "read" in node.label
    ]
    sdfg.apply_gpu_transformations(simplify=False, host_maps=[read])
    assert sdfg.arrays["v"].storage != GPU


if __name__ == "__main__":
    test_a_stream_popped_into_an_array_keeps_what_the_kernel_wrote()
    test_a_private_scalar_that_host_code_names_too_stays_private()
    test_a_private_scalar_that_a_serial_loop_names_too_stays_private()
    test_a_kernel_that_adds_to_a_scalar_argument_starts_from_its_value()
    test_a_table_in_memory_of_the_caller_is_no_constant()
    test_external_memory_gets_the_last_write_of_the_host()
    test_a_kernel_that_an_earlier_split_moved_is_still_found()
    test_a_persistent_array_that_an_arm_writes_in_part_is_copied_in()
    test_a_host_value_that_a_later_round_writes_on_the_device_is_an_array_again()
    test_a_copy_that_adds_the_value_of_a_kernel_is_refused_with_advice(False)
    test_a_copy_that_adds_the_value_of_a_kernel_is_refused_with_advice(True)
    test_a_structure_of_the_host_in_a_kernel_is_refused()
    test_a_structure_that_no_kernel_uses_is_no_reason_to_refuse()
