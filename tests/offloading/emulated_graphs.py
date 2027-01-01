# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Graphs that ``device_emulation_test.py`` runs with emulated device memory."""

from shared_graphs import add_branch, add_kernel

import dace
from dace import InterstateEdge, Memlet, SDFGState, nodes
from dace.libraries.blas.nodes.dot import Dot
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock

N = dace.symbol("N")


def add_dot(state: SDFGState, vector: nodes.AccessNode, result: str) -> nodes.AccessNode:
    """Adds the library node ``result[0] = dot(vector[0:2], vector[0:2])`` and returns the node of the result. The sum
    of two terms has the same bits in either order."""
    dot = Dot(f"dot_{result}")
    state.add_node(dot)
    for connector in ("_x", "_y"):
        state.add_edge(vector, None, dot, connector, Memlet(f"{vector.data}[0:2]"))
    written = state.add_access(result)
    state.add_edge(dot, "_result", written, None, Memlet(f"{result}[0]"))
    return written


def add_host_sum(state: SDFGState, inputs: list[nodes.AccessNode], output: str) -> nodes.AccessNode:
    """Adds a tasklet outside every map and returns the node of ``output``, which has the form ``name[index]``. The
    result is one plus the sum of the first elements of ``inputs``."""
    names = [f"i{index}" for index in range(len(inputs))]
    tasklet = state.add_tasklet(f"sum_{output[0]}", names, ["o"], f"o = {' + '.join([*names, '1'])}")
    for name, node in zip(names, inputs):
        state.add_edge(node, None, tasklet, name, Memlet(f"{node.data}[0]"))
    written = state.add_access(output[: output.index("[")])
    state.add_edge(tasklet, "o", written, None, Memlet(output))
    return written


def host_code_on_both_sides_of_a_dot() -> dace.SDFG:
    """``B[0] = A[0] + 1; r = dot(B[0:2], B[0:2]); C[0] = A[0] + r + 1``. Both sums read the same node of ``A``."""
    sdfg = dace.SDFG("host_code_on_both_sides_of_a_dot")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("r", [1], dace.float64)
    state = sdfg.add_state()
    shared = state.add_access("A")
    result = add_dot(state, add_host_sum(state, [shared], "B[0]"), "r")
    add_host_sum(state, [shared, result], "C[0]")
    sdfg.validate()
    return sdfg


def two_host_regions_crossed_by_two_dots() -> dace.SDFG:
    """Two sums read ``A``, and two read ``B``. A dot product leads from each pair to the other. Wrapping both pairs in
    kernels would make a cycle."""
    sdfg = dace.SDFG("two_host_regions_crossed_by_two_dots")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    for name, size in {"x": 2, "y": 2, "dot_x": 1, "dot_y": 1}.items():
        sdfg.add_transient(name, [size], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    for name in "xy":
        add_kernel(start, name, "0:2", {}, "o = i", {"o": f"{name}[i]"})
    state = sdfg.add_state_after(start, "main")
    first, second = state.add_access("A"), state.add_access("B")
    dot_x = add_dot(state, add_host_sum(state, [first], "x[0]"), "dot_x")
    dot_y = add_dot(state, add_host_sum(state, [second], "y[0]"), "dot_y")
    add_host_sum(state, [second, dot_x], "C[0]")
    add_host_sum(state, [first, dot_y], "C[1]")
    sdfg.validate()
    return sdfg


def dot_over_a_value_the_host_reads_first() -> dace.SDFG:
    """``B[0] = r + 1; r = dot(A[0:2], A[0:2]); C[0] = r + 1``, as in minife. An empty memlet puts the first read of
    ``r`` before its write."""
    sdfg = dace.SDFG("dot_over_a_value_the_host_reads_first")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("r", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    add_dot(start, start.add_access("A"), "r")
    state = sdfg.add_state_after(start, "main")
    old = add_host_sum(state, [state.add_access("r")], "B[0]")
    new = add_dot(state, state.add_access("A"), "r")
    state.add_nedge(state.predecessors(old)[0], new, Memlet())
    add_host_sum(state, [new], "C[0]")
    sdfg.validate()
    return sdfg


def nested_kernel_reading_a_host_value() -> dace.SDFG:
    """The host computes ``x = A[0] + 1``. A second host sum and a kernel in a nested SDFG read ``x``."""
    body = dace.SDFG("body")
    body.add_array("x", [1], dace.float64)
    body.add_array("C", [N], dace.float64)
    add_kernel(body.add_state(), "spread", "0:N", {"a": "x[0]"}, "o = a", {"o": "C[i]"})
    sdfg = dace.SDFG("nested_kernel_reading_a_host_value")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("x", [1], dace.float64)
    state = sdfg.add_state()
    *_, exit_node = add_kernel(state, "fill", "0:N", {}, "o = i", {"o": "A[i]"})
    value = add_host_sum(state, [state.successors(exit_node)[0]], "x[0]")
    add_host_sum(state, [value], "B[0]")
    call = state.add_nested_sdfg(body, {"x"}, {"C"}, symbol_mapping={"N": "N"})
    state.add_edge(value, None, call, "x", Memlet("x[0]"))
    state.add_edge(call, "C", state.add_write("C"), None, Memlet("C[0:N]"))
    sdfg.validate()
    return sdfg


def host_work_between_the_kernels_of_a_host_map() -> dace.SDFG:
    """``for h: T = A[4 * h : 4 * h + 4]; T[0] += 1; B[4 * h : 4 * h + 4] = 2 * T``."""
    sdfg = dace.SDFG("host_work_between_the_kernels_of_a_host_map")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("host", {"h": "0:2"})
    first, first_exit = state.add_map("first", {"i": "0:4"})
    second, second_exit = state.add_map("second", {"i": "0:4"})
    copy = state.add_tasklet("copy", ["a"], ["t"], "t = a")
    double = state.add_tasklet("double", ["t"], ["b"], "b = 2 * t")
    filled = state.add_access("T")
    state.add_memlet_path(state.add_read("A"), entry, first, copy, dst_conn="a", memlet=Memlet("A[4 * h + i]"))
    state.add_memlet_path(copy, first_exit, filled, src_conn="t", memlet=Memlet("T[i]"))
    changed = add_host_sum(state, [filled], "T[0]")
    state.add_memlet_path(changed, second, double, dst_conn="t", memlet=Memlet("T[i]"))
    state.add_memlet_path(
        double, second_exit, exit_node, state.add_write("B"), src_conn="b", memlet=Memlet("B[4 * h + i]")
    )
    sdfg.validate()
    return sdfg


def kernel_in_a_host_map_summing_into_a_scalar() -> dace.SDFG:
    """``s = 0; for h: s += sum(range(4)); B[0] = s + 1``. A kernel computes the inner sum."""
    sdfg = dace.SDFG("kernel_in_a_host_map_summing_into_a_scalar")
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    zero = start.add_tasklet("zero", [], ["o"], "o = 0")
    start.add_edge(zero, "o", start.add_write("s"), None, Memlet("s[0]"))
    state = sdfg.add_state_after(start, "sum")
    entry, exit_node = state.add_map("host", {"h": "0:2"})
    inner, inner_exit = state.add_map("inner", {"i": "0:4"})
    term = state.add_tasklet("term", [], ["o"], "o = i")
    state.add_nedge(entry, inner, Memlet())
    state.add_nedge(inner, term, Memlet())
    total = Memlet("s[0]", wcr="lambda x, y: x + y")
    state.add_memlet_path(term, inner_exit, exit_node, state.add_write("s"), src_conn="o", memlet=total)
    end = sdfg.add_state_after(state, "end")
    add_host_sum(end, [end.add_read("s")], "B[0]")
    sdfg.validate()
    return sdfg


def block_bound_read_on_the_host(in_condition: bool) -> dace.SDFG:
    """A host tasklet loads ``e`` from a table that the kernels read too. A nested SDFG in the map over the blocks uses
    ``e`` as the extent of its kernel or in a condition, as in ICON."""
    body = dace.SDFG("body")
    body.add_scalar("e", dace.int32)
    body.add_array("table", [4], dace.int32)
    body.add_symbol("h", dace.int64)
    for name in "AB":
        body.add_array(name, [N], dace.float64)
    head = body.add_state("head", is_start_block=True)
    if in_condition:
        guard, arm = add_branch(body, head, "h + 2 < e")
        work = arm.add_state("work", is_start_block=True)
    else:
        body.add_symbol("end", dace.int32)
        work = body.add_state_after(head, "work", assignments={"end": "e"})
    add_kernel(
        work,
        "scale",
        "0:4" if in_condition else "0:end",
        {"a": "A[4 * h + i]", "t": "table[0]"},
        "o = a * t",
        {"o": "B[4 * h + i]"},
    )

    sdfg = dace.SDFG("block_bound_read_on_the_host")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("table", [4], dace.int32)
    sdfg.add_scalar("e", dace.int32, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    add_kernel(start, "table", "0:4", {}, "o = i + 1", {"o": "table[i]"})
    state = sdfg.add_state_after(start, "main")
    table, bound = state.add_read("table"), state.add_access("e")
    load = state.add_tasklet("load", ["t"], ["o"], "o = t")
    state.add_edge(table, None, load, "t", Memlet("table[2]"))
    state.add_edge(load, "o", bound, None, Memlet("e[0]"))
    entry, exit_node = state.add_map("host", {"h": "0:2"})
    call = state.add_nested_sdfg(body, {"e", "table", "A"}, {"B"}, symbol_mapping={"h": "h", "N": "N"})
    for source, memlet in ((bound, "e[0]"), (table, "table[0:4]"), (state.add_read("A"), "A[0:N]")):
        state.add_memlet_path(source, entry, call, dst_conn=source.data, memlet=Memlet(memlet))
    state.add_memlet_path(call, exit_node, state.add_write("B"), src_conn="B", memlet=Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


def host_map_over_two_parameters() -> dace.SDFG:
    """``for g, h: B[4 * g + 2 * h + i] = 2 * A[4 * g + 2 * h + i]``. A kernel runs over the two values of ``i``."""
    sdfg = dace.SDFG("host_map_over_two_parameters")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("host", {"g": "0:2", "h": "0:2"})
    inner, inner_exit = state.add_map("inner", {"i": "0:2"})
    double = state.add_tasklet("double", ["a"], ["b"], "b = 2 * a")
    element = "4 * g + 2 * h + i"
    state.add_memlet_path(state.add_read("A"), entry, inner, double, dst_conn="a", memlet=Memlet(f"A[{element}]"))
    state.add_memlet_path(
        double, inner_exit, exit_node, state.add_write("B"), src_conn="b", memlet=Memlet(f"B[{element}]")
    )
    sdfg.validate()
    return sdfg


def loop_until_a_sum_is_small() -> dace.SDFG:
    """``total = 2; while total > 1: A = A / 2; total = sum(A)``. Kernels compute both statements. The loop ends after
    20 iterations."""
    sdfg = dace.SDFG("loop_until_a_sum_is_small")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_scalar("total", dace.float64, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    two = start.add_tasklet("two", [], ["o"], "o = 2")
    start.add_edge(two, "o", start.add_write("total"), None, Memlet("total[0]"))
    sdfg.add_symbol("k", dace.int64)
    loop = LoopRegion("until_small", "total > 1 and k < 20")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, InterstateEdge(assignments={"k": "0"}))
    halve = loop.add_state("halve", is_start_block=True)
    add_kernel(halve, "halve", "0:N", {"a": "A[i]"}, "o = a / 2", {"o": "A[i]"})
    add_up = loop.add_state_after(halve, "add_up", assignments={"k": "k + 1"})
    reduce = add_up.add_reduce("lambda x, y: x + y", None, 0)
    add_up.add_edge(add_up.add_read("A"), None, reduce, None, Memlet("A[0:N]"))
    add_up.add_edge(reduce, None, add_up.add_write("total"), None, Memlet("total[0]"))
    sdfg.validate()
    return sdfg


def kernel_overwriting_the_element_it_divides_by() -> dace.SDFG:
    """``p = A[0]; A = A / p`` in one state. A kernel computes the division."""
    sdfg = dace.SDFG("kernel_overwriting_the_element_it_divides_by")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_scalar("p", dace.float64, transient=True)
    state = sdfg.add_state()
    values, pivot = state.add_read("A"), state.add_access("p")
    state.add_nedge(values, pivot, Memlet("A[0] -> [0]"))
    entry, exit_node = state.add_map("divide", {"i": "0:N"})
    divide = state.add_tasklet("divide", ["a", "d"], ["o"], "o = a / d")
    state.add_memlet_path(values, entry, divide, dst_conn="a", memlet=Memlet("A[i]"))
    state.add_memlet_path(pivot, entry, divide, dst_conn="d", memlet=Memlet("p[0]"))
    state.add_memlet_path(divide, exit_node, state.add_write("A"), src_conn="o", memlet=Memlet("A[i]"))
    sdfg.validate()
    return sdfg


def transient_filled_by_copies_in_a_loop() -> dace.SDFG:
    """``for i: T[i] = A[i]``, then ``B = 2 * T``. The first part consists of copies outside every map, and the second
    is a kernel."""
    sdfg = dace.SDFG("transient_filled_by_copies_in_a_loop")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    loop = LoopRegion("fill", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    copy = loop.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("A"), copy.add_write("T"), Memlet("A[i] -> [i]"))
    add_kernel(sdfg.add_state_after(loop, "double"), "double", "0:N", {"t": "T[i]"}, "o = 2 * t", {"o": "B[i]"})
    sdfg.validate()
    return sdfg


def transient_of_an_arm_that_returns() -> dace.SDFG:
    """``if c > 2: T[0] = A[0]; B[0] = T[0]; return``, then ``T = A; B = 2 * T``. The arm consists of copies outside
    every map, and the rest runs in kernels."""
    sdfg = dace.SDFG("transient_of_an_arm_that_returns")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    guard.add_branch(CodeBlock("c > 2"), arm)
    copy = arm.add_state("copy", is_start_block=True)
    first = copy.add_access("T")
    copy.add_nedge(copy.add_read("A"), first, Memlet("A[0] -> [0]"))
    copy.add_nedge(first, copy.add_write("B"), Memlet("T[0] -> [0]"))
    leave = ReturnBlock("leave")
    arm.add_node(leave)
    arm.add_edge(copy, leave, InterstateEdge())
    fill = sdfg.add_state_after(guard, "fill")
    add_kernel(fill, "fill", "0:N", {"a": "A[i]"}, "o = a", {"o": "T[i]"})
    add_kernel(sdfg.add_state_after(fill, "double"), "double", "0:N", {"t": "T[i]"}, "o = 2 * t", {"o": "B[i]"})
    sdfg.validate()
    return sdfg


def kernel_with_a_one_iteration_inner_map() -> dace.SDFG:
    """A map around a map with one iteration. The inner map writes and reads the length-1 transient ``acc``."""
    sdfg = dace.SDFG("kernel_with_a_one_iteration_inner_map")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("B", [256], dace.float64)
    sdfg.add_array("acc", [1], dace.float64, transient=True)
    state = sdfg.add_state("kernel")
    outer_entry, outer_exit = state.add_map("device", {"i": "0:256"})
    inner_entry, inner_exit = state.add_map("once", {"k": "0:1"})
    double = state.add_tasklet("double", {"inp": None}, {"out": None}, "out = inp * 2.0")
    acc = state.add_access("acc")
    bump = state.add_tasklet("bump", {"inp": None}, {"out": None}, "out = inp + 1.0")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, double, dst_conn="inp", memlet=dace.Memlet("A[i]")
    )
    state.add_edge(double, "out", acc, None, dace.Memlet("acc[0]"))
    state.add_edge(acc, None, bump, "inp", dace.Memlet("acc[0]"))
    state.add_memlet_path(
        bump, inner_exit, outer_exit, state.add_write("B"), src_conn="out", memlet=dace.Memlet("B[i]")
    )
    sdfg.validate()
    return sdfg
