# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Graphs and helpers of more than one offloading test."""

from typing import NamedTuple

import dace
from dace import InterstateEdge, Memlet, SDFGState, nodes
from dace.libraries.blas.nodes.dot import Dot
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToAccelerator

N = dace.symbol("N")


def map_guids(sdfg: dace.SDFG, label: str) -> list[str]:
    """The GUIDs of the maps of ``sdfg`` with that label, nested SDFGs included."""
    maps = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    return [entry.guid for entry in maps if entry.map.label == label]


def offloaded(sdfg: dace.SDFG) -> dace.SDFG:
    """``sdfg`` itself, offloaded."""
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


class Copy(NamedTuple):
    """An edge between two access nodes, in a state of ``region``."""

    source: str
    target: str
    region: ControlFlowRegion


def copies(region: ControlFlowRegion) -> list[Copy]:
    """Every copy in ``region``, the regions and the SDFGs nested in it included."""
    return [
        Copy(node.data, edge.dst.data, state.parent_graph)
        for node, state in region.all_nodes_recursive()
        if isinstance(node, nodes.AccessNode)
        for edge in state.out_edges(node)
        if isinstance(edge.dst, nodes.AccessNode)
    ]


def in_a_loop(region: ControlFlowRegion) -> bool:
    while not isinstance(region, (LoopRegion, dace.SDFG)):
        region = region.parent_graph
    return isinstance(region, LoopRegion)


@dace.program
def loop_then_host_read(A: dace.float64[N], B: dace.float64[N]):
    for k in range(3):
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
    s = A[0]
    if s > 2.0:
        B[0] = s


def host_write_then_kernel_arm() -> dace.SDFG:
    """``if c > 0: A[0] = 5; B = A + 1`` (a host state, then a kernel), then ``C = 2 * A`` in a kernel."""
    sdfg = dace.SDFG("host_write_then_kernel_arm")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard)
    sdfg.add_edge(start, guard, InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    guard.add_branch(CodeBlock("c > 0"), arm)
    write = arm.add_state("host_write", is_start_block=True)
    five = write.add_tasklet("five", {}, {"o"}, "o = 5.0")
    write.add_edge(five, "o", write.add_write("A"), None, Memlet("A[0]"))
    arm.add_state_after(write, "kernel_b").add_mapped_tasklet(
        "b", {"i": "0:N"}, {"a": Memlet("A[i]")}, "o = a + 1", {"o": Memlet("B[i]")}, external_edges=True
    )
    after = sdfg.add_state("kernel_c")
    sdfg.add_edge(guard, after, InterstateEdge())
    after.add_mapped_tasklet(
        "c", {"i": "0:N"}, {"a": Memlet("A[i]")}, "o = a * 2", {"o": Memlet("C[i]")}, external_edges=True
    )
    sdfg.validate()
    return sdfg


def add_dot(state: SDFGState, vector: nodes.AccessNode, result: str) -> nodes.AccessNode:
    """``result[0] = dot(vector[0:2], vector[0:2])``, a library node that runs on the device; returns the result's node.
    Two terms add up to the same bits in either order."""
    dot = Dot(f"dot_{result}")
    state.add_node(dot)
    for connector in ("_x", "_y"):
        state.add_edge(vector, None, dot, connector, Memlet(f"{vector.data}[0:2]"))
    written = state.add_access(result)
    state.add_edge(dot, "_result", written, None, Memlet(f"{result}[0]"))
    return written


def add_host_sum(state: SDFGState, inputs: list[nodes.AccessNode], output: str) -> nodes.AccessNode:
    """``output`` (``name[index]``) is one more than the sum of the first elements of ``inputs``, computed by a tasklet
    outside every map; returns the output's node."""
    names = [f"i{index}" for index in range(len(inputs))]
    tasklet = state.add_tasklet(f"sum_{output[0]}", names, ["o"], f"o = {' + '.join([*names, '1'])}")
    for name, node in zip(names, inputs):
        state.add_edge(node, None, tasklet, name, Memlet(f"{node.data}[0]"))
    written = state.add_access(output[: output.index("[")])
    state.add_edge(tasklet, "o", written, None, Memlet(output))
    return written


def host_code_on_both_sides_of_a_dot() -> dace.SDFG:
    """``B[0] = A[0] + 1; r = dot(B[0:2], B[0:2]); C[0] = A[0] + r + 1``: both sums read one node of ``A``."""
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
    """Two pairs of host sums, one pair per shared input, and a dot from each pair to the other: a kernel around
    either pair is fine, kernels around both wait for each other."""
    sdfg = dace.SDFG("two_host_regions_crossed_by_two_dots")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    for name, size in {"x": 2, "y": 2, "dot_x": 1, "dot_y": 1}.items():
        sdfg.add_transient(name, [size], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    for name in "xy":
        start.add_mapped_tasklet(name, {"i": "0:2"}, {}, "o = i", {"o": Memlet(f"{name}[i]")}, external_edges=True)
    state = sdfg.add_state_after(start, "main")
    first, second = state.add_access("A"), state.add_access("B")
    dot_x = add_dot(state, add_host_sum(state, [first], "x[0]"), "dot_x")
    dot_y = add_dot(state, add_host_sum(state, [second], "y[0]"), "dot_y")
    add_host_sum(state, [second, dot_x], "C[0]")
    add_host_sum(state, [first, dot_y], "C[1]")
    sdfg.validate()
    return sdfg


def dot_over_a_value_the_host_reads_first() -> dace.SDFG:
    """minife: ``B[0] = r + 1; r = dot(A[0:2], A[0:2]); C[0] = r + 1``, the write of ``r`` ordered after its first read."""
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
    """``x = A[0] + 1`` on the host, read by a second host sum and by a nested SDFG that holds a kernel."""
    body = dace.SDFG("body")
    body.add_array("x", [1], dace.float64)
    body.add_array("C", [N], dace.float64)
    body.add_state().add_mapped_tasklet(
        "spread", {"i": "0:N"}, {"a": Memlet("x[0]")}, "o = a", {"o": Memlet("C[i]")}, external_edges=True
    )
    sdfg = dace.SDFG("nested_kernel_reading_a_host_value")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("x", [1], dace.float64)
    state = sdfg.add_state()
    *_, exit_node = state.add_mapped_tasklet(
        "fill", {"i": "0:N"}, {}, "o = i", {"o": Memlet("A[i]")}, external_edges=True
    )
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
    """``s = 0; for h: s += sum(range(4)); B[0] = s + 1``, the sum over the range in a kernel."""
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
    """ICON's block bound: a host tasklet loads ``e`` from a table that the kernels read too, and the body of the map
    over the blocks reads it as the extent of its kernel, or in a branch condition."""
    body = dace.SDFG("body")
    body.add_scalar("e", dace.int32)
    body.add_array("table", [4], dace.int32)
    body.add_symbol("h", dace.int64)
    for name in "AB":
        body.add_array(name, [N], dace.float64)
    head = body.add_state("head", is_start_block=True)
    if in_condition:
        guard = ConditionalBlock("guard")
        body.add_node(guard)
        body.add_edge(head, guard, InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=body)
        guard.add_branch(CodeBlock("h + 2 < e"), arm)
        work = arm.add_state("work", is_start_block=True)
    else:
        body.add_symbol("end", dace.int32)
        work = body.add_state_after(head, "work", assignments={"end": "e"})
    work.add_mapped_tasklet(
        "scale",
        {"i": "0:4" if in_condition else "0:end"},
        {"a": Memlet("A[4 * h + i]"), "t": Memlet("table[0]")},
        "o = a * t",
        {"o": Memlet("B[4 * h + i]")},
        external_edges=True,
    )

    sdfg = dace.SDFG("block_bound_read_on_the_host")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("table", [4], dace.int32)
    sdfg.add_scalar("e", dace.int32, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    start.add_mapped_tasklet("table", {"i": "0:4"}, {}, "o = i + 1", {"o": Memlet("table[i]")}, external_edges=True)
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
    """``for g, h: B[4 * g + 2 * h + i] = 2 * A[...]`` for two ``i`` in a kernel."""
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


def copy_that_adds_to_an_array() -> dace.SDFG:
    """``T = 2 * A`` in a kernel, then ``B += T`` as a copy with a WCR."""
    sdfg = dace.SDFG("copy_that_adds_to_an_array")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    state = sdfg.add_state()
    *_, exit_node = state.add_mapped_tasklet(
        "double", {"i": "0:N"}, {"a": Memlet("A[i]")}, "o = 2 * a", {"o": Memlet("T[i]")}, external_edges=True
    )
    (filled,) = state.successors(exit_node)
    state.add_nedge(filled, state.add_write("B"), Memlet("T[0:N] -> [0:N]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    return sdfg


def dots_added_up_by_a_host_map() -> dace.SDFG:
    """``for h: B[0] += dot(A[2 * h : 2 * h + 2], A[2 * h : 2 * h + 2])`` with a dot that only the host can issue."""
    sdfg = dace.SDFG("dots_added_up_by_a_host_map")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_scalar("d", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"h": "0:2"}, schedule=dace.ScheduleType.Sequential)
    dot = Dot("dot")
    dot.implementation = "cuBLAS"
    state.add_node(dot)
    values = state.add_read("A")
    for connector in ("_x", "_y"):
        state.add_memlet_path(values, entry, dot, dst_conn=connector, memlet=Memlet("A[2 * h : 2 * h + 2]"))
    result = state.add_access("d")
    state.add_edge(dot, "_result", result, None, Memlet("d[0]"))
    state.add_memlet_path(result, exit_node, state.add_write("B"), memlet=Memlet("B[0]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    return sdfg


def kernel_range_read_from_an_array(written_by_a_kernel: bool) -> dace.SDFG:
    """``for i in map[0 : n[0]]: B[i] = n[1] * A[i]``, where a kernel before it can set ``n[0]`` in the same state."""
    sdfg = dace.SDFG(f"kernel_range_read_from_an_array_{written_by_a_kernel}")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("n", [2], dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    start.add_mapped_tasklet("sizes", {"i": "0:2"}, {}, "o = i + 3", {"o": Memlet("n[i]")}, external_edges=True)
    state = sdfg.add_state_after(start, "main")
    sizes = state.add_access("n")
    if written_by_a_kernel:
        state.add_mapped_tasklet(
            "resize",
            {"i": "0:1"},
            {},
            "o = 5",
            {"o": Memlet("n[i]")},
            output_nodes={"n": sizes},
            external_edges=True,
        )
    entry, exit_node = state.add_map("scale", {"i": "0:end"})
    entry.add_in_connector("end")
    state.add_edge(sizes, None, entry, "end", Memlet("n[0]"))
    scale = state.add_tasklet("scale", ["a", "f"], ["b"], "b = a * f")
    state.add_memlet_path(state.add_read("A"), entry, scale, dst_conn="a", memlet=Memlet("A[i]"))
    state.add_memlet_path(sizes, entry, scale, dst_conn="f", memlet=Memlet("n[1]"))
    state.add_memlet_path(scale, exit_node, state.add_write("B"), src_conn="b", memlet=Memlet("B[i]"))
    sdfg.validate()
    return sdfg


def nested_body_reading_a_device_scalar(in_condition: bool) -> dace.SDFG:
    """``e = T[3]`` beside a kernel that reads ``T``, bound to a nested SDFG whose host code reads it: on an
    interstate edge or in a branch condition."""
    body = dace.SDFG("body")
    body.add_scalar("e", dace.float64)
    body.add_array("B", [N], dace.float64)
    head = body.add_state("head", is_start_block=True)
    if in_condition:
        guard = ConditionalBlock("guard")
        body.add_node(guard)
        body.add_edge(head, guard, InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=body)
        guard.add_branch(CodeBlock("e > 2"), arm)
        work = arm.add_state("work", is_start_block=True)
    else:
        body.add_symbol("value", dace.float64)
        work = body.add_state_after(head, "work", assignments={"value": "e"})
    work.add_mapped_tasklet(
        "fill",
        {"i": "0:N"},
        {},
        "o = 1" if in_condition else "o = value",
        {"o": Memlet("B[i]")},
        external_edges=True,
    )
    sdfg = dace.SDFG(f"nested_body_reading_a_device_scalar_{in_condition}")
    for name in "BC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    sdfg.add_scalar("e", dace.float64, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    start.add_mapped_tasklet("fill_t", {"i": "0:N"}, {}, "o = i", {"o": Memlet("T[i]")}, external_edges=True)
    state = sdfg.add_state_after(start, "main")
    values, bound = state.add_read("T"), state.add_access("e")
    load = state.add_tasklet("load", ["t"], ["o"], "o = t")
    state.add_edge(values, None, load, "t", Memlet("T[3]"))
    state.add_edge(load, "o", bound, None, Memlet("e[0]"))
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:N"},
        {"t": Memlet("T[i]")},
        "o = t",
        {"o": Memlet("C[i]")},
        input_nodes={"T": values},
        external_edges=True,
    )
    call = state.add_nested_sdfg(body, {"e"}, {"B"}, symbol_mapping={"N": "N"})
    state.add_edge(bound, None, call, "e", Memlet("e[0]"))
    state.add_edge(call, "B", state.add_write("B"), None, Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


def loop_until_a_sum_is_small() -> dace.SDFG:
    """``total = 2; while total > 1: A = A / 2; total = sum(A)``, at most 20 times, both in kernels."""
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
    halve.add_mapped_tasklet(
        "halve", {"i": "0:N"}, {"a": Memlet("A[i]")}, "o = a / 2", {"o": Memlet("A[i]")}, external_edges=True
    )
    add_up = loop.add_state_after(halve, "add_up", assignments={"k": "k + 1"})
    reduce = add_up.add_reduce("lambda x, y: x + y", None, 0)
    add_up.add_edge(add_up.add_read("A"), None, reduce, None, Memlet("A[0:N]"))
    add_up.add_edge(reduce, None, add_up.add_write("total"), None, Memlet("total[0]"))
    sdfg.validate()
    return sdfg


def kernel_overwriting_the_element_it_divides_by() -> dace.SDFG:
    """``p = A[0]; A = A / p`` in one state, the division in a kernel."""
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
    """``for i: T[i] = A[i]`` as plain copies, which leave ``T`` on the host, then ``B = 2 * T`` in a kernel."""
    sdfg = dace.SDFG("transient_filled_by_copies_in_a_loop")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    loop = LoopRegion("fill", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    copy = loop.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("A"), copy.add_write("T"), Memlet("A[i] -> [i]"))
    sdfg.add_state_after(loop, "double").add_mapped_tasklet(
        "double", {"i": "0:N"}, {"t": Memlet("T[i]")}, "o = 2 * t", {"o": Memlet("B[i]")}, external_edges=True
    )
    sdfg.validate()
    return sdfg


def transient_of_an_arm_that_returns() -> dace.SDFG:
    """``if c > 2: T[0] = A[0]; B[0] = T[0]; return`` as plain copies on the host, else ``T = A; B = 2 * T`` in kernels."""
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
    fill.add_mapped_tasklet(
        "fill", {"i": "0:N"}, {"a": Memlet("A[i]")}, "o = a", {"o": Memlet("T[i]")}, external_edges=True
    )
    sdfg.add_state_after(fill, "double").add_mapped_tasklet(
        "double", {"i": "0:N"}, {"t": Memlet("T[i]")}, "o = 2 * t", {"o": Memlet("B[i]")}, external_edges=True
    )
    sdfg.validate()
    return sdfg
