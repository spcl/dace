# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Graphs more than one offloading test builds."""

import dace
from dace import InterstateEdge, Memlet, SDFGState, nodes
from dace.libraries.blas.nodes.dot import Dot
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

N = dace.symbol("N")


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
