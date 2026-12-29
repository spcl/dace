# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Programs whose values the offloading lost or refused: names that clash with a twin, early returns, values that outlive a
call, streams, references, and nested SDFGs that share a container."""

import pytest

import dace
from dace import Memlet, dtypes
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock
from dace.transformation.passes import FoldConstantTables

N = dace.symbol("N")


def program(*arrays: str) -> dace.SDFG:
    sdfg = dace.SDFG("values_that_must_survive")
    for name in arrays:
        sdfg.add_array(name, [N], dace.float64)
    return sdfg


def add_kernel(state: dace.SDFGState, code: str, reads: dict[str, str], write: str) -> nodes.MapEntry:
    ends = {connector: Memlet(memlet) for connector, memlet in reads.items()}
    return state.add_mapped_tasklet("kernel", {"i": "0:N"}, ends, code, {"o": Memlet(write)}, external_edges=True)[1]


def add_host_copy(state: dace.SDFGState, read: str, write: str) -> None:
    """``write = read`` in a tasklet outside every map; ``read`` can be a literal."""
    tasklet = state.add_tasklet("host", {"x"} if "[" in read else {}, {"y"}, "y = x" if "[" in read else f"y = {read}")
    if "[" in read:
        state.add_edge(state.add_read(read.split("[")[0]), None, tasklet, "x", Memlet(read))
    state.add_edge(tasklet, "y", state.add_write(write.split("[")[0]), None, Memlet(write))


def add_branch(sdfg: dace.SDFG, after: dace.SDFGState) -> tuple[ConditionalBlock, ControlFlowRegion]:
    sdfg.add_symbol("c", dace.int64)
    branch, arm = ConditionalBlock("branch"), ControlFlowRegion("arm", sdfg=sdfg)
    sdfg.add_node(branch)
    sdfg.add_edge(after, branch, dace.InterstateEdge())
    branch.add_branch(CodeBlock("c > 0"), arm)
    return branch, arm


def offload(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    """Offload ``sdfg``; return the copies between containers, as ``(from, to)``, of all its states."""
    sdfg.validate()
    sdfg.apply_gpu_transformations(simplify=False)
    ends = [
        (edge.src, edge.dst) for nested in sdfg.all_sdfgs_recursive() for s in nested.states() for edge in s.edges()
    ]
    return [(a.data, b.data) for a, b in ends if isinstance(a, nodes.AccessNode) and isinstance(b, nodes.AccessNode)]


# Reproducer (never remove): the array x_gpu of the program served as device memory for x, and was overwritten (#2553)
def test_an_argument_named_as_a_twin_is_left_alone():
    sdfg = program("x", "x_host", "x_gpu")
    add_kernel(sdfg.add_state(), "o = a + b", {"a": "x[i]", "b": "x_host[i]"}, "x_gpu[i]")
    copies = offload(sdfg)
    assert ("x", "x_gpu") not in copies, copies
    assert len(copies) == 3 and all(
        sdfg.arrays[name].storage == dace.StorageType.Default for name in ("x_host", "x_gpu")
    )


# Reproducer (never remove): a length-1 argument was copied back at the end only, so a return lost its value (#2553)
def test_a_return_keeps_a_length_one_result():
    sdfg = program("B")
    sdfg.add_array("out", [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    add_host_copy(first, "1.0", "out[0]")
    branch, arm = add_branch(sdfg, first)
    arm.add_node(ReturnBlock("leave"), is_start_block=True)
    add_kernel(sdfg.add_state_after(branch), "o = 2 * a", {"a": "B[i]"}, "B[i]")
    offload(sdfg)
    assert [node.data for node in first.sink_nodes()] == ["out"]


# Reproducer (never remove): an optional length-1 argument was read ahead of its guard: None crashed (#2553)
def test_an_optional_length_one_argument_is_read_behind_its_guard_only():
    sdfg = program("B")
    sdfg.add_array("maybe", [1], dace.float64)
    sdfg.arrays["maybe"].optional = True
    _, arm = add_branch(sdfg, sdfg.add_state(is_start_block=True))
    inside = arm.add_state(is_start_block=True)
    add_host_copy(inside, "maybe[0]", "B[0]")
    offload(sdfg)
    readers = [state for state in sdfg.states() for node in state.data_nodes() if node.data == "maybe"]
    assert readers == [inside]


# Reproducer (never remove): a map around ``float(a)`` became a host loop because a callback is called ``f`` (#2553)
def test_a_callback_is_recognized_by_its_whole_name():
    sdfg = program("A", "B")
    sdfg.add_symbol("f", dtypes.callback(None, dace.float64))
    entry = add_kernel(sdfg.add_state(), "o = float(a)", {"a": "A[i]"}, "B[i]")
    offload(sdfg)
    assert entry.map.schedule == dace.ScheduleType.GPU_Device


# Reproducer (never remove): the kernel of the next call read a persistent container without what the host wrote last (#2553)
def test_a_persistent_container_ends_a_call_where_the_next_one_reads_it():
    sdfg = program("A")
    sdfg.add_transient("total", [N], dace.float64, lifetime=dace.AllocationLifetime.Persistent)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "o = a", {"a": "total[i]"}, "A[i]")
    host = sdfg.add_state_after(kernel)
    add_host_copy(host, "1.0 + 2.0", "total[0]")
    copies = offload(sdfg)
    (read,), (written,) = ([node.data for node in ends] for ends in (kernel.source_nodes(), host.sink_nodes()))
    assert read != written and copies.count((written, read)) == 1, copies


# Reproducer (never remove): the only write of a scalar moved into a kernel that may have no iteration (#2553)
def test_a_scalar_that_is_read_again_is_not_written_in_a_kernel():
    sdfg = program("A", "B", "C")
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)
    scalar = state.add_access("s")
    state.add_nedge(state.add_read("A"), scalar, Memlet("A[0]"))
    ends = {"a": Memlet("s[0]")}, "o = a", {"o": Memlet("B[i]")}
    state.add_mapped_tasklet("kernel", {"i": "0:N"}, *ends, input_nodes={"s": scalar}, external_edges=True)
    last = sdfg.add_state_after(state)
    last.add_nedge(last.add_read("s"), last.add_write("C"), Memlet("C[1]"))
    offload(sdfg)
    assert state.scope_dict()[scalar] is None


# Reproducer (never remove): a stream that a kernel fills stayed on the host, and code generation failed (#2553)
def test_a_stream_that_a_kernel_fills_is_on_the_device():
    sdfg = program("A", "B")
    sdfg.add_stream("found", dace.float64, transient=True, buffer_size=N)
    push = sdfg.add_state(is_start_block=True)
    add_kernel(push, "o = a", {"a": "A[i]"}, "found[0]")
    drain = sdfg.add_state_after(push)
    drain.add_nedge(drain.add_read("found"), drain.add_write("B"), Memlet("B[0:N]"))
    offload(sdfg)
    assert sdfg.arrays["found"].storage == dace.StorageType.GPU_Global
    assert sdfg.generate_code()


# Reproducer (never remove): a kernel got the twin of a reference, which nothing sets (#2553)
def test_a_reference_in_a_kernel_is_refused():
    sdfg = program("A")
    sdfg.add_reference("r", [N], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_edge(state.add_read("A"), None, state.add_write("r"), "set", Memlet("A[0:N]"))
    add_kernel(sdfg.add_state_after(state), "o = 2.0", {}, "r[i]")
    with pytest.raises(NotImplementedError, match="reference 'r'"):
        offload(sdfg)


def body_beside_a_kernel(written: str) -> dace.SDFG:
    """A nested SDFG fills ``written`` in a kernel, then reads ``a[0]`` on the host. It takes ``A`` as ``a``, and as ``b`` too
    if that is what it writes; else it writes ``C``, next to a kernel that reads ``A``."""
    body = dace.SDFG("body")
    for name in ("a", written, "out"):
        body.add_array(name, [N], dace.float64)
    fill = body.add_state(is_start_block=True)
    add_kernel(fill, "o = 5.0", {}, f"{written}[i]")
    add_host_copy(body.add_state_after(fill), "a[0]", "out[0]")
    sdfg = program("A", "B", "C", "O")
    state = sdfg.add_state()
    if written == "c":
        add_kernel(state, "o = a", {"a": "A[i]"}, "B[i]")
    call = state.add_nested_sdfg(body, {"a": None}, {written: None, "out": None}, {"N": "N"})
    state.add_edge(state.add_read("A"), None, call, "a", Memlet("A[0:N]"))
    for connector, name in ((written, "A" if written == "b" else "C"), ("out", "O")):
        state.add_edge(call, connector, state.add_write(name), None, Memlet(f"{name}[0:N]"))
    return sdfg


# Reproducer (never remove): the host read its copy of one connector after a kernel wrote the container through another one (#2553)
def test_a_container_bound_twice_and_used_on_both_sides_is_refused():
    with pytest.raises(NotImplementedError, match="bind the container once"):
        offload(body_beside_a_kernel(written="b"))


# Reproducer (never remove): a nested SDFG that launches a kernel was refused beside a kernel that reads the same array (#2553)
def test_a_nested_sdfg_beside_a_kernel_on_the_same_array_is_offloaded():
    sdfg = body_beside_a_kernel(written="c")
    offload(sdfg)
    kernels = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert [n.map.schedule for n in kernels] == [dace.ScheduleType.GPU_Device] * 2


def test_an_unknown_host_map_is_refused():
    sdfg = program("A")
    add_kernel(sdfg.add_state(), "o = 1.0", {}, "A[i]")
    with pytest.raises(ValueError, match="no_such_map"):
        sdfg.apply_gpu_transformations(host_maps=["no_such_map"])


# Reproducer (never remove): one literal written to an array of symbolic size crashed the folding (#2553)
def test_an_array_of_symbolic_size_is_no_constant_table():
    sdfg = dace.SDFG("symbolic_size")
    sdfg.add_transient("table", [N], dace.float64)
    add_host_copy(sdfg.add_state(), "3.0", "table[0]")
    assert FoldConstantTables().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_an_argument_named_as_a_twin_is_left_alone()
    test_a_return_keeps_a_length_one_result()
    test_an_optional_length_one_argument_is_read_behind_its_guard_only()
    test_a_callback_is_recognized_by_its_whole_name()
    test_a_persistent_container_ends_a_call_where_the_next_one_reads_it()
    test_a_scalar_that_is_read_again_is_not_written_in_a_kernel()
    test_a_stream_that_a_kernel_fills_is_on_the_device()
    test_a_reference_in_a_kernel_is_refused()
    test_a_container_bound_twice_and_used_on_both_sides_is_refused()
    test_a_nested_sdfg_beside_a_kernel_on_the_same_array_is_offloaded()
    test_an_unknown_host_map_is_refused()
    test_an_array_of_symbolic_size_is_no_constant_table()
