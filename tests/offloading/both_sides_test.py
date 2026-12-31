# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Programs in which host code and kernels use the same names, calls and orders."""

import pytest
from shared_graphs import copies, cuda_backend, in_a_loop, map_guids

import dace
from dace import nodes
from dace.libraries.blas.nodes.dot import Dot
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock

N = dace.symbol("N")


# Reproducer (never remove): a map that became host code ran before the kernel it had to wait for (fuzzing of #2553)
@pytest.mark.parametrize("small", (True, False), ids=("small_map", "host_map"))
def test_host_code_waits_for_the_kernel_that_an_ordering_edge_puts_first(small: bool):
    sdfg = dace.SDFG(f"ordered_kernels_{int(small)}")
    for name in "ABD":
        sdfg.add_array(name, [4, N], dace.float64)
    state = sdfg.add_state()
    first, second = state.add_access("A"), state.add_access("A")
    state.add_mapped_tasklet(
        "first",
        {"i": "0:N"},
        {"a": dace.Memlet("B[0, i]")},
        "o = a",
        {"o": dace.Memlet("A[0, i]")},
        output_nodes={"A": first},
        external_edges=True,
    )
    entry, exit_node = state.add_map("second", {"k": "0:4"} if small else {"k": "0:4", "i": "0:N"})
    copy = state.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    entries, exits = [entry], [exit_node]
    if small:
        inner_entry, inner_exit = state.add_map("inner", {"i": "0:N"})
        entries, exits = [entry, inner_entry], [inner_exit, exit_node]
    state.add_memlet_path(state.add_read("D"), *entries, copy, dst_conn="a", memlet=dace.Memlet("D[k, i]"))
    state.add_memlet_path(copy, *exits, second, src_conn="o", memlet=dace.Memlet("A[k, i]"))
    state.add_nedge(first, entry, dace.Memlet())
    sdfg.apply_gpu_transformations(simplify=False, host_maps=None if small else map_guids(sdfg, "second"))
    order = [
        node.map.label
        for block in sdfg.bfs_nodes()
        for inside in ([block] if isinstance(block, dace.SDFGState) else block.states())
        for node in inside.nodes()
        if isinstance(node, nodes.MapEntry)
    ]
    assert order == ["first_map", "inner" if small else "second"]


# Reproducer (never remove): every iteration copied an array both ways that nothing in the loop writes (fuzzing of #2553)
def test_a_loop_that_only_reads_an_array_on_both_sides_copies_it_before():
    @dace.program
    def reads_on_both_sides(A: dace.float64[N], B: dace.float64[N], steps: dace.int64):
        for i in dace.map[0:N]:
            A[i] += 1
        for t in range(steps):
            if A[0] > t:
                for i in dace.map[0:N]:
                    B[i] += A[i]

    sdfg = reads_on_both_sides.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)
    made = copies(sdfg)
    assert ("gpu_A", "A") in {(copy.source, copy.target) for copy in made}
    assert not [copy for copy in made if in_a_loop(copy.region)]


# Reproducer (never remove): one view of a host array and of a device array got one storage (fuzzing of #2553)
@pytest.mark.parametrize("kernel_first", (True, False))
def test_a_view_name_on_both_sides_becomes_two_views(kernel_first: bool):
    sdfg = dace.SDFG(f"view_on_both_sides_{int(kernel_first)}")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    for name in "TU":
        sdfg.add_transient(name, [N], dace.float64)
    sdfg.add_view("V", [N], dace.float64)
    fill = sdfg.add_state(is_start_block=True)
    fill.add_mapped_tasklet(
        "fill", {"i": "0:N"}, {"a": dace.Memlet("A[i]")}, "o = a", {"o": dace.Memlet("U[i]")}, external_edges=True
    )
    host_fill = last = sdfg.add_state_after(fill)
    three = host_fill.add_tasklet("three", {}, {"o"}, "o = 3")
    host_fill.add_edge(three, "o", host_fill.add_write("T"), None, dace.Memlet("T[0]"))
    for in_kernel in (kernel_first, not kernel_first):
        last = state = sdfg.add_state_after(last)
        view, source = state.add_access("V"), "U" if in_kernel else "T"
        state.add_edge(state.add_read(source), None, view, "views", dace.Memlet(f"{source}[0:N]"))
        if in_kernel:
            state.add_mapped_tasklet(
                "use",
                {"i": "0:N"},
                {"a": dace.Memlet("V[i]")},
                "o = a",
                {"o": dace.Memlet("B[i]")},
                input_nodes={"V": view},
                external_edges=True,
            )
        else:
            read = state.add_tasklet("read", {"a"}, {"o"}, "o = a")
            state.add_edge(view, None, read, "a", dace.Memlet("V[0]"))
            state.add_edge(read, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.apply_gpu_transformations(simplify=False)
    with cuda_backend():
        assert sdfg.generate_code()


# Reproducer (never remove): a state behind arms that all return kept its access to device data (fuzzing of #2553)
def test_states_that_no_path_reaches_are_removed():
    sdfg = dace.SDFG("unreachable")
    sdfg.add_transient("T", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    branch = ConditionalBlock("either")
    before = sdfg.add_state(is_start_block=True)
    sdfg.add_node(branch)
    sdfg.add_edge(before, branch, dace.InterstateEdge())
    for index, condition in enumerate(("c > 0", None)):
        arm = ControlFlowRegion(f"arm_{index}", sdfg=sdfg)
        branch.add_branch(CodeBlock(condition) if condition else None, arm)
        kernel = arm.add_state(is_start_block=True)
        kernel.add_mapped_tasklet(
            "kernel", {"i": "0:N"}, {"a": dace.Memlet("B[i]")}, "o = a", {"o": dace.Memlet("T[i]")}, external_edges=True
        )
        leave = ReturnBlock(f"return_{index}")
        arm.add_node(leave)
        arm.add_edge(kernel, leave, dace.InterstateEdge())
    dead = sdfg.add_state("dead")
    sdfg.add_edge(branch, dead, dace.InterstateEdge())
    read = dead.add_tasklet("read", {"a"}, {"o"}, "o = a")
    dead.add_edge(dead.add_read("T"), None, read, "a", dace.Memlet("T[0]"))
    dead.add_edge(read, "o", dead.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert dead not in sdfg.nodes()


# Reproducer (never remove): a call to a host library got pointers to device memory (fuzzing of #2553)
@pytest.mark.parametrize("implementation", ("OpenBLAS", "OpenMP"))
def test_a_call_to_a_host_library_stays_on_the_host(implementation: str):
    sdfg = dace.SDFG(f"call_{implementation}")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet("fill", {"i": "0:N"}, {}, "o = 1", {"o": dace.Memlet("A[i]")}, external_edges=True)
    state = sdfg.add_state_after(state)
    read, write = state.add_read("A"), state.add_write("R")
    if implementation == "OpenBLAS":
        node = Dot("dot")
        state.add_node(node)
        for connector in ("_x", "_y"):
            state.add_edge(read, None, node, connector, dace.Memlet("A[0:N]"))
        state.add_edge(node, "_result", write, None, dace.Memlet("R[0]"))
    else:
        node = state.add_reduce("lambda a, b: a + b", None, 0)
        state.add_edge(read, None, node, None, dace.Memlet("A[0:N]"))
        state.add_edge(node, None, write, None, dace.Memlet("R[0]"))
    node.implementation = implementation
    sdfg.apply_gpu_transformations(simplify=False)
    assert node.schedule not in dace.dtypes.GPU_SCHEDULES
    (caller,) = [s for s in sdfg.states() if node in s.nodes()]
    assert {access.data for access in caller.data_nodes()} == {"A", "R"}


def test_a_stream_that_kernels_and_host_code_use_is_refused():
    sdfg = dace.SDFG("stream_on_both_sides")
    sdfg.add_stream("S", dace.float64, buffer_size=256, transient=True)
    kernel = sdfg.add_state(is_start_block=True)
    kernel.add_mapped_tasklet("push", {"i": "0:N"}, {}, "o = 1", {"o": dace.Memlet("S[0]")}, external_edges=True)
    host = sdfg.add_state_after(kernel)
    push = host.add_tasklet("push_one", {}, {"o"}, "o = 1")
    host.add_edge(push, "o", host.add_write("S"), None, dace.Memlet("S[0]"))
    with pytest.raises(NotImplementedError, match="stream 'S'"):
        sdfg.apply_gpu_transformations(simplify=False)


if __name__ == "__main__":
    for case in (True, False):
        test_host_code_waits_for_the_kernel_that_an_ordering_edge_puts_first(case)
        test_a_view_name_on_both_sides_becomes_two_views(case)
    test_a_loop_that_only_reads_an_array_on_both_sides_copies_it_before()
    test_states_that_no_path_reaches_are_removed()
    for name in ("OpenBLAS", "OpenMP"):
        test_a_call_to_a_host_library_stays_on_the_host(name)
    test_a_stream_that_kernels_and_host_code_use_is_refused()
