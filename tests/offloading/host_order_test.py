# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Host code runs in the order of the program, and the pass removes code that no path reaches."""

import pytest
from shared_graphs import map_guids

import dace
from dace import nodes
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock

N = dace.symbol("N")


# Reproducer (never remove): a map on the host ran before the kernel that an empty memlet puts first (fuzzing of #2553)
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


# Reproducer (never remove): all arms of a branch return. The state after them still used data on the device (fuzzing of
# #2553)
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


if __name__ == "__main__":
    for case in (True, False):
        test_host_code_waits_for_the_kernel_that_an_ordering_edge_puts_first(case)
    test_states_that_no_path_reaches_are_removed()
