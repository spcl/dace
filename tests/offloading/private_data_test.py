# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Which kernels get a copy of their own of a temporary that several of them use by one name."""

import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

GPU = dace.StorageType.GPU_Global


def with_temporary(name: str, size: int = 1) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for array in "ABC":
        sdfg.add_array(array, [256], dace.float64)
    sdfg.add_transient("tmp", [size], dace.float64)
    return sdfg


def add_kernel(
    sdfg: dace.SDFG,
    source: str,
    target: str,
    iterations: int = 256,
    write: str = "tmp[0]",
    read: str = "tmp[0]",
    accumulate: bool = False,
    dynamic: bool = False,
) -> None:
    """A state after the last one with a map that computes ``target[i]`` from ``source[i]`` through ``tmp``."""
    last = sdfg.sink_nodes()
    state = sdfg.add_state_after(last[0]) if last else sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("kernel", {"i": f"0:{iterations}"})
    fill = state.add_tasklet("fill", {"a"}, {"o"}, "if a > 0: o = a" if dynamic else "o = a")
    use = state.add_tasklet("use", {"t"}, {"o"}, "o = t")
    tmp = state.add_access("tmp")
    state.add_memlet_path(state.add_read(source), entry, fill, dst_conn="a", memlet=dace.Memlet(f"{source}[i]"))
    if accumulate:
        zero = state.add_tasklet("zero", {}, {"o"}, "o = 0")
        cleared = state.add_access("tmp")
        state.add_nedge(entry, zero, dace.Memlet())
        state.add_edge(zero, "o", cleared, None, dace.Memlet(write))
        state.add_nedge(cleared, fill, dace.Memlet())
        state.add_edge(fill, "o", tmp, None, dace.Memlet(write, wcr="lambda a, b: a + b"))
    else:
        state.add_edge(fill, "o", tmp, None, dace.Memlet(write, dynamic=dynamic))
    state.add_edge(tmp, None, use, "t", dace.Memlet(read))
    state.add_memlet_path(use, exit_node, state.add_write(target), src_conn="o", memlet=dace.Memlet(f"{target}[i]"))


def temporaries_in_kernels(sdfg: dace.SDFG) -> list[str]:
    """The name of the temporary in each kernel, in program order."""
    sdfg.apply_gpu_transformations(simplify=False)
    names = []
    for state in sdfg.bfs_nodes():
        if isinstance(state, dace.SDFGState):
            inside = {node.data for node in state.data_nodes() if state.entry_node(node) is not None}
            names += sorted(inside)
    return names


# Reproducer (never remove): a sum in a private temporary shared one buffer between all threads (review of #2553)
def test_a_private_sum_gets_a_name_per_kernel():
    sdfg = with_temporary("private_sum")
    add_kernel(sdfg, "A", "B", accumulate=True)
    add_kernel(sdfg, "B", "C", accumulate=True)
    first, second = temporaries_in_kernels(sdfg)
    assert first != second and GPU not in (sdfg.arrays[first].storage, sdfg.arrays[second].storage)


# Reproducer (never remove): host code that reused the name made the temporary of a kernel shared (review of #2553)
def test_a_private_temporary_is_separate_from_host_code_with_the_same_name():
    sdfg = with_temporary("reused_on_the_host")
    add_kernel(sdfg, "A", "B")
    host = sdfg.add_state_after(sdfg.sink_nodes()[0])
    tmp = host.add_access("tmp")
    fill, use = host.add_tasklet("fill", {}, {"o"}, "o = 1"), host.add_tasklet("use", {"t"}, {"o"}, "o = t")
    host.add_edge(fill, "o", tmp, None, dace.Memlet("tmp[0]"))
    host.add_edge(tmp, None, use, "t", dace.Memlet("tmp[0]"))
    host.add_edge(use, "o", host.add_write("C"), None, dace.Memlet("C[0]"))
    (inside,) = temporaries_in_kernels(sdfg)
    assert inside != "tmp" and sdfg.arrays[inside].storage != GPU


# Reproducer (never remove): the second kernel lost the value that the first, of one iteration, left (review of #2553)
@pytest.mark.parametrize("partial", (True, False))
def test_a_kernel_of_one_iteration_hands_its_value_on(partial: bool):
    sdfg = with_temporary(f"handed_on_{int(partial)}", size=2)
    add_kernel(sdfg, "A", "B", iterations=1, write="tmp[1]", read="tmp[1]")
    add_kernel(
        sdfg, "B", "C", iterations=1, write="tmp[0]" if partial else "tmp[1]", read="tmp[1]", dynamic=not partial
    )
    assert temporaries_in_kernels(sdfg) == ["tmp", "tmp"]
    assert sdfg.arrays["tmp"].storage == GPU


# Reproducer (never remove): a condition read a temporary that only existed inside a kernel (review of #2553)
@pytest.mark.parametrize("kernels", (1, 2))
def test_a_condition_reads_the_value_that_a_kernel_leaves(kernels: int):
    sdfg = with_temporary(f"read_by_a_condition_{kernels}")
    for source, target in ("AB", "BC")[:kernels]:
        add_kernel(sdfg, source, target, iterations=1)
    branch = ConditionalBlock("positive")
    last = sdfg.sink_nodes()[0]
    sdfg.add_node(branch)
    sdfg.add_edge(last, branch, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("tmp[0] > 0"), arm)
    arm.add_state(is_start_block=True)
    assert temporaries_in_kernels(sdfg) == ["tmp"] * kernels
    assert sdfg.arrays["tmp"].storage == GPU
    assert branch.branches[0][0].as_string == "(host_tmp[0] > 0)"


def test_a_sum_of_all_iterations_is_no_private_data():
    sdfg = with_temporary("sum_of_all")
    for source in "AB":
        last = sdfg.sink_nodes()
        state = sdfg.add_state_after(last[0]) if last else sdfg.add_state(is_start_block=True)
        entry, exit_node = state.add_map("kernel", {"i": "0:256"})
        add = state.add_tasklet("add", {"a"}, {"o"}, "o = a")
        tmp = state.add_access("tmp")
        state.add_memlet_path(state.add_read(source), entry, add, dst_conn="a", memlet=dace.Memlet(f"{source}[i]"))
        state.add_edge(add, "o", tmp, None, dace.Memlet("tmp[0]", wcr="lambda a, b: a + b"))
        state.add_nedge(tmp, exit_node, dace.Memlet())
    assert temporaries_in_kernels(sdfg) == ["tmp", "tmp"]


def view_in_a_condition(kernel_in_between: bool) -> dace.SDFG:
    """A kernel writes ``A``; host code reads the view ``v`` of it, and so does the condition after."""
    sdfg = dace.SDFG(f"view_in_a_condition_{int(kernel_in_between)}")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_view("v", [10], dace.float64)

    def fill(state: dace.SDFGState) -> None:
        state.add_mapped_tasklet("fill", {"i": "0:256"}, {}, "o = 1", {"o": dace.Memlet("A[i]")}, external_edges=True)

    fill(first := sdfg.add_state(is_start_block=True))
    last = host = sdfg.add_state_after(first)
    view, use = host.add_access("v"), host.add_tasklet("use", {"a"}, {"o"}, "o = a")
    host.add_edge(host.add_read("A"), None, view, "views", dace.Memlet("A[10:20]"))
    host.add_edge(view, None, use, "a", dace.Memlet("v[0]"))
    host.add_edge(use, "o", host.add_write("S"), None, dace.Memlet("S[0]"))
    if kernel_in_between:
        fill(last := sdfg.add_state_after(host))
    branch = ConditionalBlock("positive")
    sdfg.add_node(branch)
    sdfg.add_edge(last, branch, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("v[0] > 0"), arm)
    fill(arm.add_state(is_start_block=True))
    return sdfg


# Reproducer (never remove): a condition on a view of host data was refused, or read a stale copy (review of #2553)
@pytest.mark.parametrize("kernel_in_between", (True, False))
def test_a_condition_on_a_view_reads_what_the_last_kernel_wrote(kernel_in_between: bool):
    sdfg = view_in_a_condition(kernel_in_between)
    sdfg.apply_gpu_transformations(simplify=False)
    (branch,) = [block for block in sdfg.nodes() if isinstance(block, ConditionalBlock)]
    before = sdfg.predecessors(branch)[0]
    while not any(node.data == "A" for node in before.data_nodes()) and sdfg.in_degree(before):
        before = sdfg.predecessors(before)[0]
    assert not any(node.data == "gpu_A" and before.in_degree(node) for node in before.data_nodes())


# Reproducer (never remove): two writes with a gap between them counted as a full overwrite (review of #2553)
def test_two_writes_with_a_gap_keep_the_elements_between_them():
    sdfg = dace.SDFG("two_writes")
    sdfg.add_array("A", [256], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"t": "0:2", "i": "0:64"})
    exit_node.add_in_connector("IN_A")
    exit_node.add_out_connector("OUT_A")
    for offset in (0, 192):
        one = state.add_tasklet(f"one_{offset}", {}, {"o"}, "o = 1")
        state.add_nedge(entry, one, dace.Memlet())
        state.add_edge(one, "o", exit_node, "IN_A", dace.Memlet(f"A[i + {offset}]"))
    state.add_edge(exit_node, "OUT_A", state.add_write("A"), None, dace.Memlet("A[0:256]", volume=256))
    sdfg.apply_gpu_transformations(simplify=False)
    assert any(node.data == "A" and s.out_degree(node) for s in sdfg.states() for node in s.data_nodes())


@pytest.mark.parametrize("condition", ("(A is not None) and (A[0] > 0)", "A is not None"))
def test_a_none_test_that_needs_a_copy_of_the_data_is_refused(condition: str):
    sdfg = dace.SDFG("none_test_and_read")
    sdfg.add_array("A", [256], dace.float64, storage=GPU)
    sdfg.arrays["A"].optional = True
    sdfg.add_symbol("given", dace.bool_)
    first = sdfg.add_state(is_start_block=True)
    if condition == "A is not None":  # validation takes a test on an interstate edge for a read
        sdfg.add_edge(first, sdfg.add_state(), dace.InterstateEdge(assignments={"given": condition}))
    else:
        branch = ConditionalBlock("given_and_positive")
        sdfg.add_node(branch)
        sdfg.add_edge(first, branch, dace.InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=sdfg)
        branch.add_branch(CodeBlock(condition), arm)
        arm.add_state(is_start_block=True)
    with pytest.raises(NotImplementedError, match="against None"):
        sdfg.apply_gpu_transformations(simplify=False)


if __name__ == "__main__":
    test_a_private_sum_gets_a_name_per_kernel()
    test_a_private_temporary_is_separate_from_host_code_with_the_same_name()
    for case in (True, False):
        test_a_kernel_of_one_iteration_hands_its_value_on(case)
        test_a_condition_on_a_view_reads_what_the_last_kernel_wrote(case)
    for count in (1, 2):
        test_a_condition_reads_the_value_that_a_kernel_leaves(count)
    test_a_sum_of_all_iterations_is_no_private_data()
    test_two_writes_with_a_gap_keep_the_elements_between_them()
    for test in ("(A is not None) and (A[0] > 0)", "A is not None"):
        test_a_none_test_that_needs_a_copy_of_the_data_is_refused(test)
