# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A temporary that several kernels use under one name becomes private to each kernel if this is safe."""

import pytest
from shared_graphs import add_branch

import dace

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
    """Appends a state with a map that computes ``target[i]`` from ``source[i]`` through ``tmp``."""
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
    """The names of the temporaries in the kernels, in program order."""
    sdfg.apply_gpu_transformations(simplify=False)
    names = []
    for state in sdfg.bfs_nodes():
        if isinstance(state, dace.SDFGState):
            inside = {node.data for node in state.data_nodes() if state.entry_node(node) is not None}
            names += sorted(inside)
    return names


# Reproducer (never remove): all threads shared one buffer for a sum in a private temporary (review of #2553)
def test_a_private_sum_gets_a_name_per_kernel():
    sdfg = with_temporary("private_sum")
    add_kernel(sdfg, "A", "B", accumulate=True)
    add_kernel(sdfg, "B", "C", accumulate=True)
    first, second = temporaries_in_kernels(sdfg)
    assert first != second and GPU not in (sdfg.arrays[first].storage, sdfg.arrays[second].storage)


# Reproducer (never remove): the temporary of a kernel became shared, because host code used the same name (review of
# #2553)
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


# Reproducer (never remove): a kernel with one iteration left a value for a second kernel, which did not get it (review
# of #2553)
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
    last = sdfg.sink_nodes()[0]
    branch, arm = add_branch(sdfg, last, "tmp[0] > 0")
    arm.add_state(is_start_block=True)
    assert temporaries_in_kernels(sdfg) == ["tmp"] * kernels
    assert sdfg.arrays["tmp"].storage == GPU
    assert branch.branches[0][0].as_string == "(host_tmp[0] > 0)"


# Reproducer (never remove): the kernel renamed a temporary that it also reads from outside (review of #2553)
def test_a_temporary_that_enters_the_kernel_is_not_private():
    sdfg = with_temporary("enters_the_kernel")
    first = sdfg.add_state(is_start_block=True)
    first.add_edge(
        first.add_tasklet("fill", {}, {"o"}, "o = 3"), "o", first.add_write("tmp"), None, dace.Memlet("tmp[0]")
    )
    add_kernel(sdfg, "tmp", "B")
    kernel = sdfg.sink_nodes()[0]
    (read,) = [edge for edge in kernel.edges() if edge.dst_conn == "a"]
    for edge in kernel.memlet_path(read):
        edge.data = dace.Memlet("tmp[0]")
    sdfg.validate()
    assert temporaries_in_kernels(sdfg) == ["gpu_tmp"]
    sdfg.validate()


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
    if condition == "A is not None":  # validation treats a test on an edge as a read
        sdfg.add_edge(first, sdfg.add_state(), dace.InterstateEdge(assignments={"given": condition}))
    else:
        branch, arm = add_branch(sdfg, first, condition)
        arm.add_state(is_start_block=True)
    with pytest.raises(NotImplementedError, match="against None"):
        sdfg.apply_gpu_transformations(simplify=False)


if __name__ == "__main__":
    test_a_private_sum_gets_a_name_per_kernel()
    test_a_private_temporary_is_separate_from_host_code_with_the_same_name()
    for case in (True, False):
        test_a_kernel_of_one_iteration_hands_its_value_on(case)
    for count in (1, 2):
        test_a_condition_reads_the_value_that_a_kernel_leaves(count)
    test_a_temporary_that_enters_the_kernel_is_not_private()
    test_a_sum_of_all_iterations_is_no_private_data()
    test_two_writes_with_a_gap_keep_the_elements_between_them()
    for test in ("(A is not None) and (A[0] > 0)", "A is not None"):
        test_a_none_test_that_needs_a_copy_of_the_data_is_refused(test)
