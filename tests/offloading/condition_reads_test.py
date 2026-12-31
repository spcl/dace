# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conditions and interstate edges are host code: what they read of device data gets a copy on the host."""

import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion


def value_beside_a_kernel(read_by: str, scalar: bool) -> dace.SDFG:
    """A kernel fills ``A``, tasklets of its state compute ``s = 2 * A[3]`` and ``B[0] = s + 1``, and a condition or an
    interstate edge reads ``s``."""
    sdfg = dace.SDFG(f"value_beside_a_kernel_{read_by}_{int(scalar)}")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    if scalar:
        sdfg.add_scalar("s", dace.float64, transient=True)
    else:
        sdfg.add_transient("s", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    filled, value = state.add_access("A"), state.add_access("s")
    state.add_mapped_tasklet(
        "fill", {"i": "0:256"}, {}, "o = 1", {"o": dace.Memlet("A[i]")}, output_nodes={"A": filled}, external_edges=True
    )
    double = state.add_tasklet("double", {"a"}, {"o"}, "o = a * 2")
    add = state.add_tasklet("add", {"a"}, {"o"}, "o = a + 1")
    state.add_edge(filled, None, double, "a", dace.Memlet("A[3]"))
    state.add_edge(double, "o", value, None, dace.Memlet("s[0]"))
    state.add_edge(value, None, add, "a", dace.Memlet("s[0]"))
    state.add_edge(add, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    element = "s" if scalar else "s[0]"
    if read_by == "condition":
        branch = ConditionalBlock("positive")
        sdfg.add_node(branch)
        sdfg.add_edge(state, branch, dace.InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=sdfg)
        branch.add_branch(CodeBlock(f"{element} > 0"), arm)
        after = arm.add_state(is_start_block=True)
    else:
        sdfg.add_symbol("v", dace.float64)
        after = sdfg.add_state_after(state, assignments={"v": element})
    after.add_mapped_tasklet("use", {"i": "0:256"}, {}, "o = 5", {"o": dace.Memlet("B[i]")}, external_edges=True)
    return sdfg


def read_by_control_flow(sdfg: dace.SDFG) -> set[str]:
    names = {name for edge in sdfg.all_interstate_edges() for name in edge.data.used_arrays(sdfg.arrays)}
    for block in sdfg.all_control_flow_blocks():
        names |= (
            {memlet.data for memlet in block.get_meta_read_memlets(include_scalars=True)}
            if isinstance(block, ConditionalBlock)
            else set()
        )
    return names


# Reproducer (never remove): the host tested its own uninitialized ``s``, which a kernel had by value (offloading review,
# in 1.2.1 too)
@pytest.mark.parametrize("scalar", (True, False))
@pytest.mark.parametrize("read_by", ("condition", "edge"))
def test_control_flow_reads_the_value_that_a_kernel_computed(read_by: str, scalar: bool):
    sdfg = value_beside_a_kernel(read_by, scalar)
    sdfg.apply_gpu_transformations(simplify=False)
    (name,) = read_by_control_flow(sdfg)
    assert sdfg.arrays[name].storage != dace.StorageType.GPU_Global
    written_by_host_code = [
        node
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == name and state.in_degree(node) and state.entry_node(node) is None
    ]
    assert written_by_host_code


def optional_on_the_device(condition: str) -> tuple[dace.SDFG, ConditionalBlock]:
    sdfg = dace.SDFG("optional_on_the_device")
    sdfg.add_array("A", [256], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.arrays["A"].optional = True
    sdfg.add_array("B", [256], dace.float64)
    before = sdfg.add_state(is_start_block=True)
    branch = ConditionalBlock("given")
    sdfg.add_node(branch)
    sdfg.add_edge(before, branch, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock(condition), arm)
    arm.add_state(is_start_block=True).add_mapped_tasklet(
        "copy", {"i": "0:256"}, {"a": dace.Memlet("A[i]")}, "o = a", {"o": dace.Memlet("B[i]")}, external_edges=True
    )
    return sdfg, branch


# Reproducer (never remove): ``A is not None`` tested the host copy, which always exists (offloading review)
def test_a_none_test_reads_the_pointer_of_the_caller():
    sdfg, branch = optional_on_the_device("A is not None")
    sdfg.apply_gpu_transformations(simplify=False)
    code = branch.branches[0][0].as_string
    assert "A_host" not in code and "A" in code


def test_a_none_test_beside_a_read_of_the_data_is_refused():
    sdfg, _ = optional_on_the_device("(A is not None) and (A[0] > 0)")
    with pytest.raises(NotImplementedError, match="against None"):
        sdfg.apply_gpu_transformations(simplify=False)


# Reproducer (never remove): the condition read the value from before the kernel (offloading review)
def test_a_condition_on_a_view_reads_what_the_last_kernel_wrote():
    sdfg = dace.SDFG("condition_on_a_view")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_view("v", [10], dace.float64)

    def fill(state: dace.SDFGState) -> None:
        state.add_mapped_tasklet("fill", {"i": "0:256"}, {}, "o = 1", {"o": dace.Memlet("A[i]")}, external_edges=True)

    host = sdfg.add_state(is_start_block=True)
    view, use = host.add_access("v"), host.add_tasklet("use", {"a"}, {"o"}, "o = a")
    host.add_edge(host.add_read("A"), None, view, "views", dace.Memlet("A[10:20]"))
    host.add_edge(view, None, use, "a", dace.Memlet("v[0]"))
    host.add_edge(use, "o", host.add_write("S"), None, dace.Memlet("S[0]"))
    kernel = sdfg.add_state_after(host)
    fill(kernel)
    branch = ConditionalBlock("positive")
    sdfg.add_node(branch)
    sdfg.add_edge(kernel, branch, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("v[0] > 0"), arm)
    fill(arm.add_state(is_start_block=True))
    sdfg.apply_gpu_transformations(simplify=False)
    (copy,) = sdfg.predecessors(branch)
    assert ("A_gpu", "A") in {
        (e.src.data, e.dst.data) for e in copy.edges() if isinstance(e.src, dace.nodes.AccessNode)
    }


if __name__ == "__main__":
    for reader in ("condition", "edge"):
        for is_scalar in (True, False):
            test_control_flow_reads_the_value_that_a_kernel_computed(reader, is_scalar)
    test_a_none_test_reads_the_pointer_of_the_caller()
    test_a_none_test_beside_a_read_of_the_data_is_refused()
    test_a_condition_on_a_view_reads_what_the_last_kernel_wrote()
