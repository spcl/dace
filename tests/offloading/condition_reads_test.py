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


if __name__ == "__main__":
    for reader in ("condition", "edge"):
        for is_scalar in (True, False):
            test_control_flow_reads_the_value_that_a_kernel_computed(reader, is_scalar)
