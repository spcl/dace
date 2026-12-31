# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The thread-block size around a node in device code, also from SDFGs nested in control flow regions."""

import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.scope import devicelevel_block_size
from dace.sdfg.state import ConditionalBlock

S = dace.ScheduleType


@dace.program
def inner(A: dace.float64[32], i: dace.int64):
    A[i] = A[i] + 1


inner_sdfg = inner.to_sdfg(simplify=False)  # Calls of an SDFG are always nested


@dace.program
def outer(A: dace.float64[32], flag: dace.int32[32]):
    for i in dace.map[0:32]:
        if flag[i] > 0:
            inner_sdfg(A=A, i=i)


def test_nested_sdfg_in_a_branch():
    sdfg = outer.to_sdfg(simplify=False)
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.GPU_Device
    # The innermost SDFG, nested in a state of a branch
    nested = [n for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG) and "inner" in n.sdfg.name]
    assert nested
    region = nested[0].sdfg.parent.parent_graph
    while region is not None and not isinstance(region, ConditionalBlock):
        region = region.parent_graph
    assert region is not None, "The nested SDFG is not in a branch"
    nested_sdfg = nested[0].sdfg
    state, node = next((s, n) for s in nested_sdfg.states() for n in s.nodes() if isinstance(n, nodes.Tasklet))
    expected = tuple(int(s) for s in dace.Config.get("compiler", "cuda", "default_block_size").split(","))
    assert devicelevel_block_size(nested_sdfg, state, node) == expected


@dace.program
def two_maps(A: dace.float64[32, 32]):
    for i in dace.map[0:32]:
        for j in dace.map[0:32]:
            A[i, j] = i + j


@pytest.mark.parametrize(
    "outer_schedule, inner_schedule, expected",
    [
        (S.GPU_Device(block_size=(128,)), S.GPU_ThreadBlock(dynamic=True), (128, 1, 1)),
        (S.GPU_Device(block_size=(128, 1, 1)), S.Sequential, (128, 1, 1)),
        (S.GPU_Device, S.GPU_ThreadBlock(dynamic=True), None),
        (S.GPU_Persistent(block_size=(128, 1, 1)), S.GPU_Device, (128, 1, 1)),
        (S.GPU_Device, S.GPU_ThreadBlock, (32,)),
        (S.Sequential, S.Sequential, ()),
    ],
)
def test_block_size_of_kernel_schedule(outer_schedule: S, inner_schedule: S, expected: tuple[int, ...] | None):
    """The size is that of a static thread-block map, or else of the kernel schedule, or else the configured default
    (``None`` here; an empty tuple stands for a node outside device code)."""
    sdfg = two_maps.to_sdfg(simplify=True)
    state, tasklet = next((s, n) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet))
    inner_entry = state.entry_node(tasklet)
    inner_entry.map.schedule = inner_schedule
    state.entry_node(inner_entry).map.schedule = outer_schedule
    if expected is None:
        expected = tuple(int(s) for s in dace.Config.get("compiler", "cuda", "default_block_size").split(","))
    assert devicelevel_block_size(state.sdfg, state, tasklet) == (expected or None)


if __name__ == "__main__":
    test_nested_sdfg_in_a_branch()
    test_block_size_of_kernel_schedule(S.GPU_Device(block_size=(128,)), S.GPU_ThreadBlock(dynamic=True), (128, 1, 1))
    test_block_size_of_kernel_schedule(S.GPU_Device(block_size=(128, 1, 1)), S.Sequential, (128, 1, 1))
    test_block_size_of_kernel_schedule(S.GPU_Device, S.GPU_ThreadBlock(dynamic=True), None)
    test_block_size_of_kernel_schedule(S.GPU_Persistent(block_size=(128, 1, 1)), S.GPU_Device, (128, 1, 1))
    test_block_size_of_kernel_schedule(S.GPU_Device, S.GPU_ThreadBlock, (32,))
    test_block_size_of_kernel_schedule(S.Sequential, S.Sequential, ())
