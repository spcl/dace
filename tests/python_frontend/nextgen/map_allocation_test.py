# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that schedule trees record which map iteration owns a variable."""

import numpy as np
import pytest

import dace
from dace import dtypes, nodes, subsets
from dace.frontend.python import nextgen
from dace.frontend.python.nextgen.common import TreeVerificationError
from dace.frontend.python.nextgen.verify import verify_tree
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _allocations(tree: tn.ScheduleTreeRoot, name: str) -> list[list[str]]:
    """Returns the parameters of the map that directly contains each allocation of a container."""
    result = []
    for node in tree.preorder_traversal():
        if isinstance(node, tn.AllocNode) and node.target == name:
            assert isinstance(node.parent, tn.MapScope)
            result.append(node.parent.node.map.params)
    return result


def _is_argument(sdfg: dace.SDFG, name: str) -> bool:
    """Whether a nested SDFG receives a container from outside."""
    return any(name in nested.arrays and not nested.arrays[name].transient for nested in sdfg.all_sdfgs_recursive())


@pytest.mark.parametrize("simplify", (False, True))
def test_partially_written_array(simplify):
    """The first statement writes one element, so the contents of the array look as if they came from outside."""

    @dace.program
    def partially_written(A: dace.float64[64], B: dace.float64[64]):
        for i in dace.map[0:64]:
            local = dace.define_local([4], dace.float64)
            local[1] = A[i]
            for _ in range(3):
                local[1] += 1
            B[i] = local[1]

    assert _allocations(nextgen.parse_program(partially_written), "local") == [["i"]]
    sdfg = partially_written.to_sdfg(simplify=simplify)
    assert not _is_argument(sdfg, "local")
    result = np.zeros(64)
    sdfg(A=np.arange(64.0), B=result)
    assert np.array_equal(result, np.arange(64.0) + 3)


def test_array_that_function_accumulates():
    """A function that is called in a loop reads and writes an array that the map creates."""

    @dace.program
    def add_to(values: dace.float64[4], total: dace.float64[4]):
        total[:] = total + values

    @dace.program
    def accumulated(A: dace.float64[16, 3, 4], B: dace.float64[16, 4]):
        for i in dace.map[0:16]:
            total = dace.ndarray([4], dtype=dace.float64)
            total[:] = 0
            for k in range(3):
                values = dace.ndarray([4], dtype=dace.float64)
                values[:] = A[i, k]
                add_to(values, total)
            B[i] = total

    tree = nextgen.parse_program(accumulated)
    assert _allocations(tree, "total") == [["i"]]
    assert _allocations(tree, "values") == [["i"]]
    sdfg = accumulated.to_sdfg()
    assert not _is_argument(sdfg, "total") and not _is_argument(sdfg, "values")
    array = np.random.default_rng(0).random((16, 3, 4))
    result = np.zeros((16, 4))
    sdfg(A=array.copy(), B=result)
    assert np.allclose(result, array.sum(axis=1))


def test_scalar_in_several_maps():
    """Maps that use the same name for a temporary value do not share it."""

    @dace.program
    def several_maps(A: dace.float64[8], B: dace.float64[8]):
        for i in dace.map[0:8]:
            x = A[i] + 1
            B[i] = x * x
        for j in dace.map[0:8]:
            x = A[j] + 2
            B[j] += x * x

    assert _allocations(nextgen.parse_program(several_maps), "x") == [["i"], ["j"]]
    array, result = np.arange(8.0), np.zeros(8)
    several_maps(array.copy(), result)
    assert np.array_equal(result, (array + 1) ** 2 + (array + 2) ** 2)


def test_scalar_in_several_inner_maps():
    @dace.program
    def several_inner_maps(A: dace.float64[4, 8], B: dace.float64[4, 8]):
        for i in dace.map[0:4]:
            for j in dace.map[0:8]:
                x = A[i, j] + 1
                B[i, j] = x * x
            for k in dace.map[0:8]:
                x = A[i, k] + 2
                B[i, k] += x * x

    assert _allocations(nextgen.parse_program(several_inner_maps), "x") == [["j"], ["k"]]
    array, result = np.arange(32.0).reshape(4, 8).copy(), np.zeros((4, 8))
    several_inner_maps(array.copy(), result)
    assert np.array_equal(result, (array + 1) ** 2 + (array + 2) ** 2)


def test_array_shared_by_inner_maps():
    """The iteration of the outer map owns the array, as the second map reads what the first one writes."""

    @dace.program
    def shared_by_inner_maps(A: dace.float64[4, 8], B: dace.float64[4, 8]):
        for i in dace.map[0:4]:
            local = dace.define_local([8], dace.float64)
            for j in dace.map[0:8]:
                local[j] = A[i, j]
            for k in dace.map[0:8]:
                B[i, k] = local[7 - k]

    assert _allocations(nextgen.parse_program(shared_by_inner_maps), "local") == [["i"]]
    array, result = np.arange(32.0).reshape(4, 8).copy(), np.zeros((4, 8))
    shared_by_inner_maps(array.copy(), result)
    assert np.array_equal(result, array[:, ::-1])


def test_array_created_outside_of_map():
    """The iterations of a map share an array that exists before the map."""

    @dace.program
    def created_outside(A: dace.float64[8], B: dace.float64[8]):
        shared = dace.define_local([8], dace.float64)
        for i in dace.map[0:8]:
            shared[i] = A[i]
        for i in dace.map[0:8]:
            B[i] = shared[7 - i]

    assert not _allocations(nextgen.parse_program(created_outside), "shared")
    result = np.zeros(8)
    created_outside(np.arange(8.0), result)
    assert np.array_equal(result, np.arange(8.0)[::-1])


def test_unknown_container_is_invalid():
    map_ = nodes.Map("map", ["i"], subsets.Range([(0, 7, 1)]), dtypes.ScheduleType.Default)
    scope = tn.MapScope(node=nodes.MapEntry(map_), children=[tn.AllocNode(target="missing")])
    tree = tn.ScheduleTreeRoot(name="tree", children=[scope])
    with pytest.raises(TreeVerificationError, match="missing"):
        verify_tree(tree)


def test_container_in_range_or_subset_is_invalid():
    """Ranges of maps and subsets of memlets can only name symbols: a scalar has to be read into a symbol first."""
    containers = {"n": dace.data.Scalar(dace.int64), "A": dace.data.Array(dace.float64, [8])}
    map_ = nodes.Map("map", ["i"], subsets.Range.from_string("0:n"), dtypes.ScheduleType.Default)
    scope = tn.MapScope(node=nodes.MapEntry(map_), children=[])
    tree = tn.ScheduleTreeRoot(name="tree", containers=dict(containers), children=[scope])
    with pytest.raises(TreeVerificationError, match='names the container "n"'):
        verify_tree(tree)

    bound = tn.DynScopeCopyNode(target="__dyn0", memlet=dace.Memlet("A[n]"))
    tree = tn.ScheduleTreeRoot(name="tree", containers=dict(containers), children=[bound])
    with pytest.raises(TreeVerificationError, match='names the container "n"'):
        verify_tree(tree)


if __name__ == "__main__":
    test_partially_written_array(False)
    test_partially_written_array(True)
    test_array_that_function_accumulates()
    test_scalar_in_several_maps()
    test_scalar_in_several_inner_maps()
    test_array_shared_by_inner_maps()
    test_array_created_outside_of_map()
    test_unknown_container_is_invalid()
    test_container_in_range_or_subset_is_invalid()
