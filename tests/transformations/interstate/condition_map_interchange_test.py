# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the conditional map interchange transformation."""

from copy import deepcopy

import numpy as np

import dace
from dace.transformation.interstate import ConditionMapInterchange


def _test_for_unchanged_behavior(prog, num_apps):
    sdfg: dace.SDFG = prog.to_sdfg(simplify=True)
    sdfg.validate()

    # Get ground truth values if we expect eliminations
    if num_apps > 0:
        input_data = {}
        for argName, argType in sdfg.arglist().items():
            if isinstance(argType, dace.data.Scalar):
                input_data[argName] = np.random.rand(1).astype(argType.dtype.type)[0]
            elif isinstance(argType, dace.data.Array):
                arr = dace.ndarray(shape=argType.shape, dtype=argType.dtype)
                arr[:] = np.random.rand(*argType.shape).astype(argType.dtype.type)
                input_data[argName] = arr
        ground_truth = deepcopy(input_data)
        sdfg(**ground_truth)

    # Apply the transformation
    assert sdfg.apply_transformations_repeated(ConditionMapInterchange) == num_apps
    sdfg.validate()

    # Test if the behavior is unchanged if we expect eliminations
    if num_apps > 0:
        output_data = deepcopy(input_data)
        sdfg(**output_data)
        np.testing.assert_equal(output_data, ground_truth)


def test_condition_map_interchange_basic():

    @dace.program
    def tester(A: dace.float32[10], cond: dace.bool[1]):
        if cond[0]:
            for i in dace.map[0:10]:
                A[i] = A[i] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_nested():

    @dace.program
    def tester(A: dace.float32[10, 10], cond: dace.bool[1]):
        for i in dace.map[0:10]:
            if cond[0]:
                for j in dace.map[0:10]:
                    A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_nested_dep():

    @dace.program
    def tester(A: dace.float32[10, 10]):
        for i in dace.map[0:10]:
            if A[i, 0] * A[i, 0] >= 0:
                for j in dace.map[0:10]:
                    A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_multiple_conditions():

    @dace.program
    def tester(A: dace.float32[10, 10], cond1: dace.bool[1], cond2: dace.bool[1]):
        for i in dace.map[0:10]:
            if cond1[0] and cond2[0]:
                for j in dace.map[0:10]:
                    A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_nested_multiple_conditions():

    @dace.program
    def tester(A: dace.float32[10, 10], cond1: dace.bool[1], cond2: dace.bool[1]):
        for i in dace.map[0:10]:
            if cond1[0]:
                for j in dace.map[0:10]:
                    if cond2[0]:
                        A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_conditional_write():

    @dace.program
    def tester(A: dace.float32[10, 10]):
        for i in dace.map[0:10]:
            if i % 2 == 0:
                for j in dace.map[0:10]:
                    A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_multiple_writes():

    @dace.program
    def tester(A: dace.float32[10, 10], cond: dace.bool[1]):
        for i in dace.map[0:10]:
            if cond[0]:
                for j in dace.map[0:10]:
                    A[i, j] = A[i, j] + 1
                    A[i, j] = A[i, j] * 2

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_nested_dependency():

    @dace.program
    def tester(A: dace.float32[10, 10]):
        for i in dace.map[0:10]:
            if A[i, 0] > 0.5:
                for j in dace.map[1:10]:
                    A[i, j] = A[i, j] + A[i, 0]

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_no_condition():

    @dace.program
    def tester(A: dace.float32[10, 10]):
        for i in dace.map[0:10]:
            for j in dace.map[0:10]:
                A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 0)


def test_condition_map_interchange_complex_condition():

    @dace.program
    def tester(A: dace.float32[10, 10], cond1: dace.bool[1], cond2: dace.bool[1]):
        for i in dace.map[0:10]:
            if (cond1[0] or cond2[0]) and i % 2 == 0:
                for j in dace.map[0:10]:
                    A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_dependent_condition():

    @dace.program
    def tester(A: dace.float32[10, 10]):
        for i in dace.map[0:10]:
            if A[i, 0] > 0:
                for j in dace.map[0:10]:
                    if A[i, j] < 0.5:
                        A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_multiple_nested_conditions():

    @dace.program
    def tester(A: dace.float32[10, 10], cond1: dace.bool[1], cond2: dace.bool[1]):
        for i in dace.map[0:10]:
            if cond1[0]:
                for j in dace.map[0:10]:
                    if cond2[0] and j % 2 == 0:
                        A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_non_affine_condition():

    @dace.program
    def tester(A: dace.float32[10, 10]):
        for i in dace.map[0:10]:
            if i * i < 50:
                for j in dace.map[0:10]:
                    A[i, j] = A[i, j] + 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_data_dependency():

    @dace.program
    def tester(A: dace.float32[10]):
        if A[4] < 10:
            for i in dace.map[0:10]:
                A[i] = 10

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_data_dependency2():

    @dace.program
    def tester(A: dace.float32[10]):
        if A[4] < 10:
            for i in dace.map[0:10]:
                A[i] = A[i] + 10

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_data_dependency3():

    @dace.program
    def tester(A: dace.float32[10], i_sym: dace.int32[1]):
        if i_sym[0] < 10:
            for i in dace.map[0:10]:
                A[i] = A[i] + 10
                i_sym[0] += 1

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_symbol_dependency():

    @dace.program
    def tester(A: dace.float32[20], i_sym: dace.int32):
        if i_sym < 10:
            for i in dace.map[0:10]:
                A[i_sym + i] = A[i_sym + i] + 10

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_scalar_index():
    """A map body that indexes with a scalar argument keeps reading it through a symbol after simplification."""

    @dace.program
    def tester(A: dace.float32[20], B: dace.float32[20], i_sym: dace.int32):
        if i_sym < 10:
            for i in dace.map[0:10]:
                B[i] = A[i_sym] + 10

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_symbol_dependency2():

    @dace.program
    def tester(A: dace.float32[10], count: dace.int32[1]):
        if count[0] < 10:
            for i in dace.map[0:10]:
                A[i] = A[i] + 10
                count[0] += 1
        if count[0] < 10:
            A[0] = A[0] + 10

    _test_for_unchanged_behavior(tester, 1)


def test_condition_map_interchange_conditional_assignment():
    """Values that are assigned in a branch without a map have to keep their condition."""
    sdfg = dace.SDFG("conditional_assignment")
    sdfg.add_array("A", [1], dace.int64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_symbol("j", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    block = dace.sdfg.state.ConditionalBlock("block")
    sdfg.add_node(block)
    sdfg.add_edge(start, block, dace.InterstateEdge(assignments={"k": "0"}))
    branch = dace.sdfg.state.ControlFlowRegion("branch", sdfg)
    first = branch.add_state("first", is_start_block=True)
    branch.add_state_after(first, "second", assignments={"k": "j"})
    block.add_branch(dace.properties.CodeBlock("i > 0"), branch)
    end = sdfg.add_state_after(block, "end")
    tasklet = end.add_tasklet("write", {}, {"out"}, "out = k")
    end.add_edge(tasklet, "out", end.add_write("A"), None, dace.Memlet("A[0]"))

    assert sdfg.apply_transformations_repeated(ConditionMapInterchange) == 0
    A = np.ones(1, dtype=np.int64)
    sdfg(A=A, i=0, j=5)
    assert A[0] == 0


def test_condition_map_interchange_break():
    """The branch ends the loop around it, which is lost if only the states of the branch are moved."""

    @dace.program
    def program(A: dace.float64[4]):
        i = 0
        while i < 4:
            if A[i] > 2:
                break
            A[i] = 10
            i += 1

    sdfg = program.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(ConditionMapInterchange) == 0
    A = np.array([1.0, 2.0, 3.0, 1.0])
    sdfg(A=A)
    assert A.tolist() == [10, 10, 3, 1]


if __name__ == "__main__":
    test_condition_map_interchange_basic()
    test_condition_map_interchange_nested()
    test_condition_map_interchange_nested_dep()
    test_condition_map_interchange_multiple_conditions()
    test_condition_map_interchange_nested_multiple_conditions()
    test_condition_map_interchange_conditional_write()
    test_condition_map_interchange_multiple_writes()
    test_condition_map_interchange_nested_dependency()
    test_condition_map_interchange_no_condition()
    test_condition_map_interchange_complex_condition()
    test_condition_map_interchange_dependent_condition()
    test_condition_map_interchange_multiple_nested_conditions()
    test_condition_map_interchange_non_affine_condition()
    test_condition_map_interchange_data_dependency()
    test_condition_map_interchange_data_dependency2()
    test_condition_map_interchange_data_dependency3()
    test_condition_map_interchange_symbol_dependency()
    test_condition_map_interchange_scalar_index()
    test_condition_map_interchange_symbol_dependency2()
    test_condition_map_interchange_conditional_assignment()
    test_condition_map_interchange_break()
