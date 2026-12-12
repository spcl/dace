# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the vectorized copy lowering: correctness, 2D, refusal cases."""

import numpy as np

import dace
from dace import Memlet
from dace.libraries.standard.nodes import CopyLibraryNode
from dace.sdfg.analysis.copy_planner import plan_copy
from dace.transformation.passes.lower_copy_plan import LowerCopyPlan
from dace.transformation.passes.plan_copies import copy_pattern


def copy_sdfg(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...], *, subset_a: str, subset_b: str
) -> tuple[dace.SDFG, CopyLibraryNode]:
    sdfg = dace.SDFG("lower_copy")
    state = sdfg.add_state("s")
    sdfg.add_array("A", shape_a, dace.float64)
    sdfg.add_array("S", shape_b, dace.float64)
    copy = CopyLibraryNode("copy")
    state.add_node(copy)
    state.add_edge(
        state.add_read("A"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, Memlet(data="A", subset=subset_a)
    )
    state.add_edge(
        copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("S"), None, Memlet(data="S", subset=subset_b)
    )
    return sdfg, copy


def run(sdfg: dace.SDFG, a: np.ndarray) -> np.ndarray:
    s = np.zeros_like(a)
    compiled = sdfg.compile()
    compiled(A=a, S=s)
    return s


def test_one_dimensional_copy_is_vectorized_and_correct():
    sdfg, _ = copy_sdfg((16,), (16,), subset_a="0:16", subset_b="0:16")
    results = LowerCopyPlan().apply_pass(sdfg, {})
    assert results["copy"] == "lowered"
    a = np.arange(16.0)
    np.testing.assert_array_equal(run(sdfg, a), a)


def test_two_dimensional_copy_vectorizes_the_last_axis():
    sdfg, _ = copy_sdfg((8, 16), (8, 16), subset_a="0:8, 0:16", subset_b="0:8, 0:16")
    results = LowerCopyPlan().apply_pass(sdfg, {})
    assert results["copy"] == "lowered"
    a = np.arange(128.0).reshape(8, 16)
    np.testing.assert_array_equal(run(sdfg, a), a)


def test_non_divisible_extent_is_left_as_a_copy():
    sdfg, copy = copy_sdfg((15,), (15,), subset_a="0:15", subset_b="0:15")
    results = LowerCopyPlan().apply_pass(sdfg, {})
    assert "not divisible" in results["copy"]
    assert any(node is copy for node in list(sdfg.states())[0].nodes())


def test_transpose_is_left_as_a_copy():
    sdfg, copy = copy_sdfg((16, 8), (8, 16), subset_a="0:16, 0:8", subset_b="0:8, 0:16")
    results = LowerCopyPlan().apply_pass(sdfg, {})
    assert results["copy"] != "lowered"
    assert any(node is copy for node in list(sdfg.states())[0].nodes())


def test_a_plan_can_be_computed_on_demand():
    sdfg, copy = copy_sdfg((16,), (16,), subset_a="0:16", subset_b="0:16")
    pattern = copy_pattern(sdfg, list(sdfg.states())[0], copy)
    assert pattern is not None
    assert plan_copy(pattern).vector_elements == 2
    assert LowerCopyPlan().apply_pass(sdfg, {})["copy"] == "lowered"
