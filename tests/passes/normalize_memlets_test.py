# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the normal form of memlets between two access nodes."""

import numpy as np
import pytest

import dace
from dace import subsets
from dace.sdfg.state import LoopRegion
from dace.sdfg.validation import InvalidSDFGEdgeError
from dace.transformation.interstate import LoopToMap, StateFusionExtended
from dace.transformation.passes.normalize_memlets import NormalizeMemlets

SUM = "lambda x, y: x + y"


def normalize(sdfg: dace.SDFG) -> int:
    """Normalizes ``sdfg``, checks that validation accepts the result and that a second run changes nothing."""
    modified = NormalizeMemlets().apply_pass(sdfg, {}) or 0
    with dace.config.set_temporary("experimental", "check_memlet_normalization", value=True):
        sdfg.validate()
    assert NormalizeMemlets().apply_pass(sdfg, {}) is None
    return modified


def copy_sdfg(
    name: str, memlet: dace.Memlet, dst: str = "B", dst_shape: tuple[int, ...] = (10,)
) -> tuple[dace.SDFG, dace.Memlet]:
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [10], dace.float64)
    if dst != "A":
        sdfg.add_array(dst, dst_shape, dace.float64)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("A"), state.add_write(dst), memlet)
    return sdfg, memlet


def assert_memlet(memlet: dace.Memlet, data: str, subset: str, other_subset: str | None) -> None:
    assert memlet.data == data
    assert memlet.subset == subsets.Range.from_string(subset)
    assert memlet.other_subset == (None if other_subset is None else subsets.Range.from_string(other_subset))


def test_direct_copy_names_the_source():
    sdfg, memlet = copy_sdfg("normalize_direct", dace.Memlet("B[6:9] -> [2:5]"))
    assert normalize(sdfg) == 1
    assert_memlet(memlet, "A", "2:5", "6:9")
    b = np.zeros(10)
    sdfg(A=np.arange(10.0), B=b)
    assert np.array_equal(b, [0, 0, 0, 0, 0, 0, 2, 3, 4, 0])


def test_copy_within_one_array_names_the_source():
    sdfg, memlet = copy_sdfg("normalize_same_array", dace.Memlet("A[5:8] -> [0:3]"), dst="A")
    memlet._is_data_src = False
    assert normalize(sdfg) == 1
    assert_memlet(memlet, "A", "0:3", "5:8")
    a = np.arange(10.0)
    sdfg(A=a)
    assert np.array_equal(a, [0, 1, 2, 3, 4, 0, 1, 2, 8, 9])


@pytest.mark.parametrize(
    "named, wcr, read, written",
    [("A", None, "2:5", "2:5"), ("B", None, "2:5", "2:5"), ("A", SUM, "2:5", "0:3"), ("B", SUM, "0:3", "2:5")],
)
def test_omitted_region_is_the_one_that_is_copied(named, wcr, read, written):
    """A plain copy reuses the region of the other end, a reduction starts at 0."""
    kind = "plain" if wcr is None else "wcr"
    sdfg, memlet = copy_sdfg(f"normalize_omitted_{named}_{kind}", dace.Memlet(f"{named}[2:5]", wcr=wcr))
    assert normalize(sdfg) == 1
    assert_memlet(memlet, "A", read, written)
    a, b = np.arange(10.0), np.zeros(10)
    sdfg(A=a, B=b)
    expected = np.zeros(10)
    expected[slice(*map(int, written.split(":")))] = a[slice(*map(int, read.split(":")))]
    assert np.array_equal(b, expected)


def test_reduction_that_changes_the_shape_is_unchanged():
    sdfg, _ = copy_sdfg("normalize_reshape", dace.Memlet("B[1:4, 0:2] -> [0:6]", wcr=SUM), dst_shape=(4, 5))
    assert normalize(sdfg) == 0


# Reproducer (never remove): reductions of one element that name their source were written to the source index
@pytest.mark.parametrize("named", ["source", "destination"])
def test_conflicting_reductions_of_one_element(named):
    sdfg = dace.SDFG(f"normalize_conflict_{named}")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [3, 3], dace.float64)
    state = sdfg.add_state()
    write = state.add_write("B")
    for _ in range(2):
        memlet = dace.Memlet("A[0] -> [1, 2]" if named == "source" else "B[1, 2] -> [0]", wcr=SUM)
        state.add_nedge(state.add_read("A"), write, memlet)
    b = np.zeros((3, 3))
    sdfg(A=np.ones(1), B=b)
    expected = np.zeros((3, 3))
    expected[1, 2] = 2
    assert np.array_equal(b, expected)


# Reproducer (never remove): LoopToMap compared the source regions of copies that name their source, and made a race
@pytest.mark.parametrize("named", ["source", "destination"])
def test_loop_to_map_compares_written_regions(named):
    """``A[i] = X[i]; A[i + 1] = Y[i]`` writes each element in two iterations."""
    sdfg = dace.SDFG(f"normalize_loop_to_map_{named}")
    for name in ("X", "Y", "A"):
        sdfg.add_array(name, [20], dace.float64)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state(is_start_block=True)
    for state, source, index in ((first, "X", "i"), (loop.add_state_after(first), "Y", "i + 1")):
        memlet = dace.Memlet(f"{source}[i] -> [{index}]" if named == "source" else f"A[{index}] -> [i]")
        state.add_nedge(state.add_read(source), state.add_write("A"), memlet)
    assert sdfg.apply_transformations(LoopToMap) == 0


# Reproducer (never remove): StateFusionExtended missed that a reduction that names its source reads its destination
@pytest.mark.parametrize("named", ["source", "destination"])
def test_state_fusion_keeps_a_reduction_after_its_initialization(named):
    sdfg = dace.SDFG(f"normalize_state_fusion_{named}")
    sdfg.add_array("X", [5], dace.float64)
    sdfg.add_array("A", [5], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    second = sdfg.add_state_after(first)
    outputs = {"o": dace.Memlet("A[i]")}
    first.add_mapped_tasklet("init", dict(i="0:5"), {}, "o = 0", outputs, external_edges=True)
    memlet = dace.Memlet("X[0:5] -> [0:5]" if named == "source" else "A[0:5] -> [0:5]", wcr=SUM)
    second.add_nedge(second.add_read("X"), second.add_write("A"), memlet)
    assert sdfg.apply_transformations(StateFusionExtended) == 0


def map_sdfg(name: str) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.AccessNode]:
    """Copies the rows of A to C through a map-local array that all memlets name."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4, 5], dace.float64)
    sdfg.add_array("C", [4, 5], dace.float64)
    sdfg.add_transient("loc", [5], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", dict(i="0:4"))
    loc = state.add_access("loc")
    entry.add_scope_connectors("A")
    exit_node.add_scope_connectors("C")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:4, 0:5]"))
    state.add_edge(entry, "OUT_A", loc, None, dace.Memlet("loc[0:5] -> [i, 0:5]"))
    state.add_edge(loc, None, exit_node, "IN_C", dace.Memlet("loc[0:5] -> [i, 0:5]"))
    state.add_edge(exit_node, "OUT_C", state.add_write("C"), None, dace.Memlet("C[0:4, 0:5]"))
    return sdfg, state, loc


def test_memlets_through_a_scope_name_the_outer_container():
    sdfg, state, loc = map_sdfg("normalize_map")
    assert normalize(sdfg) == 2
    assert_memlet(state.in_edges(loc)[0].data, "A", "i, 0:5", "0:5")
    assert_memlet(state.out_edges(loc)[0].data, "C", "i, 0:5", "0:5")
    a, c = np.random.rand(4, 5), np.zeros((4, 5))
    sdfg(A=a, C=c)
    assert np.array_equal(a, c)


def test_only_the_inner_edge_describes_the_inner_container():
    sdfg, state, _ = map_sdfg("normalize_outer_edge")
    normalize(sdfg)
    outer = state.out_edges(state.source_nodes()[0])[0].data
    outer.other_subset = subsets.Range.from_string("0:5")
    outer.allow_oob = True
    assert NormalizeMemlets().apply_pass(sdfg, {}) == 1
    assert_memlet(outer, "A", "0:4, 0:5", None)


def test_container_that_passes_through_a_scope_has_no_other_subset():
    sdfg = dace.SDFG("normalize_identity")
    sdfg.add_array("A", [10], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("elements", dict(i="0:10"))
    inner = state.add_access("A")
    increment = state.add_tasklet("increment", {"a"}, {"b"}, "b = a + 1")
    state.add_memlet_path(state.add_read("A"), entry, inner, memlet=dace.Memlet("A[i] -> [i]"))
    state.add_edge(inner, None, increment, "a", dace.Memlet("A[i]"))
    state.add_memlet_path(increment, exit_node, state.add_write("A"), src_conn="b", memlet=dace.Memlet("A[i]"))
    normalize(sdfg)
    assert_memlet(state.in_edges(inner)[0].data, "A", "i", None)
    a = np.arange(10.0)
    sdfg(A=a)
    assert np.array_equal(a, np.arange(10.0) + 1)


def test_nested_sdfg():
    inner, memlet = copy_sdfg("normalize_inner", dace.Memlet("B[6:9] -> [2:5]"))
    sdfg = dace.SDFG("normalize_nested")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {"A": None}, {"B": None})
    state.add_edge(state.add_read("A"), None, node, "A", dace.Memlet("A[0:10]"))
    state.add_edge(node, "B", state.add_write("B"), None, dace.Memlet("B[0:10]"))
    assert normalize(sdfg) == 1
    assert_memlet(memlet, "A", "2:5", "6:9")


def test_view_memlet_is_unchanged():
    """The container that a memlet next to a view names tells which array the view refers to."""
    sdfg = dace.SDFG("normalize_view")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_view("V", [2, 5], dace.float64)
    sdfg.add_array("B", [2, 5], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("V")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet("A[0:10]"))
    state.add_nedge(view, state.add_write("B"), dace.Memlet("V[0:2, 0:5]"))
    assert normalize(sdfg) == 0


def test_validation_rejects_a_memlet_that_is_not_normalized():
    sdfg, _, _ = map_sdfg("normalize_validation")
    sdfg.validate()
    with dace.config.set_temporary("experimental", "check_memlet_normalization", value=True):
        with pytest.raises(InvalidSDFGEdgeError, match="not normalized"):
            sdfg.validate()


def test_simplify_normalizes():
    sdfg, memlet = copy_sdfg("normalize_simplify", dace.Memlet("B[6:9] -> [2:5]"))
    sdfg.simplify()
    assert_memlet(memlet, "A", "2:5", "6:9")


if __name__ == "__main__":
    test_direct_copy_names_the_source()
    test_copy_within_one_array_names_the_source()
    test_omitted_region_is_the_one_that_is_copied("A", None, "2:5", "2:5")
    test_omitted_region_is_the_one_that_is_copied("B", None, "2:5", "2:5")
    test_omitted_region_is_the_one_that_is_copied("A", SUM, "2:5", "0:3")
    test_omitted_region_is_the_one_that_is_copied("B", SUM, "0:3", "2:5")
    test_reduction_that_changes_the_shape_is_unchanged()
    test_conflicting_reductions_of_one_element("source")
    test_conflicting_reductions_of_one_element("destination")
    for named in ("source", "destination"):
        test_loop_to_map_compares_written_regions(named)
        test_state_fusion_keeps_a_reduction_after_its_initialization(named)
    test_memlets_through_a_scope_name_the_outer_container()
    test_only_the_inner_edge_describes_the_inner_container()
    test_container_that_passes_through_a_scope_has_no_other_subset()
    test_nested_sdfg()
    test_view_memlet_is_unchanged()
    test_validation_rejects_a_memlet_that_is_not_normalized()
    test_simplify_normalizes()
