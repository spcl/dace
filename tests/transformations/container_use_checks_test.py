# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests that transformations which remove a transient, or the computation that writes it, see every read of the
transient, also the reads that have no access node: interstate edges of any control flow region, conditions of
conditional blocks, loop statements and symbol mappings of nested SDFGs.
"""

import numpy
import pytest

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.dataflow import (
    MapFusionVertical,
    MapReduceFusion,
    RedundantArray,
    RedundantSecondArray,
    TaskletFusion,
)
from dace.transformation.passes.analysis import FindSingleUseData

READERS = ["interstate_edge", "interstate_edge_in_loop", "conditional_block", "loop_condition", "symbol_mapping"]
PRODUCERS = ["tasklet_fusion", "redundant_array", "redundant_second_array", "map_fusion", "map_reduce_fusion"]
TRANSFORMATIONS = {
    "tasklet_fusion": TaskletFusion,
    "redundant_array": RedundantArray,
    "redundant_second_array": RedundantSecondArray,
    "map_fusion": MapFusionVertical,
    "map_reduce_fusion": MapReduceFusion,
}


def add_producer(sdfg: SDFG, state: SDFGState, producer: str) -> str:
    """
    Adds a computation to ``state`` that goes through the transient ``tmp``, in the pattern that the transformation
    named by ``producer`` matches.

    :param sdfg: The SDFG to add the containers to.
    :param state: The state to add the computation to.
    :param producer: One of ``PRODUCERS``.
    :return: An expression that reads one element of ``tmp``.
    """
    sdfg.add_array("A", [4], dace.int64)
    sdfg.add_array("B", [4], dace.int64)
    if producer == "tasklet_fusion":
        sdfg.add_scalar("tmp", dace.int64, transient=True)
        first = state.add_tasklet("first", {"a"}, {"out"}, "out = a + 1")
        second = state.add_tasklet("second", {"inp"}, {"out"}, "out = inp * 2")
        tmp = state.add_access("tmp")
        state.add_edge(state.add_read("A"), None, first, "a", Memlet("A[0]"))
        state.add_edge(first, "out", tmp, None, Memlet("tmp"))
        state.add_edge(tmp, None, second, "inp", Memlet("tmp"))
        state.add_edge(second, "out", state.add_write("B"), None, Memlet("B[0]"))
        return "tmp"

    if producer == "map_reduce_fusion":
        sdfg.add_array("tmp", [4, 4], dace.int64, transient=True)
        state.add_mapped_tasklet(
            "outer_product",
            dict(i="0:4", j="0:4"),
            {"a": Memlet("A[i]"), "b": Memlet("A[j]")},
            "out = a * b",
            {"out": Memlet("tmp[i, j]")},
            external_edges=True,
        )
        tmp = next(node for node in state.data_nodes() if node.data == "tmp")
        reduce = state.add_reduce("lambda a, b: a + b", axes=[1], identity=0)
        state.add_edge(tmp, None, reduce, None, Memlet("tmp[0:4, 0:4]"))
        state.add_edge(reduce, None, state.add_write("B"), None, Memlet("B[0:4]"))
        return "tmp[1, 1]"

    sdfg.add_array("tmp", [4], dace.int64, transient=True)
    if producer == "redundant_array":
        state.add_mapped_tasklet(
            "increment",
            dict(i="0:4"),
            {"a": Memlet("A[i]")},
            "out = a + 1",
            {"out": Memlet("tmp[i]")},
            external_edges=True,
        )
        tmp = next(node for node in state.data_nodes() if node.data == "tmp")
        state.add_edge(tmp, None, state.add_write("B"), None, Memlet("tmp[0:4] -> [0:4]"))
    elif producer == "redundant_second_array":
        tmp = state.add_access("tmp")
        state.add_edge(state.add_read("A"), None, tmp, None, Memlet("A[0:4] -> [0:4]"))
        state.add_mapped_tasklet(
            "increment",
            dict(i="0:4"),
            {"a": Memlet("tmp[i]")},
            "out = a + 1",
            {"out": Memlet("B[i]")},
            external_edges=True,
            input_nodes={"tmp": tmp},
        )
    elif producer == "map_fusion":
        state.add_mapped_tasklet(
            "increment",
            dict(i="0:4"),
            {"a": Memlet("A[i]")},
            "out = a + 1",
            {"out": Memlet("tmp[i]")},
            external_edges=True,
        )
        tmp = next(node for node in state.data_nodes() if node.data == "tmp")
        state.add_mapped_tasklet(
            "double",
            dict(i="0:4"),
            {"a": Memlet("tmp[i]")},
            "out = a * 2",
            {"out": Memlet("B[i]")},
            external_edges=True,
            input_nodes={"tmp": tmp},
        )
    else:
        raise ValueError(producer)
    return "tmp[1]"


def add_marker_write(state: SDFGState) -> None:
    """
    Adds a write of a constant to ``C`` to ``state``, so that the state is not empty.

    :param state: The state to add the write to.
    """
    tasklet = state.add_tasklet("mark", {}, {"out"}, "out = 5")
    state.add_edge(tasklet, "out", state.add_write("C"), None, Memlet("C[0]"))


def add_reader(sdfg: SDFG, producer_state: SDFGState, element: str, reader: str) -> None:
    """
    Adds control flow after ``producer_state`` that reads ``element`` without an access node.

    :param sdfg: The SDFG to extend.
    :param producer_state: The state after which the read happens.
    :param element: The expression that reads the container.
    :param reader: One of ``READERS``.
    """
    sdfg.add_array("C", [1], dace.int64)
    condition = f"{element} > 0"
    if reader in ("interstate_edge_in_loop", "loop_condition"):
        sdfg.add_symbol("k", dace.int64)
    if reader == "interstate_edge":
        after = sdfg.add_state("after")
        sdfg.add_edge(producer_state, after, InterstateEdge(condition=condition))
        add_marker_write(after)
    elif reader == "interstate_edge_in_loop":
        loop = LoopRegion(
            "loop", condition_expr="k < 3", loop_var="k", initialize_expr="k = 0", update_expr="k = k + 1", sdfg=sdfg
        )
        sdfg.add_node(loop)
        sdfg.add_edge(producer_state, loop, InterstateEdge())
        first = loop.add_state("first", is_start_block=True)
        second = loop.add_state("second")
        loop.add_edge(first, second, InterstateEdge(condition=condition))
        add_marker_write(second)
    elif reader == "conditional_block":
        conditional = ConditionalBlock("conditional")
        sdfg.add_node(conditional)
        sdfg.add_edge(producer_state, conditional, InterstateEdge())
        branch = ControlFlowRegion("branch", sdfg=sdfg)
        conditional.add_branch(CodeBlock(condition), branch)
        add_marker_write(branch.add_state("inside", is_start_block=True))
    elif reader == "loop_condition":
        loop = LoopRegion(
            "loop",
            condition_expr=f"k < 3 and {condition}",
            loop_var="k",
            initialize_expr="k = 0",
            update_expr="k = k + 1",
            sdfg=sdfg,
        )
        sdfg.add_node(loop)
        sdfg.add_edge(producer_state, loop, InterstateEdge())
        add_marker_write(loop.add_state("body", is_start_block=True))
    elif reader == "symbol_mapping":
        nested = SDFG("nested")
        nested.add_symbol("threshold", dace.int64)
        nested.add_array("C", [1], dace.int64)
        first = nested.add_state("first", is_start_block=True)
        second = nested.add_state("second")
        nested.add_edge(first, second, InterstateEdge(condition="threshold > 0"))
        add_marker_write(second)
        after = sdfg.add_state_after(producer_state, "after")
        node = after.add_nested_sdfg(nested, {}, {"C"}, symbol_mapping={"threshold": element})
        after.add_edge(node, "C", after.add_write("C"), None, Memlet("C[0]"))
    else:
        raise ValueError(reader)


def make_sdfg(producer: str, reader: str) -> SDFG:
    """
    Creates an SDFG in which the transient ``tmp`` is computed by ``producer`` and then read by ``reader``.

    :param producer: One of ``PRODUCERS``.
    :param reader: One of ``READERS``.
    :return: The SDFG.
    """
    sdfg = SDFG(f"container_use_{producer}_{reader}")
    state = sdfg.add_state("compute", is_start_block=True)
    element = add_producer(sdfg, state, producer)
    add_reader(sdfg, state, element, reader)
    sdfg.validate()
    return sdfg


def is_written(sdfg: SDFG, name: str) -> bool:
    """
    Checks whether some access node of the container ``name`` receives data.

    :param sdfg: The SDFG to inspect.
    :param name: The name of the container.
    :return: True if an access node of the container has an incoming memlet that is not empty.
    """
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data == name and any(not edge.data.is_empty() for edge in state.in_edges(node)):
                return True
    return False


@pytest.mark.parametrize("reader", READERS)
def test_query_reports_reads_without_access_nodes(reader: str):
    sdfg = make_sdfg("redundant_array", reader)
    assert sdfg.data_read_without_access_nodes() == {"tmp"}
    assert "tmp" in sdfg.read_and_write_sets()[0]
    assert "tmp" in sdfg.shared_transients(check_toplevel=False)
    assert "tmp" not in FindSingleUseData().apply_pass(sdfg, {})[sdfg]


def test_query_ignores_containers_read_through_access_nodes():
    sdfg = SDFG("container_use_no_reader")
    add_producer(sdfg, sdfg.add_state("compute", is_start_block=True), "redundant_array")
    assert sdfg.data_read_without_access_nodes() == set()
    assert "tmp" in FindSingleUseData().apply_pass(sdfg, {})[sdfg]


@pytest.mark.parametrize("reader", READERS)
def test_remove_data_refuses_container_that_is_still_read(reader: str):
    sdfg = make_sdfg("redundant_array", reader)
    for state in sdfg.states():
        state.remove_nodes_from([node for node in state.data_nodes() if node.data == "tmp"])
    with pytest.raises(ValueError, match="tmp"):
        sdfg.remove_data("tmp")
    assert "tmp" in sdfg.arrays


@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("reader", READERS)
def test_transient_read_by_control_flow_stays_written(producer: str, reader: str):
    sdfg = make_sdfg(producer, reader)
    assert is_written(sdfg, "tmp")
    sdfg.apply_transformations_repeated(TRANSFORMATIONS[producer])
    assert "tmp" in sdfg.arrays
    assert is_written(sdfg, "tmp")
    sdfg.validate()


@pytest.mark.parametrize("producer", PRODUCERS)
def test_transient_without_other_reads_is_removed(producer: str):
    sdfg = SDFG(f"container_use_{producer}_no_reader")
    add_producer(sdfg, sdfg.add_state("compute", is_start_block=True), producer)
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(TRANSFORMATIONS[producer]) > 0
    assert not is_written(sdfg, "tmp")
    sdfg.validate()


@pytest.mark.parametrize("producer", ["tasklet_fusion", "redundant_array", "map_fusion"])
@pytest.mark.parametrize("reader", ["conditional_block", "interstate_edge_in_loop"])
def test_result_is_unchanged_by_transformation(producer: str, reader: str):
    inputs = numpy.arange(1, 5, dtype=numpy.int64)
    expected_b = numpy.zeros(4, dtype=numpy.int64)
    expected_c = numpy.zeros(1, dtype=numpy.int64)
    reference = make_sdfg(producer, reader)
    reference.name += "_reference"
    reference(A=inputs.copy(), B=expected_b, C=expected_c)
    assert expected_c[0] == 5

    sdfg = make_sdfg(producer, reader)
    sdfg.apply_transformations_repeated(TRANSFORMATIONS[producer])
    result_b = numpy.zeros(4, dtype=numpy.int64)
    result_c = numpy.zeros(1, dtype=numpy.int64)
    sdfg(A=inputs.copy(), B=result_b, C=result_c)
    assert numpy.array_equal(result_b, expected_b)
    assert numpy.array_equal(result_c, expected_c)


def make_maps_with_dependency(name: str, read_through_view: bool) -> SDFG:
    """
    Builds two maps that must not be fused: the first computes ``intermediate[i]`` from ``A[i - 1]`` and ``A[i]``,
    and the second writes ``intermediate[i]`` back to ``A[i]``. Fused, an iteration would read an element of ``A``
    that another iteration has already overwritten.

    :param name: The name of the SDFG.
    :param read_through_view: If True, the first map reads ``A[i]`` through a view of ``A``, so that the two reads
                              have access nodes with different names.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [12], dace.float64)
    sdfg.add_transient("intermediate", [12], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    source = state.add_read("A")
    if read_through_view:
        sdfg.add_view("window", [12], dace.float64)
        view = state.add_access("window")
        state.add_edge(source, None, view, "views", Memlet("A[0:12]"))
        inputs = {"previous": Memlet("A[i - 1]"), "current": Memlet("window[i]")}
        input_nodes = {"A": source, "window": view}
    else:
        inputs = {"previous": Memlet("A[i - 1]"), "current": Memlet("A[i]")}
        input_nodes = {"A": source}
    intermediate = state.add_access("intermediate")
    state.add_mapped_tasklet(
        "combine",
        {"i": "1:12"},
        inputs,
        "result = previous + current",
        {"result": Memlet("intermediate[i]")},
        input_nodes=input_nodes,
        output_nodes={"intermediate": intermediate},
        external_edges=True,
        schedule=dace.ScheduleType.Sequential,
    )
    state.add_mapped_tasklet(
        "write_back",
        {"i": "1:12"},
        {"value": Memlet("intermediate[i]")},
        "result = value",
        {"result": Memlet("A[i]")},
        input_nodes={"intermediate": intermediate},
        external_edges=True,
        schedule=dace.ScheduleType.Sequential,
    )
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("read_through_view", [False, True])
def test_map_fusion_sees_dependency_through_a_view(read_through_view: bool):
    suffix = "view" if read_through_view else "direct"
    values = numpy.arange(12, dtype=numpy.float64) + 1
    expected = values.copy()
    expected[1:] = values[:-1] + values[1:]

    sdfg = make_maps_with_dependency(f"map_fusion_dependency_{suffix}", read_through_view)
    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 0
    result = values.copy()
    sdfg(A=result)
    assert numpy.allclose(result, expected)


if __name__ == "__main__":
    for reader_name in READERS:
        test_query_reports_reads_without_access_nodes(reader_name)
        test_remove_data_refuses_container_that_is_still_read(reader_name)
        for producer_name in PRODUCERS:
            test_transient_read_by_control_flow_stays_written(producer_name, reader_name)
    test_query_ignores_containers_read_through_access_nodes()
    for producer_name in PRODUCERS:
        test_transient_without_other_reads_is_removed(producer_name)
    for producer_name in ["tasklet_fusion", "redundant_array", "map_fusion"]:
        for reader_name in ["conditional_block", "interstate_edge_in_loop"]:
            test_result_is_unchanged_by_transformation(producer_name, reader_name)
    for through_view in (False, True):
        test_map_fusion_sees_dependency_through_a_view(through_view)
