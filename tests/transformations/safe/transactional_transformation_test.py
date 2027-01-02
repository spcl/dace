# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of transformations and passes that are written as one method, which runs in a transaction.
"""

from typing import Any

import numpy
import pytest

import dace
from dace import SDFG, Memlet, SDFGState, serialize, subsets
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation import pass_pipeline as ppl
from dace.transformation import safe, transformation
from dace.transformation.dataflow import MapInterchange
from dace.transformation.refusal import Refusal
from dace.transformation.safe import maps as safe_maps

N = dace.symbol("N")
M = dace.symbol("M")


class SplitOffFirstDimension(transformation.TransactionalSingleStateTransformation):
    """A transformation that consists of one safe change: it is written as one method, and certified."""

    certified = True

    map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls) -> list[Any]:
        return [sdutil.node_path_graph(cls.map_entry)]

    def apply(self, graph: SDFGState, sdfg: SDFG) -> Any:
        return safe_maps.split_map(graph, self.map_entry, 1)


class NarrowThenSplit(transformation.TransactionalSingleStateTransformation):
    """A transformation that changes the program directly before it finds out whether it applies."""

    map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls) -> list[Any]:
        return [sdutil.node_path_graph(cls.map_entry)]

    def apply(self, graph: SDFGState, sdfg: SDFG) -> Any:
        self.map_entry.map.range = subsets.Range([(1, end, step) for _, end, step in self.map_entry.map.range.ranges])
        return safe_maps.split_map(graph, self.map_entry, 1)


class ClaimsToBeCertified(NarrowThenSplit):
    """The same transformation, with a claim that it does not keep."""

    certified = True


class NarrowAfterSplit(transformation.TransactionalSingleStateTransformation):
    """A certified transformation that changes an object directly after a safe change has changed it."""

    certified = True

    map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls) -> list[Any]:
        return [sdutil.node_path_graph(cls.map_entry)]

    def apply(self, graph: SDFGState, sdfg: SDFG) -> Any:
        split = safe_maps.split_map(graph, self.map_entry, 1)
        if isinstance(split, Refusal):
            return split
        self.map_entry.map.range = subsets.Range([(1, end, step) for _, end, step in self.map_entry.map.range.ranges])
        return split


class NameAndScheduleAroundSplit(transformation.TransactionalSingleStateTransformation):
    """
    A certified transformation that sets attributes which are not part of what the program computes itself, before
    and after a safe change: labels, schedules, diagnostics and hints for code generation.
    """

    certified = True

    map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls) -> list[Any]:
        return [sdutil.node_path_graph(cls.map_entry)]

    def apply(self, graph: SDFGState, sdfg: SDFG) -> Any:
        self.map_entry.map.label = "outer"
        self.map_entry.map.unroll_factor = 2
        self.map_entry.map.instrument = dace.InstrumentationType.Timer
        split = safe_maps.split_map(graph, self.map_entry, 1)
        if isinstance(split, Refusal):
            return split
        outer_entry, inner_entry = split
        outer_entry.map.schedule = dace.ScheduleType.Sequential
        inner_entry.map.label = "inner"
        inner_entry.map.debuginfo = None
        return split


class CountingSplit(SplitOffFirstDimension):
    """Counts how often its ``apply`` runs."""

    runs = 0

    def apply(self, graph: SDFGState, sdfg: SDFG) -> Any:
        CountingSplit.runs += 1
        return safe_maps.split_map(graph, self.map_entry, 1)


class ScheduleInnerMap(transformation.TransactionalSingleStateTransformation):
    """A certified transformation that splits a map and gives the inner map a schedule of the caller's choice."""

    certified = True

    map_entry = transformation.PatternNode(nodes.MapEntry)

    inner_schedule = dace.ScheduleType.Sequential
    storage_of_input = dace.StorageType.Default

    @classmethod
    def expressions(cls) -> list[Any]:
        return [sdutil.node_path_graph(cls.map_entry)]

    def apply(self, graph: SDFGState, sdfg: SDFG) -> Any:
        split = safe_maps.split_map(graph, self.map_entry, 1)
        if isinstance(split, Refusal):
            return split
        split[1].map.schedule = ScheduleInnerMap.inner_schedule
        sdfg.arrays["A"].storage = ScheduleInnerMap.storage_of_input
        return split


class FailsHalfway(transformation.TransactionalSingleStateTransformation):
    map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls) -> list[Any]:
        return [sdutil.node_path_graph(cls.map_entry)]

    def apply(self, graph: SDFGState, sdfg: SDFG) -> Any:
        graph.add_access("A")
        raise KeyError("an error in the middle of the transformation")


def make_program(name: str, dimensions: int = 3) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """Builds an SDFG with one map, whose result depends on each of its indices."""
    sdfg = SDFG(name)
    sdfg.add_array("A", [N, M, 4], dace.float64)
    sdfg.add_array("B", [N, M, 4], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    ranges = {"i": "0:N", "j": "0:M", "k": "0:4"} if dimensions == 3 else {"i": "0:N"}
    index = "i, j, k" if dimensions == 3 else "i, 0, 0"
    _, map_entry, _ = state.add_mapped_tasklet(
        "weigh",
        ranges,
        {"value": Memlet(f"A[{index}]")},
        "result = value * (i + 1)" + (" + 10 * j - 100 * k" if dimensions == 3 else ""),
        {"result": Memlet(f"B[{index}]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state, map_entry


def check_result(sdfg: SDFG) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(42).random((5, 3, 4))
    B = numpy.zeros_like(A)
    sdfg(A=A, B=B, N=5, M=3)
    i, j, k = numpy.meshgrid(numpy.arange(5), numpy.arange(3), numpy.arange(4), indexing="ij")
    assert numpy.allclose(B, A * (i + 1) + 10 * j - 100 * k)


def test_transformation_of_one_method():
    """``can_be_applied`` follows from ``apply``, and the ways to apply a transformation work as for any other."""
    sdfg, state, map_entry = make_program("one_method")
    before = serialize.dumps(sdfg.to_json())
    assert SplitOffFirstDimension.can_be_applied_to(sdfg, map_entry=map_entry)
    assert serialize.dumps(sdfg.to_json()) == before

    outer_entry, inner_entry = SplitOffFirstDimension.apply_to(sdfg, map_entry=map_entry)
    assert outer_entry.map.params == ["i"] and inner_entry.map.params == ["j", "k"]
    check_result(sdfg)

    # Applied wherever it applies: every map ends with one dimension, and then the transformation refuses
    assert sdfg.apply_transformations_repeated(SplitOffFirstDimension) == 1
    assert sorted(len(node.map.params) for node in state.nodes() if isinstance(node, nodes.MapEntry)) == [1, 1, 1]
    check_result(sdfg)


def test_apply_runs_once_where_every_match_is_applied():
    """
    Where a transformation is applied as soon as it matches, ``apply`` runs once for a match, and not a second time
    after a run that was undone. Validating after every application asks first, as before.
    """
    runs: dict[bool, int] = {}
    for validate_all in (False, True):
        sdfg, state, _ = make_program(f"apply_runs_once_{validate_all}")
        CountingSplit.runs = 0
        assert sdfg.apply_transformations_repeated(CountingSplit, validate_all=validate_all) == 2
        runs[validate_all] = CountingSplit.runs
        check_result(sdfg)
    assert runs[True] == runs[False] + 2

    sdfg, state, map_entry = make_program("apply_runs_once_single")
    CountingSplit.runs = 0
    assert sdfg.apply_transformations(CountingSplit) == 1
    assert CountingSplit.runs == 1
    assert sdfg.apply_transformations_once_everywhere(CountingSplit) >= 1
    check_result(sdfg)


def test_refusal_reaches_the_caller():
    sdfg, state, map_entry = make_program("one_method_refusal", dimensions=1)
    before = serialize.dumps(sdfg.to_json())
    refusal = SplitOffFirstDimension.can_be_applied_to(sdfg, map_entry=map_entry)
    assert isinstance(refusal, Refusal) and "Both maps need at least one of the dimensions" in str(refusal)
    assert sdfg.apply_transformations_repeated(SplitOffFirstDimension) == 0

    instance = SplitOffFirstDimension()
    instance.setup_match(
        sdfg,
        state.parent_graph.cfg_id,
        sdfg.node_id(state),
        {SplitOffFirstDimension.map_entry: state.node_id(map_entry)},
        0,
    )
    assert isinstance(instance.apply_or_refuse(state, sdfg), Refusal)
    with pytest.raises(safe.RefusedError, match="Both maps need at least one"):
        instance.apply(state, sdfg)
    with pytest.raises(safe.RefusedError):
        SplitOffFirstDimension.apply_to(sdfg, verify=False, map_entry=map_entry)
    assert serialize.dumps(sdfg.to_json()) == before


def test_changes_before_a_refusal_or_an_error_are_undone():
    sdfg, state, map_entry = make_program("undone_changes", dimensions=1)
    before = serialize.dumps(sdfg.to_json())
    assert not NarrowThenSplit.can_be_applied_to(sdfg, map_entry=map_entry)
    with pytest.raises(safe.RefusedError):
        NarrowThenSplit.apply_to(sdfg, verify=False, map_entry=map_entry)
    assert str(map_entry.map.range) == "0:N"
    with pytest.raises(KeyError):
        FailsHalfway.apply_to(sdfg, verify=False, map_entry=map_entry)
    assert serialize.dumps(sdfg.to_json()) == before


def test_certified_transformation_must_not_change_the_program_directly():
    sdfg, state, map_entry = make_program("certified_claim")
    before = serialize.dumps(sdfg.to_json())
    # Without the claim, the transformation applies; asking does not change the program
    assert NarrowThenSplit.can_be_applied_to(sdfg, map_entry=map_entry)
    with pytest.raises(safe.UncertifiedChangeError, match="ClaimsToBeCertified changed the program outside of safe"):
        ClaimsToBeCertified.apply_to(sdfg, verify=False, map_entry=map_entry)
    # Also where a safe change has changed the same object before
    with pytest.raises(safe.UncertifiedChangeError, match="NarrowAfterSplit"):
        NarrowAfterSplit.apply_to(sdfg, verify=False, map_entry=map_entry)
    assert serialize.dumps(sdfg.to_json()) == before


def test_schedules_and_storage_types_must_fit_their_place():
    """
    A certified transformation may set schedules and storage types, which are not part of what a program computes.
    It is refused, and undone, if what it sets cannot be used where it is.
    """
    sdfg, state, map_entry = make_program("placement")
    sdfg.arrays["A"].storage = dace.StorageType.CPU_Heap
    map_entry.map.schedule = dace.ScheduleType.CPU_Multicore
    before = serialize.dumps(sdfg.to_json())
    try:
        # Part of a GPU kernel inside of a map that runs on the host
        ScheduleInnerMap.inner_schedule = dace.ScheduleType.GPU_ThreadBlock
        refusal = ScheduleInnerMap.can_be_applied_to(sdfg, map_entry=map_entry)
        assert isinstance(refusal, Refusal)
        assert "The schedule cannot be used inside of the schedules around it" in str(refusal)
        with pytest.raises(safe.RefusedError):
            ScheduleInnerMap.apply_to(sdfg, verify=False, map_entry=map_entry)
        assert serialize.dumps(sdfg.to_json()) == before

        # Memory of the GPU, read by a map that runs on the host
        ScheduleInnerMap.inner_schedule = dace.ScheduleType.CPU_Multicore
        ScheduleInnerMap.storage_of_input = dace.StorageType.GPU_Global
        refusal = ScheduleInnerMap.can_be_applied_to(sdfg, map_entry=map_entry)
        assert "A container cannot be accessed from the schedule around its use" in str(refusal)
        assert serialize.dumps(sdfg.to_json()) == before

        # A host schedule inside of a host schedule, and memory of the host
        ScheduleInnerMap.storage_of_input = dace.StorageType.CPU_Heap
        outer_entry, inner_entry = ScheduleInnerMap.apply_to(sdfg, map_entry=map_entry)
        assert inner_entry.map.schedule == dace.ScheduleType.CPU_Multicore
    finally:
        ScheduleInnerMap.inner_schedule = dace.ScheduleType.Sequential
        ScheduleInnerMap.storage_of_input = dace.StorageType.Default
    sdfg.validate()


def test_checking_direct_changes():
    sdfg, state, map_entry = make_program("direct_changes")
    with safe.checking_direct_changes() as direct_changes:
        assert SplitOffFirstDimension.can_be_applied_to(sdfg, map_entry=map_entry)
    assert direct_changes == []

    with safe.checking_direct_changes() as direct_changes:
        assert NarrowThenSplit.can_be_applied_to(sdfg, map_entry=map_entry)
    assert [(name, changed) for name, changed in direct_changes] == [("NarrowThenSplit", map_entry.map)]

    before = serialize.dumps(sdfg.to_json())
    with safe.checking_direct_changes(strict=True):
        with pytest.raises(safe.UncertifiedChangeError):
            NarrowThenSplit.apply_to(sdfg, verify=False, map_entry=map_entry)
    assert serialize.dumps(sdfg.to_json()) == before

    # Labels and schedules are not part of what a program computes: setting them is not a direct change
    outer_entry, inner_entry = NameAndScheduleAroundSplit.apply_to(sdfg, map_entry=map_entry)
    assert (outer_entry.map.label, inner_entry.map.label) == ("outer", "inner")
    assert outer_entry.map.schedule == dace.ScheduleType.Sequential
    assert MapInterchange.certified
    with safe.checking_direct_changes() as direct_changes:
        MapInterchange.apply_to(sdfg, outer_map_entry=outer_entry, inner_map_entry=inner_entry)
    assert direct_changes == []
    check_result(sdfg)


class RemoveEmptyStatesOrFail(ppl.TransactionalPass):
    """A pass that removes states without nodes, and then fails if asked to."""

    certified = False

    def __init__(self, fail: str = "") -> None:
        self.fail = fail

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | Refusal | None:
        removed = 0
        for state in list(sdfg.states()):
            if state.number_of_nodes() == 0 and sdfg.out_degree(state) == 0 and sdfg.in_degree(state) == 1:
                sdfg.remove_node(state)
                removed += 1
        if self.fail == "refuse":
            return Refusal("The pass was asked to refuse", sdfg)
        if self.fail == "raise":
            raise KeyError("an error at the end of the pass")
        return removed or None


class CertifiedRemoval(RemoveEmptyStatesOrFail):
    certified = True


def test_transactional_pass():
    sdfg, state, _ = make_program("transactional_pass")
    sdfg.add_state_after(state, "empty")
    before = serialize.dumps(sdfg.to_json())

    assert RemoveEmptyStatesOrFail("refuse").apply_pass(sdfg, {}) is None
    assert serialize.dumps(sdfg.to_json()) == before
    with pytest.raises(KeyError):
        RemoveEmptyStatesOrFail("raise").apply_pass(sdfg, {})
    assert serialize.dumps(sdfg.to_json()) == before
    with pytest.raises(safe.UncertifiedChangeError, match="CertifiedRemoval"):
        CertifiedRemoval().apply_pass(sdfg, {})
    assert serialize.dumps(sdfg.to_json()) == before

    assert RemoveEmptyStatesOrFail().apply_pass(sdfg, {}) == 1
    assert sdfg.number_of_nodes() == 1
    check_result(sdfg)


if __name__ == "__main__":
    test_transformation_of_one_method()
    test_apply_runs_once_where_every_match_is_applied()
    test_refusal_reaches_the_caller()
    test_changes_before_a_refusal_or_an_error_are_undone()
    test_certified_transformation_must_not_change_the_program_directly()
    test_schedules_and_storage_types_must_fit_their_place()
    test_checking_direct_changes()
    test_transactional_pass()
