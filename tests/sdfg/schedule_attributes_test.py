# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the attributes of map schedules and the deprecated map properties that alias them."""

import pytest

import dace
from dace import dtypes, nodes, subsets


def _map(schedule: dtypes.ScheduleType) -> nodes.Map:
    return nodes.Map("m", ["i"], subsets.Range([(0, 9, 1)]), schedule)


def test_same_kind_template_keeps_attributes():
    """Assigning the bare template of the current kind keeps the attributes; anything else replaces them."""
    m = _map(dtypes.ScheduleType.CPU_Multicore(num_threads=4))
    m.schedule = dtypes.ScheduleType.CPU_Multicore
    assert m.schedule.num_threads == 4

    # An instance, even with the default attributes, replaces the schedule
    m.schedule = dtypes.ScheduleType.CPU_Multicore()
    assert m.schedule.num_threads == 0

    m.schedule = dtypes.ScheduleType.CPU_Multicore(num_threads=4)
    m.schedule = dtypes.ScheduleType.Sequential
    m.schedule = dtypes.ScheduleType.CPU_Multicore
    assert m.schedule.num_threads == 0

    with pytest.raises(TypeError):
        m.schedule = "CPU_Multicore"


@pytest.mark.parametrize(
    "name, value, schedule, attribute",
    [
        ("omp_num_threads", 3, dtypes.ScheduleType.CPU_Multicore, "num_threads"),
        ("omp_num_threads", 3, dtypes.ScheduleType.CPU_Persistent, "num_threads"),
        ("omp_schedule", dtypes.OMPScheduleType.Dynamic, dtypes.ScheduleType.CPU_Multicore, "schedule"),
        ("omp_chunk_size", 7, dtypes.ScheduleType.CPU_Multicore, "chunk_size"),
        ("collapse", 2, dtypes.ScheduleType.CPU_Multicore, "collapse"),
    ],
)
def test_deprecated_alias_forwards(name: str, value, schedule: dtypes.ScheduleType, attribute: str):
    """Each deprecated map property warns and reads or replaces the attribute of the schedule, on the map and on its
    entry and exit nodes."""
    m = _map(schedule)
    entry, exit_node = nodes.MapEntry(m), nodes.MapExit(m)
    for node in (m, entry, exit_node):
        m.schedule = schedule()
        with pytest.warns(DeprecationWarning):
            setattr(node, name, value)
        assert m.schedule.attributes()[attribute] == value
        with pytest.warns(DeprecationWarning):
            assert getattr(node, name) == value


@pytest.mark.parametrize(
    "name, default",
    [("omp_num_threads", 0), ("omp_schedule", dtypes.OMPScheduleType.Default), ("omp_chunk_size", 0), ("collapse", 1)],
)
def test_deprecated_alias_on_other_schedule(name: str, default):
    """On a schedule without the attribute, a deprecated map property reads as its former default, and setting it
    raises instead of dropping the value."""
    m = _map(dtypes.ScheduleType.Sequential)
    with pytest.warns(DeprecationWarning):
        assert getattr(m, name) == default
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="ScheduleType.CPU_Multicore"):
        setattr(m, name, default)


def test_deprecated_collapse_argument():
    """The ``collapse`` argument of the map constructor sets the attribute of a CPU_Multicore schedule."""
    with pytest.warns(DeprecationWarning):
        m = nodes.Map(
            "m", ["i", "j"], subsets.Range([(0, 9, 1), (0, 9, 1)]), dtypes.ScheduleType.CPU_Multicore, False, 2
        )
    assert m.schedule.collapse == 2


def test_attributes_serialize():
    """Schedule attributes round-trip through JSON; a bare template is stored by name, as before."""
    sdfg = dace.SDFG("schedule_attributes_serialize")
    sdfg.add_array("A", [10], dace.float64)
    state = sdfg.add_state()
    for schedule in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Multicore(num_threads=2)):
        state.add_mapped_tasklet(
            "m",
            {"i": "0:10"},
            {},
            "a = i",
            {"a": dace.Memlet("A[i]")},
            schedule=schedule,
            external_edges=True,
        )
    entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    json_schedules = sorted(str(n.to_json(state)["attributes"]["schedule"]) for n in entries)
    assert "CPU_Multicore" in json_schedules

    reloaded = dace.SDFG.from_json(sdfg.to_json())
    schedules = [n.map.schedule for n in reloaded.start_state.nodes() if isinstance(n, nodes.MapEntry)]
    assert sorted(s.num_threads for s in schedules) == [0, 2]
    assert any(s.is_template for s in schedules)


if __name__ == "__main__":
    test_same_kind_template_keeps_attributes()
    test_deprecated_alias_forwards("omp_num_threads", 3, dtypes.ScheduleType.CPU_Multicore, "num_threads")
    test_deprecated_alias_forwards("omp_num_threads", 3, dtypes.ScheduleType.CPU_Persistent, "num_threads")
    test_deprecated_alias_forwards(
        "omp_schedule", dtypes.OMPScheduleType.Dynamic, dtypes.ScheduleType.CPU_Multicore, "schedule"
    )
    test_deprecated_alias_forwards("omp_chunk_size", 7, dtypes.ScheduleType.CPU_Multicore, "chunk_size")
    test_deprecated_alias_forwards("collapse", 2, dtypes.ScheduleType.CPU_Multicore, "collapse")
    test_deprecated_alias_on_other_schedule("omp_num_threads", 0)
    test_deprecated_alias_on_other_schedule("omp_schedule", dtypes.OMPScheduleType.Default)
    test_deprecated_alias_on_other_schedule("omp_chunk_size", 0)
    test_deprecated_alias_on_other_schedule("collapse", 1)
    test_deprecated_collapse_argument()
    test_attributes_serialize()
