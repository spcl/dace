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


S = dtypes.ScheduleType

#: Each deprecated map property, with a value to set, a schedule that has it and the name of the attribute there
ALIASES = [
    ("omp_num_threads", 3, S.CPU_Multicore, "num_threads"),
    ("omp_num_threads", 3, S.CPU_Persistent, "num_threads"),
    ("omp_schedule", dtypes.OMPScheduleType.Dynamic, S.CPU_Multicore, "schedule"),
    ("omp_chunk_size", 7, S.CPU_Multicore, "chunk_size"),
    ("collapse", 2, S.CPU_Multicore, "collapse"),
    ("gpu_block_size", (64, 2, 1), S.GPU_Device, "block_size"),
    ("gpu_block_size", (64, 2, 1), S.GPU_Persistent, "block_size"),
    ("gpu_launch_bounds", "-1", S.GPU_Device, "launch_bounds"),
    ("gpu_min_warps_per_eu", 4, S.GPU_Persistent, "min_warps_per_eu"),
    ("gpu_maxnreg", 64, S.GPU_Device, "maxnreg"),
    ("gpu_grid_strided", True, S.GPU_Device, "grid_strided"),
    ("gpu_grid_strided", True, S.GPU_ThreadBlock, "strided"),
    ("allow_chiplet_threadblock_distribution", False, S.GPU_Device, "chiplet_distribution"),
    ("gpu_force_syncthreads", True, S.GPU_ThreadBlock, "force_syncthreads"),
]

#: Each deprecated map property, with the value it reads as on other schedules and the schedule its error names
DEFAULTS = [
    ("omp_num_threads", 0, "CPU_Multicore"),
    ("omp_schedule", dtypes.OMPScheduleType.Default, "CPU_Multicore"),
    ("omp_chunk_size", 0, "CPU_Multicore"),
    ("collapse", 1, "CPU_Multicore"),
    ("gpu_block_size", None, "GPU_Device"),
    ("gpu_launch_bounds", "0", "GPU_Device"),
    ("gpu_min_warps_per_eu", 0, "GPU_Device"),
    ("gpu_maxnreg", 0, "GPU_Device"),
    ("gpu_grid_strided", False, "GPU_Device"),
    ("allow_chiplet_threadblock_distribution", True, "GPU_Device"),
    ("gpu_force_syncthreads", False, "GPU_ThreadBlock"),
]


@pytest.mark.parametrize("name, value, schedule, attribute", ALIASES)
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


@pytest.mark.parametrize("name, default, schedule_name", DEFAULTS)
def test_deprecated_alias_on_other_schedule(name: str, default, schedule_name: str):
    """On a schedule without the attribute, a deprecated map property reads as its former default, and setting it
    raises instead of dropping the value."""
    m = _map(dtypes.ScheduleType.Sequential)
    with pytest.warns(DeprecationWarning):
        assert getattr(m, name) == default
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match=f"ScheduleType.{schedule_name}"):
        setattr(m, name, default)


def test_kernel_attributes_carry_over():
    """The launch attributes of a kernel carry over from a device to a persistent schedule; the others do not."""
    device = S.GPU_Device(block_size=[64, 1, 1], maxnreg=32, grid_strided=True)
    assert device.block_size == (64, 1, 1)
    persistent = S.GPU_Persistent(**dtypes.kernel_attributes(device), blocks_per_sm=None)
    assert persistent.block_size == (64, 1, 1) and persistent.maxnreg == 32 and persistent.blocks_per_sm is None
    assert persistent != device
    with pytest.raises(ValueError):
        dtypes.kernel_attributes(S.GPU_ThreadBlock)


def test_dynamic_thread_block():
    """The deprecated ``GPU_ThreadBlock_Dynamic`` member warns and resolves to a dynamic thread-block schedule, which the
    bare ``GPU_ThreadBlock`` template equals: the predicates tell static and dynamic thread-block maps apart."""
    with pytest.warns(DeprecationWarning):
        dynamic = S.GPU_ThreadBlock_Dynamic
    assert dynamic is S.GPU_ThreadBlock(dynamic=True)
    assert dynamic == S.GPU_ThreadBlock
    assert dtypes.is_dynamic_thread_block(dynamic) and not dtypes.is_static_thread_block(dynamic)
    assert dtypes.is_static_thread_block(S.GPU_ThreadBlock) and not dtypes.is_dynamic_thread_block(S.GPU_ThreadBlock)
    assert not dtypes.is_static_thread_block(S.GPU_Device) and not dtypes.is_dynamic_thread_block(None)
    with pytest.raises(ValueError, match="both strided and dynamic"):
        S.GPU_ThreadBlock(strided=True, dynamic=True)


@dace.program
def _persistent_program(A: dace.float64[64]):
    for _ in dace.map[0:1]:
        for i in dace.map[0:64]:
            A[i] = i


@pytest.mark.old_gpu_codegen_only
@pytest.mark.parametrize("blocks_per_sm", (3, None))
def test_persistent_grid_attributes(blocks_per_sm):
    """The grid of a persistent kernel is sized by the attributes of its schedule: a fraction of the multiprocessors,
    with a number of blocks each, or as many as fit at once."""
    sdfg = _persistent_program.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry):
            if state.entry_node(node) is None:
                node.map.schedule = S.GPU_Persistent(
                    block_size=(64, 1, 1), sm_fraction=0.5, blocks_per_sm=blocks_per_sm
                )
            else:
                node.map.schedule = S.GPU_Device
    code = next(c for c in sdfg.generate_code() if c.language == "cu").clean_code
    assert "ceil(0.5 * dace_number_SMs)" in code
    if blocks_per_sm is None:
        assert "OccupancyMaxActiveBlocksPerMultiprocessor" in code
    else:
        assert "ceil(0.5 * dace_number_SMs)) * 3" in code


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


def test_memory_pool_storage_attribute():
    """The deprecated ``pool`` property forwards to the attribute of ``GPU_Global`` storage, which a bare template of
    the same kind keeps and which round-trips through JSON."""
    sdfg = dace.SDFG("memory_pool_storage_attribute")
    _, desc = sdfg.add_transient("t", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)
    with pytest.warns(DeprecationWarning):
        desc.pool = True
    assert desc.storage == dtypes.StorageType.GPU_Global and desc.storage.pool
    desc.storage = dtypes.StorageType.GPU_Global
    with pytest.warns(DeprecationWarning):
        assert desc.pool
    assert desc.clone().storage.pool
    assert dace.SDFG.from_json(sdfg.to_json()).arrays["t"].storage.pool

    # Another storage replaces the attribute, and has no pool to set
    desc.storage = dtypes.StorageType.CPU_Heap
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="GPU_Global"):
        desc.pool = True
    with pytest.warns(DeprecationWarning):
        assert not desc.pool

    # The constructor argument goes through the storage too
    with pytest.warns(DeprecationWarning):
        array = dace.data.Array(dace.float64, [4], storage=dtypes.StorageType.GPU_Global, pool=True)
    assert array.storage.pool


if __name__ == "__main__":
    test_same_kind_template_keeps_attributes()
    for alias in ALIASES:
        test_deprecated_alias_forwards(*alias)
    for default in DEFAULTS:
        test_deprecated_alias_on_other_schedule(*default)
    test_kernel_attributes_carry_over()
    test_dynamic_thread_block()
    test_persistent_grid_attributes(3)
    test_persistent_grid_attributes(None)
    test_deprecated_collapse_argument()
    test_attributes_serialize()
    test_memory_pool_storage_attribute()
