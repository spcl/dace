# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the rules that say which schedule can be used inside of which others."""

import pytest

import dace
from dace import SDFG, Memlet, dtypes
from dace.sdfg.validation import InvalidSDFGNodeError

S = dtypes.ScheduleType


@pytest.mark.parametrize(
    "enclosing, schedule",
    [
        # Host schedules can be at the top level and mix in any order
        ([], S.CPU_Multicore),
        ([S.CPU_Multicore], S.MPI),
        ([S.CPU_Multicore, S.MPI], S.CPU_Persistent),
        ([S.MPI, S.CPU_Persistent], S.CPU_Multicore(num_threads=4)),
        # Sequential code can be anywhere
        ([], S.Sequential),
        ([S.GPU_Device, S.GPU_ThreadBlock], S.Sequential),
        ([S.SVE_Map], S.Sequential),
        # A GPU kernel begins on the host
        ([], S.GPU_Device),
        ([], S.GPU_Persistent),
        ([S.CPU_Multicore], S.GPU_Device(block_size=(64, 1, 1))),
        ([S.Sequential, S.MPI], S.GPU_Persistent),
        # Inside of a kernel: finer schedules, with levels left out, and kernels in kernels
        ([S.GPU_Device], S.GPU_Device),
        ([S.GPU_Persistent], S.GPU_Device),
        ([S.GPU_Device], S.GPU_ThreadBlock),
        ([S.GPU_Device], S.GPU_Warp),
        ([S.GPU_Device, S.GPU_Chiplet], S.GPU_ThreadBlockCluster),
        ([S.GPU_Device, S.GPU_Chiplet, S.GPU_ThreadBlockCluster, S.GPU_ThreadBlock], S.GPU_Warp),
        ([S.GPU_Device, S.Sequential, S.GPU_ThreadBlock(dynamic=True)], S.GPU_Warp),
        # Other devices
        ([], S.SVE_Map),
        ([S.CPU_Multicore], S.Snitch),
    ],
)
def test_schedules_that_can_nest(enclosing: list, schedule: dtypes.ScheduleType):
    assert dtypes.can_nest_schedule(enclosing, schedule)


@pytest.mark.parametrize(
    "enclosing, schedule",
    [
        # No way back from a device to the host or to another device
        ([S.GPU_Device], S.CPU_Multicore),
        ([S.GPU_Device], S.MPI),
        ([S.GPU_Device, S.Sequential], S.CPU_Persistent),
        ([S.GPU_Device], S.SVE_Map),
        ([S.SVE_Map], S.GPU_Device),
        ([S.Snitch], S.CPU_Multicore),
        # The parts of a kernel need a kernel
        ([], S.GPU_ThreadBlock),
        ([S.CPU_Multicore], S.GPU_Warp),
        ([], S.GPU_Chiplet),
        # Inside of a kernel, a schedule is not followed by a coarser or an equal one
        ([S.GPU_Device, S.GPU_ThreadBlock], S.GPU_Chiplet),
        ([S.GPU_Device, S.GPU_ThreadBlock], S.GPU_ThreadBlock),
        ([S.GPU_Device, S.GPU_Warp], S.GPU_ThreadBlockCluster),
        ([S.GPU_Device, S.GPU_ThreadBlock], S.GPU_Device),
        ([S.GPU_Device], S.GPU_Persistent),
        ([S.GPU_Persistent], S.GPU_Persistent),
    ],
)
def test_schedules_that_cannot_nest(enclosing: list, schedule: dtypes.ScheduleType):
    assert not dtypes.can_nest_schedule(enclosing, schedule)


def make_nested_program(outer: dtypes.ScheduleType, inner: dtypes.ScheduleType) -> SDFG:
    """
    Builds a program with a map over the rows of an array on the GPU, whose body is a nested SDFG with a map over
    the elements of one row.

    :param outer: The schedule of the map over the rows.
    :param inner: The schedule of the map in the nested SDFG.
    :return: The program, not validated.
    """
    nested = SDFG("row")
    nested.add_array("A", [4, 8], dace.float64, storage=dtypes.StorageType.GPU_Global)
    nested.add_symbol("i", dace.int64)
    nested_state = nested.add_state("fill", is_start_block=True)
    nested_state.add_mapped_tasklet(
        "fill", {"j": "0:8"}, {}, "value = 1", {"value": Memlet("A[i, j]")}, schedule=inner, external_edges=True
    )

    sdfg = SDFG("schedule_nesting_" + str(outer).split(".")[-1] + "_" + str(inner).split(".")[-1])
    sdfg.add_array("A", [4, 8], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("compute", is_start_block=True)
    map_entry, map_exit = state.add_map("rows", {"i": "0:4"}, schedule=outer)
    node = state.add_nested_sdfg(nested, {}, {"A"}, symbol_mapping={"i": "i"})
    state.add_nedge(map_entry, node, Memlet())
    state.add_memlet_path(node, map_exit, state.add_write("A"), src_conn="A", memlet=Memlet("A[0:4, 0:8]"))
    return sdfg


def test_validation_looks_through_nested_sdfgs():
    """The schedule of a map in a nested SDFG is checked against the scopes around the nested SDFG node."""
    make_nested_program(S.GPU_Device, S.GPU_ThreadBlock).validate()
    make_nested_program(S.GPU_Device, S.GPU_Device).validate()
    make_nested_program(S.GPU_Device, S.Sequential).validate()
    with pytest.raises(InvalidSDFGNodeError, match="cannot be used inside of the schedules around it"):
        make_nested_program(S.GPU_Device, S.CPU_Multicore).validate()
    with pytest.raises(InvalidSDFGNodeError, match="cannot be used inside of the schedules around it"):
        make_nested_program(S.GPU_ThreadBlock, S.GPU_ThreadBlock).validate()
    with pytest.raises(InvalidSDFGNodeError, match="cannot be used inside of the schedules around it"):
        make_nested_program(S.Sequential, S.GPU_Warp).validate()


if __name__ == "__main__":
    test_validation_looks_through_nested_sdfgs()
    test_schedules_that_can_nest([], S.CPU_Multicore)
    test_schedules_that_can_nest([S.GPU_Device], S.GPU_Device)
    test_schedules_that_cannot_nest([S.GPU_Device], S.CPU_Multicore)
    test_schedules_that_cannot_nest([], S.GPU_ThreadBlock)
