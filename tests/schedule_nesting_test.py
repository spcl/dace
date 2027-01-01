# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the rules that say which schedule can be used inside of which others."""

import pytest

from dace import dtypes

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


if __name__ == "__main__":
    test_schedules_that_can_nest([], S.CPU_Multicore)
    test_schedules_that_can_nest([S.GPU_Device], S.GPU_Device)
    test_schedules_that_cannot_nest([S.GPU_Device], S.CPU_Multicore)
    test_schedules_that_cannot_nest([], S.GPU_ThreadBlock)
