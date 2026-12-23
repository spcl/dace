# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPUGridStridedTiling rewrites kernels only, and keeps what they ask of the compiler."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow import GPUGridStridedTiling

H, W, NNZ = (dace.symbol(name, positive=True) for name in ("H", "W", "NNZ"))


@dace.program
def spmv(row: dace.uint32[H + 1], col: dace.uint32[NNZ], val: dace.float32[NNZ], x: dace.float32[W]):
    b = np.zeros([H], dtype=np.float32)
    for i in dace.map[0:H]:
        for j in dace.map[row[i] : row[i + 1]]:
            b[i] += val[j] * x[col[j]]
    return b


# Reproducer (samples/simple/spmv.py): the tiling made a kernel of two host maps, with the result left on the host heap.
def test_the_tiling_is_not_offered_on_host_maps() -> None:
    sdfg = spmv.to_sdfg(simplify=True)

    assert sdfg.apply_transformations(GPUGridStridedTiling) == 0

    sdfg.apply_gpu_transformations()
    assert sdfg.apply_transformations(GPUGridStridedTiling) == 1


def test_a_grid_strided_kernel_keeps_its_launch_settings() -> None:
    """The tiling launches a new device map, which must ask the compiler for what the old one asked."""
    sdfg = dace.SDFG("grid_strided_settings")
    sdfg.add_array("a", [512, 64], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("rows", {"i": "0:512"}, schedule=dace.ScheduleType.GPU_Device)
    inner, inner_exit = state.add_map("lanes", {"j": "0:64"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet("set", {}, {"y"}, "y = 1.0")
    state.add_nedge(outer, inner, dace.Memlet())
    state.add_nedge(inner, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("a"), src_conn="y", memlet=dace.Memlet("a[i, j]")
    )
    settings = {"gpu_launch_bounds": "64, 2", "gpu_min_warps_per_eu": 1, "gpu_maxnreg": 32}
    for name, value in settings.items():
        setattr(outer.map, name, value)

    GPUGridStridedTiling.apply_to(sdfg, outer_map_entry=outer, inner_map_entry=inner)

    (kernel,) = [
        node.map
        for node in state.nodes()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert kernel is not outer.map
    assert {name: getattr(kernel, name) for name in settings} == settings


if __name__ == "__main__":
    test_the_tiling_is_not_offered_on_host_maps()
    test_a_grid_strided_kernel_keeps_its_launch_settings()
