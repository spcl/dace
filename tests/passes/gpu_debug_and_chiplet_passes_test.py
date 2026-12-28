# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The passes behind ``compiler.cuda.syncdebug`` and ``compiler.cuda.chiplet_number``. Codegen only."""

import re

import pytest

import dace
from dace import dtypes
from dace.codegen import common
from dace.config import Config
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import ExpandLibraryNodes
from dace.transformation.passes.gpu_specialization.distribute_over_chiplets import DistributeOverChiplets


def copy_then_kernel(name: str) -> dace.SDFG:
    """``g = h`` as a copy to the device, then ``out[i] = g[i] + 1`` as a kernel."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("h", [32], dace.float64)
    sdfg.add_transient("g", [32], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [32], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    g = state.add_access("g")
    state.add_nedge(state.add_read("h"), g, dace.Memlet("h[0:32]"))
    state.add_mapped_tasklet(
        "increase",
        {"i": "0:32"},
        {"a": dace.Memlet("g[i]")},
        "o = a + 1",
        {"o": dace.Memlet("out[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        input_nodes={"g": g},
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("syncdebug", (False, True))
def test_syncdebug_waits_after_every_gpu_operation(syncdebug):
    with dace.config.temporary_config():
        Config.set("compiler", "cuda", "implementation", value="new")
        Config.set("compiler", "cuda", "syncdebug", value=syncdebug)
        code = next(c for c in copy_then_kernel(f"debug_{syncdebug}").generate_code() if c.title == "Frame").clean_code
    copy = re.search(r"MemcpyAsync\(", code).start()
    launch = re.search(r"__dace_runkernel_increase\w*\(__state", code).start()
    assert ("DeviceSynchronize()" in code[copy:launch]) == syncdebug
    assert ("DeviceSynchronize()" in code[launch:]) == syncdebug


@pytest.mark.parametrize("scope, chiplets", ((SyncScope.BLOCK, 6), (SyncScope.GRID, 1)))
def test_a_kernel_with_a_grid_barrier_is_not_distributed(scope, chiplets):
    """The padding for the chiplets adds blocks, while a grid barrier needs the whole grid on the device."""
    sdfg = dace.SDFG(f"chiplets_{scope.name.lower()}")
    sdfg.add_array("A", [32], dace.int32, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"b": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    sync = Sync("wait", scope=scope)
    state.add_node(sync)
    state.add_nedge(entry, sync, dace.Memlet())
    state.add_nedge(sync, exit_node, dace.Memlet())
    with dace.config.temporary_config():
        Config.set("compiler", "cuda", "backend", value="hip")
        Config.set("compiler", "cuda", "chiplet_number", value=6)
        common.get_gpu_backend.cache_clear()
        try:
            ExpandLibraryNodes().apply_pass(sdfg, {})
            DistributeOverChiplets().apply_pass(sdfg, {})
        finally:
            common.get_gpu_backend.cache_clear()
    assert entry.map.gpu_chiplets == chiplets


if __name__ == "__main__":
    for debug in (False, True):
        test_syncdebug_waits_after_every_gpu_operation(debug)
    test_a_kernel_with_a_grid_barrier_is_not_distributed(SyncScope.BLOCK, 6)
    test_a_kernel_with_a_grid_barrier_is_not_distributed(SyncScope.GRID, 1)
