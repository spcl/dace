# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The state-end sync tasklet waits only on top-level sinks, never on a sink inside a kernel scope."""

import dace
from dace import nodes
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (add_stream_array,
                                                                                 get_gpu_stream_array_name,
                                                                                 insert_state_end_syncs)


def kernel_with_dangling_register() -> tuple[dace.SDFG, dace.SDFGState]:
    """A GPU kernel whose body writes a register array nothing reads (a sink inside the map scope), then ``B``."""
    sdfg = dace.SDFG("dangling_register_sync")
    sdfg.add_array("A", [64], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [64], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("reg", [2], dace.float64, storage=dace.StorageType.Register, transient=True)
    state = sdfg.add_state("kernel")
    a, b = state.add_read("A"), state.add_write("B")
    entry, exit_ = state.add_map("k", {"i": "0:64"}, schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("body", {"x": None}, {"y": None, "r": None}, "y = 2 * x\nr = x")
    reg = state.add_access("reg")
    state.add_memlet_path(a, entry, tasklet, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, exit_, b, src_conn="y", memlet=dace.Memlet("B[i]"))
    state.add_edge(tasklet, "r", reg, None, dace.Memlet("reg[0]"))
    add_stream_array(sdfg, get_gpu_stream_array_name(), 1, transient=True)
    return sdfg, state


def test_state_end_sync_ignores_sinks_inside_a_kernel():
    """The sync tasklet is top-level and none of its predecessors sits inside the kernel map."""
    sdfg, state = kernel_with_dangling_register()
    insert_state_end_syncs(sdfg, {state: {0}}, {})
    syncs = [n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "gpu_streams_synchronization"]
    assert len(syncs) == 1
    scope_dict = state.scope_dict()
    assert scope_dict[syncs[0]] is None
    assert all(scope_dict[pred] is None for pred in state.predecessors(syncs[0]))
    assert any(isinstance(pred, nodes.AccessNode) and pred.data == "B" for pred in state.predecessors(syncs[0]))


if __name__ == "__main__":
    test_state_end_sync_ignores_sinks_inside_a_kernel()
