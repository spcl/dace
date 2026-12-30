# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The stream pipeline treats pre-expanded ``cudaMemcpyAsync`` / ``cudaMemsetAsync`` tasklets as
stream consumers (connectors wired, syncs emitted)."""

import dace
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    STREAM_CONNECTOR,
    is_already_lowered_gpu_runtime_call,
)
from tests.utils import stream_syncs, wire_gpu_stream


def build_h2d_d2h_pre_expanded_sdfg():
    """Build an SDFG with ``CopyLibraryNode`` H2D + D2H, then pre-expand."""
    sdfg = dace.SDFG("preexpanded_h2d_d2h")
    sdfg.add_array("host_in", [16], dace.float64, dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("host_out", [16], dace.float64, dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("dev", [16], dace.float64, dace.dtypes.StorageType.GPU_Global, transient=True)

    state = sdfg.add_state("s")
    a = state.add_access("host_in")
    d = state.add_access("dev")
    b = state.add_access("host_out")
    h2d = CopyLibraryNode(name="copy_h2d")
    h2d.implementation = "MemcpyCUDA1D"
    state.add_node(h2d)
    d2h = CopyLibraryNode(name="copy_d2h")
    d2h.implementation = "MemcpyCUDA1D"
    state.add_node(d2h)
    state.add_edge(a, None, h2d, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("host_in[0:16]"))
    state.add_edge(h2d, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, d, None, dace.Memlet("dev[0:16]"))
    state.add_edge(d, None, d2h, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("dev[0:16]"))
    state.add_edge(d2h, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, b, None, dace.Memlet("host_out[0:16]"))

    sdfg.expand_library_nodes()
    return sdfg


def runtime_tasklets(sdfg):
    return [
        (n, state)
        for nsdfg in sdfg.all_sdfgs_recursive()
        for state in nsdfg.states()
        for n in state.nodes()
        if is_already_lowered_gpu_runtime_call(n)
    ]


def stream_sync_nodes(sdfg):
    return [(n, state) for nsdfg in sdfg.all_sdfgs_recursive() for state in nsdfg.states() for n in stream_syncs(state)]


def test_expanded_copies_get_the_stream_and_a_wait():
    sdfg = build_h2d_d2h_pre_expanded_sdfg()
    assert len(runtime_tasklets(sdfg)) == 2
    wire_gpu_stream(sdfg)
    for tasklet, _ in runtime_tasklets(sdfg):
        assert tasklet.in_connectors.get(STREAM_CONNECTOR) == dace.dtypes.gpuStream_t, tasklet.label
    assert len(stream_sync_nodes(sdfg)) == 1


if __name__ == "__main__":
    test_expanded_copies_get_the_stream_and_a_wait()
