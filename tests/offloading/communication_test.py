# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Where communication nodes and tasklets with side effects run, and where their data is."""

import pytest
from shared_graphs import N, add_kernel, copies, cuda_backend, in_a_loop

import dace
from dace import Memlet, dtypes
from dace.libraries import comm
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.offloading.offloading_helpers import is_kernel


def between_kernels(name: str) -> tuple[dace.SDFG, dace.SDFGState]:
    """Two kernels that update ``A``, and the empty state between them."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("host", [4], dace.int32)
    states = [sdfg.add_state(is_start_block=True)]
    states += [sdfg.add_state_after(states[0])]
    states += [sdfg.add_state_after(states[1])]
    for state in (states[0], states[2]):
        add_kernel(state, "kernel", "0:N", {"a": "A[i]"}, "o = a + 1", {"o": "A[i]"})
    return sdfg, states[1]


def offload_and_generate(sdfg: dace.SDFG) -> None:
    sdfg.apply_gpu_transformations(simplify=False)
    with cuda_backend():
        assert sdfg.generate_code()


@pytest.mark.parametrize("root", ("host[0]", "host[1]"))
def test_a_broadcast_uses_its_buffer_on_the_device_and_its_root_on_the_host(root: str):
    sdfg, state = between_kernels("broadcast")
    node = comm.Bcast("node")
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_inbuffer", Memlet("A[0:N]"))
    state.add_edge(state.add_read("host"), None, node, "_root", Memlet(root))
    state.add_edge(node, "_outbuffer", state.add_write("A"), None, Memlet("A[0:N]"))
    offload_and_generate(sdfg)
    assert is_kernel(node)
    assert {edge.data.data for edge in state.all_edges(node)} == {"gpu_A", "host"}
    assert sorted(copy[:2] for copy in copies(sdfg)) == [("A", "gpu_A"), ("gpu_A", "A")]


# Reproducer (never remove): the request of a nonblocking send counted as the output of a kernel (review of #2553)
def test_the_request_of_a_nonblocking_send_stays_on_the_host():
    sdfg, state = between_kernels("nonblocking_send")
    sdfg.add_scalar("request", dtypes.opaque("MPI_Request"), transient=True)
    node = comm.Isend("node")
    state.add_node(node)
    values = state.add_read("host")
    state.add_edge(state.add_read("A"), None, node, "_buffer", Memlet("A[0:N]"))
    state.add_edge(values, None, node, "_dest", Memlet("host[0]"))
    state.add_edge(values, None, node, "_tag", Memlet("host[1]"))
    state.add_edge(node, "_request", state.add_write("request"), None, Memlet("request[0]"))
    offload_and_generate(sdfg)
    assert is_kernel(node)
    assert "gpu_host" not in sdfg.arrays
    assert sdfg.arrays["request"].storage not in (dace.StorageType.GPU_Global, dace.StorageType.GPU_Shared)


def test_a_tasklet_with_side_effects_stays_on_the_host_in_a_loop_of_kernels():
    sdfg = dace.SDFG("side_effects")
    sdfg.add_array("A", [N], dace.float64)
    loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state(is_start_block=True)
    add_kernel(first, "kernel", "0:N", {"a": "A[i]"}, "o = a + 1", {"o": "A[i]"})
    state = loop.add_state_after(first)
    tasklet = state.add_tasklet("log", {"a"}, {}, 'printf("%f", a);', language=dace.Language.CPP, side_effects=True)
    state.add_edge(state.add_read("A"), None, tasklet, "a", Memlet("A[0]"))
    offload_and_generate(sdfg)
    assert state.entry_node(tasklet) is None
    assert [edge.data.data for edge in state.in_edges(tasklet)] == ["A"]
    assert [copy[:2] for copy in copies(sdfg) if in_a_loop(copy.region)] == [("gpu_A", "A")]


def test_a_communication_node_without_a_device_implementation_stays_on_the_host():
    sdfg, state = between_kernels("gather")
    sdfg.add_array("all", [2 * N], dace.float64)
    node = comm.Gatherv("node", recv_counts=[N, N], recv_displs=[0, N])
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_inbuffer", Memlet("A[0:N]"))
    state.add_edge(state.add_read("host"), None, node, "_root", Memlet("host[0]"))
    state.add_edge(node, "_outbuffer", state.add_write("all"), None, Memlet("all[0:2*N]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert not is_kernel(node)
    assert {edge.data.data for edge in state.all_edges(node)} == {"A", "host", "all"}


def test_a_map_around_a_communication_node_becomes_a_loop():
    sdfg = dace.SDFG("broadcast_in_a_map")
    sdfg.add_array("A", [4, N], dace.float64)
    sdfg.add_scalar("root", dace.int32)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:4"})
    node = comm.Bcast("node")
    state.add_node(node)
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="_inbuffer", memlet=Memlet("A[i, 0:N]"))
    state.add_memlet_path(state.add_read("root"), entry, node, dst_conn="_root", memlet=Memlet("root[0]"))
    state.add_memlet_path(node, exit_node, state.add_write("A"), src_conn="_outbuffer", memlet=Memlet("A[i, 0:N]"))
    sdfg.apply_gpu_transformations(simplify=False)
    (loop,) = [region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]
    assert node in [inner for inner, _ in loop.all_nodes_recursive()]


if __name__ == "__main__":
    for root in ("host[0]", "host[1]"):
        test_a_broadcast_uses_its_buffer_on_the_device_and_its_root_on_the_host(root)
    test_the_request_of_a_nonblocking_send_stays_on_the_host()
    test_a_tasklet_with_side_effects_stays_on_the_host_in_a_loop_of_kernels()
    test_a_communication_node_without_a_device_implementation_stays_on_the_host()
    test_a_map_around_a_communication_node_becomes_a_loop()
