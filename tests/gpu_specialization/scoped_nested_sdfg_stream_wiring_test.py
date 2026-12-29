# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The stream reaches a nested SDFG inside a host map (the ``spmv`` shape) through the map entry; an edge from a
global access node past the entry would leave the graph without a scope path and ``scope_dict`` would refuse it."""

import dace
from dace.transformation.passes.gpu_specialization.gpu_stream_pipeline import GPUStreamPipeline
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
)


def _kernel_in_a_host_map_scope() -> dace.SDFG:
    """``map i (host) { nested SDFG { map j (GPU_Device) } }``."""
    inner = dace.SDFG("inner_kernel")
    inner.add_symbol("i", dace.int64)
    inner.add_array("a_in", [4, 16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    inner.add_array("b_out", [4, 16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    inner_state = inner.add_state("inner_state", is_start_block=True)
    kernel_entry, kernel_exit = inner_state.add_map(
        "gpu_map", dict(j="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device
    )
    tasklet = inner_state.add_tasklet("mul2", {"_a": dace.float32}, {"_b": dace.float32}, "_b = _a * 2.0")
    inner_state.add_memlet_path(
        inner_state.add_read("a_in"), kernel_entry, tasklet, dst_conn="_a", memlet=dace.Memlet("a_in[i, j]")
    )
    inner_state.add_memlet_path(
        tasklet, kernel_exit, inner_state.add_write("b_out"), src_conn="_b", memlet=dace.Memlet("b_out[i, j]")
    )

    sdfg = dace.SDFG("kernel_under_host_map")
    sdfg.add_array("A", [4, 16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [4, 16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("launch", is_start_block=True)
    host_entry, host_exit = state.add_map("host_map", dict(i="0:4"), schedule=dace.dtypes.ScheduleType.Sequential)
    nsdfg_node = state.add_nested_sdfg(inner, ["a_in"], ["b_out"])
    state.add_memlet_path(
        state.add_read("A"), host_entry, nsdfg_node, dst_conn="a_in", memlet=dace.Memlet("A[i, 0:16]")
    )
    state.add_memlet_path(
        nsdfg_node, host_exit, state.add_write("B"), src_conn="b_out", memlet=dace.Memlet("B[i, 0:16]")
    )
    sdfg.validate()
    return sdfg


def test_stream_reaches_a_nested_sdfg_inside_a_host_map():
    sdfg = _kernel_in_a_host_map_scope()
    GPUStreamPipeline().apply_pass(sdfg, {})
    sdfg.validate()

    state = next(iter(sdfg.states()))
    stream_name = GPU_STREAM_ARRAY
    nsdfg_node = next(n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    # Found by label: ``entry_node`` depends on the wiring under test
    host_entry = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry) and n.map.label == "host_map")

    # Every stream edge into the scoped NestedSDFG comes from its enclosing MapEntry
    stream_in_edges = [e for e in state.in_edges(nsdfg_node) if e.data.data == stream_name]
    assert stream_in_edges, "the NestedSDFG holding the kernel must receive the stream"
    for edge in stream_in_edges:
        assert edge.src is host_entry, f"stream edge bypasses the map scope: {edge.src} -> {edge.dst}"

    # ``scope_dict`` accepts the graph; the enclosing map carries the stream pass-through connectors
    state.scope_dict()
    assert f"IN_{STREAM_CONNECTOR}" in host_entry.in_connectors
    assert f"OUT_{STREAM_CONNECTOR}" in host_entry.out_connectors


def test_gpu_kernel_inside_cpu_multicore_map_threads_stream_through_scope():
    """A GPU kernel directly inside a ``CPU_Multicore`` map receives its stream through the map entry."""
    sdfg = dace.SDFG("cpu_mc_gpu_scope")
    sdfg.add_array("A", [4], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s", is_start_block=True)
    host_entry, host_exit = state.add_map("mc", {"t": "0:2"}, schedule=dace.dtypes.ScheduleType.CPU_Multicore)
    gpu_entry, gpu_exit = state.add_map("g0", {"i": "0:4"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tk = state.add_tasklet("t0", {}, {"y": dace.float64}, "y = 1.0")
    state.add_nedge(host_entry, gpu_entry, dace.Memlet())
    state.add_nedge(gpu_entry, tk, dace.Memlet())
    state.add_memlet_path(tk, gpu_exit, host_exit, state.add_write("A"), src_conn="y", memlet=dace.Memlet("A[i]"))

    GPUStreamPipeline().apply_pass(sdfg, {})
    sdfg.validate()
    assert state.scope_dict()[gpu_entry] is host_entry
    assert all(e.src is host_entry for e in state.in_edges(gpu_entry) if e.dst_conn == STREAM_CONNECTOR)


def test_two_kernels_inside_one_sequential_map_share_the_stream_of_the_map():
    """Two kernels inside one ``Sequential`` map take the stream from one edge into the map."""
    from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring

    sdfg = dace.SDFG("seq_two_kernels")
    for name in ("A", "B", "C", "D"):
        sdfg.add_array(name, [4], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s", is_start_block=True)
    seq_entry, seq_exit = state.add_map("seq", {"t": "0:2"}, schedule=dace.dtypes.ScheduleType.Sequential)
    for idx, (inp, out) in enumerate((("A", "B"), ("C", "D"))):
        me, mx = state.add_map(f"g{idx}", {"i": "0:4"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
        tk = state.add_tasklet(f"t{idx}", {"x": dace.float64}, {"y": dace.float64}, "y = x")
        state.add_memlet_path(state.add_read(inp), seq_entry, me, tk, dst_conn="x", memlet=dace.Memlet(f"{inp}[i]"))
        state.add_memlet_path(tk, mx, seq_exit, state.add_write(out), src_conn="y", memlet=dace.Memlet(f"{out}[i]"))

    GPUStreamWiring().apply_pass(sdfg, {})
    sdfg.validate()
    outer_edges = [e for e in state.in_edges(seq_entry) if e.dst_conn == f"IN_{STREAM_CONNECTOR}"]
    assert len(outer_edges) == 1 and str(outer_edges[0].data.subset) == "0"
    kernels = [n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry) and n is not seq_entry]
    assert all(len(list(state.in_edges_by_connector(kernel, STREAM_CONNECTOR))) == 1 for kernel in kernels)


if __name__ == "__main__":
    test_stream_reaches_a_nested_sdfg_inside_a_host_map()
    test_gpu_kernel_inside_cpu_multicore_map_threads_stream_through_scope()
    test_two_kernels_inside_one_sequential_map_share_the_stream_of_the_map()
