# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One stream for all GPU work: few waits, whatever the number of kernels."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import STREAM_CONNECTOR
from tests.gpu_specialization.host_wait_checker import HostWaitChecker
from tests.utils import gpu_stream_sdfg, stream_syncs, stream_waits, wire_gpu_stream

N = dace.symbol("N")


def mixed_host_gpu_sdfg() -> dace.SDFG:
    """A NestedSDFG whose one state holds a free host tasklet next to a GPU kernel."""
    # Built by hand: the frontend won't produce a free host tasklet next to a GPU kernel in one body.
    outer = dace.SDFG("outer_mixed")
    outer.add_array("A", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    outer.add_array("B", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    outer.add_array("C", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    state = outer.add_state("main")

    inner = dace.SDFG("inner_mixed")
    inner.add_array("a", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    inner.add_array("b", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    inner.add_array("c", [1], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    istate = inner.add_state("mixed")
    # Host-side bare tasklet (no GPU map ancestor inside the inner SDFG).
    t = istate.add_tasklet(
        "host_tasklet", {}, {"__out": dace.pointer(dace.float32)}, "__out = 0.0", language=dace.Language.CPP
    )
    cw = istate.add_write("c")
    istate.add_edge(t, "__out", cw, None, dace.Memlet("c[0]"))
    # GPU_Device map alongside it.
    me, mx = istate.add_map("gpu_map", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    kt = istate.add_tasklet("kernel_body", {"_a": dace.float32}, {"_b": dace.float32}, "_b = _a + 1.0")
    ar = istate.add_read("a")
    bw = istate.add_write("b")
    istate.add_memlet_path(ar, me, kt, dst_conn="_a", memlet=dace.Memlet("a[i]"))
    istate.add_memlet_path(kt, mx, bw, src_conn="_b", memlet=dace.Memlet("b[i]"))

    nsdfg_node = state.add_nested_sdfg(inner, {"a": None, "b": None}, {"c": None, "b": None}, symbol_mapping={})
    state.add_edge(state.add_read("A"), None, nsdfg_node, "a", dace.Memlet("A[0:16]"))
    state.add_edge(state.add_read("B"), None, nsdfg_node, "b", dace.Memlet("B[0:16]"))
    state.add_edge(nsdfg_node, "b", state.add_write("B"), None, dace.Memlet("B[0:16]"))
    state.add_edge(nsdfg_node, "c", state.add_write("C"), None, dace.Memlet("C[0:1]"))
    return outer


def add_gpu_state(sdfg: dace.SDFG, label: str, array: str) -> dace.SDFGState:
    """A root state with one GPU kernel that updates ``array`` in place."""
    state = sdfg.add_state(label)
    me, mx = state.add_map(f"{label}_map", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    body = state.add_tasklet(f"{label}_body", {"_x": dace.float32}, {"_y": dace.float32}, "_y = _x + 1.0")
    state.add_memlet_path(state.add_read(array), me, body, dst_conn="_x", memlet=dace.Memlet(f"{array}[i]"))
    state.add_memlet_path(body, mx, state.add_write(array), src_conn="_y", memlet=dace.Memlet(f"{array}[i]"))
    return state


def kernel_streams(sdfg: dace.SDFG) -> set[str]:
    """The streams that the kernels of ``sdfg`` take."""
    return {
        str(edge.data)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
        for edge in state.in_edges_by_connector(node, STREAM_CONNECTOR)
    }


def test_gpu_states_around_a_state_with_host_work_do_not_wait():
    outer = mixed_host_gpu_sdfg()
    main = next(s for s in outer.states() if s.label == "main")
    g1, g2 = add_gpu_state(outer, "g1", "A"), add_gpu_state(outer, "g2", "A")
    g3, g4 = add_gpu_state(outer, "g3", "B"), add_gpu_state(outer, "g4", "B")
    outer.add_edge(g1, g2, dace.InterstateEdge())
    outer.add_edge(g2, main, dace.InterstateEdge())
    outer.add_edge(main, g3, dace.InterstateEdge())
    outer.add_edge(g3, g4, dace.InterstateEdge())
    outer.start_block = outer.node_id(g1)

    wire_gpu_stream(outer)

    HostWaitChecker(outer)
    for src, dst in ((g1, g2), (g3, g4)):
        assert outer.out_edges(src)[0].dst is dst, f"no sync state between the GPU states {src} and {dst}"
        assert not stream_syncs(src), f"{src} waits for nothing: stream 0 orders {dst} after it"
    assert len(stream_waits(outer)) == 1
    assert kernel_streams(outer) == {"gpu_streams[0]"}


@dace.program
def per_iter_host_then_parallel_then_host(A: dace.float64[N], B: dace.float64[N]):
    for k in range(4):
        scratch = np.empty((N,), dtype=np.float64)
        for i in range(N):
            scratch[i] = A[i] + np.float64(k)
        gscratch = np.empty((N,), dtype=np.float64)
        for i in dace.map[0:N]:
            gscratch[i] = scratch[i] * np.float64(k + 1)
        for i in range(N):
            B[i] = B[i] + gscratch[i]


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_a_loop_of_host_and_gpu_work_waits_once_per_iteration():
    sdfg = gpu_stream_sdfg(per_iter_host_then_parallel_then_host)
    assert len(stream_waits(sdfg)) == 1
    A, B = np.array(np.linspace(0.0, 2.0, 16)), np.zeros(16)  # DaCe takes no view
    sdfg(A=A, B=B, N=16)
    np.testing.assert_allclose(B, sum((A + k) * (k + 1) for k in range(4)), rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    test_gpu_states_around_a_state_with_host_work_do_not_wait()
    test_a_loop_of_host_and_gpu_work_waits_once_per_iteration()
