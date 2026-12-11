# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :class:`AutoGPUStreamScheduler`.

The strategy is the new default for the GPU stream pipeline. It classifies each top-level node
in the SDFG hierarchy as CPU / GPU / MIXED, pins every GPU consumer to stream 0 when no MIXED
node exists, and splices a one-node sync state between any GPU state and a CPU successor
(or any successor reached via an iedge whose condition / assignment reads a GPU-written
array). A root block that classifies as MIXED waits inside itself, after each of its states, on stream 0; every
other block keeps the auto rule.

Tests build SDFGs through the Python frontend, run ``apply_gpu_transformations``, then push them
through the pipeline so we can inspect the *real* shape the strategy sees in production.
"""

import warnings

import numpy as np
import pytest

import dace
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    AutoGPUStreamScheduler,
    PerComponentGPUStreamScheduler,
    configured_stream_scheduler,
)
from tests.utils import GPUStreamPipeline, gpu_stream_sdfg, stream_syncs

N = dace.symbol("N")


def all_sync_states(sdfg):
    return [(nsdfg, state) for nsdfg in sdfg.all_sdfgs_recursive() for state in nsdfg.states() if stream_syncs(state)]


def mixed_host_gpu_sdfg() -> dace.SDFG:
    """A NestedSDFG whose one state holds a free host tasklet next to a GPU kernel, so it classifies as MIXED."""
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


def test_mixed_block_waits_inside_itself_on_stream_zero():
    """A MIXED NestedSDFG keeps the auto strategy: no fallback warning, everything on stream 0, and the mixed state
    waits for its kernel before it ends."""
    outer = mixed_host_gpu_sdfg()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(outer, {})

    assert not [w for w in caught if "falling back" in str(w.message)]
    streams = {
        n.gpu_stream_id
        for n, _ in outer.all_nodes_recursive()
        if isinstance(n, dace.nodes.Node) and n.gpu_stream_id is not None
    }
    assert streams == {0}
    mixed = [state for nsdfg in outer.all_sdfgs_recursive() for state in nsdfg.states() if state.label == "mixed"]
    assert len(mixed) == 1 and stream_syncs(mixed[0]), "the mixed state waits for the kernel it issued"


def test_gpu_states_around_a_mixed_block_keep_the_auto_rule():
    """GPU states before and after a MIXED state get no sync between them: only the mixed block waits inside."""
    outer = mixed_host_gpu_sdfg()
    main = next(s for s in outer.states() if s.label == "main")
    g1, g2 = add_gpu_state(outer, "g1", "A"), add_gpu_state(outer, "g2", "A")
    g3, g4 = add_gpu_state(outer, "g3", "B"), add_gpu_state(outer, "g4", "B")
    outer.add_edge(g1, g2, dace.InterstateEdge())
    outer.add_edge(g2, main, dace.InterstateEdge())
    outer.add_edge(main, g3, dace.InterstateEdge())
    outer.add_edge(g3, g4, dace.InterstateEdge())
    outer.start_block = outer.node_id(g1)

    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(outer, {})

    for src, dst in ((g1, g2), (g3, g4)):
        assert outer.out_edges(src)[0].dst is dst, f"no sync state between the GPU states {src} and {dst}"
        assert not stream_syncs(src), f"{src} waits for nothing: stream 0 orders {dst} after it"
    mixed = [state for nsdfg in outer.all_sdfgs_recursive() for state in nsdfg.states() if state.label == "mixed"]
    assert stream_syncs(mixed[0])
    assert {
        n.gpu_stream_id
        for n, _ in outer.all_nodes_recursive()
        if isinstance(n, dace.nodes.Node) and n.gpu_stream_id is not None
    } == {0}


def test_configured_stream_scheduler_builds_the_named_strategy():
    with dace.config.set_temporary("compiler", "cuda", "gpu_stream_scheduler", value="per_component"):
        assert isinstance(configured_stream_scheduler(), PerComponentGPUStreamScheduler)
    with dace.config.set_temporary("compiler", "cuda", "gpu_stream_scheduler", value="auto"):
        assert isinstance(configured_stream_scheduler(), AutoGPUStreamScheduler)
    with dace.config.set_temporary("compiler", "cuda", "gpu_stream_scheduler", value="per_state"):
        assert isinstance(configured_stream_scheduler(), PerComponentGPUStreamScheduler)
    with dace.config.set_temporary("compiler", "cuda", "gpu_stream_scheduler", value="per_kernel"):
        with pytest.raises(ValueError, match="choose one of auto, per_component, per_state"):
            configured_stream_scheduler()


def test_per_state_puts_every_component_on_stream_zero():
    """``per_state`` is the per-component rule on one stream: two independent kernels share stream 0."""
    outer = dace.SDFG("two_components")
    outer.add_array("A", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    outer.add_array("B", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    state = add_gpu_state(outer, "both", "A")
    me, mx = state.add_map("b_map", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    body = state.add_tasklet("b_body", {"_x": dace.float32}, {"_y": dace.float32}, "_y = _x + 1.0")
    state.add_memlet_path(state.add_read("B"), me, body, dst_conn="_x", memlet=dace.Memlet("B[i]"))
    state.add_memlet_path(body, mx, state.add_write("B"), src_conn="_y", memlet=dace.Memlet("B[i]"))

    with dace.config.set_temporary("compiler", "cuda", "gpu_stream_scheduler", value="per_state"):
        GPUStreamPipeline(scheduling_strategy=configured_stream_scheduler()).apply_pass(outer, {})

    streams = {n.gpu_stream_id for n in state.nodes() if n.gpu_stream_id is not None}
    assert streams == {0}
    assert stream_syncs(state), "the state waits for its kernels before it ends"


# GPU -> GPU with no host iedge work: no sync state spliced between consecutive GPU states.


# End-to-end: split + auto strategy run through the full codegen pipeline; compile + run.


# Stencil chains: many GPU maps writing GPU transients that later maps read. Every node runs on stream 0, with one
# stream sync at the sink of the SDFG, whatever the number of kernels and transients.


@dace.program
def stencil_chain_with_transients(A: dace.float64[N], OUT: dace.float64[N]):
    # Neighbour-offset reads keep the stages as separate kernels (resist map fusion).
    t1 = np.zeros_like(A)
    t2 = np.zeros_like(A)
    for i in dace.map[1 : N - 1]:
        t1[i] = A[i - 1] + 2.0 * A[i] + A[i + 1]
    for i in dace.map[1 : N - 1]:
        t2[i] = t1[i - 1] - t1[i + 1]
    for i in dace.map[1 : N - 1]:
        OUT[i] = 0.5 * t2[i] + A[i]


@dace.program
def deep_stencil_pipeline(A: dace.float64[N], OUT: dace.float64[N]):
    t1 = np.zeros_like(A)
    t2 = np.zeros_like(A)
    t3 = np.zeros_like(A)
    t4 = np.zeros_like(A)
    t5 = np.zeros_like(A)
    for i in dace.map[1 : N - 1]:
        t1[i] = A[i - 1] + A[i + 1]
    for i in dace.map[1 : N - 1]:
        t2[i] = t1[i - 1] + t1[i + 1]
    for i in dace.map[1 : N - 1]:
        t3[i] = t2[i - 1] + t2[i + 1]
    for i in dace.map[1 : N - 1]:
        t4[i] = t3[i - 1] + t3[i + 1]
    for i in dace.map[1 : N - 1]:
        t5[i] = t4[i - 1] + t4[i + 1]
    for i in dace.map[1 : N - 1]:
        OUT[i] = t5[i - 1] + t5[i + 1]


def test_sync_count_independent_of_kernel_count():
    """Pass-structure only (no GPU needed): a deeper GPU pipeline must still get exactly one
    program-end sync. Codifies that the per-SDFG sink sync count does not grow with the number
    of kernels -- the over-synchronization is per-SDFG, not per-kernel."""
    sdfg = gpu_stream_sdfg(deep_stencil_pipeline)
    gpu_device_maps = [
        n
        for nsdfg in sdfg.all_sdfgs_recursive()
        for s in nsdfg.states()
        for n in s.nodes()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.dtypes.ScheduleType.GPU_Device
    ]
    assert len(gpu_device_maps) >= 3, f"expected a deep multi-kernel pipeline, got {len(gpu_device_maps)}"
    syncs = all_sync_states(sdfg)
    assert len(syncs) == 1, f"sync count must be independent of kernel count (expected 1, got {len(syncs)})"


# compiler.cuda.synchronize_on_exit -- drop the per-SDFG exit sync for GPU-resident pipelines.
# The exit sync is what serializes the host across back-to-back stencil calls; for a host app that
# shares one GPU stream and syncs at its own boundaries (e.g. icon4py) it is pure overhead. Opting
# out removes it for sinks whose outputs stay GPU-resident, while sinks that write host-visible
# (numpy / copy-out) outputs are always synchronized so correctness is preserved.


def _build_gpu_resident_pipeline(strategy=None):
    """Hand-built pure-GPU pipeline with GPU_Global, non-transient I/O (no copy-out) -- the
    icon4py shape where outputs stay on the device."""
    GPU = dace.dtypes.StorageType.GPU_Global
    sdfg = dace.SDFG("gpu_resident_pipeline")
    for nm in ("A", "B", "C"):
        sdfg.add_array(nm, [16], dace.float32, storage=GPU)
    s0 = sdfg.add_state("k0")
    me0, mx0 = s0.add_map("m0", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    t0 = s0.add_tasklet("b0", {"a": None}, {"o": None}, "o = a * 2.0")
    s0.add_memlet_path(s0.add_read("A"), me0, t0, dst_conn="a", memlet=dace.Memlet("A[i]"))
    s0.add_memlet_path(t0, mx0, s0.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    s1 = sdfg.add_state_after(s0, "k1")
    me1, mx1 = s1.add_map("m1", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    t1 = s1.add_tasklet("b1", {"a": None}, {"o": None}, "o = a + 1.0")
    s1.add_memlet_path(s1.add_read("B"), me1, t1, dst_conn="a", memlet=dace.Memlet("B[i]"))
    s1.add_memlet_path(t1, mx1, s1.add_write("C"), src_conn="o", memlet=dace.Memlet("C[i]"))
    GPUStreamPipeline(scheduling_strategy=strategy or AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    return sdfg


def test_gpu_resident_sink_synced_by_default():
    """Default (synchronize_on_exit=True): a GPU-resident sink still gets its exit sync."""
    sdfg = _build_gpu_resident_pipeline()
    assert len(all_sync_states(sdfg)) == 1, "default must keep the exit sync"


def test_gpu_resident_sink_exit_sync_dropped_when_opted_out():
    """synchronize_on_exit=False: a GPU-resident sink (no host-visible output) gets NO exit sync;
    stream-0 ordering still covers the GPU->GPU hand-off. This removes the per-stencil host stall."""
    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        sdfg = _build_gpu_resident_pipeline()
    assert len(all_sync_states(sdfg)) == 0, "opted-out GPU-resident sink must get no exit sync"
    streams = {
        n.gpu_stream_id
        for nsdfg in sdfg.all_sdfgs_recursive()
        for s in nsdfg.states()
        for n in s.nodes()
        if n.gpu_stream_id is not None
    }
    assert streams == {0}, f"streams must still be wired for ordering, got {streams}"


if __name__ == "__main__":
    test_mixed_block_waits_inside_itself_on_stream_zero()
    test_gpu_states_around_a_mixed_block_keep_the_auto_rule()
    test_configured_stream_scheduler_builds_the_named_strategy()
    test_per_state_puts_every_component_on_stream_zero()
    test_sync_count_independent_of_kernel_count()
    test_gpu_resident_sink_synced_by_default()
    test_gpu_resident_sink_exit_sync_dropped_when_opted_out()
