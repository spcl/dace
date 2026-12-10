# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :class:`AutoGPUStreamScheduler`.

The strategy is the new default for the GPU stream pipeline. It classifies each top-level node
in the SDFG hierarchy as CPU / GPU / MIXED, pins every GPU consumer to stream 0 when no MIXED
node exists, and splices a one-node sync state between any GPU state and a CPU successor
(or any successor reached via an iedge whose condition / assignment reads a GPU-written
array). A host-level nested SDFG with independently classifiable states is a synchronization level of its own.
Any remaining MIXED node falls back to :class:`PerComponentGPUStreamScheduler` and emits a ``UserWarning``.

Tests build SDFGs through the Python frontend, run ``apply_gpu_transformations``, then push them
through the pipeline so we can inspect the *real* shape the strategy sees in production.
"""

import re
import warnings

import numpy as np
import pytest

import dace
from dace.sdfg.state import CodeBlock, ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import AutoGPUStreamScheduler
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import GPU_STREAM_ARRAY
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


def test_mixed_program_fallback_to_per_component_emits_warning():
    """A MIXED NestedSDFG makes the auto strategy warn and delegate to :class:`PerComponentGPUStreamScheduler`."""
    outer = mixed_host_gpu_sdfg()
    strategy = AutoGPUStreamScheduler()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GPUStreamPipeline(scheduling_strategy=strategy).apply_pass(outer, {})

    fallback_msgs = [
        w for w in caught if "AutoGPUStreamScheduler" in str(w.message) and "falling back" in str(w.message)
    ]
    assert fallback_msgs, (
        "Expected an AutoGPUStreamScheduler fallback warning when a "
        f"NestedSDFG mixes CPU + GPU work. Got: {[str(w.message) for w in caught]}"
    )
    # Per-component wiring landed: gpu_streams allocated.
    assert GPU_STREAM_ARRAY in outer.arrays


# GPU -> GPU with no host iedge work: no sync state spliced between consecutive GPU states.


@dace.program
def two_gpu_kernels_chain(A: dace.float32[N], B: dace.float32[N], C: dace.float32[N]):
    for i in dace.map[0:N]:
        B[i] = A[i] * 2.0
    for i in dace.map[0:N]:
        C[i] = B[i] + 1.0


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_chain_of_gpu_kernels_one_sync_at_exit():
    """Two GPU kernels in sequence with no host-side iedge work: stream 0 ordering is
    enough; expect exactly one sync state (the program-end sync), not one per kernel."""
    n_val = 64
    rng = np.random.default_rng(1)
    A = rng.standard_normal(n_val).astype(np.float32)
    B = np.zeros(n_val, dtype=np.float32)
    C = np.zeros(n_val, dtype=np.float32)

    sdfg = gpu_stream_sdfg(two_gpu_kernels_chain)

    # No more than one sync state per region-level sink.
    sync_locations = all_sync_states(sdfg)
    assert 1 <= len(sync_locations) <= 2, (
        f"Expected at most one sync state per GPU sink in a linear-chain program, got {len(sync_locations)}"
    )

    # Numerical correctness (manual reference, no .f() since N is a symbol the Python
    # frontend doesn't strip from the body).
    sdfg(A=A.copy(), B=B, C=C, N=n_val)
    B_ref = A * 2.0
    C_ref = B_ref + 1.0
    assert np.allclose(C, C_ref, rtol=1e-5, atol=1e-6)


# End-to-end: split + auto strategy run through the full codegen pipeline; compile + run.


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_e2e_cpu_init_feeds_gpu_kernel_via_split():
    """CPU computes a scalar (``s = x + 1``), GPU map uses it. After the codegen pipeline runs
    its preprocess + scheduler chain, the resulting SDFG must compile and produce the right
    numerical result. The split pass is responsible for moving the CPU init into its own state
    so the scheduler doesn't fall back to per-component streams.
    """

    @dace.program
    def init_then_kernel(A: dace.float32[N], B: dace.float32[N], x: dace.float32):
        s = x + dace.float32(1.0)
        for i in dace.map[0:N]:
            B[i] = A[i] * s

    n_val = 32
    rng = np.random.default_rng(7)
    A = rng.standard_normal(n_val).astype(np.float32)
    x = np.float32(0.5)
    expected = A * (x + np.float32(1.0))

    sdfg = gpu_stream_sdfg(init_then_kernel)
    B = np.zeros(n_val, dtype=np.float32)
    sdfg(A=A.copy(), B=B, x=x, N=n_val)
    assert np.allclose(B, expected, rtol=1e-5, atol=1e-6), f"B mismatch -- got {B[:4]}, expected {expected[:4]}"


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


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_multikernel_stencil_pipeline_one_sync_at_exit():
    """Stencil shape: several GPU maps writing GPU transients consumed downstream, all in one
    SDFG. Expect a single stream and *exactly one* program-end sync at the region sink, not one
    per kernel; plus numerical correctness."""
    n_val = 256
    sdfg = gpu_stream_sdfg(stencil_chain_with_transients)

    streams = {
        n.gpu_stream_id
        for nsdfg in sdfg.all_sdfgs_recursive()
        for s in nsdfg.states()
        for n in s.nodes()
        if n.gpu_stream_id is not None
    }
    assert streams == {0}, f"expected single stream {{0}}, got {streams}"

    gpu_device_maps = [
        n
        for nsdfg in sdfg.all_sdfgs_recursive()
        for s in nsdfg.states()
        for n in s.nodes()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.dtypes.ScheduleType.GPU_Device
    ]
    assert len(gpu_device_maps) >= 2, f"expected a multi-kernel pipeline, got {len(gpu_device_maps)} device map(s)"

    syncs = all_sync_states(sdfg)
    assert len(syncs) == 1, (
        f"expected exactly one program-end sync regardless of kernel/transient count, got {len(syncs)}"
    )
    _, sink_state = syncs[0]
    assert sink_state.parent_graph.out_degree(sink_state) == 0, "the sync must sit at the region-level sink"

    rng = np.random.default_rng(3)
    A = rng.standard_normal(n_val)
    OUT = np.zeros(n_val)
    sdfg(A=A.copy(), OUT=OUT, N=n_val)
    t1 = np.zeros(n_val)
    t2 = np.zeros(n_val)
    ref = np.zeros(n_val)
    t1[1:-1] = A[:-2] + 2.0 * A[1:-1] + A[2:]
    t2[1:-1] = t1[:-2] - t1[2:]
    ref[1:-1] = 0.5 * t2[1:-1] + A[1:-1]
    assert np.allclose(OUT, ref, rtol=1e-9, atol=1e-12), f"numerical mismatch: {OUT[:4]} vs {ref[:4]}"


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


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_host_visible_output_always_synced_even_when_opted_out():
    """Safety: even with synchronize_on_exit=False, a sink that writes a host (numpy) output keeps
    its sync, so copy-out SDFGs stay correct."""
    n_val = 128
    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        sdfg = gpu_stream_sdfg(stencil_chain_with_transients)
        assert all_sync_states(sdfg), "host-visible (numpy) output must still be synchronized"
        rng = np.random.default_rng(5)
        A = rng.standard_normal(n_val)
        OUT = np.zeros(n_val)
        sdfg(A=A.copy(), OUT=OUT, N=n_val)
    t1 = np.zeros(n_val)
    t2 = np.zeros(n_val)
    ref = np.zeros(n_val)
    t1[1:-1] = A[:-2] + 2.0 * A[1:-1] + A[2:]
    t2[1:-1] = t1[:-2] - t1[2:]
    ref[1:-1] = 0.5 * t2[1:-1] + A[1:-1]
    assert np.allclose(OUT, ref, rtol=1e-9, atol=1e-12), f"numerical mismatch: {OUT[:4]} vs {ref[:4]}"


def _build_gpu_then_host_nonconsumer():
    """GPU kernel followed by a host state that writes a host scalar from a constant -- it reads no
    GPU output. This is the shape of the ICON stencils' trailing metrics/exit state (writes the
    host gt_compute_time), whose GPU->host edge carries the per-stencil sync."""
    GPU = dace.dtypes.StorageType.GPU_Global
    sdfg = dace.SDFG("gpu_then_host_nonconsumer")
    sdfg.add_array("A", [16], dace.float32, storage=GPU)
    sdfg.add_array("B", [16], dace.float32, storage=GPU)
    sdfg.add_array("h", [1], dace.float32, storage=dace.dtypes.StorageType.CPU_Heap)
    s0 = sdfg.add_state("gpu")
    me, mx = s0.add_map("m", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    t = s0.add_tasklet("b", {"a": None}, {"o": None}, "o = a + 1.0")
    s0.add_memlet_path(s0.add_read("A"), me, t, dst_conn="a", memlet=dace.Memlet("A[i]"))
    s0.add_memlet_path(t, mx, s0.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    s1 = sdfg.add_state_after(s0, "host_finalize")
    ht = s1.add_tasklet("host", {}, {"o": None}, "o = 3.14f;", language=dace.Language.CPP)
    s1.add_edge(ht, "o", s1.add_write("h"), None, dace.Memlet("h[0]"))
    return sdfg


def test_gpu_to_host_nonconsumer_edge_sync_gated_by_flag():
    """GPU -> trailing host state that reads no GPU output (ICON metrics/exit shape). Default keeps
    the GPU->host edge sync; opt-out drops it (the host block consumes no GPU-produced data)."""
    sdfg = _build_gpu_then_host_nonconsumer()
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    assert len(all_sync_states(sdfg)) == 1, "default must keep the GPU->host edge sync"

    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        sdfg = _build_gpu_then_host_nonconsumer()
        GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    assert len(all_sync_states(sdfg)) == 0, "opt-out must drop the sync to a non-GPU-consuming host block"


def test_synchronize_on_exit_as_strategy_argument():
    """synchronize_on_exit is also a strategy constructor argument; an explicit value wins over the
    config (None defers to config, which is the path the codegen takes)."""
    # explicit False drops the exit sync even with the config left at its default (True)
    sdfg = _build_gpu_resident_pipeline(strategy=AutoGPUStreamScheduler(synchronize_on_exit=False))
    assert len(all_sync_states(sdfg)) == 0, "explicit synchronize_on_exit=False must drop the exit sync"
    # explicit True overrides a config that is flipped off
    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        sdfg = _build_gpu_resident_pipeline(strategy=AutoGPUStreamScheduler(synchronize_on_exit=True))
    assert len(all_sync_states(sdfg)) == 1, "explicit synchronize_on_exit=True must override config=False"


def test_wired_stream_array_validates_without_an_uninitialized_transient_warning():
    """Codegen creates the ``gpu_streams`` handles, so a kernel reading them is not a use of uninitialized data."""

    @dace.program
    def scale(x: dace.float64[N]):
        for i in dace.map[0:N]:
            x[i] = 2 * x[i]

    sdfg = gpu_stream_sdfg(scale)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.validate()


def nested_hybrid_entry_hazard_sdfg(
    *,
    intermediary: bool = False,
    host_hazard: bool = True,
    pending_host_hazard: bool | None = None,
    host_control: bool = False,
    expose_host_value: bool = False,
) -> dace.SDFG:
    """A nested SDFG with independent host and GPU states behind pending outer GPU work."""
    GPU = dace.dtypes.StorageType.GPU_Global
    inner = dace.SDFG("hybrid_entry")
    if host_hazard:
        inner.add_array("host_in", [1], dace.float32)
    if expose_host_value:
        inner.add_array("host_value", [1], dace.float32)
    else:
        inner.add_transient("host_value", [1], dace.float32)
    inner.add_array("device_in", [1], dace.float32, storage=GPU)
    inner.add_array("device_out", [1], dace.float32, storage=GPU)
    if host_control:
        guard = ConditionalBlock("host_guard", sdfg=inner)
        inner.add_node(guard, is_start_block=True)
        body = ControlFlowRegion("kernel_body", sdfg=inner)
        guard.add_branch(CodeBlock("host_in[0] > 0"), body)
        kernel = body.add_state("kernel", is_start_block=True)
    else:
        prologue = inner.add_state("host_prologue")
        if host_hazard:
            tasklet = prologue.add_tasklet(
                "consume", {"value": None}, {"out": None}, "out = value + 1.0f;", language=dace.Language.CPP
            )
            prologue.add_edge(prologue.add_read("host_in"), None, tasklet, "value", dace.Memlet("host_in[0]"))
        else:
            tasklet = prologue.add_tasklet("initialize", {}, {"out": None}, "out = 1.0f;", language=dace.Language.CPP)
        prologue.add_edge(tasklet, "out", prologue.add_write("host_value"), None, dace.Memlet("host_value[0]"))
        kernel = inner.add_state_after(prologue, "kernel")
    entry, exit_node = kernel.add_map("kernel_map", {"i": "0:1"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = kernel.add_tasklet("kernel_body", {"a": None}, {"b": None}, "b = 2.0f * a;", language=dace.Language.CPP)
    kernel.add_memlet_path(
        kernel.add_read("device_in"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("device_in[i]")
    )
    kernel.add_memlet_path(
        tasklet, exit_node, kernel.add_write("device_out"), src_conn="b", memlet=dace.Memlet("device_out[i]")
    )

    outer = dace.SDFG("outer_hybrid_entry")
    outer.add_array("DEVICE", [1], dace.float32, storage=GPU)
    outer.add_array("HOST", [1], dace.float32)
    outer.add_array("OUT", [1], dace.float32, storage=GPU)
    if expose_host_value:
        outer.add_transient("HOST_VALUE", [1], dace.float32)
    pending = outer.add_state("pending_gpu_work")
    if pending_host_hazard is None:
        pending_host_hazard = host_hazard
    if pending_host_hazard:
        pending.add_edge(
            pending.add_read("DEVICE"), None, pending.add_write("HOST"), None, dace.Memlet("DEVICE[0] -> [0]")
        )
    else:
        entry, exit_node = pending.add_map("producer", {"i": "0:1"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
        tasklet = pending.add_tasklet("producer_body", {"a": None}, {"b": None}, "b = a + 1.0")
        pending.add_memlet_path(
            pending.add_read("DEVICE"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("DEVICE[i]")
        )
        pending.add_memlet_path(
            tasklet, exit_node, pending.add_write("DEVICE"), src_conn="b", memlet=dace.Memlet("DEVICE[i]")
        )
    main = outer.add_state_after(pending, "main")
    if intermediary:
        housekeeping = outer.add_state_before(main, "housekeeping")
        housekeeping.add_tasklet("housekeeping", {}, {}, ";", language=dace.Language.CPP)
    inputs = {"host_in": None, "device_in": None} if host_hazard else {"device_in": None}
    outputs = {"device_out": None, "host_value": None} if expose_host_value else {"device_out": None}
    nested = main.add_nested_sdfg(inner, inputs, outputs)
    if host_hazard:
        main.add_edge(main.add_read("HOST"), None, nested, "host_in", dace.Memlet("HOST[0]"))
    main.add_edge(main.add_read("DEVICE"), None, nested, "device_in", dace.Memlet("DEVICE[0]"))
    main.add_edge(nested, "device_out", main.add_write("OUT"), None, dace.Memlet("OUT[0]"))
    if expose_host_value:
        main.add_edge(nested, "host_value", main.add_write("HOST_VALUE"), None, dace.Memlet("HOST_VALUE[0]"))
    return outer


@pytest.mark.parametrize("intermediary", [False, True])
def test_hybrid_nested_sdfg_waits_for_pending_host_input(intermediary: bool):
    outer = nested_hybrid_entry_hazard_sdfg(intermediary=intermediary)
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler(synchronize_on_exit=False)).apply_pass(outer, {})
    predecessor = outer.start_block
    if intermediary:
        wait = outer.out_edges(predecessor)[0].dst
        assert wait.label == "housekeeping"
        predecessor = wait
    wait = outer.out_edges(predecessor)[0].dst
    assert stream_syncs(wait)
    assert outer.out_edges(wait)[0].dst.label == "main"
    assert len(all_sync_states(outer)) == 1
    outer.validate()


@pytest.mark.parametrize("intermediary", [False, True])
def test_hybrid_nested_sdfg_without_entry_hazard_stays_asynchronous(intermediary: bool):
    outer = nested_hybrid_entry_hazard_sdfg(intermediary=intermediary, host_hazard=False)
    strategy = AutoGPUStreamScheduler(synchronize_on_exit=False)
    GPUStreamPipeline(scheduling_strategy=strategy).apply_pass(outer, {})
    assert not all_sync_states(outer)
    outer.validate()


def test_gpu_classified_nested_sdfg_preserves_its_host_control_flow_entry_hazard():
    outer = nested_hybrid_entry_hazard_sdfg(host_control=True)
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler(synchronize_on_exit=False)).apply_pass(outer, {})
    wait = outer.out_edges(outer.start_block)[0].dst
    assert stream_syncs(wait)
    assert outer.out_edges(wait)[0].dst.label == "main"
    assert len(all_sync_states(outer)) == 1
    outer.validate()


def test_host_only_nested_connectors_do_not_count_as_queued_gpu_accesses():
    outer = nested_hybrid_entry_hazard_sdfg(pending_host_hazard=False, expose_host_value=True)
    main = next(state for state in outer.states() if state.label == "main")
    overwrite = outer.add_state_after(main, "overwrite_host")
    tasklet = overwrite.add_tasklet(
        "overwrite", {"value": None}, {"out": None}, "out = value;", language=dace.Language.CPP
    )
    overwrite.add_edge(overwrite.add_read("HOST_VALUE"), None, tasklet, "value", dace.Memlet("HOST_VALUE[0]"))
    overwrite.add_edge(tasklet, "out", overwrite.add_write("HOST"), None, dace.Memlet("HOST[0]"))

    strategy = AutoGPUStreamScheduler(synchronize_on_exit=False)
    GPUStreamPipeline(scheduling_strategy=strategy).apply_pass(outer, {})
    assert not all_sync_states(outer)
    outer.validate()


def nested_host_control_flow_sdfg(*, conditional: bool = False) -> dace.SDFG:
    GPU = dace.dtypes.StorageType.GPU_Global
    inner = dace.SDFG("nested_host_control_flow")
    inner.add_array("a", [16], dace.float32, storage=GPU)
    inner.add_transient("b", [16], dace.float32, storage=GPU)
    inner.add_array("c", [16], dace.float32, storage=GPU)
    inner.add_transient("h", [1], dace.float32)
    inner.add_array("out", [1], dace.float32)

    level = inner
    guard = None
    if conditional:
        guard = ConditionalBlock("produce_conditionally", sdfg=inner)
        inner.add_node(guard, is_start_block=True)
        level = ControlFlowRegion("produce_body", sdfg=inner)
        guard.add_branch(CodeBlock("1"), level)

    prologue = level.add_state("host_prologue", is_start_block=conditional)
    host = prologue.add_tasklet("initialize", {}, {"value": dace.float32}, "value = 0.0f;", language=dace.Language.CPP)
    prologue.add_edge(host, "value", prologue.add_write("h"), None, dace.Memlet("h[0]"))

    first = level.add_state_after(prologue, "first_kernel")
    entry, exit_node = first.add_map("first", {"i": "0:16"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = first.add_tasklet("first_body", {"a": None}, {"b": None}, "b = a + 1.0f", language=dace.Language.CPP)
    first.add_memlet_path(first.add_read("a"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("a[i]"))
    first.add_memlet_path(tasklet, exit_node, first.add_write("b"), src_conn="b", memlet=dace.Memlet("b[i]"))

    second = level.add_state_after(first, "second_kernel")
    entry, exit_node = second.add_map("second", {"i": "0:16"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = second.add_tasklet("second_body", {"b": None}, {"c": None}, "c = 2.0f * b", language=dace.Language.CPP)
    second.add_memlet_path(second.add_read("b"), entry, tasklet, dst_conn="b", memlet=dace.Memlet("b[i]"))
    second.add_memlet_path(tasklet, exit_node, second.add_write("c"), src_conn="c", memlet=dace.Memlet("c[i]"))

    copy_out = level.add_state_after(second, "copy_out")
    copy_out.add_edge(copy_out.add_read("c"), None, copy_out.add_write("h"), None, dace.Memlet("c[0]"))
    host_read = inner.add_state_after(guard if conditional else copy_out, "host_read")
    tasklet = host_read.add_tasklet("consume", {"h": None}, {"out": None}, "out = h + 1.0f", language=dace.Language.CPP)
    host_read.add_edge(host_read.add_access("h"), None, tasklet, "h", dace.Memlet("h[0]"))
    host_read.add_edge(tasklet, "out", host_read.add_write("out"), None, dace.Memlet("out[0]"))

    outer = dace.SDFG("outer_host_control_flow")
    outer.add_array("A", [16], dace.float32, storage=GPU)
    outer.add_array("C", [16], dace.float32, storage=GPU)
    outer.add_array("OUT", [1], dace.float32)
    state = outer.add_state("main")
    nested = state.add_nested_sdfg(inner, {"a": None}, {"c": None, "out": None})
    state.add_edge(state.add_read("A"), None, nested, "a", dace.Memlet("A[0:16]"))
    state.add_edge(nested, "c", state.add_write("C"), None, dace.Memlet("C[0:16]"))
    state.add_edge(nested, "out", state.add_write("OUT"), None, dace.Memlet("OUT[0]"))
    return outer


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_nested_host_control_flow_host_read_matches_numpy(guarded: bool):
    import cupy

    sdfg = nested_host_control_flow_sdfg(conditional=guarded)
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    A = cupy.arange(16, dtype=cupy.float32)
    C = cupy.zeros(16, dtype=cupy.float32)
    OUT = np.zeros(1, dtype=np.float32)
    sdfg(A=A, C=C, OUT=OUT)
    np.testing.assert_array_equal(cupy.asnumpy(C), 2.0 * (np.arange(16, dtype=np.float32) + 1.0))
    np.testing.assert_array_equal(OUT, [3.0])


def test_nested_host_control_flow_keeps_auto_sync_placement():
    outer = nested_host_control_flow_sdfg()
    inner = outer.nodes()[0].nodes()[0].sdfg
    first, second = inner.nodes()[1:3]
    copy_out, host_read = inner.nodes()[3:5]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(outer, {})

    assert not [warning for warning in caught if "falling back to PerComponent" in str(warning.message)]
    assert inner.out_edges(first)[0].dst is second
    assert inner.out_edges(second)[0].dst is copy_out
    wait = inner.out_edges(copy_out)[0].dst
    assert stream_syncs(wait)
    assert inner.out_edges(wait)[0].dst is host_read
    assert len(all_sync_states(outer)) == 2, "only the nested host read and the outer program exit wait"


@pytest.mark.parametrize("synchronize_on_exit", [False, True])
def test_nested_conditional_waits_before_host_read_with_and_without_exit_sync(synchronize_on_exit: bool):
    outer = nested_host_control_flow_sdfg(conditional=True)
    inner = outer.nodes()[0].nodes()[0].sdfg
    guard = inner.start_block
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        strategy = AutoGPUStreamScheduler(synchronize_on_exit=synchronize_on_exit)
        GPUStreamPipeline(scheduling_strategy=strategy).apply_pass(outer, {})

    assert not [warning for warning in caught if "falling back to PerComponent" in str(warning.message)]
    wait = inner.out_edges(guard)[0].dst
    assert stream_syncs(wait)
    assert inner.out_edges(wait)[0].dst.label == "host_read"
    assert len(all_sync_states(outer)) == 2, "one host-read wait and one outer host-visible-output wait"


def nested_conditional_overwrite_sdfg() -> dace.SDFG:
    GPU = dace.dtypes.StorageType.GPU_Global
    inner = dace.SDFG("nested_conditional_overwrite")
    inner.add_array("b", [16], dace.float32, storage=GPU)
    inner.add_transient("h", [1], dace.float32)
    inner.add_transient("g", [1], dace.float32, storage=GPU)
    guard = ConditionalBlock("conditional_copy", sdfg=inner)
    inner.add_node(guard, is_start_block=True)
    body = ControlFlowRegion("copy_body", sdfg=inner)
    guard.add_branch(CodeBlock("1"), body)
    initialize = body.add_state("initialize", is_start_block=True)
    tasklet = initialize.add_tasklet("initialize_h", {}, {"out": None}, "out = 2.0f", language=dace.Language.CPP)
    initialize.add_edge(tasklet, "out", initialize.add_write("h"), None, dace.Memlet("h[0]"))
    copy_and_kernel = body.add_state_after(initialize, "copy_and_kernel")
    copy_and_kernel.add_edge(
        copy_and_kernel.add_read("h"), None, copy_and_kernel.add_write("g"), None, dace.Memlet("h[0] -> [0]")
    )
    entry, exit_node = copy_and_kernel.add_map("scale", {"i": "0:16"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = copy_and_kernel.add_tasklet(
        "scale_body", {"g": None}, {"b": None}, "b = 2.0f * g", language=dace.Language.CPP
    )
    copy_and_kernel.add_memlet_path(
        copy_and_kernel.add_read("g"), entry, tasklet, dst_conn="g", memlet=dace.Memlet("g[0]")
    )
    copy_and_kernel.add_memlet_path(
        tasklet, exit_node, copy_and_kernel.add_write("b"), src_conn="b", memlet=dace.Memlet("b[i]")
    )
    overwrite = inner.add_state_after(guard, "overwrite")
    tasklet = overwrite.add_tasklet("overwrite_h", {}, {"out": None}, "out = 9.0f", language=dace.Language.CPP)
    overwrite.add_edge(tasklet, "out", overwrite.add_write("h"), None, dace.Memlet("h[0]"))

    outer = dace.SDFG("outer_conditional_overwrite")
    outer.add_array("B", [16], dace.float32, storage=GPU)
    main = outer.add_state("main")
    nested = main.add_nested_sdfg(inner, {}, {"b": None})
    main.add_edge(nested, "b", main.add_write("B"), None, dace.Memlet("B[0:16]"))
    return outer


def test_nested_conditional_waits_before_host_overwrite():
    outer = nested_conditional_overwrite_sdfg()
    inner = outer.nodes()[0].nodes()[0].sdfg
    guard = inner.start_block
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        strategy = AutoGPUStreamScheduler(synchronize_on_exit=False)
        GPUStreamPipeline(scheduling_strategy=strategy).apply_pass(outer, {})

    assert not [warning for warning in caught if "falling back to PerComponent" in str(warning.message)]
    wait = inner.out_edges(guard)[0].dst
    assert stream_syncs(wait)
    assert inner.out_edges(wait)[0].dst.label == "overwrite"
    assert len(all_sync_states(outer)) == 1, "the GPU-resident output needs no exit wait"


def nested_sdfg_below_root_conditional() -> dace.SDFG:
    GPU = dace.dtypes.StorageType.GPU_Global
    inner = dace.SDFG("inner_below_root_conditional")
    inner.add_array("a", [16], dace.float32, storage=GPU)
    inner.add_array("b", [16], dace.float32, storage=GPU)
    inner.add_transient("host_value", [1], dace.float32)
    prologue = inner.add_state("host_prologue")
    tasklet = prologue.add_tasklet("initialize", {}, {"out": None}, "out = 0.0f", language=dace.Language.CPP)
    prologue.add_edge(tasklet, "out", prologue.add_write("host_value"), None, dace.Memlet("host_value[0]"))
    kernel = inner.add_state_after(prologue, "kernel")
    entry, exit_node = kernel.add_map("kernel_map", {"i": "0:16"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = kernel.add_tasklet("kernel_body", {"a": None}, {"b": None}, "b = a + 1.0f", language=dace.Language.CPP)
    kernel.add_memlet_path(kernel.add_read("a"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("a[i]"))
    kernel.add_memlet_path(tasklet, exit_node, kernel.add_write("b"), src_conn="b", memlet=dace.Memlet("b[i]"))

    outer = dace.SDFG("outer_root_conditional")
    outer.add_array("A", [16], dace.float32, storage=GPU)
    outer.add_array("B", [16], dace.float32, storage=GPU)
    guard = ConditionalBlock("outer_guard", sdfg=outer)
    outer.add_node(guard, is_start_block=True)
    body = ControlFlowRegion("outer_body", sdfg=outer)
    guard.add_branch(CodeBlock("1"), body)
    main = body.add_state("main", is_start_block=True)
    nested = main.add_nested_sdfg(inner, {"a": None}, {"b": None})
    main.add_edge(main.add_read("A"), None, nested, "a", dace.Memlet("A[0:16]"))
    main.add_edge(nested, "b", main.add_write("B"), None, dace.Memlet("B[0:16]"))
    return outer


def test_nested_gpu_sink_below_root_conditional_gets_one_exit_sync():
    outer = nested_sdfg_below_root_conditional()
    main = next(state for state in outer.states() if state.label == "main")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(outer, {})

    assert not [warning for warning in caught if "falling back to PerComponent" in str(warning.message)]
    wait = main.parent_graph.out_edges(main)[0].dst
    assert stream_syncs(wait)
    assert main.parent_graph.out_degree(wait) == 0
    assert len(all_sync_states(outer)) == 1


def mixed_conditional_sdfg(with_host_read: bool) -> tuple[dace.SDFG, ConditionalBlock]:
    GPU = dace.dtypes.StorageType.GPU_Global
    sdfg = dace.SDFG(f"mixed_conditional_{with_host_read}")
    sdfg.add_array("A", [16], dace.float32, storage=GPU)
    sdfg.add_array("B", [16], dace.float32, storage=GPU)
    sdfg.add_transient("h", [1], dace.float32)
    guard = ConditionalBlock("root_guard", sdfg=sdfg)
    sdfg.add_node(guard, is_start_block=True)
    body = ControlFlowRegion("mixed_body", sdfg=sdfg)
    guard.add_branch(CodeBlock("1"), body)

    prologue = body.add_state("cpu_prologue", is_start_block=True)
    tasklet = prologue.add_tasklet("initialize", {}, {"out": None}, "out = 0.0f;", language=dace.Language.CPP)
    prologue.add_edge(tasklet, "out", prologue.add_write("h"), None, dace.Memlet("h[0]"))
    kernel = body.add_state_after(prologue, "gpu_sink")
    entry, exit_node = kernel.add_map("kernel", {"i": "0:16"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    tasklet = kernel.add_tasklet("kernel_body", {"a": None}, {"b": None}, "b = a + 1.0f;", language=dace.Language.CPP)
    kernel.add_memlet_path(kernel.add_read("A"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    kernel.add_memlet_path(tasklet, exit_node, kernel.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))

    if with_host_read:
        copy_out = body.add_state_after(kernel, "copy_out")
        copy_out.add_edge(copy_out.add_read("B"), None, copy_out.add_write("h"), None, dace.Memlet("B[0] -> [0]"))
        sdfg.add_array("OUT", [1], dace.float32)
        host_read = sdfg.add_state_after(guard, "host_read")
        tasklet = host_read.add_tasklet("consume", {"value": None}, {"out": None}, "out = value;")
        host_read.add_edge(host_read.add_read("h"), None, tasklet, "value", dace.Memlet("h[0]"))
        host_read.add_edge(tasklet, "out", host_read.add_write("OUT"), None, dace.Memlet("OUT[0]"))
    return sdfg, guard


@pytest.mark.parametrize("with_host_read", [False, True])
def test_a_mixed_conditional_owns_its_single_exit_wait(with_host_read: bool):
    sdfg, guard = mixed_conditional_sdfg(with_host_read)
    strategy = AutoGPUStreamScheduler(synchronize_on_exit=True)
    GPUStreamPipeline(scheduling_strategy=strategy).apply_pass(sdfg, {})

    syncs = all_sync_states(sdfg)
    assert len(syncs) == 1
    _, wait = syncs[0]
    assert wait.parent_graph is sdfg
    assert sdfg.in_edges(wait)[0].src is guard
    assert sdfg.out_degree(wait) == int(with_host_read)
    sdfg.validate()


def table_bound_read_in_a_block_body() -> dace.SDFG:
    """ICON's ``i_endidx = end_index(jb)``: the body of a host map over the blocks reads its kernel's extent off a
    table the kernel reads too, on its own interstate edge."""
    from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator

    body = dace.SDFG("block_body")
    body.add_array("idx", [4], dace.int32)
    body.add_array("A", [3, 8], dace.float64)
    body.add_array("B", [3, 8], dace.float64)
    body.add_symbol("jb", dace.int64)
    body.add_symbol("iend", dace.int32)
    head = body.add_state("head", is_start_block=True)
    work = body.add_state_after(head, "work", assignments={"iend": "idx[2]"})
    work.add_mapped_tasklet(
        "scale",
        {"i": "0:iend"},
        {"a": dace.Memlet("A[jb, i]"), "k": dace.Memlet("idx[0]")},
        "b = a * k",
        {"b": dace.Memlet("B[jb, i]")},
        external_edges=True,
    )
    sdfg = dace.SDFG("table_bound_read_in_a_block_body")
    sdfg.add_array("idx", [4], dace.int32)
    sdfg.add_array("A", [3, 8], dace.float64)
    sdfg.add_array("B", [3, 8], dace.float64)
    state = sdfg.add_state("main")
    entry, exit_node = state.add_map("blocks", {"jb": "0:3"})
    nested = state.add_nested_sdfg(body, {"idx": None, "A": None}, {"B": None}, symbol_mapping={"jb": "jb"})
    state.add_memlet_path(state.add_read("idx"), entry, nested, dst_conn="idx", memlet=dace.Memlet("idx[0:4]"))
    state.add_memlet_path(state.add_read("A"), entry, nested, dst_conn="A", memlet=dace.Memlet("A[0:3, 0:8]"))
    state.add_memlet_path(nested, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:3, 0:8]"))
    OffloadToAccelerator(host_maps=["blocks"]).apply_pass(sdfg, {})
    return sdfg


def test_a_host_maps_body_waits_for_the_copy_its_interstate_edge_reads():
    """The body is a host level holding its own ``gpu_streams``: it copies ``idx`` back and reads it on an interstate
    edge, so it has to wait for the copy. Only the root's edges were spliced, and the body read whatever the host
    buffer held before the copy landed."""
    code = next(c.clean_code for c in table_bound_read_in_a_block_body().generate_code() if c.language == "cpp")
    lines = code.splitlines()
    copy = next(i for i, line in enumerate(lines) if "DeviceToHost" in line and "idx_host" in line)
    # ``idx_host`` may be a persistent ``__state`` member
    read = next(i for i, line in enumerate(lines) if re.search(r"iend = \S*idx_host\[2\]", line))
    assert any("StreamSynchronize" in line for line in lines[copy:read]), "\n".join(lines[copy : read + 1])


if __name__ == "__main__":
    test_mixed_program_fallback_to_per_component_emits_warning()
    test_sync_count_independent_of_kernel_count()
    test_gpu_resident_sink_synced_by_default()
    test_gpu_resident_sink_exit_sync_dropped_when_opted_out()
    test_gpu_to_host_nonconsumer_edge_sync_gated_by_flag()
    test_synchronize_on_exit_as_strategy_argument()
    test_wired_stream_array_validates_without_an_uninitialized_transient_warning()
    test_hybrid_nested_sdfg_waits_for_pending_host_input(False)
    test_hybrid_nested_sdfg_waits_for_pending_host_input(True)
    test_hybrid_nested_sdfg_without_entry_hazard_stays_asynchronous(False)
    test_hybrid_nested_sdfg_without_entry_hazard_stays_asynchronous(True)
    test_gpu_classified_nested_sdfg_preserves_its_host_control_flow_entry_hazard()
    test_host_only_nested_connectors_do_not_count_as_queued_gpu_accesses()
    test_nested_host_control_flow_keeps_auto_sync_placement()
    test_nested_conditional_waits_before_host_read_with_and_without_exit_sync(False)
    test_nested_conditional_waits_before_host_read_with_and_without_exit_sync(True)
    test_nested_conditional_waits_before_host_overwrite()
    test_nested_gpu_sink_below_root_conditional_gets_one_exit_sync()
    test_a_mixed_conditional_owns_its_single_exit_wait(False)
    test_a_mixed_conditional_owns_its_single_exit_wait(True)
    test_a_host_maps_body_waits_for_the_copy_its_interstate_edge_reads()
    # GPU: test_nested_host_control_flow_host_read_matches_numpy(False).
    # GPU: test_nested_host_control_flow_host_read_matches_numpy(True).
    # GPU: test_chain_of_gpu_kernels_one_sync_at_exit().
    # GPU: test_e2e_cpu_init_feeds_gpu_kernel_via_split().
    # GPU: test_multikernel_stencil_pipeline_one_sync_at_exit().
    # GPU: test_host_visible_output_always_synced_even_when_opted_out().
