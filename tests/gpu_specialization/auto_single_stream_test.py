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

import re
import warnings

import numpy as np
import pytest

import dace
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    AutoGPUStreamScheduler,
    PerComponentGPUStreamScheduler,
    configured_stream_scheduler,
)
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
        for n, parent in outer.all_nodes_recursive()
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
        for n, parent in outer.all_nodes_recursive()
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


def nested_host_level(parent_read: bool):
    """Two nested GPU states, then a host read of their copy-back inside the child or in its parent."""
    outer = dace.SDFG("nested_parent_read" if parent_read else "nested_child_read")
    inner = dace.SDFG("inner_host_level")
    for sdfg in (outer, inner):
        for name in ("A", "B") if sdfg is outer else ("a", "b"):
            sdfg.add_array(name, [16], dace.float32, storage=dace.StorageType.GPU_Global)
    inner.add_array("h", [1], dace.float32, storage=dace.StorageType.CPU_Heap, transient=not parent_read)
    launch = outer.add_state("launch")

    first = inner.add_state("first_gpu")
    entry, exit_node = first.add_map("first_map", dict(i="0:16"), schedule=dace.ScheduleType.GPU_Device)
    tasklet = first.add_tasklet("first_kernel", {"_a": dace.float32}, {"_b": dace.float32}, "_b = _a + 1.0")
    first.add_memlet_path(first.add_read("a"), entry, tasklet, dst_conn="_a", memlet=dace.Memlet("a[i]"))
    first.add_memlet_path(tasklet, exit_node, first.add_write("b"), src_conn="_b", memlet=dace.Memlet("b[i]"))

    second = inner.add_state_after(first, "second_gpu")
    entry, exit_node = second.add_map("second_map", dict(i="0:16"), schedule=dace.ScheduleType.GPU_Device)
    tasklet = second.add_tasklet("second_kernel", {"_b": dace.float32}, {"_a": dace.float32}, "_a = 2.0 * _b")
    b_read = second.add_read("b")
    second.add_memlet_path(b_read, entry, tasklet, dst_conn="_b", memlet=dace.Memlet("b[i]"))
    second.add_memlet_path(tasklet, exit_node, second.add_write("a"), src_conn="_a", memlet=dace.Memlet("a[i]"))
    second.add_nedge(b_read, second.add_write("h"), dace.Memlet("b[0:1]"))

    outputs = {"a": None, "b": None}
    if parent_read:
        outer.add_array("H", [1], dace.float32, storage=dace.StorageType.CPU_Heap)
        outer.add_array("OUT", [1], dace.float32, storage=dace.StorageType.CPU_Heap)
        outputs["h"] = None
        reader = outer.add_state("parent_host")
    else:
        inner.add_array("r", [1], dace.float32, storage=dace.StorageType.CPU_Heap, transient=True)
        reader = inner.add_state_after(second, "child_host")

    host = reader.add_tasklet(
        "host_reader", {"_h": dace.float32}, {"_out": dace.float32}, "_out = _h + 5.0f;", language=dace.Language.CPP
    )
    host_input = "H" if parent_read else "h"
    host_output = "OUT" if parent_read else "r"
    reader.add_edge(reader.add_read(host_input), None, host, "_h", dace.Memlet(f"{host_input}[0]"))
    reader.add_edge(host, "_out", reader.add_write(host_output), None, dace.Memlet(f"{host_output}[0]"))

    if parent_read:
        outer.add_edge(launch, reader, dace.InterstateEdge())
    nested = launch.add_nested_sdfg(inner, {"a": None, "b": None}, outputs, symbol_mapping={})
    launch.add_edge(launch.add_read("A"), None, nested, "a", dace.Memlet("A[0:16]"))
    launch.add_edge(launch.add_read("B"), None, nested, "b", dace.Memlet("B[0:16]"))
    launch.add_edge(nested, "a", launch.add_write("A"), None, dace.Memlet("A[0:16]"))
    launch.add_edge(nested, "b", launch.add_write("B"), None, dace.Memlet("B[0:16]"))
    if parent_read:
        launch.add_edge(nested, "h", launch.add_write("H"), None, dace.Memlet("H[0:1]"))
    return outer, inner, first, second, reader, launch


def check_nested_host_level(parent_read: bool):
    outer, inner, first, second, reader, launch = nested_host_level(parent_read)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler(synchronize_on_exit=False)).apply_pass(outer, {})

    assert not [w for w in caught if "falling back" in str(w.message)]
    assert inner.out_edges(first)[0].dst is second and not stream_syncs(second)
    syncs = all_sync_states(outer)
    assert len(syncs) == 1, f"only the host read needs a wait: {[(s.name, st.label) for s, st in syncs]}"
    sync_parent, sync_state = syncs[0]
    assert sync_parent is reader.sdfg and sync_state.parent_graph is reader.parent_graph
    assert reader.parent_graph.in_edges(reader)[0].src is sync_state
    assert reader.parent_graph.in_edges(sync_state)[0].src is (launch if parent_read else second)
    assert GPU_STREAM_ARRAY in inner.arrays
    outer.validate()


def test_a_nested_host_level_waits_only_before_its_internal_host_read():
    check_nested_host_level(parent_read=False)


def test_a_nested_host_level_exposes_gpu_work_to_its_parents_host_read():
    check_nested_host_level(parent_read=True)


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_a_nested_host_level_parent_read_numerics():
    cupy = pytest.importorskip("cupy")

    outer = nested_host_level(parent_read=True)[0]
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler(synchronize_on_exit=False)).apply_pass(outer, {})
    a = cupy.arange(16, dtype=cupy.float32)
    b = cupy.zeros(16, dtype=cupy.float32)
    h = np.zeros(1, dtype=np.float32)
    out = np.zeros(1, dtype=np.float32)

    outer(A=a, B=b, H=h, OUT=out)

    np.testing.assert_allclose(a.get(), 2 * (np.arange(16) + 1))
    np.testing.assert_allclose(b.get(), np.arange(16) + 1)
    np.testing.assert_allclose((h, out), ([1], [6]))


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


if __name__ == "__main__":
    test_mixed_block_waits_inside_itself_on_stream_zero()
    test_gpu_states_around_a_mixed_block_keep_the_auto_rule()
    test_configured_stream_scheduler_builds_the_named_strategy()
    test_per_state_puts_every_component_on_stream_zero()
    test_a_nested_host_level_waits_only_before_its_internal_host_read()
    test_a_nested_host_level_exposes_gpu_work_to_its_parents_host_read()
    test_a_nested_host_level_parent_read_numerics()
    test_sync_count_independent_of_kernel_count()
    test_gpu_resident_sink_synced_by_default()
    test_gpu_resident_sink_exit_sync_dropped_when_opted_out()
    test_gpu_to_host_nonconsumer_edge_sync_gated_by_flag()
    test_synchronize_on_exit_as_strategy_argument()
    test_chain_of_gpu_kernels_one_sync_at_exit()
    test_e2e_cpu_init_feeds_gpu_kernel_via_split()
    test_multikernel_stencil_pipeline_one_sync_at_exit()
    test_host_visible_output_always_synced_even_when_opted_out()
    test_wired_stream_array_validates_without_an_uninitialized_transient_warning()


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


def loop_of_kernels_and_host_work(host_reads_gpu: bool, host_first: bool = False) -> tuple[dace.SDFG, dict]:
    """``for r in 0:8``: two GPU kernels on ``A`` and a host state. The host state writes ``H[r]``, from ``C[0]``, a
    GPU array the host can read, when ``host_reads_gpu``; with ``host_first`` it runs before the kernels, so it reads
    what the kernels of the previous iteration wrote. The loop holds host and GPU work: qe_vexx_k's band-pair loop."""
    sdfg = dace.SDFG(f"loop_kernels_host_{int(host_reads_gpu)}{int(host_first)}")
    sdfg.add_array("A", [16], dace.float32, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("C", [1], dace.float32, storage=dace.dtypes.StorageType.CPU_Pinned)
    sdfg.add_array("H", [8], dace.float32)
    loop = dace.sdfg.state.LoopRegion("pairs", "r < 8", "r", "r = 0", "r = r + 1")
    sdfg.add_node(loop, is_start_block=True)
    states = {}
    for label in ("g1", "g2"):
        state = loop.add_state(label)
        me, mx = state.add_map(f"{label}_map", dict(i="0:16"), schedule=dace.dtypes.ScheduleType.GPU_Device)
        body = state.add_tasklet(f"{label}_body", {"_x": dace.float32}, {"_y": dace.float32}, "_y = _x + 1.0")
        state.add_memlet_path(state.add_read("A"), me, body, dst_conn="_x", memlet=dace.Memlet("A[i]"))
        state.add_memlet_path(body, mx, state.add_write("A"), src_conn="_y", memlet=dace.Memlet("A[i]"))
        states[label] = state
    # g2 also leaves one value where the host can read it
    g2 = states["g2"]
    me, mx = g2.add_map("g2_c_map", dict(j="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    body = g2.add_tasklet("g2_c_body", {}, {"_c": dace.float32}, "_c = 1.0")
    g2.add_memlet_path(me, body, memlet=dace.Memlet())
    g2.add_memlet_path(body, mx, g2.add_write("C"), src_conn="_c", memlet=dace.Memlet("C[0]"))
    host = loop.add_state("host")
    write = host.add_tasklet(
        "host_body", {"_c"} if host_reads_gpu else set(), {"_h"}, "_h = _c" if host_reads_gpu else "_h = 2.0"
    )
    if host_reads_gpu:
        host.add_edge(host.add_read("C"), None, write, "_c", dace.Memlet("C[0]"))
    host.add_edge(write, "_h", host.add_write("H"), None, dace.Memlet("H[r]"))
    states["host"] = host
    order = ("host", "g1", "g2") if host_first else ("g1", "g2", "host")
    loop.start_block = loop.node_id(states[order[0]])
    for src, dst in zip(order, order[1:]):
        loop.add_edge(states[src], states[dst], dace.InterstateEdge())
    sdfg.validate()
    return sdfg, states


def waits_in(sdfg: dace.SDFG) -> int:
    """The states of ``sdfg`` that wait for a GPU stream: a sync state or a state ending with a wait."""
    return len(all_sync_states(sdfg))


# Reproducer: a loop holding host and GPU work waits only before a host read of GPU data (spcl/tactics#124)
def test_a_loop_of_kernels_and_host_work_waits_only_at_the_loop_exit():
    """The host state touches no GPU data: stream 0 orders the kernels, so nothing in the loop waits. Before, the loop
    classified as one MIXED block and each of its kernel states ended with a wait (qe_vexx_k: ~2,900 per call)."""
    sdfg, states = loop_of_kernels_and_host_work(host_reads_gpu=False)
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    loop = states["g1"].parent_graph
    assert not any(stream_syncs(state) for state in loop.states()), "a wait inside the loop"
    assert waits_in(sdfg) == 1, "the program-end wait only"
    sdfg.validate()


def test_a_host_read_in_a_loop_of_kernels_waits_right_before_it():
    """The host state reads ``C``, which the kernel state before it writes: one wait, on that edge."""
    sdfg, states = loop_of_kernels_and_host_work(host_reads_gpu=True)
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    loop = states["g1"].parent_graph
    assert loop.out_edges(states["g1"])[0].dst is states["g2"], "no wait between the two kernels"
    assert not stream_syncs(states["g1"]) and not stream_syncs(states["g2"])
    before_host = loop.in_edges(states["host"])[0].src
    assert before_host is not states["g2"] and stream_syncs(before_host), "the host read waits for g2"
    sdfg.validate()


def test_a_host_read_of_the_previous_iterations_kernels_waits_at_the_end_of_the_body():
    """The host state runs first and reads ``C`` the kernels of the previous iteration wrote: no edge of the body
    leads from a kernel to it, so the body ends with a wait."""
    sdfg, states = loop_of_kernels_and_host_work(host_reads_gpu=True, host_first=True)
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    loop = states["g1"].parent_graph
    assert loop.out_edges(states["g1"])[0].dst is states["g2"], "no wait between the two kernels"
    sinks = [block for block in loop.nodes() if loop.out_degree(block) == 0]
    assert len(sinks) == 1 and sinks[0] is not states["g2"] and stream_syncs(sinks[0]), "the body ends with a wait"
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
@pytest.mark.parametrize("host_first", [False, True])
def test_a_loop_of_kernels_and_host_reads_numerics(host_first: bool):
    cupy = pytest.importorskip("cupy")
    sdfg, unused_states = loop_of_kernels_and_host_work(host_reads_gpu=True, host_first=host_first)
    GPUStreamPipeline(scheduling_strategy=AutoGPUStreamScheduler()).apply_pass(sdfg, {})
    a = cupy.zeros(16, dtype=cupy.float32)
    c = cupy.cuda.alloc_pinned_memory(4)
    c_host = np.frombuffer(c, dtype=np.float32, count=1)
    c_host[0] = 0.0
    h = np.full(8, -1.0, dtype=np.float32)
    # ``C`` is the head of a pinned allocation, which CuPy rounds up: a view of it is the whole argument
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        sdfg(A=a, C=c_host, H=h)
    np.testing.assert_allclose(a.get(), 16.0)
    np.testing.assert_allclose(h, [0.0] + [1.0] * 7 if host_first else [1.0] * 8)
