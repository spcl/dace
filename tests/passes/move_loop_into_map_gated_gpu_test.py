# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``MoveLoopIntoMapGated(target='gpu')`` inside ``canonicalize(target='gpu')``: a loop over maps becomes one kernel that
runs the loop per thread, when the fork/join cost model says the launches it saves pay and the loop axis is not the
contiguous one."""

import contextlib
import os

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.move_loop_into_map_gated import MoveLoopIntoMapGated, launches_saved
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize import finalize
from dace.transformation.passes.finalize.finalize import place_kernel_buffers_on_device
from dace.transformation.passes.gpu_block_size_selection import select_gpu_device_block_size
from dace.transformation.passes.gpu_specialization.promote_host_maps_to_kernels import PromoteHostMapsToKernels
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising

K = dace.symbol("K")
N = dace.symbol("N")


@dace.program
def rows(a: dace.float64[K, N], b: dace.float64[N], w: dace.float64[K], c: dace.float64[K]):
    for k in range(1, K):
        for i in dace.map[0:N]:
            a[k, i] = a[k - 1, i] + b[i] * w[k]
        if c[k] > 0.5:
            for i in dace.map[0:N]:
                b[i] = b[i] * 0.5 + a[k, i]


# A single map whose loop axis ``k`` is the contiguous one.
@dace.program
def single_map_columns(a: dace.float64[N, K], b: dace.float64[N]):
    for k in range(1, K):
        for i in dace.map[0:N]:
            a[i, k] = a[i, k - 1] + b[i]


# The same recurrence stored transposed: the loop axis ``k`` is now the contiguous one.
@dace.program
def columns(a: dace.float64[N, K], b: dace.float64[N], w: dace.float64[K], c: dace.float64[K]):
    for k in range(1, K):
        for i in dace.map[0:N]:
            a[i, k] = a[i, k - 1] + b[i] * w[k]
        if c[k] > 0.5:
            for i in dace.map[0:N]:
                b[i] = b[i] * 0.5 + a[i, k]


M = dace.symbol("M")
C = dace.symbol("C")


# Each color's keys are distinct, so the map over one color writes ``y`` without a conflict; across colors they repeat.
@dace.program
def colored_scatter(y: dace.float64[M], v: dace.float64[N], key: dace.int64[N], color: dace.int64[N]):
    for c in range(C):
        for i in dace.map[0:N]:
            if color[i] == c:
                y[key[i]] = y[key[i]] + v[i]


def canonical(prog) -> dace.SDFG:
    sdfg = prog.to_sdfg(simplify=False)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        canonicalize(sdfg, target="gpu")
    return sdfg


def top_level_loops(sdfg: dace.SDFG) -> list:
    return [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]


def test_canonicalize_moves_a_loop_over_branching_maps_into_one_map():
    sdfg = canonical(rows)
    assert top_level_loops(sdfg) == []
    outer = [n for s in sdfg.states() for n in s.nodes() if isinstance(n, dace.nodes.MapEntry)]
    assert len(outer) == 1 and str(outer[0].map.range) == "0:N", outer


@pytest.mark.parametrize("prog", [columns, single_map_columns], ids=["branching", "single_map"])
def test_the_loop_stays_outside_when_its_own_axis_is_contiguous(prog):
    """Threads over ``i`` would stride by ``K``; one kernel per trip keeps them coalesced. The single-map shape follows
    the same rule, no longer interchanged unconditionally."""
    sdfg = canonical(prog)
    assert len(top_level_loops(sdfg)) == 1


def loop_over_maps(name: str, trips: str, maps: int, width: int = 16) -> tuple:
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", (4, width), dace.float64)
    loop = LoopRegion("kloop", f"k < {trips}", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    previous = None
    for m in range(maps):
        state = loop.add_state(f"step{m}", is_start_block=previous is None)
        state.add_mapped_tasklet(
            f"step{m}",
            {"i": f"0:{width}"},
            {"__in": dace.Memlet("a[k, i]")},
            "__out = __in + 1.0",
            {"__out": dace.Memlet("a[k, i]")},
            external_edges=True,
        )
        if previous is not None:
            loop.add_edge(previous, state, dace.InterstateEdge())
        previous = state
    return sdfg, loop


@pytest.mark.parametrize("trips, maps, saved", [("1", 1, 0), ("1", 2, 1), ("3", 2, 5), ("K", 1, float("inf"))])
def test_the_cost_model_counts_the_kernel_launches_the_interchange_saves(trips, maps, saved):
    """One launch per map per trip before, one after; a symbolic trip count is as large as any other extent."""
    loop = loop_over_maps(f"launches_{trips}_{maps}", trips, maps)[1]
    assert launches_saved(loop) == saved


# Reproducer: the color loop moved into the map, lanes of different colors stored to one key at once (lost updates).
def test_a_color_loop_stays_outside_a_scatter_whose_keys_repeat_across_colors():
    sdfg = colored_scatter.to_sdfg(simplify=True)
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {}) is None
    assert len(top_level_loops(sdfg)) == 1
    colors, width = 4, 1024
    key = np.tile(np.arange(width), colors)
    color = np.repeat(np.arange(colors), width)
    v = np.random.default_rng(0).random(colors * width)
    y = np.zeros(width)
    sdfg(y=y, v=v, key=key, color=color, N=colors * width, M=width, C=colors)
    want = np.zeros(width)
    np.add.at(want, key, v)
    np.testing.assert_allclose(y, want, rtol=1e-13, atol=0)


def test_a_single_launch_loop_is_not_worth_a_kernel_of_its_own():
    sdfg = loop_over_maps("single_launch", "1", 1)[0]
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {}) is None
    assert len(top_level_loops(sdfg)) == 1


def loop_over_block_maps(name: str, small: bool) -> dace.SDFG:
    """A level loop over two maps that span only the blocks, ``0:NB``; ``small`` declares ``NB`` SMALL."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("NB", dace.int64)
    if small:
        sdfg.add_premise("NB", dace.PremiseKind.SMALL)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("a", ("K", "NB"), dace.float64)
    loop = LoopRegion("kloop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    previous = None
    for m in range(2):
        state = loop.add_state(f"step{m}", is_start_block=previous is None)
        state.add_mapped_tasklet(
            f"step{m}",
            {"b": "0:NB"},
            {"__in": dace.Memlet("a[k, b]")},
            "__out = __in + 1.0",
            {"__out": dace.Memlet("a[k, b]")},
            external_edges=True,
        )
        if previous is not None:
            loop.add_edge(previous, state, dace.InterstateEdge())
        previous = state
    return sdfg


@pytest.mark.parametrize("small", [False, True])
def test_small_lanes_do_not_take_the_loop_inside(small):
    """A handful of threads would each run the whole loop: velocity_tendencies' level loop around maps over its one
    block. The same loop over default-scale lanes is interchanged."""
    sdfg = loop_over_block_maps(f"block_lanes_{small}", small)
    applied = MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {})
    assert (applied is None) == small
    assert len(top_level_loops(sdfg)) == int(small)


@pytest.mark.gpu
def test_the_column_form_runs_as_one_kernel_and_matches_numpy():
    import cupy  # Only present on GPU runners.

    sdfg = canonical(rows)
    finalize.offload_to_gpu(sdfg)
    finalize.finalize_for_target(sdfg, "gpu")
    kernels = [
        n
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert len(kernels) == 1, [k.map.label for k in kernels]

    rng = np.random.default_rng(0)
    a, b, w, c = rng.random((7, 33)), rng.random(33), rng.random(7), rng.random(7)
    want_a, want_b = a.copy(), b.copy()
    for k in range(1, 7):
        want_a[k] = want_a[k - 1] + want_b * w[k]
        if c[k] > 0.5:
            want_b = want_b * 0.5 + want_a[k]
    args = {name: cupy.asarray(v) for name, v in dict(a=a, b=b, w=w, c=c).items()}
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        sdfg(**args, K=7, N=33)
    np.testing.assert_allclose(cupy.asnumpy(args["a"]), want_a, rtol=1e-13, atol=0)
    np.testing.assert_allclose(cupy.asnumpy(args["b"]), want_b, rtol=1e-13, atol=0)


def carry_through_single_iteration_kernel(name: str, lanes: str = "0:1") -> dace.SDFG:
    """``for j: a[j] += a[j - 1]`` whose body is one ``GPU_Device`` map over ``lanes``, the shape the offload's hybrid
    resolution leaves around a sequential carry (npbench ``seidel_2d``'s ``j`` loop): one launch per trip."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", (16,), dace.float64, storage=dace.StorageType.GPU_Global)
    loop = LoopRegion("jloop", "j < 16", "j", "j = 1", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    state.add_mapped_tasklet(
        "carry",
        {"w": lanes},
        {"prev": dace.Memlet("a[j - 1]"), "cur": dace.Memlet("a[j]")},
        "out = cur + prev",
        {"out": dace.Memlet("a[j]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    return sdfg


def device_kernels(sdfg: dace.SDFG) -> list:
    return [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device
    ]


def test_a_loop_around_a_single_iteration_kernel_moves_into_it():
    """The GPU specialization of an offloaded graph runs the loop inside the one-thread kernel: one launch instead of
    one per trip. A single-iteration map has no thread axis to coalesce, so the loop axis being the contiguous one
    does not veto it, and with one lane the interchange cannot reorder anything."""
    sdfg = carry_through_single_iteration_kernel("size1_carry")
    finalize.gpu_specialize_offloaded(sdfg)
    assert top_level_loops(sdfg) == []
    kernels = device_kernels(sdfg)
    assert len(kernels) == 1 and str(kernels[0].map.range) == "0", kernels
    nested = [n for n in sdfg.start_block.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    assert len(nested) == 1
    assert [r.loop_variable for r in nested[0].sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)] == ["j"]
    sdfg.validate()


def test_the_offloaded_graph_stage_leaves_a_loop_around_a_wide_kernel_alone():
    """Only single-iteration kernels are taken after the offload: a loop around a map with threads was already weighed
    by the canonicalize-time interchange, and its coalescing veto is not revisited here."""
    sdfg = carry_through_single_iteration_kernel("wide_carry", lanes="0:4")
    assert MoveLoopIntoMapGated(target="gpu", single_iteration_only=True).apply_pass(sdfg, {}) is None
    assert len(top_level_loops(sdfg)) == 1


def offloaded_loop_over_maps(name: str) -> dace.SDFG:
    """:func:`loop_over_maps` after the offload: every map a kernel over device memory, wide enough that its lanes are
    no ``SMALL`` extent."""
    sdfg = loop_over_maps(name, "3", 2, width=256)[0]
    sdfg.arrays["a"].storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.GPU_Device
    return sdfg


def lane_maps(sdfg: dace.SDFG) -> list:
    return [
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and n.label.endswith("_lanes")
    ]


# Reproducer: GPU lane maps: a host loop until promoted, and a nested argument does not block the kernel (870caa447b)
def test_the_lane_map_over_kernels_is_a_host_loop_until_it_is_promoted():
    """The lane map the interchange wraps around device maps launches them, so it is created as a host map. Left
    ``Default``, schedule inference made an unpromoted one a device map around the kernels it launches
    (velocity_tendencies)."""
    sdfg = offloaded_loop_over_maps("lanes_over_kernels")
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {})
    lanes = lane_maps(sdfg)
    assert len(lanes) == 1 and lanes[0].map.schedule == dace.ScheduleType.Sequential, lanes


# Reproducer: GPU lane maps: a host loop until promoted, and a nested argument does not block the kernel (870caa447b)
def test_a_nested_argument_without_storage_of_its_own_does_not_block_the_kernel():
    """A nested SDFG's non-transient array is the caller's array; its own ``Default`` storage does not keep the lane
    map off the device."""
    sdfg = offloaded_loop_over_maps("lanes_default_arg")
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {})
    nested = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    for desc in nested.sdfg.arrays.values():
        if not desc.transient:
            desc.storage = dace.StorageType.Default
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) == 1
    assert lane_maps(sdfg)[0].map.schedule == dace.ScheduleType.GPU_Device


def guarded_by_a_flag(name: str, storage: dace.StorageType) -> dace.SDFG:
    """:func:`offloaded_loop_over_maps` whose trips run under ``flag[k]``, read on an interstate edge of the loop
    (CloudSC's ``llfall_host``)."""
    sdfg = offloaded_loop_over_maps(name)
    sdfg.add_array("flag", (4,), dace.int32, storage=storage)
    (loop,) = top_level_loops(sdfg)
    first = loop.start_block
    guard = loop.add_state("guard", is_start_block=True)
    loop.add_edge(guard, first, dace.InterstateEdge(condition="flag[k] > 0"))
    skip = loop.add_state("skip")
    loop.add_edge(guard, skip, dace.InterstateEdge(condition="not (flag[k] > 0)"))
    ControlFlowRaising().apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(
    "storage, moved",
    [(dace.StorageType.CPU_Heap, None), (dace.StorageType.Default, None), (dace.StorageType.CPU_Pinned, 1)],
)
def test_a_loop_whose_guard_reads_host_memory_stays_around_its_kernels(storage, moved):
    """Moved into the lane map, the guard would run in the kernel and read the host pointer."""
    sdfg = guarded_by_a_flag(f"guard_{storage.name}", storage)
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {}) == moved


def test_a_host_buffer_only_the_loop_reads_moves_along():
    """A host copy made for the guard alone goes to device memory with it (gathered GEMM's ``idx_host``)."""
    sdfg = guarded_by_a_flag("guard_own_copy", dace.StorageType.CPU_Heap)
    sdfg.arrays["flag"].transient = True
    sdfg.add_array("source", (4,), dace.int32, storage=dace.StorageType.GPU_Global)
    copy = sdfg.add_state_before(sdfg.start_block, "copy", is_start_block=True)
    copy.add_nedge(copy.add_read("source"), copy.add_write("flag"), dace.Memlet("source[0:4]"))
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {}) == 1
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) == 1
    assert place_kernel_buffers_on_device(sdfg) == [f"{sdfg.name}.flag"]


def test_a_host_map_that_reads_a_host_array_is_no_kernel():
    """The nested body's argument has no storage of its own; its caller's array lies on the host heap."""
    sdfg = guarded_by_a_flag("promote_host_flag", dace.StorageType.CPU_Pinned)
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {}) == 1
    nested = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    nested.sdfg.arrays["flag"].storage = dace.StorageType.Default
    sdfg.arrays["flag"].storage = dace.StorageType.CPU_Heap
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) is None
    sdfg.arrays["flag"].storage = dace.StorageType.GPU_Global
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) == 1


def lanes_reading(name: str, desc: dace.data.Data) -> dace.SDFG:
    """:func:`offloaded_loop_over_maps` interchanged, its lane body also reading ``t`` of ``desc``."""
    sdfg = offloaded_loop_over_maps(name)
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {})
    nested = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    nested.sdfg.add_datadesc("t", desc)
    state = next(st for st in nested.sdfg.states() if any(isinstance(n, dace.nodes.Tasklet) for n in st.nodes()))
    tasklet = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
    tasklet.add_in_connector("_t")
    state.add_edge(state.add_read("t"), None, tasklet, "_t", dace.Memlet("t[0]"))
    return sdfg


# Reproducer: PromoteHostMapsToKernels: a scalar the body only reads does not block the kernel (1f622a53b7)
def test_a_host_scalar_the_body_only_reads_does_not_block_the_kernel():
    """A kernel takes a scalar it only reads by value: one in host memory does not keep the lane map off the device
    (cloudsc's ``zqtmst``)."""
    sdfg = lanes_reading("lanes_host_scalar", dace.data.Scalar(dace.float64, storage=dace.StorageType.CPU_Heap))
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) == 1
    assert lane_maps(sdfg)[0].map.schedule == dace.ScheduleType.GPU_Device


def test_a_constant_in_host_storage_does_not_block_the_kernel():
    """A constant is written into the code that reads it; the same array as a host transient keeps the lane map off the
    device (cloudsc_monolith's ``loop_body_iphase``)."""
    table = dace.data.Array(dace.int32, [5], transient=True, storage=dace.StorageType.CPU_Heap)
    sdfg = lanes_reading("lanes_constant_table", table)
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) is None
    sdfg.add_constant("t", np.array([1, 2, 1, 2, 0], dtype=np.int32), table)
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) == 1
    assert lane_maps(sdfg)[0].map.schedule == dace.ScheduleType.GPU_Device


@pytest.mark.gpu
def test_the_carry_in_a_single_iteration_kernel_matches_numpy():
    import cupy  # Only present on GPU runners.

    sdfg = carry_through_single_iteration_kernel("size1_carry_run")
    select_gpu_device_block_size(sdfg)  # What ``offload_to_gpu`` leaves on every kernel.
    finalize.gpu_specialize_offloaded(sdfg)
    assert len(device_kernels(sdfg)) == 1
    a = np.random.default_rng(0).random(16)
    want = a.copy()
    for j in range(1, 16):
        want[j] += want[j - 1]
    dev = cupy.asarray(a)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        sdfg(a=dev)
    np.testing.assert_allclose(cupy.asnumpy(dev), want, rtol=1e-13, atol=0)


def offloaded_lanes(name: str, width: int) -> dace.SDFG:
    sdfg = loop_over_maps(name, "3", 2, width=width)[0]
    sdfg.arrays["a"].storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.GPU_Device
    assert MoveLoopIntoMapGated(target="gpu").apply_pass(sdfg, {})
    return sdfg


def test_small_lanes_stay_a_host_loop():
    """Sixteen lanes launch too few kernels to be worth one kernel over them."""
    sdfg = offloaded_lanes("small_lanes", 16)
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) is None
    assert lane_maps(sdfg)[0].map.schedule == dace.ScheduleType.Sequential


def test_the_outermost_of_nested_host_maps_is_the_kernel_whatever_the_node_order():
    """Added first, the inner map is visited first. Promoted then, it would be a wide kernel that refuses the outer."""
    sdfg = dace.SDFG("nested_host_maps")
    sdfg.add_array("a", [256, 256, 4], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    inner_entry, inner_exit = state.add_map("inner", {"j": "0:256"}, schedule=dace.ScheduleType.Sequential)
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:256"}, schedule=dace.ScheduleType.Sequential)
    dev_entry, dev_exit = state.add_map("dev", {"k": "0:4"}, schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1.0")
    state.add_nedge(outer_entry, inner_entry, dace.Memlet())
    state.add_nedge(inner_entry, dev_entry, dace.Memlet())
    state.add_nedge(dev_entry, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, dev_exit, inner_exit, outer_exit, state.add_write("a"), src_conn="o", memlet=dace.Memlet("a[i, j, k]")
    )
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) == 1
    assert outer_entry.map.schedule == dace.ScheduleType.GPU_Device
    assert inner_entry.map.schedule == dace.ScheduleType.Sequential


def test_a_host_map_launching_a_wide_kernel_stays_on_the_host():
    """``for i in map(0:256): kernel over 0:N``: the wide kernel amortizes its launch, and inside one kernel each
    thread would run it serially."""
    inner = dace.SDFG("wide_body")
    inner.add_array("b", [256, N], dace.float64, storage=dace.StorageType.GPU_Global)
    inner.add_symbol("i", dace.int64)
    st = inner.add_state()
    st.add_mapped_tasklet(
        "wide",
        {"j": "0:N"},
        {},
        "o = 1.0",
        {"o": dace.Memlet("b[i, j]")},
        external_edges=True,
        schedule=dace.ScheduleType.GPU_Device,
    )
    sdfg = dace.SDFG("host_map_over_wide_kernel")
    sdfg.add_array("b", [256, N], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    me, mx = state.add_map("lanes", {"i": "0:256"}, schedule=dace.ScheduleType.Sequential)
    nest = state.add_nested_sdfg(inner, {}, {"b"}, {"N": "N", "i": "i"})
    state.add_nedge(me, nest, dace.Memlet())
    state.add_memlet_path(nest, mx, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:256, 0:N]"))
    sdfg.validate()
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) is None
    assert me.map.schedule == dace.ScheduleType.Sequential


if __name__ == "__main__":
    test_canonicalize_moves_a_loop_over_branching_maps_into_one_map()
    test_the_loop_stays_outside_when_its_own_axis_is_contiguous(columns)
    test_the_loop_stays_outside_when_its_own_axis_is_contiguous(single_map_columns)
    test_the_cost_model_counts_the_kernel_launches_the_interchange_saves("1", 1, 0)
    test_the_cost_model_counts_the_kernel_launches_the_interchange_saves("1", 2, 1)
    test_the_cost_model_counts_the_kernel_launches_the_interchange_saves("3", 2, 5)
    test_the_cost_model_counts_the_kernel_launches_the_interchange_saves("K", 1, float("inf"))
    test_a_color_loop_stays_outside_a_scatter_whose_keys_repeat_across_colors()
    test_a_single_launch_loop_is_not_worth_a_kernel_of_its_own()
    test_small_lanes_do_not_take_the_loop_inside(False)
    test_small_lanes_do_not_take_the_loop_inside(True)
    test_the_column_form_runs_as_one_kernel_and_matches_numpy()
    test_a_loop_around_a_single_iteration_kernel_moves_into_it()
    test_the_offloaded_graph_stage_leaves_a_loop_around_a_wide_kernel_alone()
    test_the_lane_map_over_kernels_is_a_host_loop_until_it_is_promoted()
    test_a_nested_argument_without_storage_of_its_own_does_not_block_the_kernel()
    test_a_host_scalar_the_body_only_reads_does_not_block_the_kernel()
    test_a_constant_in_host_storage_does_not_block_the_kernel()
    test_the_carry_in_a_single_iteration_kernel_matches_numpy()
    test_small_lanes_stay_a_host_loop()
    test_the_outermost_of_nested_host_maps_is_the_kernel_whatever_the_node_order()
    test_a_host_map_launching_a_wide_kernel_stays_on_the_host()
    test_a_loop_whose_guard_reads_host_memory_stays_around_its_kernels(dace.StorageType.CPU_Heap, None)
    test_a_loop_whose_guard_reads_host_memory_stays_around_its_kernels(dace.StorageType.Default, None)
    test_a_loop_whose_guard_reads_host_memory_stays_around_its_kernels(dace.StorageType.CPU_Pinned, 1)
    test_a_host_buffer_only_the_loop_reads_moves_along()
    test_a_host_map_that_reads_a_host_array_is_no_kernel()
