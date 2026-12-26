# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A row map holding work that leaves it beside a column map becomes one kernel per part on GPU, not a host loop of
launches."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.fission_imperfect_kernels import (
    FissionImperfectKernels,
    imperfect_after_offload,
)

N, M, K = dace.symbol("N"), dace.symbol("M"), dace.symbol("K")


@dace.program
def row_work_beside_columns(y: dace.float64[N], s: dace.float64[N], a: dace.float64[N, M], c: dace.float64[N, M]):
    for i in range(N):
        s[i] = y[i] + 1.0
        if y[i] > 0.0:
            for j in range(M):
                c[i, j] = a[i, j] * 2.0


def gpu_sdfg() -> dace.SDFG:
    sdfg = row_work_beside_columns.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    return sdfg


def test_row_work_beside_a_column_map_becomes_two_kernels():
    """The guard's prep ``y_index = y[i]`` sinks into the column kernel and the row work gets its own: the row map
    was a host loop launching two kernels per row."""
    sdfg = gpu_sdfg()
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    kernels = [
        n
        for n, state in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert sorted(len(k.map.params) for k in kernels) == [1, 2], [k.map.params for k in kernels]


@pytest.mark.gpu
def test_row_work_beside_a_column_map_computes_the_same_values():
    import cupy as cp

    sdfg = gpu_sdfg()
    n, m = 37, 300
    rng = np.random.default_rng(4)
    y, a = rng.uniform(-1.0, 1.0, n), rng.random((n, m))
    s, c = cp.zeros(n), cp.full((n, m), 5.0)
    sdfg(y=cp.asarray(y), s=s, a=cp.asarray(a), c=c, N=n, M=m)
    np.testing.assert_allclose(cp.asnumpy(s), y + 1.0)
    np.testing.assert_allclose(cp.asnumpy(c), np.where(y[:, None] > 0.0, 2.0 * a, 5.0))


def inner_map_fed_only_by_prep() -> dace.SDFG:
    sdfg = dace.SDFG("fission_inner_map_fed_only_by_prep")
    sdfg.add_array("r", [N], dace.float64)
    sdfg.add_array("c", [N, M], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("rows", {"i": "0:N"})
    inner, inner_exit = state.add_map("cols", {"j": "0:M"})
    # Row work that leaves the map, reading nothing
    leave = state.add_tasklet("leave", {}, {"o": None}, "o = 2.0 * i")
    state.add_nedge(outer, leave, dace.Memlet())
    state.add_memlet_path(leave, outer_exit, state.add_write("r"), src_conn="o", memlet=dace.Memlet("r[i]"))
    # The inner map's only link to the row map is the prep it reads
    prep = state.add_tasklet("prep", {}, {"o": None}, "o = 1.0 * i")
    state.add_nedge(outer, prep, dace.Memlet())
    scalar = state.add_access("s")
    state.add_edge(prep, "o", scalar, None, dace.Memlet("s[0]"))
    body = state.add_tasklet("body", {"v": None}, {"o": None}, "o = v + j")
    state.add_memlet_path(scalar, inner, body, dst_conn="v", memlet=dace.Memlet("s[0]"))
    state.add_memlet_path(
        body, inner_exit, outer_exit, state.add_write("c"), src_conn="o", memlet=dace.Memlet("c[i, j]")
    )
    return sdfg


def test_an_inner_map_fed_only_by_sunk_prep_stays_in_its_row_map():
    # Reproducer (E1 GPU canon, stockham_fft): sinking the prep cut the inner map's only edge from the row map, so
    # it left the scope, fission isolated its output and the offload hit StopIteration walking the memlet tree
    sdfg = inner_map_fed_only_by_prep()
    sdfg.validate()
    assert FissionImperfectKernels().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    r, c = np.zeros(5), np.zeros((5, 4))
    sdfg(r=r, c=c, N=5, M=4)
    np.testing.assert_allclose(r, 2.0 * np.arange(5))
    np.testing.assert_allclose(c, np.arange(5)[:, None] + np.arange(4)[None, :])


@dace.program
def row_sums_onto_five(a: dace.float64[N, M], s: dace.float64[N]):
    for i in range(N):
        s[i] = 5.0
        for j in range(M):
            s[i] += abs(a[i, j])


def row_sums_sdfg(strides: list[str]) -> dace.SDFG:
    """``row_sums_onto_five`` offloaded with ``a`` laid out by ``strides``."""
    sdfg = row_sums_onto_five.to_sdfg(simplify=True)
    desc = sdfg.arrays["a"]
    desc.strides = [dace.symbolic.pystr_to_symbolic(x) for x in strides]
    desc.total_size = dace.symbolic.pystr_to_symbolic("size")
    for name in ["size"] + [str(x) for stride in desc.strides for x in stride.free_symbols]:
        if name not in sdfg.symbols:
            sdfg.add_symbol(name, dace.int64)
    canonicalize(sdfg, target="gpu", validate=True)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    return sdfg


GPU_DEVICE = dtypes.ScheduleType.GPU_Device


def kernel_entries(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]


def kernels_per_run(region: ControlFlowRegion) -> set[int]:
    """How many kernels a run may launch: one arm of every conditional in ``region``."""
    counts = {0}
    for block in region.nodes():
        if isinstance(block, dace.SDFGState):
            launched = {sum(isinstance(n, nodes.MapEntry) and n.map.schedule == GPU_DEVICE for n in block.nodes())}
        elif isinstance(block, ConditionalBlock):
            launched = set().union(*(kernels_per_run(branch) for test, branch in block.branches))
        else:
            launched = kernels_per_run(block)
        counts = {a + b for a in counts for b in launched}
    return counts


# The fill stays with its sum when each thread folds it at unit stride. A stride that does not compare at all
# (``S - K``, which raised UndecidableStride) gives the fill its own kernel, as a fold over two axes does.
@pytest.mark.parametrize("strides, kernels", [(["M", "1"], 1), (["1", "S - K"], 2)])
def test_the_zero_fill_leaves_the_kernel_iff_no_thread_can_fold(strides: list[str], kernels: int):
    # The split fold runs as a block or as a thread per row (``OwnerAxesToThreads``): either way beside the fill
    assert kernels_per_run(row_sums_sdfg(strides)) == {kernels}


def arm_kernels(sdfg: dace.SDFG) -> list[tuple[str | None, int]]:
    """``(condition, kernels)`` of every arm of the one conditional in ``sdfg``."""
    (conditional,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    return [
        (None if test is None else test.as_string, len(kernel_entries_of(branch)))
        for test, branch in conditional.branches
    ]


def kernel_entries_of(region: ControlFlowRegion) -> list[nodes.MapEntry]:
    return [
        n
        for state in region.all_control_flow_blocks()
        if isinstance(state, dace.SDFGState)
        for n in state.nodes()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]


# A column-major row sum: adjacent threads read adjacent rows, so the fill stays with enough rows and splits off with
# few. A symbolic row count decides at run time
@pytest.mark.parametrize("strides", [["1", "N"], ["1", "S"]])
def test_a_coalesced_row_sum_is_versioned_on_its_thread_count(strides: list[str]):
    sdfg = row_sums_sdfg(strides)
    # The split fold then takes a block per row or, for short rows, a thread per row. Below 16384 rows never fill a device
    arms = [("(N >= 16384)", 1), ("(M >= 256)", 2), (None, 2)]
    assert arm_kernels(sdfg) == arms
    assert FissionImperfectKernels().apply_pass(sdfg, {}) is None
    assert arm_kernels(sdfg) == arms


@pytest.mark.parametrize("rows, kernels", [(64, 2), (16383, 2), (16384, 1), (65536, 1)])
def test_a_constant_thread_count_needs_no_conditional(rows: int, kernels: int):
    sdfg = dace.SDFG("coalesced_fold_of_constant_rows")
    state = sdfg.add_state()
    add_column_major_row_sum(state, rows)
    FissionImperfectKernels().apply_pass(sdfg, {})
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks())
    assert len(kernel_entries(sdfg)) == kernels


def add_column_major_row_sum(state: dace.SDFGState, rows: int) -> None:
    """An offloaded kernel over ``rows`` rows, each zeroed and summed along a column-major array."""
    sdfg = state.sdfg
    sdfg.add_array("a", [rows, M], dace.float64, strides=[1, rows], storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("s", [rows], dace.float64, storage=dtypes.StorageType.GPU_Global)
    outer, outer_exit = state.add_map("rows", {"i": f"0:{rows}"}, schedule=dtypes.ScheduleType.GPU_Device)
    inner, inner_exit = state.add_map("cols", {"j": "0:M"}, schedule=dtypes.ScheduleType.Sequential)
    body = state.add_tasklet("body", {"v": None}, {"o": None}, "o = v")
    zero = state.add_tasklet("zero", {}, {"o": None}, "o = 0.0")
    out = state.add_write("s")
    state.add_memlet_path(state.add_read("a"), outer, inner, body, dst_conn="v", memlet=dace.Memlet("a[i, j]"))
    state.add_memlet_path(
        body, inner_exit, outer_exit, out, src_conn="o", memlet=dace.Memlet("s[i]", wcr="lambda x, y: x + y")
    )
    state.add_nedge(outer, zero, dace.Memlet())
    state.add_memlet_path(zero, outer_exit, out, src_conn="o", memlet=dace.Memlet("s[i]"))


def add_row_scalar(state: dace.SDFGState) -> None:
    """Scale each element of the row sum by a scalar ``t`` that each row loads from ``y``, inside the map."""
    sdfg = state.sdfg
    sdfg.add_array("y", ["N"], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_scalar("t", dace.float64, transient=True)
    entries = {n.map.label: n for n in state.nodes() if isinstance(n, nodes.MapEntry)}
    outer, inner = entries["rows"], entries["cols"]
    body = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "body")
    load = state.add_tasklet("load", {"v": None}, {"o": None}, "o = v")
    scalar = state.add_access("t")
    state.add_memlet_path(state.add_read("y"), outer, load, dst_conn="v", memlet=dace.Memlet("y[i]"))
    state.add_edge(load, "o", scalar, None, dace.Memlet("t[0]"))
    body.add_in_connector("w")
    body.code.as_string = "o = v * w"
    state.add_memlet_path(scalar, inner, body, dst_conn="w", memlet=dace.Memlet("t[0]"))


def test_each_arm_owns_its_map_local_scalar():
    """A transient two states name is allocated outside both maps, where the threads of a kernel share it."""
    sdfg = dace.SDFG("coalesced_fold_with_a_row_scalar")
    state = sdfg.add_state()
    add_column_major_row_sum(state, N)
    add_row_scalar(state)
    sdfg.validate()
    FissionImperfectKernels().apply_pass(sdfg, {})
    sdfg.validate()
    (conditional,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    held = [
        {
            node.data
            for block in branch.all_control_flow_blocks()
            if isinstance(block, dace.SDFGState)
            for node in block.data_nodes()
            if sdfg.arrays[node.data].transient
        }
        for _, branch in conditional.branches
    ]
    assert all(held) and not held[0] & held[1], held


def test_a_versioned_kernel_in_a_loop_gives_its_copy_its_own_buffer():
    """Reproducer (never remove): the copy was asked for the buffers a loop carries before it had an SDFG to look them
    up in, so the pass failed (qe_vexx_k)."""
    sdfg = dace.SDFG("coalesced_fold_in_a_loop")
    for name in ("N", "M"):
        sdfg.add_symbol(name, dace.int64)
    steps = LoopRegion("steps", "k < 2", "k", "k = 0", "k = k + 1", sdfg=sdfg)
    sdfg.add_node(steps, is_start_block=True)
    state = steps.add_state("work", is_start_block=True)
    add_column_major_row_sum(state, N)
    sdfg.add_transient("kept", [N], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [N], dace.float64, storage=dtypes.StorageType.GPU_Global)
    kept = state.add_access("kept")
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:N"},
        {},
        "o = i",
        {"o": dace.Memlet("kept[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        output_nodes={"kept": kept},
        external_edges=True,
    )
    state.add_nedge(kept, state.add_write("out"), dace.Memlet("kept[0:N]"))
    sdfg.validate()

    assert FissionImperfectKernels().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    (conditional,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    buffers = [
        {
            node.data
            for block in branch.all_control_flow_blocks()
            if isinstance(block, dace.SDFGState)
            for node in block.data_nodes()
            if sdfg.arrays[node.data].transient
        }
        for _, branch in conditional.branches
    ]
    assert all(buffers) and not buffers[0] & buffers[1], buffers


@pytest.mark.gpu
@pytest.mark.parametrize("n", [37, 20000])
def test_both_arms_of_a_versioned_row_sum_compute_the_same_values(n: int):
    import cupy as cp

    m = 50
    a = np.asfortranarray(np.random.default_rng(5).random((n, m)) - 0.5)
    sdfg = row_sums_sdfg(["1", "N"])
    s = cp.zeros(n)
    sdfg(a=cp.asarray(a, order="F"), s=s, N=n, M=m, size=n * m)
    np.testing.assert_allclose(cp.asnumpy(s), 5.0 + np.abs(a).sum(axis=1))


@dace.program
def box_sums(q: dace.float64[N, M, M, K], w: dace.float64[N, M, M], out: dace.float64[N, K]):
    src = q * w[:, :, :, None]
    for k0 in range(N):
        for k3 in range(K):
            out[k0, k3] = 0
            for j1 in range(M):
                for j2 in range(M):
                    out[k0, k3] = out[k0, k3] + src[k0, j1, j2, k3]


def test_a_fold_over_two_axes_splits_the_fill_although_the_kernel_reads_contiguously():
    sdfg = box_sums.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    assert kernels_per_run(sdfg) == {2}


@dace.program
def block_sums_onto_five(a: dace.float64[N, M, K], s: dace.float64[N]):
    for i in range(N):
        s[i] = 5.0
        for j in range(M):
            for k in range(K):
                s[i] += abs(a[i, j, k])


@pytest.mark.gpu
def test_a_split_fill_that_is_not_the_identity_is_added_onto():
    import cupy as cp

    n, m, k = 300, 40, 70
    a = np.random.default_rng(3).random((n, m, k)) - 0.5
    sdfg = block_sums_onto_five.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    assert kernels_per_run(sdfg) == {2}
    s = cp.zeros(n)
    sdfg(a=cp.asarray(a), s=s, N=n, M=m, K=k)
    np.testing.assert_allclose(cp.asnumpy(s), 5.0 + np.abs(a).sum(axis=(1, 2)))


def add_fold_kernel(state: dace.SDFGState, name: str, fill: bool, nested: bool) -> nodes.MapEntry:
    """An offloaded kernel over ``i`` folding ``{name}_a`` into ``{name}_s`` in a sequential ``j`` loop; with ``fill``
    the zero fill beside it, with ``nested`` a ``k`` loop inside ``j`` that walks ``{name}_a`` a row apart."""
    sdfg = state.sdfg
    shape, index = ([N, M, M], "i, k, j") if nested else ([N, M], "i, j")
    a, _ = sdfg.add_array(f"{name}_a", shape, dace.float64, storage=dtypes.StorageType.GPU_Global)
    s, _ = sdfg.add_array(f"{name}_s", [N], dace.float64, storage=dtypes.StorageType.GPU_Global)
    outer, outer_exit = state.add_map(name, {"i": "0:N"}, schedule=dtypes.ScheduleType.GPU_Device)
    scopes = [state.add_map(f"{name}_j", {"j": "0:M"}, schedule=dtypes.ScheduleType.Sequential)]
    if nested:
        scopes.append(state.add_map(f"{name}_k", {"k": "0:M"}, schedule=dtypes.ScheduleType.Sequential))
    body = state.add_tasklet("body", {"v": None}, {"o": None}, "o = v")
    out = state.add_write(s)
    state.add_memlet_path(
        state.add_read(a), outer, *[e for e, _ in scopes], body, dst_conn="v", memlet=dace.Memlet(f"{a}[{index}]")
    )
    state.add_memlet_path(
        body,
        *[x for _, x in reversed(scopes)],
        outer_exit,
        out,
        src_conn="o",
        memlet=dace.Memlet(f"{s}[i]", wcr="lambda x, y: x + y"),
    )
    if fill:
        zero = state.add_tasklet("zero", {}, {"o": None}, "o = 0.0")
        state.add_nedge(outer, zero, dace.Memlet())
        state.add_memlet_path(zero, outer_exit, out, src_conn="o", memlet=dace.Memlet(f"{s}[i]"))
    return outer


def test_a_strided_axis_nested_in_the_reduced_nest_splits_the_fill():
    sdfg = dace.SDFG("strided_axis_nested_in_the_fold")
    state = sdfg.add_state()
    assert imperfect_after_offload(state, add_fold_kernel(state, "x", fill=True, nested=True))


def test_splitting_a_kernel_leaves_the_sequential_loop_of_another():
    sdfg = dace.SDFG("split_beside_a_kernel_with_a_loop")
    state = sdfg.add_state()
    # The first kernel folds over two axes, so it splits
    add_fold_kernel(state, "x", fill=True, nested=True)
    other = add_fold_kernel(state, "y", fill=False, nested=False)
    sdfg.validate()
    assert FissionImperfectKernels().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert other.map.params == ["i"]
    assert [n.map.params for n in state.scope_children()[other] if isinstance(n, nodes.MapEntry)] == [["j"]]


if __name__ == "__main__":
    test_row_work_beside_a_column_map_becomes_two_kernels()
    test_row_work_beside_a_column_map_computes_the_same_values()
    test_an_inner_map_fed_only_by_sunk_prep_stays_in_its_row_map()
    test_the_zero_fill_leaves_the_kernel_iff_no_thread_can_fold(["M", "1"], 1)
    test_a_coalesced_row_sum_is_versioned_on_its_thread_count(["1", "N"])
    test_a_coalesced_row_sum_is_versioned_on_its_thread_count(["1", "S"])
    for rows, kernels in [(64, 2), (16383, 2), (16384, 1), (65536, 1)]:
        test_a_constant_thread_count_needs_no_conditional(rows, kernels)
    test_each_arm_owns_its_map_local_scalar()
    test_a_versioned_kernel_in_a_loop_gives_its_copy_its_own_buffer()
    test_both_arms_of_a_versioned_row_sum_compute_the_same_values(37)
    test_both_arms_of_a_versioned_row_sum_compute_the_same_values(20000)
    test_the_zero_fill_leaves_the_kernel_iff_no_thread_can_fold(["1", "S - K"], 2)
    test_a_fold_over_two_axes_splits_the_fill_although_the_kernel_reads_contiguously()
    test_a_split_fill_that_is_not_the_identity_is_added_onto()
    test_a_strided_axis_nested_in_the_reduced_nest_splits_the_fill()
    test_splitting_a_kernel_leaves_the_sequential_loop_of_another()
