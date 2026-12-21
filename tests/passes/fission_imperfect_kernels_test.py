# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A row map holding work that leaves it beside a column map becomes one kernel per part on GPU, not a host loop of
launches."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.fission_imperfect_kernels import (
    FissionImperfectKernels,
    imperfect_after_offload,
)

N, M = dace.symbol("N"), dace.symbol("M")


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


def kernel_entries(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]


# Contiguous rows keep the fill with its sum. Column-major, a symbolic stride, and a stride that does not compare
# with 1 at all (``S - K``, which raised UndecidableStride) are strided folds: the fill gets its own kernel.
@pytest.mark.parametrize("strides, kernels", [(["M", "1"], 1), (["1", "N"], 2), (["1", "S"], 2), (["1", "S - K"], 2)])
def test_the_zero_fill_leaves_the_kernel_iff_the_fold_is_strided(strides: list[str], kernels: int):
    assert len(kernel_entries(row_sums_sdfg(strides))) == kernels


@pytest.mark.gpu
def test_a_split_fill_that_is_not_the_identity_is_added_onto():
    import cupy as cp

    n, m = 300, 700
    a = np.asfortranarray(np.random.default_rng(3).random((n, m)) - 0.5)
    s = cp.zeros(n)
    row_sums_sdfg(["1", "N"])(a=cp.asarray(a, order="F"), s=s, N=n, M=m, size=n * m)
    np.testing.assert_allclose(cp.asnumpy(s), 5.0 + np.abs(a).sum(axis=1))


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
    # Column-major, so the first kernel's fold is strided and it splits
    add_fold_kernel(state, "x", fill=True, nested=False)
    sdfg.arrays["x_a"].strides = [1, N]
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
    test_the_zero_fill_leaves_the_kernel_iff_the_fold_is_strided(["M", "1"], 1)
    test_the_zero_fill_leaves_the_kernel_iff_the_fold_is_strided(["1", "N"], 2)
    test_the_zero_fill_leaves_the_kernel_iff_the_fold_is_strided(["1", "S"], 2)
    test_the_zero_fill_leaves_the_kernel_iff_the_fold_is_strided(["1", "S - K"], 2)
    test_a_split_fill_that_is_not_the_identity_is_added_onto()
    test_a_strided_axis_nested_in_the_reduced_nest_splits_the_fill()
    test_splitting_a_kernel_leaves_the_sequential_loop_of_another()
