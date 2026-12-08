# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A kernel whose body holds maps side by side becomes one kernel per map, each over both axes.

ICON VT fuses ``z_ekinh`` (levels ``1:nlev``) and ``z_w_concorr_mc`` (levels ``nflatlev:nlev``) into one map over
``jc`` that holds both level maps and a tasklet. As one kernel over ``jc``, each thread looped over the levels.
"""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapFusionVertical, ReduceExpansion
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator
from dace.transformation.subgraph import MultiExpansion, SubgraphFusion

N, L, F = (dace.symbol(name) for name in ("N", "L", "F"))


def sibling_maps_sdfg() -> dace.SDFG:
    """``A[j, k] = 2 B[j, k]`` over ``k < L`` and ``C[j, k] = B[j, k] + 1`` over ``F <= k < L`` in two maps, and
    ``D[j] = 0``, all under one map over ``j``."""
    sdfg = dace.SDFG("sibling_maps_in_a_kernel")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [N, L], dace.float64)
    sdfg.add_array("D", [N], dace.float64)
    sdfg.add_symbol("F", dace.int64)
    state = sdfg.add_state("compute")
    outer_entry, outer_exit = state.add_map("outer", {"j": "0:N"})
    b = state.add_read("B")
    for name, low, code in (("A", "0", "y = 2.0 * x"), ("C", "F", "y = x + 1.0")):
        entry, exit_ = state.add_map(f"inner_{name}", {"k": f"{low}:L"})
        tasklet = state.add_tasklet(f"t_{name}", {"x"}, {"y"}, code)
        state.add_memlet_path(b, outer_entry, entry, tasklet, dst_conn="x", memlet=dace.Memlet("B[j, k]"))
        state.add_memlet_path(
            tasklet, exit_, outer_exit, state.add_write(name), src_conn="y", memlet=dace.Memlet(f"{name}[j, k]")
        )
    zero = state.add_tasklet("zero", {}, {"y"}, "y = 0.0")
    state.add_nedge(outer_entry, zero, dace.Memlet())
    state.add_memlet_path(zero, outer_exit, state.add_write("D"), src_conn="y", memlet=dace.Memlet("D[j]"))
    sdfg.validate()
    return sdfg


def test_sibling_maps_in_a_kernel_become_kernels_over_both_axes():
    sdfg = sibling_maps_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    maps = [node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert sorted(len(m.params) for m in maps) == [1, 2, 2], [(m.params, m.schedule) for m in maps]
    assert all(m.schedule == dtypes.ScheduleType.GPU_Device for m in maps), [(m.params, m.schedule) for m in maps]


@pytest.mark.gpu
def test_sibling_maps_split_into_kernels_compute_what_the_fused_map_did():
    rng = np.random.default_rng(0)
    B = rng.random((6, 5))
    expected = {"A": 2.0 * B, "C": np.zeros((6, 5)), "D": np.zeros(6)}
    expected["C"][:, 2:] = B[:, 2:] + 1.0
    sdfg = sibling_maps_sdfg()
    sdfg.apply_gpu_transformations()
    A, C, D = np.zeros((6, 5)), np.zeros((6, 5)), np.ones(6)
    sdfg(A=A, B=B, C=C, D=D, N=6, L=5, F=2)
    assert np.allclose(A, expected["A"]) and np.allclose(C, expected["C"]) and np.allclose(D, expected["D"])


def count_then_clip_sdfg() -> dace.SDFG:
    """ICON VT's CFL clipping per level ``k``: one map over ``j`` flags the cells above the limit into ``flags[j, k]``
    and sums them into ``count``; after it (an empty tasklet relays the order, as InlineSDFG leaves one), the next map
    halves the flagged cells when ``count`` is nonzero and takes their maximum, which leaves the kernel as a copy that
    reduces into ``peak``. ``flags`` is also read after the kernel."""
    sdfg = dace.SDFG("count_then_clip")
    sdfg.add_array("W", [L, N], dace.float64)
    sdfg.add_array("clip", [N, L], dace.int32)
    sdfg.add_array("peak", [1], dace.float64)
    sdfg.add_array("flags", [N, L], dace.int32, transient=True)
    sdfg.add_scalar("count", dace.int32, transient=True)
    sdfg.add_scalar("level_peak", dace.float64, transient=True)
    sdfg.add_scalar("level_peak_out", dace.float64, transient=True)
    state = sdfg.add_state("compute")
    levels, levels_exit = state.add_map("levels", {"k": "0:L"})
    init = state.add_tasklet("init", {}, {"c", "p"}, "c = 0\np = 0.0")
    state.add_nedge(levels, init, dace.Memlet())
    zeroed, peak_seed = state.add_access("count"), state.add_access("level_peak")
    state.add_edge(init, "c", zeroed, None, dace.Memlet("count[0]"))
    state.add_edge(init, "p", peak_seed, None, dace.Memlet("level_peak[0]"))
    w = state.add_read("W")
    flag_entry, flag_exit = state.add_map("flag_cells", {"j": "0:N"})
    flag = state.add_tasklet("flag", {"w"}, {"f", "c"}, "f = 1 if w > 1.0 else 0\nc = f")
    state.add_nedge(zeroed, flag_entry, dace.Memlet())
    state.add_memlet_path(w, levels, flag_entry, flag, dst_conn="w", memlet=dace.Memlet("W[k, j]"))
    flagged = state.add_access("flags")
    state.add_memlet_path(flag, flag_exit, flagged, src_conn="f", memlet=dace.Memlet("flags[j, k]"))
    state.add_memlet_path(flagged, levels_exit, state.add_write("flags"), memlet=dace.Memlet("flags[0:N, k]"))
    counted = state.add_access("count")
    state.add_memlet_path(
        flag, flag_exit, counted, src_conn="c", memlet=dace.Memlet("count[0]", wcr="lambda a, b: a + b")
    )
    clip_entry, clip_exit = state.add_map("clip_cells", {"j": "0:N"})
    relay = state.add_tasklet("W_order", {}, {}, "")
    state.add_nedge(flag_exit, relay, dace.Memlet())
    state.add_nedge(relay, clip_entry, dace.Memlet())
    state.add_nedge(peak_seed, clip_entry, dace.Memlet())
    halve = state.add_tasklet(
        "halve", {"n", "f", "w"}, {"o", "m"}, "o = 0.5 * w if n > 0 and f > 0 else w\nm = w if f > 0 else 0.0"
    )
    state.add_memlet_path(counted, clip_entry, halve, dst_conn="n", memlet=dace.Memlet("count[0]"))
    state.add_memlet_path(flagged, clip_entry, halve, dst_conn="f", memlet=dace.Memlet("flags[j, k]"))
    state.add_memlet_path(w, levels, clip_entry, halve, dst_conn="w", memlet=dace.Memlet("W[k, j]"))
    state.add_memlet_path(
        halve, clip_exit, levels_exit, state.add_write("W"), src_conn="o", memlet=dace.Memlet("W[k, j]")
    )
    peaked = state.add_access("level_peak")
    state.add_memlet_path(
        halve, clip_exit, peaked, src_conn="m", memlet=dace.Memlet("level_peak[0]", wcr="lambda a, b: max(a, b)")
    )
    copy = state.add_tasklet("copy_peak", {"i"}, {"o"}, "o = i")
    state.add_edge(peaked, None, copy, "i", dace.Memlet("level_peak[0]"))
    peak_out = state.add_access("level_peak_out")
    state.add_edge(copy, "o", peak_out, None, dace.Memlet("level_peak_out[0]"))
    state.add_memlet_path(
        peak_out, levels_exit, state.add_write("peak"), memlet=dace.Memlet("peak[0]", wcr="lambda a, b: max(a, b)")
    )
    after = sdfg.add_state_after(state, "after")
    after.add_nedge(after.add_read("flags"), after.add_write("clip"), dace.Memlet("flags[0:N, 0:L]"))
    sdfg.validate()
    return sdfg


def test_a_count_between_maps_in_a_kernel_splits_it_into_kernels_over_both_axes():
    """The level kernel ran both cell maps on each thread; ``count`` and the level maximum are now one per level in
    device memory, and ``flags`` keeps its shape for its reader after the kernel."""
    sdfg = count_then_clip_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    maps = [node.map for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert [len(m.params) for m in maps].count(2) == 2, [(m.params, m.schedule) for m in maps]
    assert all(m.schedule == dtypes.ScheduleType.GPU_Device for m in maps), [(m.params, m.schedule) for m in maps]
    assert (sdfg.arrays["count"].shape, sdfg.arrays["count"].storage) == ((L,), dtypes.StorageType.GPU_Global)
    assert sdfg.arrays["flags"].shape == (N, L)


@pytest.mark.gpu
def test_a_count_between_maps_split_into_kernels_computes_what_the_kernel_did():
    W = np.random.default_rng(1).random((5, 7)) * 1.5
    W[2] = 0.5
    expected = {"W": W.copy(), "clip": np.zeros((7, 5), dtype=np.int32), "peak": np.zeros(1)}
    count_then_clip_sdfg()(**expected, L=5, N=7)
    sdfg = count_then_clip_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    got = {"W": W.copy(), "clip": np.zeros((7, 5), dtype=np.int32), "peak": np.zeros(1)}
    sdfg(**got, L=5, N=7)
    assert all(np.array_equal(got[name], expected[name]) for name in expected), got
    assert np.array_equal(expected["W"], np.where(W > 1.0, 0.5 * W, W)) and expected["peak"][0] == W.max()


def test_an_ordering_tasklet_bypassed_for_a_declined_fission_is_put_back():
    """Kernel fission bypasses InlineSDFG's empty ``*_order`` tasklets before MapFission decides; when it declines,
    the state must be as before: the tasklet and its edges back, no ordering edge of its own left."""
    sdfg = dace.SDFG("ordering_relay")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    a, b = state.add_access("A"), state.add_access("B")
    relay = state.add_tasklet("x_order", {}, {}, "")
    state.add_nedge(a, relay, dace.Memlet())
    state.add_nedge(relay, b, dace.Memlet())
    before = [(e.src, e.dst) for e in state.edges()]
    bypassed = OffloadToAccelerator.bypass_ordering_tasklets(state, [a, relay, b])
    assert relay not in state.nodes() and [(e.src, e.dst) for e in state.edges()] == [(a, b)]
    OffloadToAccelerator.restore_ordering_tasklets(state, bypassed)
    assert relay in state.nodes() and [(e.src, e.dst) for e in state.edges()] == before
    sdfg.validate()


@dace.program
def row_softmax(x: dace.float64[N, L], y: dace.float64[N, L]):
    shifted = np.exp(x - np.reshape(np.max(x, axis=-1), (N, 1)))
    y[:] = shifted / np.reshape(np.sum(shifted, axis=-1), (N, 1))


def test_row_reductions_between_wide_maps_keep_one_kernel():
    """Softmax's max and sum are expanded Reduce parts that fission cannot collapse; split, each stays a row kernel."""
    sdfg = row_softmax.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(ReduceExpansion)
    MultiExpansion.apply_to(sdfg, sdfg.node(0).nodes())
    SubgraphFusion.apply_to(sdfg, sdfg.node(0).nodes())
    sdfg.expand_library_nodes()
    sdfg.simplify()
    sdfg.apply_transformations_repeated(MapFusionVertical)
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    kernels = [
        node.map
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert [m.params for m in kernels] == [["__i0"]], [m.params for m in kernels]


if __name__ == "__main__":
    test_sibling_maps_in_a_kernel_become_kernels_over_both_axes()
    test_sibling_maps_split_into_kernels_compute_what_the_fused_map_did()
    test_a_count_between_maps_in_a_kernel_splits_it_into_kernels_over_both_axes()
    test_a_count_between_maps_split_into_kernels_computes_what_the_kernel_did()
    test_an_ordering_tasklet_bypassed_for_a_declined_fission_is_put_back()
    test_row_reductions_between_wide_maps_keep_one_kernel()
