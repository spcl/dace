# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kernel whose body holds maps side by side becomes one kernel per map, each over both axes.

ICON VT fuses ``z_ekinh`` (levels ``1:nlev``) and ``z_w_concorr_mc`` (levels ``nflatlev:nlev``) into one map over
``jc`` that holds both level maps and a tasklet. As one kernel over ``jc``, each thread looped over the levels.
"""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapFusionVertical, ReduceExpansion
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator
from dace.transformation.passes.offloading.split_kernels import bypass_ordering_tasklets, restore_ordering_tasklets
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
    bypassed = bypass_ordering_tasklets(state, [a, relay, b])
    assert relay not in state.nodes() and [(e.src, e.dst) for e in state.edges()] == [(a, b)]
    restore_ordering_tasklets(state, bypassed)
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


def level_outputs_sdfg() -> dace.SDFG:
    """``Z[i, k, j] = 2 A[i, k, j]`` and ``Y[i, k, j] = A[i, k, j] + 1`` in two maps over ``(i, j)`` under one map over
    the level ``k``, each writing its output through an access node inside its map and one beside it."""
    sdfg = dace.SDFG("level_outputs")
    for name in ("A", "Z", "Y"):
        sdfg.add_array(name, [N, L, F], dace.float64)
    state = sdfg.add_state("compute")
    levels, levels_exit = state.add_map("levels", {"k": "0:L"})
    a = state.add_read("A")
    for name, code in (("Z", "y = 2.0 * x"), ("Y", "y = x + 1.0")):
        entry, exit_ = state.add_map(f"cells_{name}", {"i": "0:N", "j": "0:F"})
        tasklet = state.add_tasklet(f"t_{name}", {"x"}, {"y"}, code)
        state.add_memlet_path(a, levels, entry, tasklet, dst_conn="x", memlet=dace.Memlet("A[i, k, j]"))
        inside, beside = state.add_access(name), state.add_access(name)
        state.add_edge(tasklet, "y", inside, None, dace.Memlet(f"{name}[i, k, j]"))
        state.add_memlet_path(inside, exit_, beside, memlet=dace.Memlet(f"{name}[i, k, j]"))
        state.add_memlet_path(beside, levels_exit, state.add_write(name), memlet=dace.Memlet(f"{name}[0:N, k, 0:F]"))
    sdfg.validate()
    return sdfg


# Reproducer: ICON VT's doall196 and doall209 kept the level map as the only kernel, both cell maps Sequential per thread
def test_level_kernel_with_two_output_maps_becomes_two_kernels_over_all_axes():
    sdfg = level_outputs_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    maps = [node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert sorted(len(m.params) for m in maps) == [3, 3], [(m.params, m.schedule) for m in maps]
    assert all(m.schedule == dtypes.ScheduleType.GPU_Device for m in maps), [(m.params, m.schedule) for m in maps]


@pytest.mark.gpu
def test_level_kernel_split_into_kernels_computes_what_the_kernel_did():
    A = np.random.default_rng(2).random((3, 4, 5))
    sdfg = level_outputs_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    Z, Y = np.zeros_like(A), np.zeros_like(A)
    sdfg(A=A, Z=Z, Y=Y, N=3, L=4, F=5)
    assert np.allclose(Z, 2.0 * A) and np.allclose(Y, A + 1.0)


def guarded_block_max_sdfg() -> dace.SDFG:
    """Per block ``b``: when ``L > 2``, ``V[b] = 2 W[b]`` and ``M[b] = max(V[b])`` seeded with ``-inf``, all in one
    nested SDFG under the map over ``b``, the guard testing only symbols the map does not vary."""
    body = dace.SDFG("block_body")
    body.add_symbol("b", dace.int64)
    body.add_array("W", [N, L, F], dace.float64)
    body.add_array("V", [N, L, F], dace.float64)
    body.add_array("M", [N], dace.float64)
    guard = ConditionalBlock("guard")
    body.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion("taken", sdfg=body)
    guard.add_branch(CodeBlock("L > 2"), branch)
    state = branch.add_state("compute", is_start_block=True)
    init = state.add_tasklet("init", {}, {"m"}, "m = -1.7976931348623157e308")
    seeded = state.add_access("M")
    state.add_edge(init, "m", seeded, None, dace.Memlet("M[b]"))
    entry, exit_ = state.add_map("cells", {"k": "0:L", "j": "0:F"})
    state.add_nedge(seeded, entry, dace.Memlet())
    tasklet = state.add_tasklet("t", {"w"}, {"v", "m"}, "v = 2.0 * w\nm = v")
    state.add_memlet_path(state.add_read("W"), entry, tasklet, dst_conn="w", memlet=dace.Memlet("W[b, k, j]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("V"), src_conn="v", memlet=dace.Memlet("V[b, k, j]"))
    state.add_memlet_path(
        tasklet, exit_, state.add_write("M"), src_conn="m", memlet=dace.Memlet("M[b]", wcr="lambda x, y: max(x, y)")
    )
    sdfg = dace.SDFG("guarded_block_max")
    sdfg.add_array("W", [N, L, F], dace.float64)
    sdfg.add_array("V", [N, L, F], dace.float64)
    sdfg.add_array("M", [N], dace.float64)
    outer = sdfg.add_state("blocks")
    blocks, blocks_exit = outer.add_map("blocks", {"b": "0:N"})
    nested = outer.add_nested_sdfg(body, {"W": None}, {"V": None, "M": None}, {"N": N, "L": L, "F": F, "b": "b"})
    outer.add_memlet_path(outer.add_read("W"), blocks, nested, dst_conn="W", memlet=dace.Memlet("W[b, 0:L, 0:F]"))
    for name, subset in (("V", "V[b, 0:L, 0:F]"), ("M", "M[b]")):
        outer.add_memlet_path(nested, blocks_exit, outer.add_write(name), src_conn=name, memlet=dace.Memlet(subset))
    sdfg.validate()
    return sdfg


# Reproducer: ICON VT's doall73 (3.3 s on GH200) ran its level map Sequential on nblks_c threads under a guard on nlev
def test_guarded_block_max_becomes_an_init_kernel_and_a_kernel_over_all_axes():
    sdfg = guarded_block_max_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    maps = [node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert sorted(len(m.params) for m in maps) == [1, 3], [(m.params, m.schedule) for m in maps]
    assert all(m.schedule == dtypes.ScheduleType.GPU_Device for m in maps), [(m.params, m.schedule) for m in maps]


@pytest.mark.gpu
@pytest.mark.parametrize("levels", [4, 2])
def test_guarded_block_max_split_into_kernels_computes_what_the_kernel_did(levels: int):
    W = np.random.default_rng(3).random((3, levels, 5)) - 0.5
    sdfg = guarded_block_max_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    V, M = np.full_like(W, 7.0), np.full(3, 7.0)
    sdfg(W=W, V=V, M=M, N=3, L=levels, F=5)
    if levels > 2:
        assert np.allclose(V, 2.0 * W) and np.allclose(M, (2.0 * W).max(axis=(1, 2)))
    else:
        assert np.all(V == 7.0) and np.all(M == 7.0)


def reversed_row_then_scan_sdfg() -> dace.SDFG:
    """max_filter's row pass: a map over the window reverses a row into ``window``, then one tasklet scans it."""
    sdfg = dace.SDFG("reversed_row_then_scan")
    sdfg.add_array("A", [N, L], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("window", [L], dace.float64)
    sdfg.add_scalar("head", dace.float64, transient=True)
    state = sdfg.add_state("compute")
    rows, rows_exit = state.add_map("rows", {"i": "0:N"})
    entry, exit_ = state.add_map("reverse", {"k": "0:L"})
    reverse = state.add_tasklet("reverse", {"x"}, {"y"}, "y = x")
    seed = state.add_tasklet("seed", {"x"}, {"y"}, "y = x")
    scan = state.add_tasklet("scan", {"x", "s"}, {"y"}, "y = x[0] + s")
    state.add_memlet_path(state.add_read("A"), rows, seed, dst_conn="x", memlet=dace.Memlet("A[i, 0]"))
    head = state.add_access("head")
    state.add_edge(seed, "y", head, None, dace.Memlet("head[0]"))
    state.add_edge(head, None, scan, "s", dace.Memlet("head[0]"))
    window = state.add_access("window")
    state.add_memlet_path(
        state.add_read("A"), rows, entry, reverse, dst_conn="x", memlet=dace.Memlet("A[i, L - 1 - k]")
    )
    state.add_memlet_path(reverse, exit_, window, src_conn="y", memlet=dace.Memlet("window[k]"))
    state.add_edge(window, None, scan, "x", dace.Memlet("window[0:L]"))
    state.add_memlet_path(scan, rows_exit, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    sdfg.validate()
    return sdfg


def test_a_map_that_fills_an_array_for_the_rest_of_its_kernel_becomes_a_kernel():
    """The window buffer is global memory per row either way; one kernel over rows walked the window on each thread.
    What reads it stays together: one kernel over rows."""
    sdfg = reversed_row_then_scan_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    kernels = [
        node.map
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert sorted(len(m.params) for m in kernels) == [1, 2], [m.params for m in kernels]


def filled_then_scanned_sdfg() -> dace.SDFG:
    """A column kernel whose level map fills the buffer ``b`` and whose nested loop scans it into ``s``."""
    sdfg = dace.SDFG("filled_then_scanned")
    for name in ("x", "s"):
        sdfg.add_array(name, [L, N], dace.float64)
    sdfg.add_array("b", [L], dace.float64, transient=True)

    body = dace.SDFG("scan")
    body.add_array("b", [L], dace.float64)
    body.add_array("s", [L, N], dace.float64)
    body.add_symbol("i", dace.int64)
    loop = LoopRegion("levels", "k < L", "k", "k = 1", "k = k + 1")
    body.add_node(loop, is_start_block=True)
    step = loop.add_state("step", is_start_block=True)
    add = step.add_tasklet("add", {"a", "c"}, {"y"}, "y = a + c")
    step.add_edge(step.add_read("s"), None, add, "a", dace.Memlet("s[k - 1, i]"))
    step.add_edge(step.add_read("b"), None, add, "c", dace.Memlet("b[k]"))
    step.add_edge(add, "y", step.add_write("s"), None, dace.Memlet("s[k, i]"))

    state = sdfg.add_state("columns")
    outer_entry, outer_exit = state.add_map("columns", {"i": "0:N"})
    entry, exit_ = state.add_map("fill", {"j": "0:L"})
    square = state.add_tasklet("square", {"a"}, {"y"}, "y = a * a")
    filled = state.add_access("b")
    scan = state.add_nested_sdfg(body, {"b", "s"}, {"s"}, {"i": "i", "L": "L", "N": "N"})
    state.add_memlet_path(state.add_read("x"), outer_entry, entry, square, dst_conn="a", memlet=dace.Memlet("x[j, i]"))
    state.add_memlet_path(square, exit_, filled, src_conn="y", memlet=dace.Memlet("b[j]"))
    state.add_edge(filled, None, scan, "b", dace.Memlet("b[0:L]"))
    state.add_memlet_path(state.add_read("s"), outer_entry, scan, dst_conn="s", memlet=dace.Memlet("s[0:L, i]"))
    state.add_memlet_path(scan, outer_exit, state.add_write("s"), src_conn="s", memlet=dace.Memlet("s[0:L, i]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): fission widened a per-column buffer a loop walks, so each thread read it with the column
# count as stride, in four kernels for one (fuse_physics_into_scan, 2.34 times dace-extended 1.1.10 on an RTX 3090)
def test_a_map_filling_an_array_a_loop_walks_stays_in_its_kernel():
    sdfg = filled_then_scanned_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    kernels = [
        node.map
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert [m.params for m in kernels] == [["i"]], [m.params for m in kernels]


# Reproducer (never remove): splitting a kernel also collapsed the kernels beside it that happen to name their parameter
# alike, split_kernels.fission_kernels_over_maps (4c93428a96)
def test_splitting_a_kernel_leaves_the_kernels_beside_it_alone():
    def offloaded(param: str) -> list[int]:
        sdfg = sibling_maps_sdfg()
        sdfg.add_array("E", [N, L], dace.float64)
        state = next(sdfg.states())
        entry, exit_ = state.add_map("beside", {param: "0:N"})
        inner, inner_exit = state.add_map("in_order", {"k": "0:L"})
        one = state.add_tasklet("one", {}, {"y"}, "y = 1.0")
        state.add_nedge(entry, inner, dace.Memlet())
        state.add_nedge(inner, one, dace.Memlet())
        state.add_memlet_path(
            one, inner_exit, exit_, state.add_write("E"), src_conn="y", memlet=dace.Memlet(f"E[{param}, k]")
        )
        sdfg.validate()
        OffloadToAccelerator().apply_pass(sdfg, {})
        return sorted(len(n.map.params) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))

    # ``j`` is the parameter of the kernel that is split
    assert offloaded("j") == offloaded("other")


if __name__ == "__main__":
    test_splitting_a_kernel_leaves_the_kernels_beside_it_alone()
    test_sibling_maps_in_a_kernel_become_kernels_over_both_axes()
    test_sibling_maps_split_into_kernels_compute_what_the_fused_map_did()
    test_a_count_between_maps_in_a_kernel_splits_it_into_kernels_over_both_axes()
    test_a_count_between_maps_split_into_kernels_computes_what_the_kernel_did()
    test_an_ordering_tasklet_bypassed_for_a_declined_fission_is_put_back()
    test_row_reductions_between_wide_maps_keep_one_kernel()
    test_level_kernel_with_two_output_maps_becomes_two_kernels_over_all_axes()
    test_level_kernel_split_into_kernels_computes_what_the_kernel_did()
    test_guarded_block_max_becomes_an_init_kernel_and_a_kernel_over_all_axes()
    test_guarded_block_max_split_into_kernels_computes_what_the_kernel_did(4)
    test_guarded_block_max_split_into_kernels_computes_what_the_kernel_did(2)
    test_a_map_that_fills_an_array_for_the_rest_of_its_kernel_becomes_a_kernel()
    test_a_map_filling_an_array_a_loop_walks_stays_in_its_kernel()
