# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :class:`ContiguousAxisToThreads` epilogue forwarding (zero-fill sibling + owned WCR)
and non-unit-stride SMALL axes on the inner map."""

import json

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import ContiguousAxisToThreads

B = dace.symbol("B", dtype=dace.int64, positive=True)
K = dace.symbol("K", dtype=dace.int64, positive=True)
L = dace.symbol("L", dtype=dace.int64, positive=True)


def gather_reduce_epilogue_sdfg(name: str, small_b: bool = False, shared_l_target: bool = False) -> dace.SDFG:
    """Outer ``GPU_Device`` map ``jk=0:K`` wrapping inner ``Sequential`` map ``(b, l)=(0:B, 0:L)`` that
    zero-fills ``out[b, jk, l]`` (exiting to a sibling sink ``AccessNode``) and accumulates over ``n=0:4`` with WCR
    (exiting through a pass-through ``AccessNode`` to ``outer_exit``)."""
    sdfg = dace.SDFG(name)
    for sym in ("B", "K", "L"):
        sdfg.add_symbol(sym, dace.int64)
    sdfg.add_array("a", [B, 4, K, L], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [B, K, L], dace.float64, storage=dtypes.StorageType.GPU_Global)
    if small_b:
        sdfg.set_symbol_scale("B", dace.symbolic.Scale.SMALL)

    state = sdfg.add_state("main")
    oe, ox = state.add_map("outer", dict(jk="0:K"), schedule=dtypes.ScheduleType.GPU_Device)
    ie, ix = state.add_map("inner", dict(b="0:B", l="0:L"), schedule=dtypes.ScheduleType.Sequential)
    re, rx = state.add_map("nbr", dict(n="0:4"), schedule=dtypes.ScheduleType.Sequential)

    a_in = state.add_read("a")
    out_zero_sink = state.add_access("out")
    out_wcr_fwd = state.add_access("out")
    out_final = state.add_write("out")

    zero = state.add_tasklet("zero", {}, {"z": None}, "z = 0.0")
    acc = state.add_tasklet("acc", {"x": None}, {"y": None}, "y = x")

    target_idx = "b, jk, 0" if shared_l_target else "b, jk, l"
    wcr_str = "lambda p, q: p + q"

    # Control edge from inner entry to zero tasklet; zero writes through inner exit to sibling sink AccessNode
    state.add_nedge(ie, zero, dace.Memlet())
    state.add_memlet_path(zero, ix, out_zero_sink, src_conn="z", memlet=dace.Memlet("out[b, jk, l]"))

    # Gather/accumulate inside nbr map, exiting through inner_exit -> out_wcr_fwd -> outer_exit -> out_final
    state.add_memlet_path(a_in, oe, ie, re, acc, dst_conn="x", memlet=dace.Memlet("a[b, n, jk, l]"))
    state.add_memlet_path(acc, rx, ix, out_wcr_fwd, src_conn="y", memlet=dace.Memlet(f"out[{target_idx}]", wcr=wcr_str))
    state.add_memlet_path(out_wcr_fwd, ox, out_final, memlet=dace.Memlet("out[0:B, jk, 0:L]"))

    sdfg.validate()
    return sdfg


def test_epilogue_zero_fill_and_wcr_access_nodes_collapse_to_nonatomic_3d_kernel():
    """Outer GPU map + inner Sequential map with sibling zero-fill sink and pass-through WCR AccessNode collapses
    into one 3D GPU_Device kernel with ``wcr_nonatomic = True`` on all WCR edges."""
    sdfg = gather_reduce_epilogue_sdfg("epilogue_3d")
    assert ContiguousAxisToThreads().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    state = next(iter(sdfg.states()))
    scope = state.scope_dict()
    top_maps = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and scope[n] is None]
    assert len(top_maps) == 1
    kernel = top_maps[0]
    assert kernel.map.schedule == dtypes.ScheduleType.GPU_Device
    assert kernel.map.params == ["b", "jk", "l"], "the order of out[b, jk, l] in memory"

    wcr_edges = [e for e in state.edges() if e.data.wcr is not None]
    assert wcr_edges, "expected WCR edges from inner reduction"
    assert all(e.data.wcr_nonatomic for e in wcr_edges), "all owned WCR edges must be marked non-atomic"


def test_small_non_unit_stride_inner_axis_collapses_and_isolates_small_axis():
    """When an inner map has a SMALL outer axis (``B``) above a non-SMALL unit-stride axis (``L``),
    ``ContiguousAxisToThreads`` still collapses ``jk`` and ``l`` into the GPU grid and leaves ``b`` as an inner
    Sequential loop, with ``wcr_nonatomic = True``."""
    sdfg = gather_reduce_epilogue_sdfg("epilogue_small_b", small_b=True)
    assert ContiguousAxisToThreads().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    state = next(iter(sdfg.states()))
    scope = state.scope_dict()
    top_maps = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and scope[n] is None]
    assert len(top_maps) == 1
    kernel = top_maps[0]
    assert kernel.map.schedule == dtypes.ScheduleType.GPU_Device
    assert kernel.map.params == ["jk", "l"]

    direct_inner_maps = [n for n in state.scope_children()[kernel] if isinstance(n, nodes.MapEntry)]
    assert len(direct_inner_maps) == 1
    assert direct_inner_maps[0].map.params == ["b"]
    assert direct_inner_maps[0].map.schedule == dtypes.ScheduleType.Sequential

    wcr_edges = [e for e in state.edges() if e.data.wcr is not None]
    assert wcr_edges, "expected WCR edges from inner reduction"
    assert all(e.data.wcr_nonatomic for e in wcr_edges), "all owned WCR edges must be marked non-atomic"


def test_epilogue_wcr_not_owned_by_iteration_is_refused():
    """When inner lanes collide on the WCR destination (``out[b, jk, 0]`` across ``l``), the pass refuses."""
    sdfg = gather_reduce_epilogue_sdfg("epilogue_collision", shared_l_target=True)
    before = json.dumps(sdfg.to_json(), sort_keys=True)
    assert ContiguousAxisToThreads().apply_pass(sdfg, {}) is None
    assert json.dumps(sdfg.to_json(), sort_keys=True) == before


def test_two_sums_that_meet_across_iterations_are_refused():
    """``A[i, j] += b`` beside ``A[i, j + 1] += b``: each names its own element per iteration, and thread ``j`` still
    updates the element of thread ``j + 1``, so neither update may lose its atomic."""
    sdfg = dace.SDFG("epilogue_overlap")
    for sym in ("K", "L"):
        sdfg.add_symbol(sym, dace.int64)
    sdfg.add_array("A", [K, L + 1], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [K, L], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("main")
    oe, ox = state.add_map("outer", dict(i="0:K"), schedule=dtypes.ScheduleType.GPU_Device)
    ie, ix = state.add_map("inner", dict(j="0:L"), schedule=dtypes.ScheduleType.Sequential)
    both = state.add_tasklet("both", {"b": None}, {"x": None, "y": None}, "x = b\ny = b")
    state.add_memlet_path(state.add_read("B"), oe, ie, both, dst_conn="b", memlet=dace.Memlet("B[i, j]"))
    forwarded = state.add_access("A")
    wcr = "lambda p, q: p + q"
    for conn, index in (("x", "j"), ("y", "j + 1")):
        ix.add_in_connector("IN_" + conn)
        ix.add_out_connector("OUT_" + conn)
        state.add_edge(both, conn, ix, "IN_" + conn, dace.Memlet(f"A[i, {index}]", wcr=wcr))
        state.add_edge(ix, "OUT_" + conn, forwarded, None, dace.Memlet("A[i, 0:L + 1]", wcr=wcr))
    state.add_memlet_path(forwarded, ox, state.add_write("A"), memlet=dace.Memlet("A[i, 0:L + 1]"))
    sdfg.validate()
    ContiguousAxisToThreads().apply_pass(sdfg, {})
    assert not any(e.data.wcr_nonatomic for e in state.edges() if e.data.wcr is not None)


if __name__ == "__main__":
    test_epilogue_zero_fill_and_wcr_access_nodes_collapse_to_nonatomic_3d_kernel()
    test_small_non_unit_stride_inner_axis_collapses_and_isolates_small_axis()
    test_epilogue_wcr_not_owned_by_iteration_is_refused()
    test_two_sums_that_meet_across_iterations_are_refused()
