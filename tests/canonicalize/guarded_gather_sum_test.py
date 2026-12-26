# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON velocity tendencies' ``z_w_concorr_mc``: a sum over the three edges of a cell, gathered through index arrays under
``istep == 1``, is one fill and one kernel on the GPU, with no array between them."""

import numpy as np
import pytest

import dace
from dace import data
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.guards import move_equal_map_guards
from dace.transformation.passes.canonicalize.pipeline import RECOMPOSE, canonicalize, stage_labels
from dace.transformation.passes.finalize.finalize import offload_to_gpu

B, E, L, Q = (dace.symbol(name, dtype=dace.int64, positive=True) for name in ("B", "E", "L", "Q"))
istep = dace.symbol("istep", dtype=dace.int64)


@dace.program
def guarded_gather_sum(
    values: dace.float64[E, L, Q],
    blk: dace.int64[3, B, Q],
    idx: dace.int64[3, B, Q],
    weight: dace.float64[B, 3, Q],
    out: dace.float64[B, L, Q],
):
    """The nest as the recompose stage gets it: each map holds the guard."""
    for i0, jk, i1 in dace.map[0:B, 0:L, 0:Q]:
        if istep == 1:
            out[i0, jk, i1] = 0.0
    for jk in dace.map[1:L]:
        acc = np.empty((B, Q), np.float64)
        for i0, i1 in dace.map[0:B, 0:Q]:
            if istep == 1:
                acc[i0, i1] = 0.0
        for n in dace.map[0:3]:
            gathered = np.empty((B, Q), np.float64)
            for i0, i1 in dace.map[0:B, 0:Q]:
                if istep == 1:
                    gathered[i0, i1] = values[blk[n, i0, i1], jk, idx[n, i0, i1]]
            for i0, i1 in dace.map[0:B, 0:Q]:
                if istep == 1:
                    acc[i0, i1] += weight[i0, n, i1] * gathered[i0, i1]
        if istep == 1:
            out[:, jk, :] = acc


def recomposed(name: str) -> dace.SDFG:
    sdfg = guarded_gather_sum.to_sdfg(simplify=True)
    sdfg.name = name
    labels = stage_labels("gpu")
    return canonicalize(sdfg, target="gpu", stages=labels[labels.index(RECOMPOSE) :])


def check_values(sdfg: dace.SDFG, step: int, place=np.asarray, fetch=np.asarray) -> None:
    rng = np.random.default_rng(20261224)
    b, e, levels, q = 3, 4, 9, 70
    values, weight = rng.random((e, levels, q)), rng.random((b, 3, q))
    blk, idx = rng.integers(0, e, (3, b, q)), rng.integers(0, q, (3, b, q))
    out = np.full((b, levels, q), 7.0)
    expected = out.copy()
    if step == 1:
        expected[:] = 0
        for level in range(1, levels):
            expected[:, level] = sum(weight[:, n] * values[blk[n], level, idx[n]] for n in range(3))
    values, blk, idx, weight, out = (place(array) for array in (values, blk, idx, weight, out))
    sdfg(values=values, blk=blk, idx=idx, weight=weight, out=out, B=b, E=e, L=levels, Q=q, istep=step)
    np.testing.assert_allclose(fetch(out), expected, rtol=1e-13)


def test_a_guarded_gather_sum_is_one_fill_and_one_kernel():
    """Reproducer (12-24): the sum was four kernels per level under a host loop, with the arrays ``acc`` and
    ``gathered`` between them."""
    sdfg = recomposed("guarded_gather_sum_structure")
    offload_to_gpu(sdfg, validate=True)
    maps = [node.map for node, unused in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert sum(m.schedule == dace.ScheduleType.GPU_Device for m in maps) == 2
    assert not [region for region in sdfg.all_control_flow_regions(recursive=True) if isinstance(region, LoopRegion)]
    device_copies = {f"{name}_gpu" for name in ("values", "blk", "idx", "weight", "out")}
    buffers = [
        name
        for unused, name, desc in sdfg.arrays_recursive()
        if desc.transient and isinstance(desc, data.Array) and desc.total_size != 1 and name not in device_copies
    ]
    assert buffers == []


@pytest.mark.parametrize("step", [1, 2])
def test_the_whole_pipeline_takes_guards_in_every_element(step: int):
    """Reproducer (12-25): the arm without the guard kept the map that fills ``gathered``, read by the guard alone. Its
    exit had no edge, and the next validation failed."""
    sdfg = guarded_gather_sum.to_sdfg(simplify=True)
    sdfg.name = f"guarded_gather_sum_whole_{step}"
    canonicalize(sdfg, target="cpu", validate=True)
    check_values(sdfg, step)


def guarded_store() -> dace.SDFG:
    """``if flag == 1: o[j, i] = a[0]``"""
    body = dace.SDFG("guarded_store")
    for name in ("flag", "i", "j"):
        body.add_symbol(name, dace.int64)
    body.add_array("a", [1], dace.float64)
    body.add_array("o", [4, 5], dace.float64)
    guard, arm = ConditionalBlock("guard"), ControlFlowRegion("arm")
    body.add_node(guard, is_start_block=True)
    guard.add_branch(CodeBlock("flag == 1"), arm)
    state = arm.add_state("store", is_start_block=True)
    store = state.add_tasklet("store", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("a"), None, store, "x", dace.Memlet("a[0]"))
    state.add_edge(store, "y", state.add_write("o"), None, dace.Memlet("o[j, i]"))
    return body


def row_of_guarded_and_free_map(order: str) -> dace.SDFG:
    """Per row, ``if flag == 1: o[j, i] = 2 * a[j, i]`` in one map and ``w[j, i] = a[j, i] + 1`` in another, with an
    ordering edge from the first to the second (``after``), the other way (``before``) or none."""
    sdfg = dace.SDFG(f"guarded_and_free_map_{order}")
    sdfg.add_symbol("flag", dace.int64)
    for name in ("a", "o", "w"):
        sdfg.add_array(name, [4, 5], dace.float64)
    sdfg.add_transient("buffer", [1], dace.float64)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", {"j": "0:4"})
    guarded, guarded_exit = state.add_map("guarded", {"i": "0:5"})
    free, free_exit = state.add_map("free", {"i": "0:5"})
    scale = state.add_tasklet("scale", {"x"}, {"y"}, "y = 2.0 * x")
    increment = state.add_tasklet("increment", {"x"}, {"y"}, "y = x + 1.0")
    nest = state.add_nested_sdfg(guarded_store(), {"a"}, {"o"}, {name: name for name in ("flag", "i", "j")})
    read, buffer = state.add_read("a"), state.add_access("buffer")
    state.add_memlet_path(read, rows, guarded, scale, dst_conn="x", memlet=dace.Memlet("a[j, i]"))
    state.add_edge(scale, "y", buffer, None, dace.Memlet("buffer[0]"))
    state.add_edge(buffer, None, nest, "a", dace.Memlet("buffer[0]"))
    whole = dace.Memlet("o[0:4, 0:5]")
    state.add_memlet_path(nest, guarded_exit, rows_exit, state.add_write("o"), src_conn="o", memlet=whole)
    state.add_memlet_path(read, rows, free, increment, dst_conn="x", memlet=dace.Memlet("a[j, i]"))
    written = dace.Memlet("w[j, i]")
    state.add_memlet_path(increment, free_exit, rows_exit, state.add_write("w"), src_conn="y", memlet=written)
    if order != "none":
        state.add_nedge(*((guarded_exit, free) if order == "after" else (free_exit, guarded)), dace.Memlet())
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("order", ["none", "after", "before"])
def test_a_map_the_guard_leaves_empty_goes_from_the_arm_without_it(order: str):
    """Reproducer (cloudsc on the GPU): beside a map with other work, the arm without the guard kept the entry and the
    exit of a map that held only guarded work, and memlet propagation failed on the exit."""
    sdfg = row_of_guarded_and_free_map(order)
    (state,) = sdfg.states()
    rows = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == "rows")
    move_equal_map_guards(state, rows, [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)])
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()

    a = np.random.default_rng(0).random((4, 5))
    for flag in (0, 1):
        o, w = np.zeros((4, 5)), np.zeros((4, 5))
        sdfg(a=a, o=o, w=w, flag=flag)
        np.testing.assert_allclose(o, 2.0 * a * flag)
        np.testing.assert_allclose(w, a + 1.0)


def test_the_arm_without_the_guard_owns_a_transient_a_copy_fills():
    """Reproducer (cloudsc): in a loop, whether the arm may own a transient is asked of its writes, and one is a copy
    between access nodes, whose descriptors the arm could not look up before it had its SDFG."""
    sdfg = dace.SDFG("guard_beside_a_copied_row")
    sdfg.add_symbol("flag", dace.int64)
    for name in ("a", "o", "w"):
        sdfg.add_array(name, [4, 5], dace.float64)
    sdfg.add_transient("row", [5], dace.float64)
    sdfg.add_transient("buffer", [1], dace.float64)
    loop = LoopRegion("rows", "j < 4", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    row = state.add_access("row")
    state.add_edge(state.add_read("a"), None, row, None, dace.Memlet("a[j, 0:5] -> [0:5]"))
    entry, exit_ = state.add_map("cells", {"i": "0:5"})
    nest = state.add_nested_sdfg(guarded_store(), {"a"}, {"o"}, {name: name for name in ("flag", "i", "j")})
    increment = state.add_tasklet("increment", {"x"}, {"y"}, "y = x + 1.0")
    take, buffer = state.add_tasklet("take", {"x"}, {"y"}, "y = x"), state.add_access("buffer")
    state.add_memlet_path(row, entry, take, dst_conn="x", memlet=dace.Memlet("row[i]"))
    state.add_edge(take, "y", buffer, None, dace.Memlet("buffer[0]"))
    state.add_edge(buffer, None, nest, "a", dace.Memlet("buffer[0]"))
    state.add_memlet_path(row, entry, increment, dst_conn="x", memlet=dace.Memlet("row[i]"))
    whole = dace.Memlet("o[0:4, 0:5]")
    state.add_memlet_path(nest, exit_, state.add_write("o"), src_conn="o", memlet=whole)
    state.add_memlet_path(increment, exit_, state.add_write("w"), src_conn="y", memlet=dace.Memlet("w[j, i]"))
    sdfg.validate()

    move_equal_map_guards(state, entry, [nest])
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    a = np.random.default_rng(0).random((4, 5))
    for flag in (0, 1):
        o, w = np.zeros((4, 5)), np.zeros((4, 5))
        sdfg(a=a, o=o, w=w, flag=flag)
        np.testing.assert_array_equal(o, a * flag)
        np.testing.assert_array_equal(w, a + 1.0)


@pytest.mark.gpu
@pytest.mark.parametrize("step", [1, 2])
def test_a_guarded_gather_sum_computes_what_numpy_does(step: int):
    import cupy as cp

    sdfg = recomposed(f"guarded_gather_sum_values_{step}")
    offload_to_gpu(sdfg, validate=True)
    # The arguments of an offloaded program live on the device
    check_values(sdfg, step, cp.asarray, cp.asnumpy)
