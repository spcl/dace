# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU specialization fuses a chain of guarded per-element maps over one range into one map over it, so the
intermediates between them stay in the iteration."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.fuse_iteration_chains import FuseIterationChains
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.helpers.premises import nonnegative

N = dace.symbol("N", dtype=dace.int64, positive=True)
O = dace.symbol("O", dtype=dace.int64)


@dace.program
def guarded_shape_gather(xp: dace.float64[N], typ: dace.int32[3], grid: dace.float64[64], out: dace.float64[N]):
    x = (xp - 1.0) * 2.0
    sx_node = np.zeros((O + 1, N), dtype=np.float64)
    sx_cell = np.zeros((O + 1, N), dtype=np.float64)
    j_node = np.zeros(N, dtype=np.int64)
    j_cell = np.zeros(N, dtype=np.int64)
    if typ[0] == 1 or typ[1] == 1:
        idx = np.zeros(N, dtype=np.int64)
        if O == 1:
            j = x.astype(np.int64)
            xint = x - j
            sx_node[0, :] = 1.0 - xint
            sx_node[1, :] = xint
            idx[:] = j
        if O == 2:
            r = x + 0.5
            j2 = r.astype(np.int64)
            xint2 = x - j2
            sx_node[0, :] = 0.5 * (0.5 - xint2) * (0.5 - xint2)
            sx_node[1, :] = 0.75 - xint2 * xint2
            sx_node[2, :] = 0.5 * (0.5 + xint2) * (0.5 + xint2)
            idx[:] = j2 - 1
        j_node[:] = idx
    if typ[0] == 0 or typ[1] == 0:
        xm = x - 0.5
        idx2 = np.zeros(N, dtype=np.int64)
        if O == 1:
            j3 = xm.astype(np.int64)
            xint3 = xm - j3
            sx_cell[0, :] = 1.0 - xint3
            sx_cell[1, :] = xint3
            idx2[:] = j3
        if O == 2:
            r2 = xm + 0.5
            j4 = r2.astype(np.int64)
            xint4 = xm - j4
            sx_cell[0, :] = 0.5 * (0.5 - xint4) * (0.5 - xint4)
            sx_cell[1, :] = 0.75 - xint4 * xint4
            sx_cell[2, :] = 0.5 * (0.5 + xint4) * (0.5 + xint4)
            idx2[:] = j4 - 1
        j_cell[:] = idx2
    sx = np.where(typ[2] == 1, sx_node, sx_cell)
    jj = np.where(typ[2] == 1, j_node, j_cell)
    for p in dace.map[0:N]:
        acc = 0.0
        for t in range(O + 1):
            acc += sx[t, p] * grid[jj[p] + t]
        out[p] += acc


def reference(xp: np.ndarray, typ: np.ndarray, grid: np.ndarray, out: np.ndarray, order: int) -> None:
    for p, x in enumerate((xp - 1.0) * 2.0):
        xm = x if typ[2] == 1 else x - 0.5
        if order == 1:
            j = int(xm)
            xint = xm - j
            factors, base = [1.0 - xint, xint], j
        else:
            j = int(xm + 0.5)
            xint = xm - j
            factors, base = [0.5 * (0.5 - xint) ** 2, 0.75 - xint * xint, 0.5 * (0.5 + xint) ** 2], j - 1
        out[p] += sum(f * grid[base + t] for t, f in enumerate(factors))


def particle_sized_transients(sdfg: dace.SDFG) -> list[str]:
    return [
        name
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and any(symbolic.symlist(size).get("N") is not None for size in desc.shape)
    ]


# Reproducer: per-particle shape-factor tables materialized as (taps, N) arrays between guarded maps
# (warpx_field_gather, 0.14x numba at L, cache-z7-L)
def test_guarded_per_particle_maps_fuse_into_one_map():
    sdfg = guarded_shape_gather.to_sdfg(simplify=True)
    sdfg.set_symbol_scale("O", symbolic.Scale.SMALL)
    canonicalize(nonnegative(sdfg, ["N", "O"]), target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)

    top = [
        n
        for state in sdfg.nodes()
        if isinstance(state, SDFGState)
        for n in state.nodes()
        if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None
    ]
    assert len(top) == 1, f"the per-particle maps stayed apart: {[str(e.map) for e in top]}"
    assert not particle_sized_transients(sdfg), particle_sized_transients(sdfg)

    rng = np.random.default_rng(0)
    for order in (1, 2):
        for typ in ([1, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0]):
            n = 37
            xp = rng.uniform(5.0, 20.0, n)
            types = np.array(typ, dtype=np.int32)
            grid = rng.random(64)
            out = rng.random(n)
            expected = out.copy()
            reference(xp, types, grid, expected, order)
            sdfg(xp=xp, typ=types, grid=grid, out=out, N=n, O=order)
            assert np.allclose(out, expected), (order, typ)


def chain_with_an_ordering_edge() -> dace.SDFG:
    """``t[i] = 2 a[i]; out[i] = t[i] + 1`` over two states, the first ordering a read of ``a`` before ``t``."""
    sdfg = dace.SDFG("chain_with_an_ordering_edge")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    first.add_mapped_tasklet(
        "p", {"i": "0:N"}, {"x": dace.Memlet("a[i]")}, "y = 2.0 * x", {"y": dace.Memlet("t[i]")}, external_edges=True
    )
    (written,) = [n for n in first.data_nodes() if n.data == "t"]
    first.add_nedge(first.add_read("a"), written, dace.Memlet())
    second = sdfg.add_state_after(first)
    second.add_mapped_tasklet(
        "r", {"i": "0:N"}, {"x": dace.Memlet("t[i]")}, "y = x + 1.0", {"y": dace.Memlet("out[i]")}, external_edges=True
    )
    return sdfg


# Reproducer: an empty edge between access nodes read as a copy kept warpx_field_gather's chain apart
def test_an_ordering_edge_between_access_nodes_is_no_copy_and_the_chain_fuses():
    sdfg = chain_with_an_ordering_edge()
    sdfg.validate()
    assert FuseIterationChains().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    a, out = np.random.default_rng(0).random(9), np.zeros(9)
    sdfg(a=a, out=out, N=9)
    assert np.allclose(out, 2.0 * a + 1.0)


def chain_with_a_scalar_load(source: str) -> dace.SDFG:
    """``t[i] = 2 a[i]``, then ``out[i] = t[i] + s`` beside the load ``s = source[3]``."""
    sdfg = chain_with_an_ordering_edge()
    sdfg.add_scalar("s", dace.float64, transient=True)
    (second,) = [state for state in sdfg.states() if sdfg.out_degree(state) == 0]
    load = second.add_tasklet("load", {"x"}, {"y"}, "y = x")
    loaded = second.add_access("s")
    second.add_edge(second.add_read(source), None, load, "x", dace.Memlet(f"{source}[3]"))
    second.add_edge(load, "y", loaded, None, dace.Memlet("s[0]"))
    (tasklet,) = [n for n in second.nodes() if isinstance(n, nodes.Tasklet) and n.label == "r"]
    (entry,) = [n for n in second.nodes() if isinstance(n, nodes.MapEntry)]
    tasklet.add_in_connector("v")
    tasklet.code.as_string = "y = x + v"
    second.add_memlet_path(loaded, entry, tasklet, dst_conn="v", memlet=dace.Memlet("s[0]"))
    return sdfg


@pytest.mark.parametrize("source,fused", [("a", 1), ("t", None)])
def test_a_scalar_load_fuses_only_when_the_chain_never_writes_its_source(source: str, fused):
    sdfg = chain_with_a_scalar_load(source)
    sdfg.validate()
    assert FuseIterationChains().apply_pass(sdfg, {}) == fused
    sdfg.validate()
    a, out = np.random.default_rng(0).random(9), np.zeros(9)
    sdfg(a=a, out=out, N=9)
    assert np.allclose(out, 2.0 * a + (a[3] if source == "a" else 2.0 * a[3]))


if __name__ == "__main__":
    test_guarded_per_particle_maps_fuse_into_one_map()
    test_an_ordering_edge_between_access_nodes_is_no_copy_and_the_chain_fuses()
    test_a_scalar_load_fuses_only_when_the_chain_never_writes_its_source("a", 1)
    test_a_scalar_load_fuses_only_when_the_chain_never_writes_its_source("t", None)
