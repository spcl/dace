# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A host map around device-wide dots accumulates each row's result through its exit; on the device that accumulation
is a kernel, not a host read-modify-write of device memory (bdf_newton_krylov's weighted norm, unspecialized GPU)."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.libraries.blas import Dot
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from tests.helpers.premises import nonnegative

N = dace.symbol("N", dtype=dace.int64)


def row_dots_sdfg(names_destination: bool) -> dace.SDFG:
    """``s = 0; for i in map: s += 2 * dot(a[i], a[i])`` with a cuBLAS dot, so the map stays a host loop; the
    accumulating memlet names ``s`` or ``t``."""
    sdfg = dace.SDFG(f"host_map_accumulation_{int(names_destination)}")
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("d", dace.float64, transient=True)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_array("s", [1], dace.float64, transient=True)
    init = sdfg.add_state("init", is_start_block=True)
    init.add_mapped_tasklet("zero", {"z": "0:1"}, {}, "o = 0.0", {"o": dace.Memlet("s[z]")}, external_edges=True)
    state = sdfg.add_state_after(init, "rows")
    entry, exit_node = state.add_map("rows", {"i": "0:N"})
    dot = Dot("dot")
    dot.implementation = "cuBLAS"
    state.add_node(dot)
    a = state.add_read("a")
    state.add_memlet_path(a, entry, dot, dst_conn="_x", memlet=dace.Memlet("a[i, 0:N]"))
    state.add_memlet_path(a, entry, dot, dst_conn="_y", memlet=dace.Memlet("a[i, 0:N]"))
    d = state.add_access("d")
    state.add_edge(dot, "_result", d, None, dace.Memlet("d[0]"))
    twice = state.add_tasklet("twice", {"x"}, {"y"}, "y = 2.0 * x")
    state.add_edge(d, None, twice, "x", dace.Memlet("d[0]"))
    t = state.add_access("t")
    state.add_edge(twice, "y", t, None, dace.Memlet("t[0]"))
    accumulated = dace.Memlet("s[0]" if names_destination else "t[0] -> [0]", wcr="lambda x, y: x + y")
    state.add_memlet_path(t, exit_node, state.add_write("s"), memlet=accumulated)
    fin = sdfg.add_state_after(state, "fin")
    fin.add_nedge(fin.add_read("s"), fin.add_write("out"), dace.Memlet("s[0] -> [0]"))
    sdfg.validate()
    return sdfg


@dace.program
def weighted_norm(a: dace.float64[N, N], b: dace.float64[N, N], w: dace.float64[N, N], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        du = a[i, :] / w[i, :]
        dv = b[i, :] / w[i, :]
        s = s + du @ du + dv @ dv
    out[0] = np.sqrt(s)


@pytest.mark.parametrize("names_destination", [False, True])
def test_the_accumulation_out_of_a_host_map_runs_in_a_kernel(names_destination: bool):
    sdfg = row_dots_sdfg(names_destination)
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()
    state = next(s for s in sdfg.states() if s.label == "rows")
    exit_node = next(n for n in state.nodes() if isinstance(n, nodes.MapExit) and n.map.label == "rows")
    assert exit_node.map.schedule != dace.ScheduleType.GPU_Device
    accumulations = [e for e in state.in_edges(exit_node) if e.data.wcr is not None]
    assert accumulations
    # No access node hands the host exit its accumulation: a node inside a kernel performs it
    for edge in accumulations:
        writer = state.memlet_path(edge)[0].src
        assert isinstance(writer, nodes.Tasklet)
        assert state.entry_node(writer).map.schedule == dace.ScheduleType.GPU_Device


@pytest.mark.gpu
@pytest.mark.parametrize("names_destination", [False, True])
def test_the_accumulation_out_of_a_host_map_computes_what_numpy_computes(names_destination: bool):
    sdfg = row_dots_sdfg(names_destination)
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    n = 16
    a = np.random.default_rng(0).random((n, n))
    out = np.zeros(1)
    sdfg(a=a, out=out, N=n)
    assert np.allclose(out[0], 2.0 * np.sum(a * a), rtol=1e-12)


@pytest.mark.gpu
def test_an_unspecialized_weighted_norm_computes_what_numpy_computes():
    import cupy

    sdfg = weighted_norm.to_sdfg(simplify=True)
    sdfg.set_symbol_assumptions("N", frozenset({symbolic.Predicate.POSITIVE}))
    canonicalize(nonnegative(sdfg, ["N"]), target="gpu")
    offload_to_gpu(sdfg, specialize=False)
    finalize_for_target(sdfg, target="gpu", specialize=False)
    rng = np.random.default_rng(0)
    n = 16
    a, b = rng.random((n, n)), rng.random((n, n))
    w = rng.random((n, n)) + 1.0
    out = cupy.zeros(1)
    sdfg(a=cupy.asarray(a), b=cupy.asarray(b), w=cupy.asarray(w), out=out, N=n)
    assert np.allclose(out.get()[0], np.sqrt(np.sum((a / w) ** 2) + np.sum((b / w) ** 2)), rtol=1e-12)


if __name__ == "__main__":
    test_the_accumulation_out_of_a_host_map_runs_in_a_kernel(False)
    test_the_accumulation_out_of_a_host_map_runs_in_a_kernel(True)
    test_the_accumulation_out_of_a_host_map_computes_what_numpy_computes(False)
    test_the_accumulation_out_of_a_host_map_computes_what_numpy_computes(True)
    test_an_unspecialized_weighted_norm_computes_what_numpy_computes()
