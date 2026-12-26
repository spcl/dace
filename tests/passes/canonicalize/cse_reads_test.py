# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tasklets reading one element in one map iteration share one read, unless a write may land between the reads."""

import numpy as np

import dace
from dace import data
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.common_subexpressions import EliminateCommonSubexpressions
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu

N = dace.symbol("N")
M = dace.symbol("M")


def duplicate_reads(sdfg: dace.SDFG) -> int:
    """Array element reads beyond the first that tasklets take through one connector of one node."""
    extra = 0
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for node in state.nodes():
                seen: set[tuple[str | None, str, str]] = set()
                for edge in state.out_edges(node):
                    if not isinstance(edge.dst, nodes.Tasklet) or edge.data.is_empty():
                        continue
                    if not isinstance(nested.arrays[edge.data.data], data.Array):
                        continue
                    key = (edge.src_conn, edge.data.data, str(edge.data.subset))
                    extra += key in seen
                    seen.add(key)
    return extra


@dace.program
def tidy(zl: dace.float64[N, M], zi: dace.float64[N, M], zv: dace.float64[N, M], pq: dace.float64[N, M]):
    flag = (zl + zi < 0.5) | (pq < 0.5)
    pq[:, :] = pq + np.where(flag, zl * 0.02, 0.0)
    zv[:, :] = zv + np.where(flag, zl, 0.0)
    zl[:, :] = np.where(flag, 0.0, zl)
    zv[:, :] = zv + np.where(flag, zi, 0.0)
    zi[:, :] = np.where(flag, 0.0, zi)
    pq[:, :] = np.where(flag, 0.0, pq)


@dace.program
def heat(T: dace.float64[N, M], P: dace.float64[N, M], out: dace.float64[N, M]):
    out[1:-1, 1:-1] = (
        T[1:-1, 1:-1]
        + 0.1 * (T[2:, 1:-1] + T[:-2, 1:-1] - 2.0 * T[1:-1, 1:-1])
        + 0.2 * (T[1:-1, 2:] + T[1:-1, :-2] - 2.0 * T[1:-1, 1:-1])
        + 0.3 * (P[1:-1, 1:-1] - T[1:-1, 1:-1])
    )


@dace.program
def evaporate(t: dace.float64[N, M], q: dace.float64[N, M], out: dace.float64[N, M]):
    warm = t > 0.5
    out[:, :] = np.where(warm, t * q + t, t - q) + np.where(t * t > q, t / (q + 1.0), 0.0)


def canonical(program, target: str = "cpu") -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target=target, validate=True)
    return sdfg


def test_fused_element_rewrites_read_each_element_once():
    # Reproducer: cloudsc_tidy read zqx_l and zqx_i four times each per element after fusion
    rng = np.random.default_rng(0)
    zl, zi, zv, pq = (rng.random((5, 7)) for i in range(4))
    expected = [a.copy() for a in (zl, zi, zv, pq)]
    tidy.f(*expected)
    sdfg = canonical(tidy)
    assert duplicate_reads(sdfg) == 0
    sdfg(zl=zl, zi=zi, zv=zv, pq=pq, N=5, M=7)
    for got, want in zip((zl, zi, zv, pq), expected):
        assert np.allclose(got, want)


def test_stencil_center_is_read_once():
    # Reproducer: hotspot read T[i, j] four times per point
    rng = np.random.default_rng(1)
    T, P = rng.random((6, 9)), rng.random((6, 9))
    out, expected = np.zeros((6, 9)), np.zeros((6, 9))
    heat.f(T, P, expected)
    sdfg = canonical(heat)
    assert duplicate_reads(sdfg) == 0
    sdfg(T=T, P=P, out=out, N=6, M=9)
    assert np.allclose(out, expected)


def test_element_read_by_both_selects_is_read_once():
    # Reproducer: cloudsc_rain_evaporation read ztp1 nine times per element across its np.where branches
    rng = np.random.default_rng(2)
    t, q = rng.random((4, 6)), rng.random((4, 6))
    out, expected = np.zeros((4, 6)), np.zeros((4, 6))
    evaporate.f(t, q, expected)
    sdfg = canonical(evaporate)
    assert duplicate_reads(sdfg) == 0
    sdfg(t=t, q=q, out=out, N=4, M=6)
    assert np.allclose(out, expected)


def test_offload_keeps_one_read_per_element():
    # Reproducer: the offload's structural cleanup folded the shared reads back (Triton loaded zqx_l four times)
    sdfg = canonical(tidy, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    sdfg.validate()
    assert duplicate_reads(sdfg) == 0


def two_readers(wcr: bool = False, dynamic: bool = False) -> tuple[dace.SDFG, dace.SDFGState, nodes.MapEntry]:
    """``A[i]`` read by tasklets ``r1`` and ``r2`` in one map body, into ``B[i]`` and ``C[i]``."""
    sdfg = dace.SDFG("two_readers")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:N"})
    a, b, c = (state.add_access(name) for name in "ABC")
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    state.add_edge(a, None, entry, "IN_A", dace.Memlet("A[0:N]"))
    for name, out in (("r1", b), ("r2", c)):
        tasklet = state.add_tasklet(name, {"x"}, {"y"}, "y = x + 1")
        state.add_edge(entry, "OUT_A", tasklet, "x", dace.Memlet("A[i]", dynamic=dynamic))
        state.add_memlet_path(tasklet, exit_node, out, src_conn="y", memlet=dace.Memlet(f"{out.data}[i]"))
    return sdfg, state, entry


def test_reads_merge_into_one_scalar():
    sdfg, state, entry = two_readers()
    assert EliminateCommonSubexpressions(values=False).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert duplicate_reads(sdfg) == 0
    A, B, C = np.random.rand(5), np.zeros(5), np.zeros(5)
    sdfg(A=A, B=B, C=C, N=5)
    assert np.allclose(B, A + 1) and np.allclose(C, A + 1)


def test_a_reader_copying_the_element_is_the_merged_read():
    """``t = A[i]`` (a guard's prep) beside ``B[i] = A[i] + 1``: the other reader reads ``t``; a fresh load would
    leave ``t`` a copy of a copy."""
    sdfg, state, entry = two_readers()
    sdfg.add_scalar("t", dace.float64, transient=True)
    copy_tasklet = state.add_tasklet("copy_a", {"__in"}, {"__out"}, "__out = __in")
    state.add_edge(entry, "OUT_A", copy_tasklet, "__in", dace.Memlet("A[i]"))
    t = state.add_access("t")
    state.add_edge(copy_tasklet, "__out", t, None, dace.Memlet("t[0]"))
    r2 = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "r2")
    state.remove_edge(state.in_edges(r2)[0])
    state.add_edge(t, None, r2, "x", dace.Memlet("t[0]"))
    sdfg.validate()
    assert EliminateCommonSubexpressions(values=False).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "A_read" not in sdfg.arrays
    assert sum(isinstance(n, nodes.Tasklet) and n.code.as_string.strip() == "__out = __in" for n in state.nodes()) == 1
    A, B, C = np.random.rand(5), np.zeros(5), np.zeros(5)
    sdfg(A=A, B=B, C=C, N=5)
    assert np.allclose(B, A + 1) and np.allclose(C, A + 1)


def test_a_copy_ordered_after_another_reader_is_not_the_merged_read():
    # Reproducer: CloudSC's GPU offload pointed a reader at a copy ordered after it, a cycle (State should be acyclic)
    sdfg, state, entry = two_readers()
    sdfg.add_scalar("t", dace.float64, transient=True)
    copy_tasklet = state.add_tasklet("copy_a", {"__in"}, {"__out"}, "__out = __in")
    state.add_edge(entry, "OUT_A", copy_tasklet, "__in", dace.Memlet("A[i]"))
    t = state.add_access("t")
    state.add_edge(copy_tasklet, "__out", t, None, dace.Memlet("t[0]"))
    r1, r2 = (n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label in ("r1", "r2"))
    state.remove_edge(state.in_edges(r2)[0])
    state.add_edge(t, None, r2, "x", dace.Memlet("t[0]"))
    state.add_nedge(r1, copy_tasklet, dace.Memlet())
    sdfg.validate()
    assert EliminateCommonSubexpressions(values=False).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert duplicate_reads(sdfg) == 0
    A, B, C = np.random.rand(5), np.zeros(5), np.zeros(5)
    sdfg(A=A, B=B, C=C, N=5)
    assert np.allclose(B, A + 1) and np.allclose(C, A + 1)


def test_read_after_a_write_of_the_element_stays():
    sdfg, state, entry = two_readers()
    r1, r2 = (node for node in state.nodes() if isinstance(node, nodes.Tasklet))
    # r1 also writes A[i] (through the exit) and r2 runs after it: r2 reads the new value
    a_out = state.add_access("A")
    exit_node = state.exit_node(entry)
    r1.add_out_connector("w")
    state.add_memlet_path(r1, exit_node, a_out, src_conn="w", memlet=dace.Memlet("A[i]"))
    r1.code = dace.properties.CodeBlock("y = x + 1\nw = x * 2")
    state.add_nedge(r1, r2, dace.Memlet())
    assert EliminateCommonSubexpressions(values=False).apply_pass(sdfg, {}) is None
    assert duplicate_reads(sdfg) == 1


def test_unordered_wcr_write_keeps_both_reads():
    sdfg, state, entry = two_readers()
    exit_node = state.exit_node(entry)
    w = state.add_tasklet("w", {}, {"o"}, "o = 1")
    state.add_nedge(entry, w, dace.Memlet())
    state.add_memlet_path(
        w, exit_node, state.add_access("A"), src_conn="o", memlet=dace.Memlet("A[i]", wcr="lambda a, b: a + b")
    )
    assert EliminateCommonSubexpressions(values=False).apply_pass(sdfg, {}) is None
    assert duplicate_reads(sdfg) == 1


def test_dynamic_reads_stay():
    sdfg, state, entry = two_readers(dynamic=True)
    assert EliminateCommonSubexpressions(values=False).apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_a_reader_copying_the_element_is_the_merged_read()
    test_a_copy_ordered_after_another_reader_is_not_the_merged_read()
    test_fused_element_rewrites_read_each_element_once()
    test_stencil_center_is_read_once()
    test_element_read_by_both_selects_is_read_once()
    test_offload_keeps_one_read_per_element()
    test_reads_merge_into_one_scalar()
    test_read_after_a_write_of_the_element_stays()
    test_unordered_wcr_write_keeps_both_reads()
    test_dynamic_reads_stay()
