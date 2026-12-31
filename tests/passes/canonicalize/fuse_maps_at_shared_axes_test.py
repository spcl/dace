# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``FuseMapsAtSharedAxes``: a producer map over ``(i, k)`` fuses into a consumer map over ``i`` that reads one
producer iteration row, as an inner map over ``k``; a consumer reading another row keeps the producer as it was."""

import re
from unittest.mock import patch

import numpy as np
import pytest

import dace
from dace import Memlet
from dace.sdfg import nodes
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.passes.canonicalize.fuse_scopes import FuseScopes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

N = dace.symbol("N")


@dace.program
def row_then_columns(A: dace.float64[N, 8], B: dace.float64[N]):
    T = np.empty((N, 8), dtype=np.float64)
    for i, k in dace.map[0:N, 0:8]:
        T[i, k] = A[i, k] * 2.0
    for j in dace.map[0:N]:
        B[j] = T[j, 4] + T[j, 7]


@dace.program
def row_into_columns(A: dace.float64[N], B: dace.float64[N, 8]):
    T = np.empty((N,), dtype=np.float64)
    for i in dace.map[0:N]:
        T[i] = A[i] * 2.0
    for j, k in dace.map[0:N, 0:8]:
        B[j, k] = T[j] + k


@dace.program
def next_row(A: dace.float64[N, 8], B: dace.float64[N]):
    T = np.empty((N, 8), dtype=np.float64)
    for k, i in dace.map[0:8, 0:N]:
        T[i, k] = A[i, k] * 2.0
    for j in dace.map[0 : N - 1]:
        B[j] = T[j + 1, 4]


@dace.program
def two_refused_consumers(A: dace.float64[N, 8], B: dace.float64[N], C: dace.float64[N]):
    T = np.empty((N, 8), dtype=np.float64)
    for i, k in dace.map[0:N, 0:8]:
        T[i, k] = A[i, k] * 2.0
    for j in dace.map[0:N]:
        B[j] = T[N - 1 - j, 4]
    for j in dace.map[0:N]:
        C[j] = T[N - 1 - j, 7]


@dace.program
def column_of_a_square(A: dace.float64[8, 8], B: dace.float64[8]):
    T = np.empty((8, 8), dtype=np.float64)
    for i, k in dace.map[0:8, 0:8]:
        T[i, k] = A[i, k] * 2.0
    for j in dace.map[0:8]:
        B[j] = T[3, j] + T[5, j]


M = dace.symbol("M")


@dace.program
def per_particle_then_taps(x: dace.float64[N], out: dace.float64[4, N]):
    w = np.empty(N, dtype=np.float64)
    for p in dace.map[0:N]:
        w[p] = x[p] * 2.0
    for t, p in dace.map[0:4, 0:N]:
        out[t, p] = w[p] + t


@dace.program
def two_per_particle_then_taps(x: dace.float64[N], out: dace.float64[4, N]):
    w = np.empty(N, dtype=np.float64)
    v = np.empty(N, dtype=np.float64)
    for p in dace.map[0:N]:
        w[p] = x[p] * 2.0
        v[p] = x[p] + 1.0
    for t, p in dace.map[0:4, 0:N]:
        out[t, p] = w[p] + v[p] + t


@dace.program
def outer_axis_of_equal_rank(A: dace.float64[N, 8], C: dace.float64[8], B: dace.float64[N, 8]):
    T = np.empty((N, 8), dtype=np.float64)
    for i, k in dace.map[0:N, 0:8]:
        T[i, k] = A[i, k] * 2.0
    for i, j in dace.map[0:N, 0:8]:
        B[i, j] = T[i, 0] * C[j]


@dace.program
def total_sum_then_scale(A: dace.float64[N, M], B: dace.float64[N]):
    T = np.zeros(1, dtype=np.float64)
    for i, k in dace.map[0:N, 0:M]:
        T[0] += A[i, k]
    for i in dace.map[0:N]:
        B[i] = T[0] * 2.0


@dace.program
def taps_then_gather(j: dace.float64[N], out: dace.float64[N]):
    tx = np.empty(4, dtype=np.float64)
    for t in dace.map[0:4]:
        tx[t] = t * 0.5
    ix = np.empty((4, N), dtype=np.float64)
    for t, p in dace.map[0:4, 0:N]:
        ix[t, p] = j[p] + tx[t]
    for p in dace.map[0:N]:
        out[p] = ix[0, p] * ix[3, p]


@dace.program
def taps_then_reversed_gather(j: dace.float64[N], out: dace.float64[N]):
    tx = np.empty(4, dtype=np.float64)
    for t in dace.map[0:4]:
        tx[t] = t * 0.5
    ix = np.empty((4, N), dtype=np.float64)
    for t, p in dace.map[0:4, 0:N]:
        ix[t, p] = j[p] + tx[t]
    for p in dace.map[0:N]:
        out[p] = ix[0, N - 1 - p] * ix[3, p]


K = dace.symbol("K")


@dace.program
def tap_table_then_particles(x: dace.float64[N], out: dace.float64[N, K]):
    tx = np.empty(K, dtype=np.float64)
    for t in dace.map[0:K]:
        tx[t] = t * 0.5
    for p in dace.map[0:N]:
        for t in dace.map[0:K]:
            out[p, t] = x[p] + tx[t]


@dace.program
def tap_table_then_one_tap(x: dace.float64[N], out: dace.float64[N]):
    tx = np.empty(K, dtype=np.float64)
    for t in dace.map[0:K]:
        tx[t] = t * 0.5
    for p in dace.map[0:N]:
        out[p] = x[p] + tx[2]


P = dace.symbol("P")
G = dace.symbol("G")
S = dace.symbol("S")


@dace.program
def gather_taps(
    f: dace.float64[G, G],
    j: dace.int64[P],
    k: dace.int64[P],
    sx: dace.float64[S, P],
    sy: dace.float64[S, P],
    lo: dace.int64[2],
    out: dace.float64[P],
):
    tx = np.arange(S)
    ty = np.arange(S)
    ix = ((lo[0] + j)[None, :] + tx[:, None])[:, None, :]
    iy = ((lo[1] + k)[None, :] + ty[:, None])[None, :, :]
    ix_b = np.empty((S, S, P), dtype=np.int64)
    ix_b[:] = ix
    iy_b = np.empty((S, S, P), dtype=np.int64)
    iy_b[:] = iy
    gathered = f[ix_b, iy_b]
    weight = sx[:, None, :] * sy[None, :, :]
    out[:] = out + np.sum(weight * gathered, axis=(0, 1))


def per_particle_transients(sdfg: dace.SDFG) -> list[str]:
    # Every SDFG's transients whose size names the particle count
    return [
        name
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and "P" in {str(s) for s in desc.free_symbols}
    ]


def gather_inputs(particles: int, grid: int, taps: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    return dict(
        f=rng.random((grid, grid)),
        j=rng.integers(0, grid - taps - 2, particles),
        k=rng.integers(0, grid - taps - 2, particles),
        sx=rng.random((taps, particles)),
        sy=rng.random((taps, particles)),
        lo=np.array([1, 2], dtype=np.int64),
        out=rng.random(particles),
    )


def gather_reference(
    f: np.ndarray, j: np.ndarray, k: np.ndarray, sx: np.ndarray, sy: np.ndarray, lo: np.ndarray, out: np.ndarray
) -> np.ndarray:
    taps = np.arange(sx.shape[0])
    ix = lo[0] + j[None, :] + taps[:, None]
    iy = lo[1] + k[None, :] + taps[:, None]
    return out + np.einsum("ap,bp,abp->p", sx, sy, f[ix[:, None, :], iy[None, :, :]])


def top_level_maps(sdfg: dace.SDFG) -> list[nodes.Map]:
    return [
        n.map
        for state in sdfg.states()
        for n in state.nodes()
        if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None
    ]


def test_a_producer_over_more_axes_fuses_as_an_inner_map():
    sdfg = row_then_columns.to_sdfg(simplify=True)
    assert len(top_level_maps(sdfg)) == 2
    assert FuseScopes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (outer,) = top_level_maps(sdfg)
    assert len(outer.params) == 1
    # The row the fused iteration produces replaces the full-extent intermediate.
    assert "T" not in sdfg.arrays and sdfg.arrays["__map_fusion_T"].total_size == 8
    a = np.random.default_rng(0).random((10, 8))
    b = np.zeros(10)
    sdfg(A=a, B=b, N=10)
    assert np.allclose(b, 2.0 * (a[:, 4] + a[:, 7]))


def test_the_fused_map_drops_a_thread_block_sized_for_the_split_axes():
    """A block chosen for the consumer's two axes is stale for the fused map over one; the kernel's block is
    chosen again, and a refused split keeps its block."""
    kernel = dace.ScheduleType.GPU_Device
    sdfg = row_into_columns.to_sdfg(simplify=True)
    for top in top_level_maps(sdfg):
        top.schedule = kernel(block_size=(32, 8, 1)) if len(top.params) == 2 else kernel
    FuseScopes().apply_pass(sdfg, {})
    (outer,) = top_level_maps(sdfg)
    assert outer.schedule.block_size is None

    sdfg = next_row.to_sdfg(simplify=True)
    for top in top_level_maps(sdfg):
        top.schedule = kernel(block_size=(32, 8, 1)) if len(top.params) == 2 else kernel
    assert FuseScopes().apply_pass(sdfg, {}) is None
    assert next(m for m in top_level_maps(sdfg) if len(m.params) == 2).schedule.block_size == (32, 8, 1)


def test_a_consumer_reading_another_iteration_keeps_the_producer():
    sdfg = next_row.to_sdfg(simplify=True)
    before = [(list(m.params), str(m.range)) for m in top_level_maps(sdfg)]
    assert FuseScopes().apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert [(list(m.params), str(m.range)) for m in top_level_maps(sdfg)] == before
    a = np.random.default_rng(1).random((10, 8))
    b = np.zeros(10)
    sdfg(A=a, B=b, N=10)
    assert np.allclose(b[:9], 2.0 * a[1:, 4])


def test_each_refused_consumer_sees_the_rebuilt_producer():
    """A refused try merges the producer back as a new map entry; the next consumer of the same producer must be
    matched against that entry, not the one the first try split (cp2k: ``KeyError`` on the stale entry)."""
    sdfg = two_refused_consumers.to_sdfg(simplify=True)
    # The family pass also runs the exact-map row: the two same-space consumers fuse side by side
    # (as the old map driver did); the shared-axes split of the producer still refuses.
    assert FuseScopes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    a = np.random.default_rng(2).random((10, 8))
    b, c = np.zeros(10), np.zeros(10)
    sdfg(A=a, B=b, C=c, N=10)
    assert np.allclose(b, 2.0 * a[::-1, 4]) and np.allclose(c, 2.0 * a[::-1, 7])


def test_the_split_axis_is_the_one_the_consumer_indexes_when_two_share_its_range():
    """Both producer axes iterate ``0:8``; the consumer reads ``T[3, j]``, so ``k`` (not the first equal range ``i``)
    is the shared axis."""
    sdfg = column_of_a_square.to_sdfg(simplify=True)
    assert len(top_level_maps(sdfg)) == 2
    assert FuseScopes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (outer,) = top_level_maps(sdfg)
    assert len(outer.params) == 1
    assert "T" not in sdfg.arrays and sdfg.arrays["__map_fusion_T"].total_size == 8
    a = np.random.default_rng(3).random((8, 8))
    b = np.zeros(8)
    sdfg(A=a, B=b)
    assert np.allclose(b, 2.0 * (a[3, :] + a[5, :]))


def top_level_entries(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [
        n
        for state in sdfg.states()
        for n in state.nodes()
        if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None
    ]


def test_a_consumer_sharing_an_inner_axis_keeps_its_order_and_both_maps_get_a_hint():
    """User ruling: canon does not interchange the consumer to fuse; it records the alternative on both maps."""
    sdfg = per_particle_then_taps.to_sdfg(simplify=True)
    before = [(list(m.params), str(m.range)) for m in top_level_maps(sdfg)]
    assert FuseScopes().apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert [(list(m.params), str(m.range)) for m in top_level_maps(sdfg)] == before
    hints = [e.specialization_hint or "" for e in top_level_entries(sdfg)]
    assert len(hints) == 2 and all("fusion: shares (" in h and "at an inner axis" in h and "alt: " in h for h in hints)
    FuseScopes().apply_pass(sdfg, {})
    assert [e.specialization_hint for e in top_level_entries(sdfg)] == hints, "a rerun records the hint once"
    x = np.random.default_rng(4).random(10)
    out = np.zeros((4, 10))
    sdfg(x=x, out=out, N=10)
    assert np.allclose(out, 2.0 * x[None, :] + np.arange(4.0)[:, None])


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_both_fusion_notes_name_the_intermediate_and_the_other_loop():
    """nbody, examinimd: the note named neither the intermediate nor the loop on the other side."""
    sdfg = per_particle_then_taps.to_sdfg(simplify=True)
    FuseScopes().apply_pass(sdfg, {})
    notes = sorted(e.specialization_hint or "" for e in top_level_entries(sdfg))
    assert notes[0].startswith("fusion: shares (p) with the earlier loop that writes w, at an inner axis"), notes
    assert notes[1].startswith("fusion: shares (p) with the later loop that reads w, at an inner axis of it"), notes


def test_an_existing_hint_keeps_its_line_and_the_fusion_note_follows():
    sdfg = per_particle_then_taps.to_sdfg(simplify=True)
    consumer = next(e for e in top_level_entries(sdfg) if len(e.map.params) == 2)
    consumer.specialization_hint = "parallel"
    FuseScopes().apply_pass(sdfg, {})
    first, second = consumer.specialization_hint.split("\n")
    assert first == "parallel" and second.startswith("fusion: shares (")


def test_maps_of_equal_rank_sharing_only_an_outer_axis_stay_apart_without_a_hint():
    sdfg = outer_axis_of_equal_rank.to_sdfg(simplify=True)
    before = [(list(m.params), str(m.range)) for m in top_level_maps(sdfg)]
    assert FuseScopes().apply_pass(sdfg, {}) is None
    assert [(list(m.params), str(m.range)) for m in top_level_maps(sdfg)] == before
    assert all(not e.specialization_hint for e in top_level_entries(sdfg))


def test_a_reduction_every_iteration_contributes_to_keeps_the_producer():
    """``T[0]`` collects all ``i``: no fused iteration holds the finished sum."""
    sdfg = total_sum_then_scale.to_sdfg(simplify=True)
    before = sorted((list(m.params), str(m.range)) for m in top_level_maps(sdfg))
    assert FuseScopes().apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert sorted((list(m.params), str(m.range)) for m in top_level_maps(sdfg)) == before
    a = np.random.default_rng(6).random((10, 6))
    b = np.zeros(10)
    sdfg(A=a, B=b, N=10, M=6)
    assert np.allclose(b, 2.0 * a.sum())


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_fusion_hint_names_no_map_and_is_said_once_per_pair():
    """nbody: one producer handing a consumer nine intermediates stacked nine hint lines naming DaCe map labels.
    One line per map, naming every intermediate of the pair (``ReadableNames`` gives them the rendered names)."""
    sdfg = two_per_particle_then_taps.to_sdfg(simplify=True)
    FuseScopes().apply_pass(sdfg, {})
    entries = top_level_entries(sdfg)
    labels = [e.map.label for e in entries]
    for entry in entries:
        lines = [line for line in (entry.specialization_hint or "").splitlines() if line.startswith("fusion:")]
        assert len(lines) == 1, lines
        assert not any(label in lines[0] for label in labels), lines
        assert re.search(r"\b(w and v|v and w)\b", lines[0]), lines


# Reproducer: v1.0.4 WarpX field gather: canon split a tap map into the tap loop, burying the particle axis
def test_a_producer_split_fuses_before_a_consumer_split_buries_its_axis():
    """``tx -> ix`` splits ``ix`` at the tap axis, ``ix -> out`` splits it at the particle axis; fused first, the
    second keeps the per-particle ``ix`` out of memory. The data-free ``tx`` takes the particle axis instead of a
    consumer split and becomes a private four-element table per particle."""
    sdfg = taps_then_gather.to_sdfg(simplify=True)
    assert FuseScopes().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert [str(m.range) for m in top_level_maps(sdfg)] == ["0:N"]
    assert "ix" not in sdfg.arrays and sdfg.arrays["__map_fusion_ix"].total_size == 4
    assert "tx" not in sdfg.arrays and sdfg.arrays["__map_fusion_tx"].total_size == 4
    j = np.random.default_rng(8).random(10)
    out = np.zeros(10)
    sdfg(j=j, out=out, N=10)
    assert np.allclose(out, j * (j + 1.5))


def test_a_consumer_reading_another_particle_still_takes_the_tap_producer():
    """``out[p]`` reads ``ix[0, N - 1 - p]``: no fused iteration holds that row, so ``ix`` stays whole and the tap
    map fuses into it instead."""
    sdfg = taps_then_reversed_gather.to_sdfg(simplify=True)
    assert FuseScopes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "tx" not in sdfg.arrays and sdfg.arrays["ix"].shape == (4, N)
    j = np.random.default_rng(9).random(10)
    out = np.zeros(10)
    sdfg(j=j, out=out, N=10)
    assert np.allclose(out, j[::-1] * (j + 1.5))


# Reproducer: v1.0.4 WarpX field gather kept 18 data-free tap maps beside the particle map after guard hoisting
def test_a_data_free_tap_map_fuses_into_the_particle_map_recomputed_per_particle():
    """``tx`` shares no axis with the particle map: it reads no data, so it takes the particle axis and each particle
    recomputes its ``K`` taps in a private ``tx``."""
    sdfg = tap_table_then_particles.to_sdfg(simplify=True)
    assert len(top_level_maps(sdfg)) == 2
    assert FuseScopes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (outer,) = top_level_maps(sdfg)
    assert str(outer.range) == "0:N"
    assert "tx" not in sdfg.arrays and sdfg.arrays["__map_fusion_tx"].shape == (K,)
    x = np.random.default_rng(10).random(10)
    out = np.zeros((10, 3))
    sdfg(x=x, out=out, N=10, K=3)
    assert np.allclose(out, x[:, None] + 0.5 * np.arange(3.0)[None, :])


def test_a_data_free_table_the_consumer_reads_one_element_of_stays_apart():
    """Recomputing all ``K`` taps per particle for one read would cost more than the table: no fusion."""
    sdfg = tap_table_then_one_tap.to_sdfg(simplify=True)
    before = sorted((list(m.params), str(m.range)) for m in top_level_maps(sdfg))
    assert FuseScopes().apply_pass(sdfg, {}) is None
    assert sorted((list(m.params), str(m.range)) for m in top_level_maps(sdfg)) == before


# Reproducer: v1.0.4 WarpX field gather: canon split a tap map into the tap loop, burying the particle axis
def test_a_tap_gather_canonicalizes_to_no_per_particle_buffer():
    """The index rows ``lo + j`` and ``lo + j + t`` were four per-particle buffers the gather could not fuse."""
    sdfg = gather_taps.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    assert per_particle_transients(sdfg) == []


@pytest.mark.gpu
def test_the_fused_tap_gather_matches_numpy_on_the_gpu():
    import cupy as cp

    sdfg = gather_taps.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    args = gather_inputs(particles=1000, grid=16, taps=4)
    expected = gather_reference(**args)
    # Each argument on the device, as the offloaded program takes it
    device = {name: cp.asarray(value) for name, value in args.items()}
    sdfg(**device, P=1000, G=16, S=4)
    assert np.allclose(device["out"].get(), expected, rtol=1e-12)


def rows_in_an_enclosing_map() -> dace.SDFG:
    """``row_then_columns`` inside an outer map over ``r``: both maps and ``T`` sit in that map's scope."""
    sdfg = dace.SDFG("shared_axes_in_an_enclosing_map")
    sdfg.add_array("A", [2, N, 8], dace.float64)
    sdfg.add_array("B", [2, N], dace.float64)
    sdfg.add_transient("T", [N, 8], dace.float64)
    state = sdfg.add_state()
    a, b = state.add_read("A"), state.add_write("B")
    outer_entry, outer_exit = state.add_map("outer", {"r": "0:2"})
    producer_entry, producer_exit = state.add_map("producer", {"i": "0:N", "k": "0:8"})
    double = state.add_tasklet("double", {"x"}, {"y"}, "y = x * 2.0")
    t = state.add_access("T")
    state.add_memlet_path(a, outer_entry, producer_entry, double, dst_conn="x", memlet=dace.Memlet("A[r, i, k]"))
    state.add_memlet_path(double, producer_exit, t, src_conn="y", memlet=dace.Memlet("T[i, k]"))
    consumer_entry, consumer_exit = state.add_map("consumer", {"j": "0:N"})
    add = state.add_tasklet("add", {"u", "v"}, {"w"}, "w = u + v")
    state.add_memlet_path(t, consumer_entry, add, dst_conn="u", memlet=dace.Memlet("T[j, 4]"))
    state.add_memlet_path(t, consumer_entry, add, dst_conn="v", memlet=dace.Memlet("T[j, 7]"))
    state.add_memlet_path(add, consumer_exit, outer_exit, b, src_conn="w", memlet=dace.Memlet("B[r, j]"))
    sdfg.validate()
    return sdfg


def test_a_pair_inside_an_enclosing_map_fuses_like_a_top_level_one():
    """Reproducer: the pass only looked at top-level maps, so velocity's gathers inside the level map
    (``__gather10_o`` ...) kept full-extent buffers beside the consumer nest they feed."""
    sdfg = rows_in_an_enclosing_map()
    assert FuseScopes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (state,) = sdfg.states()
    outer = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == "outer")
    assert len([n for n in state.scope_children()[outer] if isinstance(n, nodes.MapEntry)]) == 1
    a = np.random.default_rng(1).random((2, 10, 8))
    b = np.zeros((2, 10))
    sdfg(A=a, B=b, N=10)
    assert np.allclose(b, 2.0 * (a[:, :, 4] + a[:, :, 7]))


@dace.program
def any_per_row(a: dace.float64[N, M], flag: dace.int32[N], unset: dace.int32[N]):
    for i in range(N):
        flag[i] = 0
        unset[i] = 1
        for j in range(M):
            if a[i, j] > 0:
                flag[i] = 1
                unset[i] = 0


def test_a_row_reset_fuses_with_the_collapsed_nest_that_accumulates_into_it():
    """The ``i`` nest collapsed to ``[i, j]`` inside the fusion rounds before the reset of ``flag[i]`` (an argument,
    not a transient) fused in, so the reset ran as a pass of its own. The consumer splits at ``i`` and the two fuse
    side by side: one row map, the reset before the accumulation."""
    sdfg = any_per_row.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    top = [
        n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and parent.entry_node(n) is None
    ]
    assert len(top) == 1 and len(top[0].map.params) == 1, [n.map for n in top]
    a = np.random.default_rng(0).normal(size=(50, 7)) - 1.2
    flag, unset = np.full(50, 7, np.int32), np.full(50, 7, np.int32)
    sdfg(a=a, flag=flag, unset=unset, N=50, M=7)
    expected = (a > 0).any(axis=1)
    np.testing.assert_array_equal(flag, expected.astype(np.int32))
    np.testing.assert_array_equal(unset, (~expected).astype(np.int32))


def test_a_producer_whose_result_is_read_again_later_is_not_split():
    """``T = A + 1``, one row of ``T`` into ``O``, then all of ``T`` through a node that waits for ``O``: ``T`` stays
    whole, so splitting its producer at ``k`` saves no storage and only walks ``T`` by columns (jfnk_bratu)."""
    sdfg = dace.SDFG("row_then_whole")
    state = sdfg.add_state(is_start_block=True)
    for name, shape in (("A", (10, 8)), ("O", (8,)), ("R", (10, 8))):
        sdfg.add_array(name, shape, dace.float64)
    sdfg.add_array("T", (10, 8), dace.float64, transient=True)
    t, o, t_again = (state.add_access(n) for n in ("T", "O", "T"))
    whole = {"i": "0:10", "k": "0:8"}
    steps = (
        ("producer", whole, {"__a": Memlet("A[i, k]")}, "__a + 1.0", "T[i, k]", {"A": state.add_access("A")}, t),
        ("row", {"k": "0:8"}, {"__t": Memlet("T[0, k]")}, "2.0 * __t", "O[k]", {"T": t}, o),
        (
            "reader",
            whole,
            {"__t": Memlet("T[i, k]"), "__o": Memlet("O[k]")},
            "__t + __o",
            "R[i, k]",
            {"T": t_again, "O": o},
            state.add_access("R"),
        ),
    )
    exits = []
    for name, ranges, inputs, value, target, sources, sink in steps:
        exits.append(
            state.add_mapped_tasklet(
                name,
                ranges,
                inputs=inputs,
                code=f"__out = {value}",
                outputs={"__out": Memlet(target)},
                input_nodes=sources,
                output_nodes={sink.data: sink},
                external_edges=True,
            )[2]
        )
    state.add_order(exits[1], t_again)
    sdfg.validate()
    FuseScopes().apply_pass(sdfg, {})
    sdfg.validate()
    writes = [e for n in state.data_nodes() if n.data == "T" for e in state.in_edges(n) if not e.data.is_empty()]
    assert [len(e.src.map.params) for e in writes] == [2], [e.src.map for e in writes]
    a = np.random.default_rng(8).random((10, 8))
    out, r = np.zeros(8), np.zeros((10, 8))
    sdfg(A=a, O=out, R=r)
    assert np.allclose(out, 2.0 * (a[0] + 1.0))
    assert np.allclose(r, a + 1.0 + out)


# Reproducer (never remove): a refused pair of maps was split again for every transient between them, so FuseScopes
# grew with the transients squared (swin_transformer_v2: 164 splits for 28 pairs).
def test_a_refused_pair_is_split_once_whatever_it_shares():
    def splits(transients: int) -> int:
        sdfg = dace.SDFG(f"refused_pair_{transients}")
        state = sdfg.add_state()
        shared = []
        for k in range(transients):
            sdfg.add_array(f"a{k}", [8, 8], dace.float64)
            sdfg.add_array(f"c{k}", [8], dace.float64)
            sdfg.add_transient(f"t{k}", [8, 8], dace.float64)
            shared.append(state.add_access(f"t{k}"))
        state.add_mapped_tasklet(
            "producer",
            {"i": "0:8", "j": "0:8"},
            {f"x{k}": Memlet(f"a{k}[i, j]") for k in range(transients)},
            "\n".join(f"y{k} = x{k} + 1.0" for k in range(transients)),
            {f"y{k}": Memlet(f"t{k}[i, j]") for k in range(transients)},
            external_edges=True,
            output_nodes={f"t{k}": node for k, node in enumerate(shared)},
        )
        state.add_mapped_tasklet(
            "consumer",
            {"i": "0:8"},
            {f"x{k}": Memlet(f"t{k}[7 - i, 0]") for k in range(transients)},
            "\n".join(f"y{k} = x{k}" for k in range(transients)),
            {f"y{k}": Memlet(f"c{k}[i]") for k in range(transients)},
            external_edges=True,
            input_nodes={f"t{k}": node for k, node in enumerate(shared)},
        )
        with patch.object(MapExpansion, "apply", autospec=True, side_effect=MapExpansion.apply) as split:
            assert FuseScopes().apply_pass(sdfg, {}) is None
        sdfg.validate()
        return split.call_count

    assert splits(2) == splits(8) == 1


if __name__ == "__main__":
    test_a_producer_over_more_axes_fuses_as_an_inner_map()
    test_the_fused_map_drops_a_thread_block_sized_for_the_split_axes()
    test_a_consumer_reading_another_iteration_keeps_the_producer()
    test_each_refused_consumer_sees_the_rebuilt_producer()
    test_the_split_axis_is_the_one_the_consumer_indexes_when_two_share_its_range()
    test_a_consumer_sharing_an_inner_axis_keeps_its_order_and_both_maps_get_a_hint()
    test_both_fusion_notes_name_the_intermediate_and_the_other_loop()
    test_an_existing_hint_keeps_its_line_and_the_fusion_note_follows()
    test_maps_of_equal_rank_sharing_only_an_outer_axis_stay_apart_without_a_hint()
    test_a_reduction_every_iteration_contributes_to_keeps_the_producer()
    test_a_fusion_hint_names_no_map_and_is_said_once_per_pair()
    test_a_producer_split_fuses_before_a_consumer_split_buries_its_axis()
    test_a_consumer_reading_another_particle_still_takes_the_tap_producer()
    test_a_data_free_tap_map_fuses_into_the_particle_map_recomputed_per_particle()
    test_a_data_free_table_the_consumer_reads_one_element_of_stays_apart()
    test_a_tap_gather_canonicalizes_to_no_per_particle_buffer()
    test_the_fused_tap_gather_matches_numpy_on_the_gpu()
    test_a_pair_inside_an_enclosing_map_fuses_like_a_top_level_one()
    test_a_row_reset_fuses_with_the_collapsed_nest_that_accumulates_into_it()
    test_a_producer_whose_result_is_read_again_later_is_not_split()
    test_a_refused_pair_is_split_once_whatever_it_shares()
