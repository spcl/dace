# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A level map runs as a loop when its axis is the more contiguous one and its planes span every level: a gather by
the level alone counts, a plane range read per level refuses."""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.finalize import offload_to_gpu
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.demote_level_maps import (
    demote_strided_level_maps,
    demote_uncoalesced_level_maps,
)

N = dace.symbol("N")
K = dace.symbol("K")
NAT = dace.symbol("NAT")
G = dace.symbol("G")
M = dace.symbol("M")
B = dace.symbol("B")
L = dace.symbol("L")
P = dace.symbol("P")


@dace.program
def csr_rows(indptr: dace.int64[N + 1], cols: dace.int64[K], vals: dace.float64[K], out: dace.float64[N, N]):
    """spmm's shape: each row writes its own row of ``out`` at the columns its CSR segment names."""
    for i in range(N):
        for e in range(indptr[i], indptr[i + 1]):
            out[i, cols[e]] = out[i, cols[e]] + vals[e]


@dace.program
def level_planes(w: dace.float64[B, L, P], out: dace.float64[B, L, P]):
    """velocity_tendencies' shape on a GPU: a map over the levels whose planes sweep ``(b, p)``, ``p`` contiguous."""
    for jk in dace.map[0:L]:
        out[:, jk, :] = w[:, jk, :] * 2.0


@dace.program
def column_planes(w: dace.float64[B, L, P], out: dace.float64[B, L, P]):
    """The map is over the contiguous axis already: its planes over ``(b, jk)`` are strided."""
    for p in dace.map[0:P]:
        out[:, :, p] = w[:, :, p] * 2.0


@dace.program
def row_reductions(a: dace.float64[B, P], out: dace.float64[B]):
    """A row map reducing over the contiguous axis into its own element: a block reduction, not a level of planes."""
    for i in dace.map[0:B]:
        for j in dace.map[0:P]:
            out[i] += a[i, j]


@dace.program
def column_minima(dist: dace.float64[N], graph: dace.float64[N, N], out: dace.float64[N]):
    """bellman_ford's relaxation: each ``i`` reduces column ``i`` of ``graph``; ``i`` is the contiguous axis."""
    for i in dace.map[0:N]:
        best = np.min(dist + graph[:, i])
        out[i] = best


def atom_gathers(atom_plane: bool = False) -> dace.SDFG:
    """newdxx_g's shape: a map over atoms whose nested body sweeps planes over every G-vector, gathering from the
    atom's own row of ``table`` (the level alone) into the atom's slice of ``out`` at an offset the body is handed
    (the plane alone, as ``deexx[ijkb0 + ih]``). ``atom_plane`` adds a second plane over the atom's own count,
    ``0:na + 1``, which differs per atom, the way newdxx_g's projector plane does."""
    sdfg = dace.SDFG("atom_gathers")
    for name, shape, dtype in (("table", [NAT, M], dace.float64), ("idx", [G], dace.int64), ("w", [G], dace.float64)):
        sdfg.add_array(name, shape, dtype)
    sdfg.add_array("out", [NAT * G], dace.float64)
    body = dace.SDFG("atom_body")
    for name, shape, dtype in (("table", [NAT, M], dace.float64), ("idx", [G], dace.int64), ("w", [G], dace.float64)):
        body.add_array(name, shape, dtype)
    body.add_array("out", [NAT * G], dace.float64)
    body.add_symbol("na", dace.int64)
    body.add_symbol("base", dace.int64)
    body.add_state().add_mapped_tasklet(
        "gather",
        {"g": "0:G"},
        {"t": dace.Memlet("table[na, 0:M]"), "k": dace.Memlet("idx[g]"), "x": dace.Memlet("w[g]")},
        "o = t[k] * x",
        {"o": dace.Memlet("out[base + g]")},
        external_edges=True,
    )
    if atom_plane:
        body.add_symbol("nproj", dace.int64)
        body.add_array("count", [NAT], dace.float64)
        body.add_state_after(body.start_state).add_mapped_tasklet(
            "project",
            {"p": "0:nproj"},
            {},
            "o = 1.0",
            {"o": dace.Memlet("count[na]", wcr="lambda x, y: x + y")},
            external_edges=True,
        )
        sdfg.add_array("count", [NAT], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("atoms", {"na": "0:NAT"})
    nested = state.add_nested_sdfg(
        body,
        {"table", "idx", "w"},
        {"out", "count"} if atom_plane else {"out"},
        {"na": "na", "base": "na * G", "NAT": "NAT", "M": "M", "G": "G", **({"nproj": "na + 1"} if atom_plane else {})},
    )
    for name, subset in (("table", "0:NAT, 0:M"), ("idx", "0:G"), ("w", "0:G")):
        state.add_memlet_path(
            state.add_read(name), entry, nested, dst_conn=name, memlet=dace.Memlet(f"{name}[{subset}]")
        )
    state.add_memlet_path(
        nested, exit_, state.add_write("out"), src_conn="out", memlet=dace.Memlet("out[na * G:(na + 1) * G]")
    )
    if atom_plane:
        state.add_memlet_path(
            nested, exit_, state.add_write("count"), src_conn="count", memlet=dace.Memlet("count[na]")
        )
    sdfg.validate()
    return sdfg


def canonical(program):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    return sdfg


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_a_row_map_over_csr_segments_stays_a_map():
    sdfg = canonical(csr_rows)
    assert demote_strided_level_maps(sdfg) == 0
    indptr = np.array([0, 2, 3, 5], dtype=np.int64)
    cols = np.array([0, 2, 1, 0, 2], dtype=np.int64)
    vals = np.arange(1.0, 6.0)
    out = np.zeros((3, 3))
    sdfg(indptr=indptr, cols=cols, vals=vals, out=out, N=3, K=5)
    expected = np.zeros((3, 3))
    for i in range(3):
        for e in range(indptr[i], indptr[i + 1]):
            expected[i, cols[e]] += vals[e]
    assert np.allclose(out, expected)


def test_an_atom_map_over_small_planes_stays_a_map():
    """warpx_field_gather's shape: the per-particle taps sweep a SMALL extent, so there is nothing to move outside the
    level; demoted, the particle map would run on one core."""
    sdfg = atom_gathers()
    for sd in sdfg.all_sdfgs_recursive():
        sd.set_symbol_scale("G", dace.symbolic.Scale.SMALL)
    assert demote_strided_level_maps(sdfg) == 0


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_an_atom_map_gathering_its_own_row_is_demoted():
    sdfg = atom_gathers()
    assert demote_strided_level_maps(sdfg) == 1
    rng = np.random.default_rng(0)
    table, idx, w = rng.random((3, 7)), rng.integers(0, 7, 11), rng.random(11)
    out = np.zeros(33)
    sdfg(table=table, idx=idx, w=w, out=out, NAT=3, G=11, M=7)
    assert np.allclose(out, (table[:, idx] * w).ravel())


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_an_atom_map_with_one_per_atom_plane_is_still_demoted():
    """The G-vector plane spans every atom and moves out; the per-atom plane stays inside the atom loop."""
    sdfg = atom_gathers(atom_plane=True)
    assert demote_strided_level_maps(sdfg) == 1
    rng = np.random.default_rng(0)
    table, idx, w = rng.random((3, 7)), rng.integers(0, 7, 11), rng.random(11)
    out, count = np.zeros(33), np.zeros(3)
    sdfg(table=table, idx=idx, w=w, out=out, count=count, NAT=3, G=11, M=7)
    assert np.allclose(out, (table[:, idx] * w).ravel())
    assert np.allclose(count, [1.0, 2.0, 3.0])


def test_an_atom_map_whose_only_level_invariant_plane_is_small_stays_a_map():
    """cp2k_grid_integrate's shape: the plane spanning every atom is SMALL and the wide one is bound per atom, so no
    plane is worth moving outside; demoted, the atoms (cp2k's tasks) ran in order, 619 times slower than numba."""
    sdfg = atom_gathers(atom_plane=True)
    for sd in sdfg.all_sdfgs_recursive():
        sd.set_symbol_scale("G", dace.symbolic.Scale.SMALL)
    assert demote_strided_level_maps(sdfg) == 0


def test_a_level_map_whose_only_plane_reduces_into_its_element_stays_a_map():
    """The reduction over ``j`` cannot move outside ``i``: demoted, the columns would run in order."""
    sdfg = canonical(column_minima)
    assert demote_strided_level_maps(sdfg) == 0
    rng = np.random.default_rng(0)
    dist, graph, out = rng.random(9), rng.random((9, 9)), np.zeros(9)
    sdfg(dist=dist, graph=graph, out=out, N=9)
    assert np.allclose(out, np.min(dist[:, None] + graph, axis=0))


def test_a_level_map_over_contiguous_planes_is_demoted_for_the_gpu():
    """Offloaded as it is, the level map is the kernel and each thread walks whole planes; demoted, the planes are."""
    sdfg = level_planes.to_sdfg(simplify=True)
    assert demote_uncoalesced_level_maps(sdfg) == 1
    w = np.random.default_rng(0).random((2, 3, 5))
    out = np.zeros_like(w)
    sdfg(w=w, out=out, B=2, L=3, P=5)
    assert np.allclose(out, 2.0 * w)


def test_the_offload_runs_a_demoted_level_loop_inside_its_plane_kernel():
    """Demoted and left on the host, the level loop launches the plane kernel once per level."""
    sdfg = level_planes.to_sdfg(simplify=True)
    offload_to_gpu(sdfg)
    kernels = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert len(kernels) == 1 and kernels[0].map.params == ["__i0", "__i1"], [k.map for k in kernels]
    assert not [block for block in sdfg.nodes() if isinstance(block, LoopRegion)]


def test_a_map_over_the_contiguous_axis_stays_the_gpu_kernel():
    sdfg = column_planes.to_sdfg(simplify=True)
    assert demote_uncoalesced_level_maps(sdfg) == 0


def test_a_row_map_reducing_into_its_own_element_stays_the_gpu_kernel():
    sdfg = row_reductions.to_sdfg(simplify=True)
    assert demote_uncoalesced_level_maps(sdfg) == 0


@dace.program
def row_log_planes(shifted: dace.float64[B, P], total: dace.float64[B], out: dace.float64[B, P]):
    """cross_entropy_loss's ``log_probs``: per row a ``log`` that only feeds the row's plane."""
    for i in dace.map[0:B]:
        t = np.log(total[i])
        for j in dace.map[0:P]:
            out[i, j] = shifted[i, j] - t


# Reproducer: per-row log demoted the row map to a host loop of plane launches (scifix-patho2)
def test_a_level_map_with_per_level_work_feeding_its_plane_collapses_for_the_gpu():
    """Demoted, the per-row ``log`` stays host work beside the plane and the offload launches the plane per row;
    sunk into the plane, one kernel runs over rows and columns, the columns innermost."""
    sdfg = canonical(row_log_planes)
    assert demote_uncoalesced_level_maps(sdfg) == 0
    tops = [n for s in sdfg.states() for n in s.scope_children()[None] if isinstance(n, dace.nodes.MapEntry)]
    assert [len(n.map.params) for n in tops] == [2], [n.map for n in tops]
    rng = np.random.default_rng(4)
    shifted, total, out = rng.random((5, 7)), rng.random(5) + 1.0, np.zeros((5, 7))
    sdfg(shifted=shifted, total=total, out=out, B=5, P=7)
    assert np.allclose(out, shifted - np.log(total)[:, None])


@dace.program
def scale_eight_columns(A: dace.float64[N, 8], C: dace.float64[N, 8]):
    for j in dace.map[0:8]:
        for i in dace.map[0:N]:
            C[i, j] = A[i, j] * 2.0


def test_a_plane_map_sequential_inside_the_level_map_is_rescheduled_once_demoted():
    """Inside the column map the row map was sequential only because the column map enclosed it: once the columns
    are a loop, the rows are top-level again and the schedule inference decides them (else all ran on one thread)."""
    from dace.sdfg import nodes

    sdfg = scale_eight_columns.to_sdfg(simplify=True)
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.Sequential
    assert demote_strided_level_maps(sdfg) == 1
    rows = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.params == ["i"]]
    assert rows and all(n.map.schedule == dace.ScheduleType.Default for n in rows)
    a, c = np.random.default_rng(3).random((20, 8)), np.zeros((20, 8))
    sdfg(A=a, C=c, N=20)
    assert np.allclose(c, 2.0 * a)


if __name__ == "__main__":
    test_a_row_map_over_csr_segments_stays_a_map()
    test_an_atom_map_over_small_planes_stays_a_map()
    test_an_atom_map_gathering_its_own_row_is_demoted()
    test_an_atom_map_with_one_per_atom_plane_is_still_demoted()
    test_an_atom_map_whose_only_level_invariant_plane_is_small_stays_a_map()
    test_a_level_map_whose_only_plane_reduces_into_its_element_stays_a_map()
    test_a_level_map_over_contiguous_planes_is_demoted_for_the_gpu()
    test_the_offload_runs_a_demoted_level_loop_inside_its_plane_kernel()
    test_a_map_over_the_contiguous_axis_stays_the_gpu_kernel()
    test_a_row_map_reducing_into_its_own_element_stays_the_gpu_kernel()
    test_a_level_map_with_per_level_work_feeding_its_plane_collapses_for_the_gpu()
