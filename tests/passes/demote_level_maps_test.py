# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A level map runs as a loop when its axis is the more contiguous one and its planes span every level: a gather by
the level alone counts, a plane range read per level refuses."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.demote_level_maps import (
    collapse_with_repeated_fold,
    demote_strided_level_maps,
    demote_uncoalesced_level_maps,
)
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

N = dace.symbol("N")
K = dace.symbol("K")
NAT = dace.symbol("NAT")
G = dace.symbol("G")
M = dace.symbol("M")
B = dace.symbol("B")
C = dace.symbol("C")
L = dace.symbol("L")
P = dace.symbol("P")
SUM = "lambda a, b: a + b"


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


def column_sweeps(species=M) -> dace.SDFG:
    """cloudsc_solver_carry's shape: a map over the columns ``p``, the contiguous axis, whose body carries a flux down
    the levels ``k``, each level a plane over the species ``s``."""
    shapes = {"q": [species, L, P], "w": [L, P], "flux": [species, L + 1, P]}
    sdfg, body = dace.SDFG("column_sweeps"), dace.SDFG("column_body")
    for graph in (sdfg, body):
        for name, shape in shapes.items():
            graph.add_array(name, shape, dace.float64)
    body.add_symbol("p", dace.int64)
    levels = LoopRegion("levels", "k < L", "k", "k = 0", "k = k + 1")
    body.add_node(levels, is_start_block=True)
    levels.add_state("level", is_start_block=True).add_mapped_tasklet(
        "species",
        {"s": f"0:{species}"},
        {"x": dace.Memlet("q[s, k, p]"), "f": dace.Memlet("flux[s, k, p]"), "y": dace.Memlet("w[k, p]")},
        "o = (x + f) * y",
        {"o": dace.Memlet("flux[s, k + 1, p]")},
        external_edges=True,
    )
    state = sdfg.add_state()
    entry, exit_ = state.add_map("columns", {"p": "0:P"})
    nested = state.add_nested_sdfg(body, {"q", "w", "flux"}, {"flux"}, {str(name): name for name in body.free_symbols})
    for name, shape in shapes.items():
        whole = dace.Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(state.add_read(name), entry, nested, dst_conn=name, memlet=whole)
    state.add_memlet_path(
        nested,
        exit_,
        state.add_write("flux"),
        src_conn="flux",
        memlet=dace.Memlet.from_array("flux", sdfg.arrays["flux"]),
    )
    sdfg.validate()
    return sdfg


def atom_gathers(atom_plane: bool = False) -> dace.SDFG:
    """newdxx_g's shape: a map over atoms whose nested body sweeps planes over every G-vector, gathering from the
    atom's own row of ``table`` (the level alone) into the atom's slice of ``out`` at an offset the body is handed
    (the plane alone, as ``deexx[ijkb0 + ih]``). ``atom_plane`` adds a second plane over the atom's own count,
    ``0:na + 1``, which differs per atom, the way newdxx_g's projector plane does."""
    sdfg = dace.SDFG("atom_gathers")
    for name, shape, dtype in (("table", [NAT, M], dace.float64), ("idx", [G], dace.int64), ("w", [G], dace.float64)):
        sdfg.add_array(name, shape, dtype)
    sdfg.add_symbol("G", dace.int32)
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


# Reproducer: the columns ran in order around a team over the species per level, 3.6 times slower than 1.1.10
def test_a_column_map_sweeping_its_levels_stays_a_map():
    """Demoted, the level loop would still run between the columns and the species: the columns only lose their team."""
    sdfg = column_sweeps()
    assert demote_strided_level_maps(sdfg) == 0
    rng = np.random.default_rng(2)
    q, w, flux = rng.random((3, 6, 11)), rng.random((6, 11)), rng.random((3, 7, 11))
    expected = flux.copy()
    for k in range(6):
        expected[:, k + 1] = (q[:, k] + expected[:, k]) * w[k]
    sdfg(q=q, w=w, flux=flux, M=3, L=6, P=11)
    np.testing.assert_allclose(flux, expected)


def test_a_column_map_whose_repeated_plane_fills_the_team_is_demoted():
    """The same nest over a million species: each run of the plane alone is worth a team."""
    assert demote_strided_level_maps(column_sweeps(species=1 << 20)) == 1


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


def repeated_fold(name: str, trips: str = "5", target: str = "rho[g]") -> dace.SDFG:
    """``map a: { s = 2 * w[a]; map g: target += s * p[g, a] }``, the few ``a`` contiguous in ``p``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("w", [trips], dace.float64)
    sdfg.add_array("p", [N, trips], dace.float64)
    sdfg.add_array("rho", [trips, N] if "a," in target else [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    atoms, atoms_exit = state.add_map("atoms", {"a": f"0:{trips}"}, schedule=dtypes.ScheduleType.Default)
    grid, grid_exit = state.add_map("grid", {"g": "0:N"}, schedule=dtypes.ScheduleType.Default)
    weight = state.add_tasklet("weight", {"i"}, {"o"}, "o = 2 * i")
    fold = state.add_tasklet("fold", {"x", "y"}, {"o"}, "o = x * y")
    value = state.add_access("s")
    state.add_memlet_path(state.add_read("w"), atoms, weight, dst_conn="i", memlet=dace.Memlet("w[a]"))
    state.add_edge(weight, "o", value, None, dace.Memlet("s[0]"))
    state.add_memlet_path(value, grid, fold, dst_conn="x", memlet=dace.Memlet("s[0]"))
    state.add_memlet_path(state.add_read("p"), atoms, grid, fold, dst_conn="y", memlet=dace.Memlet("p[g, a]"))
    memlet = dace.Memlet(target, wcr=SUM)
    state.add_memlet_path(fold, grid_exit, atoms_exit, state.add_write("rho"), src_conn="o", memlet=memlet)
    sdfg.validate()
    return sdfg


def map_params(sdfg: dace.SDFG) -> list[tuple[str, ...]]:
    return sorted(tuple(n.map.params) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def test_the_team_shares_the_long_axis_out_once_and_repeats_inside():
    sdfg = repeated_fold("few_trips_inside")
    finalize_for_target(sdfg, "cpu", validate=True)
    teams = [
        (tuple(n.map.params), state.entry_node(n), state.parent_graph)
        for n, state in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Multicore
    ]
    # One team, opened once: no map and no loop around it
    assert len(teams) == 1 and "a" not in teams[0][0] and teams[0][1:] == (None, sdfg), teams

    rng = np.random.default_rng(0)
    w, p, rho = rng.random(5), rng.random((1000, 5)), np.ones(1000)
    sdfg(w=w, p=p, rho=rho, N=1000)
    np.testing.assert_allclose(rho, 1 + 2 * p @ w, rtol=1e-12)


# Reproducer: the atoms stayed outside as a loop, each trip read the whole table again (qe_addusxx_g, 64 threads: 8.1 ms,
# 5.9 ms in 1.1.10)
def test_few_iterations_that_repeat_a_long_fold_are_no_level_loop():
    sdfg = repeated_fold("few_trips_values")
    assert demote_strided_level_maps(sdfg) == 0
    sdfg.validate()
    assert map_params(sdfg) == [("a",), ("a", "g")]


def assert_refused_unchanged(sdfg: dace.SDFG) -> None:
    [state] = sdfg.states()
    atoms = next(n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry))
    before = sdfg.hash_sdfg()
    assert not collapse_with_repeated_fold(sdfg, state, atoms)
    assert sdfg.hash_sdfg() == before


@pytest.mark.parametrize(
    ("trips", "target"),
    [("N", "rho[g]"), ("5", "rho[a, g]"), ("5", "rho[0]")],
    ids=["many_trips", "own_rows", "shared_element"],
)
def test_other_nests_stay(trips: str, target: str):
    """Many iterations feed the team themselves, a target they index is no repetition, and a fold into one element
    is no share of the long map."""
    sdfg = repeated_fold(f"few_trips_stay_{trips}_{len(target)}", trips, target)
    assert_refused_unchanged(sdfg)


def test_a_value_the_values_read_too_leaves_the_graph_as_it_was():
    """``s`` also feeds a second value: nested, the values would write and read it."""
    sdfg = repeated_fold("few_trips_shared_value")
    sdfg.add_scalar("t", dace.float64, transient=True)
    [state] = sdfg.states()
    value = next(n for n in state.data_nodes() if n.data == "s")
    grid = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == "grid")
    fold = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "fold")
    square, second = state.add_tasklet("square", {"i"}, {"o"}, "o = i * i"), state.add_access("t")
    state.add_edge(value, None, square, "i", dace.Memlet("s[0]"))
    state.add_edge(square, "o", second, None, dace.Memlet("t[0]"))
    fold.add_in_connector("z")
    fold.code.as_string = "o = x * y + z"
    state.add_memlet_path(second, grid, fold, dst_conn="z", memlet=dace.Memlet("t[0]"))
    sdfg.validate()
    assert_refused_unchanged(sdfg)


@dace.program
def edge_and_cell_planes(
    vn: dace.float64[B, L, P], w: dace.float64[C, L, P], edges: dace.float64[B, L, P], cells: dace.float64[C, L, P]
):
    """One level map over the planes of edges and those of cells, as two level maps of ICON's velocity tendencies fuse."""
    for jk in dace.map[0:L]:
        edges[:, jk, :] = vn[:, jk, :] * 2.0
        cells[:, jk, :] = w[:, jk, :] + 1.0


@pytest.mark.parametrize("cells, loops", [(C, 2), (B + 1, 1)], ids=["unrelated blocks", "one block more"])
def test_planes_without_a_common_outer_axis_get_a_level_loop_each(cells, loops):
    """In one loop, planes over ``B x P`` and ``C x P`` left the threads only the ``P`` axis both have."""
    sdfg = edge_and_cell_planes.to_sdfg(simplify=True)
    sdfg.name = f"edge_and_cell_planes_{loops}"
    sdfg.replace("C", cells)
    assert demote_strided_level_maps(sdfg) == 1
    assert sum(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions()) == loops


def test_edge_and_cell_blocks_are_shared_out():
    """Each parallel loop runs over the blocks of its own planes, and the values stay."""
    sdfg = edge_and_cell_planes.to_sdfg(simplify=True)
    demote_strided_level_maps(sdfg)
    finalize_for_target(sdfg, "cpu")
    shared = {
        str(size)
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.CPU_Multicore
        for size in node.map.range.size()[:1]
    }
    assert {"B", "C"} <= shared and "P" not in shared
    rng = np.random.default_rng(0)
    vn, w = rng.random((6, 5, 8)), rng.random((9, 5, 8))
    edges, cells = np.zeros_like(vn), np.zeros_like(w)
    sdfg(vn=vn, w=w, edges=edges, cells=cells, B=6, C=9, L=5, P=8)
    np.testing.assert_array_equal(edges, vn * 2.0)
    np.testing.assert_array_equal(cells, w + 1.0)


if __name__ == "__main__":
    test_a_row_map_over_csr_segments_stays_a_map()
    test_an_atom_map_over_small_planes_stays_a_map()
    test_an_atom_map_gathering_its_own_row_is_demoted()
    test_an_atom_map_with_one_per_atom_plane_is_still_demoted()
    test_an_atom_map_whose_only_level_invariant_plane_is_small_stays_a_map()
    test_a_level_map_whose_only_plane_reduces_into_its_element_stays_a_map()
    test_a_column_map_sweeping_its_levels_stays_a_map()
    test_a_column_map_whose_repeated_plane_fills_the_team_is_demoted()
    test_a_level_map_over_contiguous_planes_is_demoted_for_the_gpu()
    test_the_offload_runs_a_demoted_level_loop_inside_its_plane_kernel()
    test_a_map_over_the_contiguous_axis_stays_the_gpu_kernel()
    test_a_row_map_reducing_into_its_own_element_stays_the_gpu_kernel()
    test_a_level_map_with_per_level_work_feeding_its_plane_collapses_for_the_gpu()
    test_the_team_shares_the_long_axis_out_once_and_repeats_inside()
    test_few_iterations_that_repeat_a_long_fold_are_no_level_loop()
    for case in (("N", "rho[g]"), ("5", "rho[a, g]"), ("5", "rho[0]")):
        test_other_nests_stay(*case)
    test_a_value_the_values_read_too_leaves_the_graph_as_it_was()
    test_planes_without_a_common_outer_axis_get_a_level_loop_each(C, 2)
    test_planes_without_a_common_outer_axis_get_a_level_loop_each(B + 1, 1)
    test_edge_and_cell_blocks_are_shared_out()
