# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``ExpandConstantTables``: a constant lookup table reads as its values, so no index is read from data."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.fold_constant_tables import affine_table

N = dace.symbol("N", dace.int64, positive=True)


@dace.program
def face_normal(x: dace.float64[N, 8], pf: dace.float64[N, 8]):
    area = 0.5 * (x[:, 1] + x[:, 5] - x[:, 4] - x[:, 0])
    corners = np.empty((4,), dtype=np.int64)
    corners[0] = 0
    corners[1] = 4
    corners[2] = 5
    corners[3] = 1
    for i in range(4):
        pf[:, corners[i]] = pf[:, corners[i]] + area


@dace.program
def strided_gather(x: dace.float64[N, 24], out: dace.float64[N, 12]):
    lanes = np.empty((12,), dtype=np.int64)
    lanes[0] = 1
    lanes[1] = 3
    lanes[2] = 5
    lanes[3] = 7
    lanes[4] = 9
    lanes[5] = 11
    lanes[6] = 13
    lanes[7] = 15
    lanes[8] = 17
    lanes[9] = 19
    lanes[10] = 21
    lanes[11] = 23
    for e in range(N):
        for j in range(12):
            out[e, j] = 2.0 * x[e, lanes[j]]


@dace.program
def long_table(x: dace.float64[N, 12], out: dace.float64[N]):
    order = np.empty((12,), dtype=np.int64)
    order[0] = 3
    order[1] = 0
    order[2] = 7
    order[3] = 1
    order[4] = 11
    order[5] = 2
    order[6] = 9
    order[7] = 4
    order[8] = 10
    order[9] = 5
    order[10] = 8
    order[11] = 6
    for k in range(12):
        out[:] = out[:] * 0.5 + x[:, order[k]]


OFFSETS = np.array([0, 4, 5], dtype=np.int64)


@dace.program
def offsets_broadcast(idx: dace.int64[N], out: dace.int64[N, 3]):
    out[:] = idx[:, None] + OFFSETS[None, :]


def table_reads(sdfg: dace.SDFG, name: str) -> int:
    """Reads of ``name`` left anywhere: memlets of it, and interstate assignments naming it."""
    memlets = sum(1 for n, owner in sdfg.all_nodes_recursive() if isinstance(n, nodes.AccessNode) and n.data == name)
    edges = sum(
        1
        for sd in sdfg.all_sdfgs_recursive()
        for e in sd.all_interstate_edges()
        for v in e.data.assignments.values()
        if f"{name}[" in v
    )
    return memlets + edges


def test_a_face_scatter_through_a_corner_table_is_one_element_map():
    """lulesh's face normals: the 4-trip loop over ``corners = {0, 4, 5, 1}`` read the corner from a table, so it
    stayed a sequential loop around a nested SDFG with one map over the elements per corner, and the face area went
    through an array. Unrolled, each corner is a literal: one map over the elements holds the area and all four
    updates."""
    sdfg = canonicalize(face_normal.to_sdfg(simplify=True), target="cpu")
    assert table_reads(sdfg, "corners") == 0
    assert "corners" not in sdfg.constants, "a table nothing reads is no constant left to declare"
    assert not any(isinstance(n, nodes.NestedSDFG) for n, owner in sdfg.all_nodes_recursive())
    maps = [n for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and s.entry_node(n) is None]
    assert len(maps) == 1 and str(maps[0].map.range) == "0:N", maps
    rng = np.random.default_rng(0)
    x, pf = rng.random((9, 8)), rng.random((9, 8))
    want = pf.copy()
    area = 0.5 * (x[:, 1] + x[:, 5] - x[:, 4] - x[:, 0])
    for c in (0, 4, 5, 1):
        want[:, c] += area
    sdfg(x=x, pf=pf, N=9)
    assert np.allclose(pf, want)


def test_an_affine_table_reads_as_its_index_and_the_loop_stays_rolled():
    """cp2k's ``np.arange`` tables: ``lanes[j] = 2 * j + 1`` reads as that line, so a loop of 12 trips, past the unroll
    limit, keeps its form and reads ``x[e, 2 * j + 1]``."""
    sdfg = canonicalize(strided_gather.to_sdfg(simplify=True), target="cpu")
    assert table_reads(sdfg, "lanes") == 0
    x, out = np.random.default_rng(1).random((5, 24)), np.zeros((5, 12))
    sdfg(x=x, out=out, N=5)
    assert np.allclose(out, 2.0 * x[:, 1::2])


def test_a_table_longer_than_the_unroll_limit_stays_read():
    """Twelve trips exceed the unroll limit (10): the loop stays rolled and keeps reading its table."""
    sdfg = canonicalize(long_table.to_sdfg(simplify=True), target="cpu")
    assert table_reads(sdfg, "order") > 0
    x, out = np.random.default_rng(2).random((4, 12)), np.ones(4)
    want = out.copy()
    for k in (3, 0, 7, 1, 11, 2, 9, 4, 10, 5, 8, 6):
        want = want * 0.5 + x[:, k]
    sdfg(x=x, out=out, N=4)
    assert np.allclose(out, want)


def test_a_map_reading_a_short_table_at_its_parameter_unrolls_that_dimension():
    """A broadcast against ``{0, 4, 5}`` is a map over ``0:N`` times ``0:3`` reading the table at its second parameter.
    The three-trip dimension splits off and unrolls: each copy adds its literal, and no table is left to declare
    (a kernel then needs no device copy of it)."""
    sdfg = offsets_broadcast.to_sdfg(simplify=True)
    (name,) = [k for k in sdfg.arrays if k.startswith("__g_")]
    # As HB's CPF cache stores a closure array: a transient whose value lives in ``constants_prop``
    sdfg.arrays[name].transient = True
    sdfg.add_constant(name, OFFSETS, sdfg.arrays[name])
    sdfg = canonicalize(sdfg, target="cpu")
    tables = [k for k, v in sdfg.constants.items() if np.ndim(v) == 1]
    assert not tables, tables
    assert table_reads(sdfg, name) == 0
    idx, out = np.arange(7, dtype=np.int64) * 10, np.zeros((7, 3), dtype=np.int64)
    sdfg(idx=idx, out=out, N=7)
    assert np.array_equal(out, idx[:, None] + OFFSETS[None, :])


def test_an_affine_table_is_its_line():
    assert affine_table(np.array([0, 1, 2])) == (1, 0)
    assert affine_table(np.array([5, 3, 1])) == (-2, 5)
    assert affine_table(np.array([7])) == (0, 7)
    assert affine_table(np.array([0, 4, 5, 1])) is None
    assert affine_table(np.array([0.0, 1.0])) is None


if __name__ == "__main__":
    test_a_face_scatter_through_a_corner_table_is_one_element_map()
    test_an_affine_table_reads_as_its_index_and_the_loop_stays_rolled()
    test_a_table_longer_than_the_unroll_limit_stays_read()
    test_a_map_reading_a_short_table_at_its_parameter_unrolls_that_dimension()
    test_an_affine_table_is_its_line()
