# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``MapFusionVertical`` fuses an intermediate the first Map reads and writes other than point-wise (a row recurrence)
in place, without privatizing it, when no other iteration of the first Map writes what the second reads."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.transformation.dataflow import MapFusionVertical
from dace.transformation.helpers import nest_state_subgraph

N = dace.symbol("N")
SIZE = 24


def top_level_maps(sdfg: dace.SDFG) -> int:
    return sum(
        1 for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.MapEntry) and st.entry_node(n) is None
    )


@dace.program
def recurrence_then_offset_reader(p0: dace.float64[N], q: dace.float64[N, N]):
    p = np.empty((N, N), dtype=np.float64)
    for i in dace.map[0:N]:
        p[i, 0] = p0[i]
        for j in range(1, N):
            p[i, j] = 0.5 * p[i, j - 1] + 1.0
    for k in dace.map[0:N]:
        for j in range(1, N):
            q[k, j] = q[k, j - 1] + p[k, j - 1]


@dace.program
def reader_of_the_row_above(p0: dace.float64[N], q: dace.float64[N, N]):
    p = np.empty((N, N), dtype=np.float64)
    for i in dace.map[0:N]:
        p[i, 0] = p0[i]
        for j in range(1, N):
            p[i, j] = 0.5 * p[i, j - 1] + 1.0
    for i in dace.map[1:N]:
        for j in range(1, N):
            q[i, j] = q[i, j - 1] + p[i - 1, j]


@dace.program
def recurrence_after_its_first_column(p0: dace.float64[N], q: dace.float64[N, N]):
    p = np.empty((N, N), dtype=np.float64)
    for i in dace.map[0:N]:
        p[i, 0] = p0[i]
    for i in dace.map[0:N]:
        for j in range(1, N):
            p[i, j] = 0.5 * p[i, j - 1] + 1.0
    for k in dace.map[0:N]:
        for j in range(1, N):
            q[k, j] = q[k, j - 1] + p[k, j - 1]


def rows_reference(p0: np.ndarray, q: np.ndarray) -> None:
    p = np.empty((len(p0), len(p0)))
    p[:, 0] = p0
    for j in range(1, len(p0)):
        p[:, j] = 0.5 * p[:, j - 1] + 1.0
    for j in range(1, len(p0)):
        q[:, j] = q[:, j - 1] + p[:, j - 1]


def test_a_row_recurrence_and_its_reader_fuse_in_place():
    sdfg = recurrence_then_offset_reader.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 1
    assert top_level_maps(sdfg) == 1
    # Not privatized: the fused body reads and writes the original ``p``
    assert not any(name.startswith("__map_fusion_") for name in sdfg.arrays)
    sdfg.validate()
    rng = np.random.default_rng(0)
    p0, q = rng.random(SIZE), rng.random((SIZE, SIZE))
    expected = q.copy()
    rows_reference(p0, expected)
    sdfg(p0=p0, q=q, N=SIZE)
    assert np.allclose(q, expected)


def test_a_reader_of_elements_another_map_wrote_fuses_in_place():
    """The recurrence writes ``p[i, 1:N]``, the reader reads ``p[i, 0:N-1]``: no producer covers the read, but in place
    the first column comes from memory, which no other iteration writes (NestForge #27)."""
    sdfg = recurrence_after_its_first_column.to_sdfg(simplify=True)
    # The recurrence and its reader; the first column stays its own map
    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 1
    assert top_level_maps(sdfg) == 2
    sdfg.validate()
    rng = np.random.default_rng(0)
    p0, q = rng.random(SIZE), rng.random((SIZE, SIZE))
    expected = q.copy()
    rows_reference(p0, expected)
    sdfg(p0=p0, q=q, N=SIZE)
    assert np.allclose(q, expected)


def test_a_read_another_writer_of_the_node_produced_is_refused():
    """``m0`` writes row 0 and ``m1`` row 1 of one node; the in-place reader of row 0 must not fuse with ``m1``, whose
    fused body would read row 0 unordered with ``m0``'s write (CloudSC's ``zqlhs``)."""
    sdfg = dace.SDFG("sibling_writer")
    for name, shape in (("a", [N]), ("p", [3, N]), ("q", [N])):
        sdfg.add_array(name, shape, dace.float64)
    state = sdfg.add_state()
    p_in, p_mid = state.add_access("p"), state.add_access("p")
    state.add_mapped_tasklet(
        "m0",
        dict(i="0:N"),
        dict(x=dace.Memlet("a[i]")),
        "y = x",
        dict(y=dace.Memlet("p[0, i]")),
        output_nodes=dict(p=p_mid),
        external_edges=True,
    )
    # Reads row 2 and writes row 1: not point-wise, so the fusion is in place
    first = state.add_mapped_tasklet(
        "m1",
        dict(i="0:N"),
        dict(x=dace.Memlet("p[2, i]")),
        "y = x + 1",
        dict(y=dace.Memlet("p[1, i]")),
        input_nodes=dict(p=p_in),
        output_nodes=dict(p=p_mid),
        external_edges=True,
    )[2]
    reader = state.add_mapped_tasklet(
        "reader",
        dict(i="0:N"),
        dict(x=dace.Memlet("p[0, i]")),
        "y = 2 * x",
        dict(y=dace.Memlet("q[i]")),
        input_nodes=dict(p=p_mid),
        external_edges=True,
    )[1]
    sdfg.validate()
    assert not MapFusionVertical.can_be_applied_to(sdfg, first_map_exit=first, array=p_mid, second_map_entry=reader)


def test_a_reader_of_another_iterations_row_is_refused():
    sdfg = reader_of_the_row_above.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 0
    assert top_level_maps(sdfg) == 2


@dace.program
def scale_in_place_then_read(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        A[i] = A[i] * 2
    for i in dace.map[0:N]:
        B[i] = A[i] + 1


def test_maps_whose_bodies_are_nested_sdfgs_fuse_through_an_array_the_first_updates_point_wise():
    """A nested body reading and writing ``A[i]`` updates one element per iteration, not the whole array."""
    sdfg = scale_in_place_then_read.to_sdfg(simplify=True)
    state = sdfg.start_block
    for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
        body = [n for n in state.scope_children()[entry] if n is not state.exit_node(entry)]
        nest_state_subgraph(sdfg, state, SubgraphView(state, body))
    propagate_memlets_sdfg(sdfg)
    A, B = np.random.rand(SIZE), np.zeros(SIZE)
    expected = A * 2 + 1

    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 1

    assert top_level_maps(sdfg) == 1
    sdfg(A=A, B=B, N=SIZE)
    assert np.allclose(B, expected)


def updates_of_one_column(name: str, shift: int) -> dace.SDFG:
    """Two Maps updating ``a[i, 1]``, the second reading ``a[i + shift, 1]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [SIZE + 1, 3], dace.float64)
    sdfg.add_array("c", [SIZE], dace.float64)
    state = sdfg.add_state()
    chain = [state.add_access("a") for copy in range(3)]
    state.add_mapped_tasklet(
        "first",
        {"i": f"0:{SIZE}"},
        {"p": dace.Memlet("a[i, 1]"), "q": dace.Memlet("c[i]")},
        "o = p * q + 1",
        {"o": dace.Memlet("a[i, 1]")},
        input_nodes={"a": chain[0]},
        output_nodes={"a": chain[1]},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "second",
        {"j": f"0:{SIZE}"},
        {"p": dace.Memlet(f"a[j + {shift}, 1]")},
        "o = p * 2",
        {"o": dace.Memlet("a[j, 1]")},
        input_nodes={"a": chain[1]},
        output_nodes={"a": chain[2]},
        external_edges=True,
    )
    return sdfg


def relaxed_fusion() -> MapFusionVertical:
    return MapFusionVertical(relaxed_dataflow=True)


def test_two_updates_of_one_container_fuse_in_place():
    sdfg = updates_of_one_column("two_updates", 0)
    assert sdfg.apply_transformations_repeated(relaxed_fusion()) == 1
    sdfg.validate()
    assert top_level_maps(sdfg) == 1
    array, factor = np.arange(3.0 * (SIZE + 1)).reshape(SIZE + 1, 3), np.arange(1.0, SIZE + 1)
    expected = array.copy()
    expected[:-1, 1] = (expected[:-1, 1] * factor + 1) * 2
    sdfg(a=array, c=factor)
    assert np.array_equal(array, expected)


def test_an_update_reading_another_iteration_stays_apart():
    sdfg = updates_of_one_column("shifted_updates", 1)
    assert sdfg.apply_transformations_repeated(relaxed_fusion()) == 0


def test_a_piece_computed_from_an_earlier_piece_fuses_without_a_cycle():
    """Three Maps write columns 0, 1, 2 of ``a``, each from the columns before it: fused in place, the second fusion
    finds two pieces of ``a`` in the body, one computed from the other."""
    sdfg = dace.SDFG("pieces_of_one_container")
    sdfg.add_transient("a", [SIZE, 3], dace.float64)
    sdfg.add_array("out", [SIZE, 3], dace.float64)
    sdfg.add_array("c", [SIZE], dace.float64)
    state = sdfg.add_state()
    chain = [state.add_access("a") for copy in range(3)]
    state.add_mapped_tasklet(
        "first", {"i": f"0:{SIZE}"}, {"q": dace.Memlet("c[i]")}, "o = q + 1", {"o": dace.Memlet("a[i, 0]")},
        output_nodes={"a": chain[0]}, external_edges=True,
    )  # fmt: skip
    state.add_mapped_tasklet(
        "second", {"i": f"0:{SIZE}"}, {"p": dace.Memlet("a[i, 0]")}, "o = -p", {"o": dace.Memlet("a[i, 1]")},
        input_nodes={"a": chain[0]}, output_nodes={"a": chain[1]}, external_edges=True,
    )  # fmt: skip
    state.add_mapped_tasklet(
        "third", {"i": f"0:{SIZE}"}, {"p": dace.Memlet("a[i, 0]"), "r": dace.Memlet("a[i, 1]")}, "o = p - 2 * r",
        {"o": dace.Memlet("a[i, 2]")}, input_nodes={"a": chain[1]}, output_nodes={"a": chain[2]}, external_edges=True,
    )  # fmt: skip
    state.add_nedge(chain[2], state.add_access("out"), dace.Memlet(f"a[0:{SIZE}, 0:3]"))
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(relaxed_fusion(), validate_all=True) == 2
    assert top_level_maps(sdfg) == 1
    array, values = np.zeros((SIZE, 3)), np.arange(1.0, SIZE + 1)
    sdfg(out=array, c=values)
    assert np.array_equal(array, np.stack([values + 1, -(values + 1), 3 * (values + 1)], axis=1))


def two_updates_and_a_reader(name: str, shift: int) -> dace.SDFG:
    """Two Maps updating ``a[i, 1]`` of an argument, a third writing ``a[k, 2]`` from ``a[k + shift, 1]``."""
    sdfg = updates_of_one_column(name, 0)
    state = sdfg.start_block
    last = next(n for n in state.sink_nodes() if isinstance(n, nodes.AccessNode) and n.data == "a")
    state.add_mapped_tasklet(
        "third", {"k": f"0:{SIZE}"}, {"p": dace.Memlet(f"a[k + {shift}, 1]")}, "o = p + 3",
        {"o": dace.Memlet("a[k, 2]")}, input_nodes={"a": last}, output_nodes={"a": state.add_access("a")},
        external_edges=True,
    )  # fmt: skip
    return sdfg


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_third_map_fuses_into_two_updates_fused_in_place():
    """The first fusion leaves a node of argument ``a`` inside the body; the third Map still fuses."""
    sdfg = two_updates_and_a_reader("three_updates", 0)
    assert sdfg.apply_transformations_repeated(relaxed_fusion(), validate_all=True) == 2
    assert top_level_maps(sdfg) == 1
    array, factor = np.arange(3.0 * (SIZE + 1)).reshape(SIZE + 1, 3), np.arange(1.0, SIZE + 1)
    expected = array.copy()
    expected[:-1, 1] = (expected[:-1, 1] * factor + 1) * 2
    expected[:-1, 2] = expected[:-1, 1] + 3
    sdfg(a=array, c=factor)
    assert np.array_equal(array, expected)


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_third_map_reading_another_iteration_stays_apart():
    sdfg = two_updates_and_a_reader("three_shifted_updates", 1)
    assert sdfg.apply_transformations_repeated(relaxed_fusion(), validate_all=True) == 1
    assert top_level_maps(sdfg) == 2
    array, factor = np.arange(3.0 * (SIZE + 1)).reshape(SIZE + 1, 3), np.arange(1.0, SIZE + 1)
    expected = array.copy()
    expected[:-1, 1] = (expected[:-1, 1] * factor + 1) * 2
    expected[:-1, 2] = expected[1:, 1] + 3
    sdfg(a=array, c=factor)
    assert np.array_equal(array, expected)


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_pieces_that_tile_no_box_fuse_in_place():
    """The first Map updates rows 0 and 2 of argument ``a`` (no box without row 1), the second writes row 1 from them:
    cloudsc's ``zsolqa[4, 0, i]`` and ``zsolqa[0, 4, i]``."""
    sdfg = dace.SDFG("pieces_with_a_hole")
    sdfg.add_array("a", [3, SIZE], dace.float64)
    sdfg.add_array("c", [SIZE], dace.float64)
    state = sdfg.add_state()
    chain = [state.add_access("a") for copy in range(3)]
    state.add_mapped_tasklet(
        "first", {"i": f"0:{SIZE}"},
        {"p0": dace.Memlet("a[0, i]"), "p2": dace.Memlet("a[2, i]"), "q": dace.Memlet("c[i]")},
        "o0 = p0 + q\no2 = p2 * q", {"o0": dace.Memlet("a[0, i]"), "o2": dace.Memlet("a[2, i]")},
        input_nodes={"a": chain[0]}, output_nodes={"a": chain[1]}, external_edges=True,
    )  # fmt: skip
    state.add_mapped_tasklet(
        "second", {"j": f"0:{SIZE}"}, {"p0": dace.Memlet("a[0, j]"), "p2": dace.Memlet("a[2, j]")},
        "o = p0 - p2", {"o": dace.Memlet("a[1, j]")}, input_nodes={"a": chain[1]}, output_nodes={"a": chain[2]},
        external_edges=True,
    )  # fmt: skip
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(relaxed_fusion(), validate_all=True) == 1
    assert top_level_maps(sdfg) == 1
    # The write-back names the two rows, not the box over all three
    exit_node = next(n for n in state.nodes() if isinstance(n, nodes.MapExit))
    assert sorted(str(e.data.subset) for e in state.in_edges(exit_node)) == ["0, i", "1, i", "2, i"]
    rng = np.random.default_rng(0)
    array, factor = rng.random((3, SIZE)), rng.random(SIZE)
    expected = array.copy()
    expected[0] += factor
    expected[2] *= factor
    expected[1] = expected[0] - expected[2]
    sdfg(a=array, c=factor)
    assert np.allclose(array, expected)


@dace.program
def scaled_by_the_old_sum(x: dace.float64[N], s: dace.float64[1], t: dace.float64[N]):
    part = np.empty((N,), dtype=np.float64)
    for i in dace.map[0:N]:
        part[i] = x[i] * s[0]
    for i in dace.map[0:N]:
        t[i] = part[i]
        with dace.tasklet:
            v << part[i]
            o >> s(1, lambda a, b: a + b)[0]
            o = v


# Reproducer (never remove): the reader of one element fused with the map that adds into it, and read partial sums
# (review of MapFusionVertical)
def test_a_reader_of_an_element_the_second_map_accumulates_stays_apart():
    sdfg = scaled_by_the_old_sum.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(MapFusionVertical)
    x, s, t = np.arange(SIZE, dtype=np.float64), np.ones(1), np.zeros(SIZE)
    sdfg(x=x, s=s, t=t, N=SIZE)
    np.testing.assert_array_equal(t, x)
    assert s[0] == 1.0 + x.sum()


if __name__ == "__main__":
    test_a_row_recurrence_and_its_reader_fuse_in_place()
    test_a_reader_of_elements_another_map_wrote_fuses_in_place()
    test_a_read_another_writer_of_the_node_produced_is_refused()
    test_a_reader_of_another_iterations_row_is_refused()
    test_maps_whose_bodies_are_nested_sdfgs_fuse_through_an_array_the_first_updates_point_wise()
    test_two_updates_of_one_container_fuse_in_place()
    test_an_update_reading_another_iteration_stays_apart()
    test_a_piece_computed_from_an_earlier_piece_fuses_without_a_cycle()
    test_a_third_map_fuses_into_two_updates_fused_in_place()
    test_a_third_map_reading_another_iteration_stays_apart()
    test_pieces_that_tile_no_box_fuse_in_place()
    test_a_reader_of_an_element_the_second_map_accumulates_stays_apart()
