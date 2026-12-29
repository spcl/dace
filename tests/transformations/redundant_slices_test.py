# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import warnings

import numpy as np
import pytest

import dace
from dace import data, nodes
from dace import graphlib as nx
from dace.sdfg import utils as sdutil
from dace.transformation.dataflow import RedundantReadSlice, RedundantWriteSlice


def _count_views(sdfg: dace.SDFG) -> int:
    num = 0
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, nodes.AccessNode) and isinstance(sdfg.arrays[n.data], data.View):
            num += 1
    return num


@dace.program
def jacobi1d_half(TMAX: dace.int32, A: dace.float32[12], B: dace.float32[12]):
    for _ in range(TMAX):
        B[1:-1] = 0.3333 * (A[:-2] + A[1:-1] + A[2:])


def test_read_slice():
    sdfg = jacobi1d_half.to_sdfg(simplify=False)
    num_views_before = _count_views(sdfg)
    if num_views_before != 3:
        warnings.Warn(
            "Incorrect number of Views detected. Please ensure that the test is compatible with this DaCe version."
        )
    sdfg.apply_transformations_repeated(RedundantReadSlice)
    num_views_after = _count_views(sdfg)
    assert num_views_after == 0


@dace.program
def jacobi1d_half2(TMAX: dace.int32, A: dace.float32[12, 12, 12], B: dace.float32[12]):
    for _ in range(TMAX):
        B[1:-1] = 0.3333 * (A[:-2, 3, 4] + A[5, 1:-1, 6] + A[7, 8, 2:])


def test_read_slice2():
    sdfg = jacobi1d_half2.to_sdfg(simplify=False)
    num_views_before = _count_views(sdfg)
    if num_views_before != 3:
        warnings.Warn(
            "Incorrect number of Views detected. Please ensure that the test is compatible with this DaCe version."
        )
    sdfg.apply_transformations_repeated(RedundantReadSlice)
    num_views_after = _count_views(sdfg)
    assert num_views_after == 0


@dace.program
def write_slice(A: dace.float32[10]):
    B = A[2:8]
    B[:] = np.pi


def test_write_slice():
    sdfg = write_slice.to_sdfg(simplify=False)
    num_views_before = _count_views(sdfg)
    if num_views_before == 0:
        warnings.Warn(
            "Incorrect number of Views detected. Please ensure that the test is compatible with this DaCe version."
        )
    sdfg.apply_transformations_repeated(RedundantWriteSlice)
    num_views_after = _count_views(sdfg)
    assert num_views_after == 0


@dace.program
def write_slice2(A: dace.float32[10, 10, 10]):
    B1 = A[2:8, 3, 4]
    B2 = A[5, 2:8, 6]
    B3 = A[7, 8, 2:8]
    B1[:] = np.pi
    B2[:] = np.pi
    B3[:] = np.pi


def test_write_slice2():
    sdfg = write_slice2.to_sdfg(simplify=False)
    num_views_before = _count_views(sdfg)
    if num_views_before == 0:
        warnings.Warn(
            "Incorrect number of Views detected. Please ensure that the test is compatible with this DaCe version."
        )
    sdfg.apply_transformations_repeated(RedundantWriteSlice)
    num_views_after = _count_views(sdfg)
    assert num_views_after == 0


@pytest.mark.parametrize("with_subset", (False, True))
def test_view_slice_detect_simple(with_subset):
    adesc = dace.float64[1, 1]
    vdesc = dace.data.View.view(dace.float64[1])

    if with_subset:
        subset = dace.Memlet("A[0, 0]").subset
    else:
        subset = None

    mapping, unsqueezed, squeezed = sdutil.map_view_to_array(vdesc, adesc, subset)
    assert mapping == {0: 0}
    assert len(unsqueezed) == 0
    assert tuple(squeezed) == (1,)


@pytest.mark.parametrize("with_subset", (False, True))
def test_view_slice_detect_complex(with_subset):
    M = dace.symbol("M")
    N = dace.symbol("N")
    K = dace.symbol("K")

    adesc = dace.float64[2, 2, 1, 1, N]
    adesc.strides = [5 * M * N * K, M * N * K, M * N, 1, N]
    vdesc = dace.data.View.view(
        dace.data.Array(dace.float64, [2, 1, 2, 1, N, 1], strides=[5 * M * N * K, M * N * K, M * N * K, M * N, N, N])
    )

    if with_subset:
        subset = dace.Memlet("A[0:2, 3:5, i, j, 0:M]").subset
    else:
        subset = None

    mapping, unsqueezed, squeezed = sdutil.map_view_to_array(vdesc, adesc, subset)
    assert mapping == {0: 0, 2: 1, 3: 2, 4: 4}
    assert tuple(unsqueezed) == (1, 5)
    assert tuple(squeezed) == (3,)


def test_view_slice_detect_nonslice():
    # Constant values
    assert (
        sdutil.map_view_to_array(dace.float64[60], dace.float64[30, 2], dace.subsets.Range([(0, 29, 1), (0, 0, 1)]))
        is None
    )

    # Symbolic values
    M, N, K = (dace.symbol(s) for s in "MNK")
    assert (
        sdutil.map_view_to_array(
            dace.float64[M * N], dace.float64[M, N], dace.subsets.Range([(0, M - 1, 1), (0, N - 1, 1)])
        )
        is None
    )
    assert (
        sdutil.map_view_to_array(
            dace.float64[K], dace.float64[M, N], dace.subsets.Range([(0, M - 1, 1), (0, N - 1, 1)])
        )
        is None
    )

    # A[2, 0:K] -> V[0:K]
    mapping, unsq, sq = sdutil.map_view_to_array(
        dace.float64[K], dace.float64[M, N], dace.subsets.Range([(2, 2, 1), (0, K - 1, 1)])
    )
    assert mapping == {0: 1}
    assert len(unsq) == 0
    assert tuple(sq) == (0,)


def test_strided_slice_of_a_slice_keeps_its_step():
    """A strided slice of a slice must keep its step when the intermediate view is removed.

    ``RemoveSliceView`` composed the two subsets from the inner one's offset and SIZE. That drops
    its step and re-derives the end as ``offset + size - 1``, so ``image[0:N, 0:N][:, 0:2*h:2]``
    folded into ``image[0:N, 0:h]`` -- the first half of every row instead of its even columns, an
    access of the right shape over the wrong elements.
    """
    N = dace.symbol("N", dtype=dace.int64)
    H = dace.symbol("H", dtype=dace.int64)

    @dace.program
    def even_columns_of_a_block(image: dace.float64[N, N], out: dace.float64[N, H]):
        block = image[0:N, 0:N]
        out[:] = block[:, 0 : 2 * H : 2]

    sdfg = even_columns_of_a_block.to_sdfg(simplify=True)
    reads = [
        e.data.subset
        for st in sdfg.states()
        for e in st.edges()
        if e.data is not None and e.data.data == "image" and e.data.subset is not None
    ]
    assert reads, "expected at least one read of the viewed array"
    assert any(r.ranges[1][2] == 2 for r in reads), f"the composed read must keep step 2, got {[str(r) for r in reads]}"


def test_a_view_a_nested_sdfg_reads_under_renamed_symbols_is_kept():
    """``v = A[3, S:N]`` read whole by a nested SDFG whose connector is ``[N - S0]`` with ``S0 -> S``: the connector
    describes the view, so folding the view would leave it describing ``A`` (aes_graupel ``__inl1_flux_7``)."""
    from dace.sdfg.propagation import propagate_memlets_state
    from dace.transformation.dataflow import RemoveSliceView

    N, S, S0 = (dace.symbol(name) for name in ("N", "S", "S0"))
    inner = dace.SDFG("reads_a_view")
    inner.add_symbol("S0", dace.int32)
    inner.add_array("v", [N - S0], dace.float64)
    inner.add_array("o", [N - S0], dace.float64)
    inner.add_state().add_mapped_tasklet(
        "copy", {"i": "0:N-S0"}, {"x": dace.Memlet("v[i]")}, "y = x", {"y": dace.Memlet("o[i]")}, external_edges=True
    )
    sdfg = dace.SDFG("view_into_renamed_nest")
    sdfg.add_array("A", [4, N], dace.float64)
    sdfg.add_symbol("S", dace.int32)
    sdfg.add_array("O", [N - S], dace.float64)
    sdfg.add_view("v", [N - S], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("v")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet("A[3, S:N] -> [0:N-S]"))
    nest = state.add_nested_sdfg(inner, {"v"}, {"o"}, {"N": "N", "S0": "S"})
    state.add_edge(view, None, nest, "v", dace.Memlet("v[0:N-S]"))
    state.add_edge(nest, "o", state.add_write("O"), None, dace.Memlet("O[0:N-S]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(RemoveSliceView)

    (edge,) = state.in_edges(nest)
    assert inner.arrays["v"].is_equivalent(sdfg.arrays[edge.data.data], symbol_mapping=nest.symbol_mapping), edge.data
    propagate_memlets_state(sdfg, state)


def test_a_write_slice_behind_an_ordering_edge_keeps_its_producer_ordered():
    """``A[:, :] = 1`` then ``A[1, :] = 2`` through a write view ``V`` that an empty memlet orders behind the whole
    write. Removing ``V`` makes the map writing it write ``A`` itself, so that map, not only the access node, has to
    stay behind the whole write, or the whole write overwrites the row."""
    sdfg = dace.SDFG("write_slice_behind_ordering")
    sdfg.add_array("A", [3, 8], dace.float64)
    sdfg.add_view("V", [8], dace.float64)
    state = sdfg.add_state()
    whole = state.add_access("A")
    state.add_mapped_tasklet(
        "whole",
        {"i": "0:3", "k": "0:8"},
        {},
        "y = 1.0",
        {"y": dace.Memlet("A[i, k]")},
        output_nodes={"A": whole},
        external_edges=True,
    )
    view = state.add_access("V")
    _, part_entry, _ = state.add_mapped_tasklet(
        "part",
        {"k": "0:8"},
        {},
        "y = 2.0",
        {"y": dace.Memlet("V[k]")},
        output_nodes={"V": view},
        external_edges=True,
    )
    state.add_nedge(whole, view, dace.Memlet())
    out = state.add_write("A")
    state.add_edge(view, "views", out, None, dace.Memlet(data="A", subset="1, 0:8", other_subset="0:8"))
    sdfg.validate()

    RedundantWriteSlice.apply_to(sdfg, in_array=view, out_array=out)
    sdfg.validate()
    assert "V" not in sdfg.arrays
    assert nx.has_path(state.nx, whole, part_entry), "the map writing the row must follow the whole write"

    a = np.zeros((3, 8))
    sdfg(A=a)
    expected = np.ones((3, 8))
    expected[1, :] = 2.0
    assert np.array_equal(a, expected)


def test_a_read_slice_ahead_of_an_ordering_edge_keeps_its_readers_ordered():
    """``B[:] = A[1, :]`` through a read view ``V``, then ``A[:, :] = 5`` held behind ``V`` by an empty memlet.
    Removing ``V`` makes the map reading it read ``A`` itself, so the overwrite has to wait for that map, not only
    for the access node, or the map reads the overwritten row."""
    sdfg = dace.SDFG("read_slice_ahead_of_ordering")
    sdfg.add_array("A", [3, 8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_view("V", [8], dace.float64)
    state = sdfg.add_state()
    source = state.add_read("A")
    view = state.add_access("V")
    state.add_edge(source, None, view, "views", dace.Memlet(data="A", subset="1, 0:8", other_subset="0:8"))
    _, _, use_exit = state.add_mapped_tasklet(
        "use",
        {"k": "0:8"},
        {"x": dace.Memlet("V[k]")},
        "y = x",
        {"y": dace.Memlet("B[k]")},
        input_nodes={"V": view},
        external_edges=True,
    )
    _, over_entry, _ = state.add_mapped_tasklet(
        "over", {"i": "0:3", "k": "0:8"}, {}, "y = 5.0", {"y": dace.Memlet("A[i, k]")}, external_edges=True
    )
    state.add_nedge(view, over_entry, dace.Memlet())
    sdfg.validate()

    RedundantReadSlice.apply_to(sdfg, in_array=source, out_array=view)
    sdfg.validate()
    assert "V" not in sdfg.arrays
    assert nx.has_path(state.nx, use_exit, over_entry), "the overwrite must wait for the map reading the row"

    a = np.arange(24, dtype=np.float64).reshape(3, 8)
    b = np.zeros(8)
    row = a[1, :].copy()
    sdfg(A=a, B=b)
    assert np.array_equal(b, row) and np.all(a == 5.0)


if __name__ == "__main__":
    test_read_slice()
    test_read_slice2()
    test_write_slice()
    test_write_slice2()
    test_view_slice_detect_simple(False)
    test_view_slice_detect_simple(True)
    test_view_slice_detect_complex(False)
    test_view_slice_detect_complex(True)
    test_view_slice_detect_nonslice()
    test_strided_slice_of_a_slice_keeps_its_step()
    test_a_view_a_nested_sdfg_reads_under_renamed_symbols_is_kept()
    test_a_write_slice_behind_an_ordering_edge_keeps_its_producer_ordered()
    test_a_read_slice_ahead_of_an_ordering_edge_keeps_its_readers_ordered()
