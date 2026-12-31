# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the ``InsertExplicitCopies`` pass."""

import copy as _copy

import numpy as np
import pytest

import dace
from dace import nodes
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.memlet import Memlet
from dace.sdfg import utils as sdutils
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from tests.corpus.polybench.datamining.correlation import correlation
from tests.corpus.polybench.datamining.correlation import init_array as _correlation_init_array
from tests.corpus.polybench.datamining.covariance import covariance
from tests.corpus.polybench.datamining.covariance import init_array as _covariance_init_array
from tests.corpus.polybench.stencils.fdtd_2d import fdtd2d
from tests.corpus.polybench.stencils.fdtd_2d import init_array as _fdtd2d_init_array


def _wcr_edges(sdfg):
    """``(state, edge)`` for every edge still carrying a WCR."""
    return [(st, e) for st in sdfg.states() for e in st.edges() if e.data.wcr is not None]


def _is_copy(node) -> bool:
    """A copy the pass inserted: a ``CopyLibraryNode``, or the assignment tasklet a one-element copy is."""
    return isinstance(node, CopyLibraryNode) or (
        isinstance(node, nodes.Tasklet) and CopyLibraryNode.INPUT_CONNECTOR_NAME in node.in_connectors
    )


def _count_copy_nodes(sdfg):
    """Count inserted copies across all states (recursive)."""
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if _is_copy(n))


def _count_direct_copy_edges(sdfg):
    """Count AccessNode -> AccessNode non-empty edges (recursive)."""
    count = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for e in state.edges():
                if (
                    isinstance(e.src, nodes.AccessNode)
                    and isinstance(e.dst, nodes.AccessNode)
                    and not e.data.is_empty()
                ):
                    count += 1
    return count


def _assert_no_other_subset(sdfg: dace.SDFG) -> None:
    """Assert no data-movement memlet still carries an ``other_subset`` after copy-node insertion.

    View-defining (alias) edges are excluded: they reference the underlying buffer rather than
    moving data, so ``InsertExplicitCopies`` correctly leaves them direct with ``other_subset``
    intact (mirrors the pass's own view-edge skip); a copy would change the SDFG's semantics.
    """
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for edge in state.edges():
                memlet = edge.data
                if memlet.is_empty():
                    continue
                if any(
                    isinstance(an, nodes.AccessNode)
                    and isinstance(nsdfg.arrays[an.data], dace.data.View)
                    and sdutils.get_view_edge(state, an) is edge
                    for an in (edge.src, edge.dst)
                ):
                    continue
                assert memlet.other_subset is None, (
                    f"Memlet on edge {edge.src}->{edge.dst} in SDFG '{nsdfg.name}' still "
                    f"has other_subset={memlet.other_subset}; expected None after copy insertion."
                )


def _assert_no_copynd(sdfg: dace.SDFG) -> None:
    """Assert ``generate_code`` emits no ``dace::CopyND`` template instantiations."""
    sdfg.expand_library_nodes()
    for obj in sdfg.generate_code():
        code = obj.code if isinstance(obj.code, str) else getattr(obj.code, "code", str(obj.code))
        assert "CopyND<" not in code, f"unexpected CopyND in code object {obj.title}"


def _build_copy_sdfg(name, arrays, edge_memlet):
    """Build an SDFG with two AccessNodes wired by a single edge."""
    sdfg = dace.SDFG(name)
    for arr_name, shape, storage in arrays:
        sdfg.add_array(arr_name, shape, dace.float64, storage)
    st = sdfg.add_state("s")
    src = st.add_access(arrays[0][0])
    dst = st.add_access(arrays[1][0])
    st.add_edge(src, None, dst, None, edge_memlet)
    return sdfg, st, src, dst


def _assert_copy_storages(sdfg, src_storage, dst_storage):
    """Assert that every CopyLibraryNode in ``sdfg`` has the given storages."""
    found = False
    for n, parent in sdfg.all_nodes_recursive():
        if isinstance(n, CopyLibraryNode):
            assert n.src_storage(parent) == src_storage
            assert n.dst_storage(parent) == dst_storage
            found = True
    assert found, "No CopyLibraryNode found in SDFG"


def _compile_and_run(sdfg, inputs):
    sdfg.expand_library_nodes()
    exe = sdfg.compile()
    exe(**inputs)


def test_insert_cpu_to_cpu_1d():
    """CPU_Heap -> CPU_Heap 1D copy."""
    cpu = dace.StorageType.CPU_Heap
    sdfg, _, _, _ = _build_copy_sdfg(
        "insert_cpu_cpu_1d", [("A", [100], cpu), ("B", [100], cpu)], Memlet("A[10:60]", other_subset="20:70")
    )

    assert _count_direct_copy_edges(sdfg) == 1
    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    assert _count_direct_copy_edges(sdfg) == 0
    assert _count_copy_nodes(sdfg) == 1
    _assert_copy_storages(sdfg, cpu, cpu)

    A = np.arange(100, dtype=np.float64)
    B = np.zeros(100, dtype=np.float64)
    _compile_and_run(sdfg, dict(A=A, B=B))
    np.testing.assert_array_equal(B[20:70], A[10:60])
    assert np.all(B[:20] == 0) and np.all(B[70:] == 0)


def test_insert_cpu_to_cpu_2d_slice():
    """CPU 2D slice copy with explicit other_subset."""
    cpu = dace.StorageType.CPU_Heap
    sdfg, _, _, _ = _build_copy_sdfg(
        "insert_cpu_2d",
        [("A", [10, 20], cpu), ("B", [10, 20], cpu)],
        Memlet(data="A", subset="2:8, 5:15", other_subset="0:6, 0:10"),
    )

    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    assert _count_direct_copy_edges(sdfg) == 0
    assert _count_copy_nodes(sdfg) == 1

    A = np.arange(200, dtype=np.float64).reshape(10, 20).copy()
    B = np.zeros((10, 20), dtype=np.float64)
    _compile_and_run(sdfg, dict(A=A, B=B))
    np.testing.assert_array_equal(B[0:6, 0:10], A[2:8, 5:15])


@pytest.mark.parametrize(
    "sdfg_name,memlet",
    [
        ("insert_other_dst", Memlet(data="B", subset="0:8", other_subset="2:10")),
        ("insert_other_src", Memlet(data="A", subset="2:10", other_subset="0:8")),
    ],
    ids=["data_is_dst", "data_is_src"],
)
def test_insert_other_subset_data_convention(sdfg_name, memlet):
    """Both memlet conventions yield the same copy ``_in=A[2:10]``, ``_out=B[0:8]`` with no ``other_subset``."""
    cpu = dace.StorageType.CPU_Heap
    sdfg, st, _, _ = _build_copy_sdfg(sdfg_name, [("A", [20], cpu), ("B", [20], cpu)], memlet)

    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    assert _count_copy_nodes(sdfg) == 1

    for n in st.nodes():
        if isinstance(n, CopyLibraryNode):
            in_m = list(st.in_edges(n))[0].data
            out_m = list(st.out_edges(n))[0].data
            assert in_m.data == "A" and str(in_m.subset) == "2:10"
            assert in_m.other_subset is None
            assert out_m.data == "B" and str(out_m.subset) == "0:8"
            assert out_m.other_subset is None
            break

    A = np.arange(20, dtype=np.float64)
    B = np.full(20, -1.0, dtype=np.float64)
    _compile_and_run(sdfg, dict(A=A, B=B))
    np.testing.assert_array_equal(B[0:8], A[2:10])
    assert np.all(B[8:] == -1.0)


def test_insert_cpu_to_cpu_full_array():
    """Full array copy."""
    cpu = dace.StorageType.CPU_Heap
    sdfg, _, _, _ = _build_copy_sdfg("insert_full", [("A", [64], cpu), ("B", [64], cpu)], Memlet("A[0:64]"))

    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    A = np.arange(64, dtype=np.float64)
    B = np.zeros(64, dtype=np.float64)
    _compile_and_run(sdfg, dict(A=A, B=B))
    np.testing.assert_array_equal(B, A)


def test_insert_multiple_copies_same_state():
    """Two copies in the same state: A->B and A->C."""
    sdfg = dace.SDFG("insert_multi")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [32], dace.float64, dace.StorageType.CPU_Heap)
    st = sdfg.add_state("s")
    a = st.add_access("A")
    b = st.add_access("B")
    c = st.add_access("C")
    st.add_edge(a, None, b, None, Memlet("A[0:32]"))
    st.add_edge(a, None, c, None, Memlet("A[0:32]"))

    result = InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    assert result == 2
    assert _count_copy_nodes(sdfg) == 2

    A = np.arange(32, dtype=np.float64)
    B = np.zeros(32, dtype=np.float64)
    C = np.zeros(32, dtype=np.float64)
    _compile_and_run(sdfg, dict(A=A, B=B, C=C))
    np.testing.assert_array_equal(B, A)
    np.testing.assert_array_equal(C, A)


def test_insert_empty_memlet_skipped():
    """Empty memlets (control edges) are not replaced."""
    cpu = dace.StorageType.CPU_Heap
    sdfg, _, _, _ = _build_copy_sdfg("insert_empty", [("A", [10], cpu), ("B", [10], cpu)], Memlet())

    result = InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    assert result is None
    assert _count_copy_nodes(sdfg) == 0


def test_insert_no_copies_returns_none():
    """If there are no copy edges, return None."""
    sdfg = dace.SDFG("no_copies")
    sdfg.add_array("A", [10], dace.float64, dace.StorageType.CPU_Heap)
    st = sdfg.add_state("s")
    a = st.add_access("A")
    t = st.add_tasklet("noop", {"_in"}, {"_out"}, "_out = _in + 1")
    a2 = st.add_access("A")
    st.add_edge(a, None, t, "_in", Memlet("A[0]"))
    st.add_edge(t, "_out", a2, None, Memlet("A[0]"))

    result = InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    assert result is None


def test_insert_nested_sdfg():
    """Copy inside a nested SDFG is also replaced."""
    inner = dace.SDFG("inner")
    inner.add_array("X", [20], dace.float64, dace.StorageType.CPU_Heap)
    inner.add_array("Y", [20], dace.float64, dace.StorageType.CPU_Heap)
    ist = inner.add_state("is")
    x = ist.add_access("X")
    y = ist.add_access("Y")
    ist.add_edge(x, None, y, None, Memlet("X[0:20]"))

    outer = dace.SDFG("outer")
    outer.add_array("A", [20], dace.float64, dace.StorageType.CPU_Heap)
    outer.add_array("B", [20], dace.float64, dace.StorageType.CPU_Heap)
    ost = outer.add_state("os")
    nsdfg = ost.add_nested_sdfg(inner, {"X"}, {"Y"})
    a = ost.add_access("A")
    b = ost.add_access("B")
    ost.add_edge(a, None, nsdfg, "X", Memlet("A[0:20]"))
    ost.add_edge(nsdfg, "Y", b, None, Memlet("B[0:20]"))

    result = InsertExplicitCopies().apply_pass(outer, {})
    _assert_no_other_subset(outer)
    assert result == 1
    assert _count_copy_nodes(outer) == 1


def _count_nested_sdfgs(sdfg):
    """Count NestedSDFGs in ``sdfg`` (top level only -- not recursive into them)."""
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))


def test_single_element_copies_expand_to_tasklets_no_nested_sdfg():
    """Single-element copies expand to direct ``_cpy_out = _cpy_in`` Tasklets, never a NestedSDFG.

    The ``MappedTasklet`` path would build a 0-D map for these and crash
    propagation, so routing must short-circuit to the ``Tasklet`` impl.
    """
    cpu = dace.StorageType.CPU_Heap
    pinned = dace.StorageType.CPU_Pinned
    register = dace.StorageType.Register
    gpu = dace.StorageType.GPU_Global

    sdfg = dace.SDFG("scalar_copies")
    sdfg.add_array("c_in", [1], dace.float64, cpu)
    sdfg.add_array("c_out", [1], dace.float64, pinned)
    sdfg.add_array("r_in", [1], dace.float64, register, transient=True)
    sdfg.add_array("r_out", [1], dace.float64, register, transient=True)

    st = sdfg.add_state("s")
    c_in = st.add_access("c_in")
    c_out = st.add_access("c_out")
    r_in = st.add_access("r_in")
    r_out = st.add_access("r_out")
    st.add_edge(c_in, None, c_out, None, Memlet("c_in[0]"))
    st.add_edge(r_in, None, r_out, None, Memlet("r_in[0]"))

    InsertExplicitCopies().apply_pass(sdfg, {})
    assert _count_copy_nodes(sdfg) == 2

    sdfg.expand_library_nodes()

    assert _count_nested_sdfgs(sdfg) == 0, (
        "Single-element copies should expand to a direct Tasklet, not a NestedSDFG. "
        f"Found {_count_nested_sdfgs(sdfg)} NestedSDFG(s) after expansion."
    )

    tasklets = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet)]
    assert any("_cpy_out = _cpy_in" in t.code.as_string for t in tasklets), (
        f"Expected at least one ``_cpy_out = _cpy_in`` Tasklet from CopyLibraryNode expansion; "
        f"got tasklets with code: {[t.code.as_string for t in tasklets]}"
    )


def test_insert_validates_after_pass():
    """SDFG passes validation after InsertExplicitCopies."""
    cpu = dace.StorageType.CPU_Heap
    sdfg, _, _, _ = _build_copy_sdfg("validate_after", [("A", [100], cpu), ("B", [100], cpu)], Memlet("A[0:100]"))

    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    sdfg.validate()


def _make_view_round_trip_sdfg(name, *, dst_side=False):
    """Build a round-trip through ``A_view``, a 5x6 view of the 4x5x6 array ``A``.

    Source-side (default) flows ``A[1] -> A_view -> other``; dst-side flows
    ``other -> A_view -> A[1]`` (view aliases the write target).

    :returns: ``(sdfg, state, a, view, other)`` -- ``a`` is the 4x5x6 array, ``other`` the 5x6 one.
    """
    cpu = dace.StorageType.CPU_Heap
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4, 5, 6], dace.float64, storage=cpu)
    sdfg.add_view("A_view", [5, 6], dace.float64, storage=cpu)
    sdfg.add_array("other", [5, 6], dace.float64, storage=cpu)
    st = sdfg.add_state("s")
    a, v, o = st.add_access("A"), st.add_access("A_view"), st.add_access("other")
    if dst_side:
        st.add_edge(o, None, v, None, Memlet("other[0:5, 0:6]"))
        st.add_edge(v, None, a, None, Memlet("A[1, 0:5, 0:6]"))
    else:
        st.add_edge(a, None, v, None, Memlet("A[1, 0:5, 0:6]"))
        st.add_edge(v, None, o, None, Memlet("A_view[0:5, 0:6]"))
    return sdfg, st, a, v, o


def test_insert_view_src_round_trip_lifts_movement_edge():
    """``A -> A_view -> sink``: alias edge kept, movement edge lifted to ``A -> A_view -> Copy -> sink``."""
    sdfg, st, a, v, out = _make_view_round_trip_sdfg("view_src_movement")
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()

    assert v in st.nodes(), "the view must be preserved as a copy endpoint"
    assert _count_copy_nodes(sdfg) == 1
    a_out = list(st.out_edges(a))
    assert len(a_out) == 1 and a_out[0].dst is v, "alias edge A -> A_view must be untouched"
    v_out = list(st.out_edges(v))
    assert len(v_out) == 1 and isinstance(v_out[0].dst, CopyLibraryNode)
    assert isinstance(list(st.in_edges(out))[0].src, CopyLibraryNode)


def test_insert_view_src_round_trip_numerical():
    """The copy lifted onto a source-side view reads the viewed slice correctly end to end."""
    sdfg, st, a, v, out = _make_view_round_trip_sdfg("view_src_numerical")
    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_copynd(sdfg)

    A = np.arange(4 * 5 * 6, dtype=np.float64).reshape(4, 5, 6).copy()
    other = np.zeros((5, 6), dtype=np.float64)
    sdfg(A=A, other=other)
    np.testing.assert_array_equal(other, A[1])


def test_insert_view_dst_round_trip_numerical():
    """``other -> A_view -> A``: the view aliases the write target, is preserved, and data lands in ``A[1]``."""
    sdfg, st, a, v, o = _make_view_round_trip_sdfg("view_dst_numerical", dst_side=True)
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()
    assert v in st.nodes(), "the view must be preserved as a copy endpoint"
    assert _count_copy_nodes(sdfg) == 1

    _assert_no_copynd(sdfg)
    other = np.arange(5 * 6, dtype=np.float64).reshape(5, 6).copy()
    A = np.zeros((4, 5, 6), dtype=np.float64)
    sdfg(A=A, other=other)
    np.testing.assert_array_equal(A[1], other)
    assert np.all(A[0] == 0) and np.all(A[2:] == 0)


def test_insert_self_copy_subset_is_src_side():
    """Self-copy ``p -> p``: ``subset`` maps to ``_in`` (src), ``other_subset`` to ``_out`` (dst).

    Which side ``subset`` names is carried by the memlet's own ``_is_data_src`` flag, never derivable
    from the endpoint names -- and for a self-copy both endpoints match ``memlet.data``, so
    ``try_initialize`` defaults the flag to src-relative. Reading the pair positionally instead
    reverses the copy, which is why the run below is part of the test: it pins the direction against
    the generator rather than against the pass's own bookkeeping."""
    sdfg = dace.SDFG("self_copy_subset_src")
    sdfg.add_array("p", [4, 5], dace.float64)

    st = sdfg.add_state("s")
    a = st.add_access("p")
    b = st.add_access("p")
    st.add_edge(a, None, b, None, Memlet(data="p", subset="0:4, 4", other_subset="0:4, 3"))

    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()

    copies = [n for n in st.nodes() if isinstance(n, CopyLibraryNode)]
    assert len(copies) == 1
    cn = copies[0]
    in_e = [e for e in st.in_edges(cn) if e.dst_conn == CopyLibraryNode.INPUT_CONNECTOR_NAME][0]
    out_e = [e for e in st.out_edges(cn) if e.src_conn == CopyLibraryNode.OUTPUT_CONNECTOR_NAME][0]

    assert str(in_e.data.subset) == "0:4, 4", f"src side should read column 4 (subset); got {in_e.data.subset}"
    assert str(out_e.data.subset) == "0:4, 3", f"dst side should write column 3 (other_subset); got {out_e.data.subset}"

    p = np.arange(20, dtype=np.float64).reshape(4, 5).copy()
    expected = p.copy()
    expected[:, 3] = expected[:, 4]
    _compile_and_run(sdfg, dict(p=p))
    np.testing.assert_array_equal(p, expected)


@pytest.mark.parametrize(
    "memlet", ["[0:4, 3] -> p[0:4, 4]", "p[0:4, 3] -> [0:4, 4]"], ids=["data_is_dst", "data_is_src"]
)
def test_insert_self_copy_direction(memlet):
    """Self-copy ``p -> p``: both endpoints match ``data``, so the memlet's ``_is_data_src`` decides which of
    ``subset``/``other_subset`` is the source (as in copy-edge codegen); reversing them would silently produce a
    backwards copy."""
    sdfg = dace.SDFG("self_copy_direction")
    sdfg.add_array("p", [4, 5], dace.float64)

    st = sdfg.add_state("s")
    a = st.add_access("p")
    b = st.add_access("p")
    st.add_edge(a, None, b, None, Memlet(memlet))

    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()

    copies = [n for n in st.nodes() if isinstance(n, CopyLibraryNode)]
    assert len(copies) == 1
    cn = copies[0]
    in_e = [e for e in st.in_edges(cn) if e.dst_conn == CopyLibraryNode.INPUT_CONNECTOR_NAME][0]
    out_e = [e for e in st.out_edges(cn) if e.src_conn == CopyLibraryNode.OUTPUT_CONNECTOR_NAME][0]

    assert str(in_e.data.subset) == "0:4, 3", f"src side should read column 3; got {in_e.data.subset}"
    assert str(out_e.data.subset) == "0:4, 4", f"dst side should write column 4; got {out_e.data.subset}"


def _check_reshape_copy(sdfg, dst_name, dst_shape):
    """Assert the SDFG validates and the single lifted ``CopyLibraryNode`` output memlet spans the full ``dst_shape``."""
    sdfg.validate()
    copies = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CopyLibraryNode)]
    assert len(copies) == 1, f"expected exactly one CopyLibraryNode, got {len(copies)}"
    cn = copies[0]
    parent = next(p for n, p in sdfg.all_nodes_recursive() if n is cn)
    out_e = [e for e in parent.out_edges(cn) if e.src_conn == CopyLibraryNode.OUTPUT_CONNECTOR_NAME][0]
    assert out_e.data.data == dst_name
    assert str(out_e.data.subset) == ", ".join(f"0:{s}" for s in dst_shape), (
        f"dst memlet subset should span full {dst_shape}, got {out_e.data.subset}"
    )


def _run_reshape_copy_test(prefix, src_shape, dst_shape):
    """Build ``A[full] -> B`` (no other_subset), lift, and assert the derived destination range spans all of ``B``."""
    cpu = dace.StorageType.CPU_Heap
    sdfg, _, _, _ = _build_copy_sdfg(
        f"{prefix}_{len(src_shape)}_to_{len(dst_shape)}",
        [("A", src_shape, cpu), ("B", dst_shape, cpu)],
        Memlet(data="A", subset=", ".join(f"0:{s}" for s in src_shape)),
    )
    InsertExplicitCopies().apply_pass(sdfg, {})
    _check_reshape_copy(sdfg, "B", dst_shape)


@pytest.mark.parametrize(
    "src_shape,dst_shape",
    [
        ([8, 12, 5, 3], [96, 5, 3]),  # collapse leading two: einsum_blas test_4x4 pattern
        ([8, 10, 12], [80, 12]),  # collapse leading two: einsum_blas test_3x2 pattern
        ([8, 12, 5, 3], [8, 60, 3]),  # collapse middle two
        ([2, 3, 4, 5], [6, 20]),  # double collapse: dims 0-1 and dims 2-3
        ([8, 12, 5, 3], [1440]),  # full flatten
    ],
)
def test_insert_consecutive_collapse_reshape(src_shape, dst_shape):
    """Collapsing contiguous source dims derives a full-destination subset, not the rank-mismatched ``src_subset``."""
    _run_reshape_copy_test("reshape_collapse", src_shape, dst_shape)


@pytest.mark.parametrize(
    "src_shape,dst_shape",
    [
        ([80, 12], [8, 10, 12]),  # split leading dim
        ([96, 5, 3], [8, 12, 5, 3]),  # split leading dim
        ([1440], [8, 12, 5, 3]),  # full unflatten
        ([6, 20], [2, 3, 4, 5]),  # double split
    ],
)
def test_insert_consecutive_split_reshape(src_shape, dst_shape):
    """Inverse split case: a higher-rank destination by splitting source dims, via the same symmetric code path."""
    _run_reshape_copy_test("reshape_split", src_shape, dst_shape)


@pytest.mark.parametrize(
    "src_shape,dst_shape",
    [
        ([8, 1, 12], [8, 12]),  # squeeze a length-1 dim
        ([8, 12, 1, 5], [96, 5]),  # squeeze + collapse
        ([1, 96, 5, 3], [8, 12, 5, 3]),  # leading 1 + split
    ],
)
def test_insert_reshape_with_squeezed_ones(src_shape, dst_shape):
    """Unit-length dims on either side are ignored when matching a consecutive collapse or split."""
    _run_reshape_copy_test("reshape_squeeze", src_shape, dst_shape)


def test_insert_view_rewrite_is_idempotent_under_repeated_apply():
    """Repeated ``apply_pass`` calls do not accumulate extra ``CopyLibraryNode``s; the only remaining ``AN -> AN``
    edge is the view's alias edge, so later runs are no-ops."""
    sdfg, st, _, _, _ = _make_view_round_trip_sdfg("view_rewrite_idempotent")
    p = InsertExplicitCopies()
    p.apply_pass(sdfg, {})
    n_after_first = _count_copy_nodes(sdfg)
    assert n_after_first == 1

    for _ in range(5):
        p.apply_pass(sdfg, {})

    assert _count_copy_nodes(sdfg) == n_after_first
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "sdfg_name,src_name,src_storage,dst_name,dst_storage,size",
    [
        ("insert_cpu_gpu", "H", dace.StorageType.CPU_Heap, "G", dace.StorageType.GPU_Global, 64),
        ("insert_gpu_cpu", "G", dace.StorageType.GPU_Global, "H", dace.StorageType.CPU_Heap, 64),
        ("insert_gpu_gpu", "A", dace.StorageType.GPU_Global, "B", dace.StorageType.GPU_Global, 128),
    ],
    ids=["cpu_to_gpu", "gpu_to_cpu", "gpu_to_gpu"],
)
def test_insert_cross_storage_transfer(sdfg_name, src_name, src_storage, dst_name, dst_storage, size):
    """Structural check for cross-storage (CPU<->GPU, GPU<->GPU) transfers."""
    sdfg, _, _, _ = _build_copy_sdfg(
        sdfg_name, [(src_name, [size], src_storage), (dst_name, [size], dst_storage)], Memlet(f"{src_name}[0:{size}]")
    )

    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_no_other_subset(sdfg)
    assert _count_copy_nodes(sdfg) == 1
    assert _count_direct_copy_edges(sdfg) == 0
    _assert_copy_storages(sdfg, src_storage, dst_storage)


_N = dace.symbol("_N")


def test_iec_skips_array_to_view_edge():
    """An AccessNode -> View edge is left direct (no ``CopyLibraryNode`` inserted)."""
    sdfg = dace.SDFG("skip_array_to_view")
    sdfg.add_array("A", [4, 5, 6], dace.float64)
    sdfg.add_view("Av", [5, 6], dace.float64)
    state = sdfg.add_state()
    a = state.add_access("A")
    v = state.add_access("Av")
    state.add_edge(a, None, v, None, Memlet("A[1, 0:5, 0:6]"))
    InsertExplicitCopies().apply_pass(sdfg, {})
    assert _count_copy_nodes(sdfg) == 0
    in_e = list(state.in_edges(v))
    assert len(in_e) == 1 and in_e[0].src is a


def test_iec_round_trip_view_lifts_one_copy():
    """An A -> View -> sink round-trip lifts one ``CopyLibraryNode``, keeps the View, and stays correct."""
    sdfg, state, _, v, _ = _make_view_round_trip_sdfg("round_trip_view")
    InsertExplicitCopies().apply_pass(sdfg, {})
    assert _count_copy_nodes(sdfg) == 1
    assert v in state.nodes()
    sdfg.validate()
    A = np.copy(np.arange(120, dtype=np.float64).reshape(4, 5, 6))
    other = np.zeros((5, 6), dtype=np.float64)
    sdfg(A=A, other=other)
    assert np.array_equal(other, A[1])


def test_iec_view_multiple_consumers_each_lifted():
    """Each movement edge off a multiply-consumed View is lifted; the View is kept."""
    sdfg, state, _, v, _ = _make_view_round_trip_sdfg("view_multiple_consumers")
    sdfg.add_array("also_reads", [5, 6], dace.float64, storage=dace.StorageType.CPU_Heap)
    state.add_edge(v, None, state.add_access("also_reads"), None, Memlet("A_view[0:5, 0:6]"))
    InsertExplicitCopies().apply_pass(sdfg, {})
    assert v in state.nodes()
    assert _count_copy_nodes(sdfg) == 2
    sdfg.validate()


def test_iec_skips_reshape_view_edge():
    """A reshape (rank-changing) AccessNode -> View edge is left direct with no ``CopyLibraryNode``."""
    sdfg = dace.SDFG("skip_reshape_view")
    sdfg.add_array("A", [2, 3, 4], dace.float64)
    sdfg.add_view("Av", [8, 3], dace.float64)
    state = sdfg.add_state()
    a = state.add_access("A")
    v = state.add_access("Av")
    state.add_edge(a, None, v, None, Memlet(data="A", subset="0:2, 0:3, 0:4", other_subset="0:8, 0:3"))
    InsertExplicitCopies().apply_pass(sdfg, {})
    assert _count_copy_nodes(sdfg) == 0


@pytest.mark.parametrize(
    "name,src_shape,dst_shape,subset,other_subset,expected",
    [
        # constant-index dims collapse to matching rank...
        ("const_first", [5, 4, 3], [4, 3], "2, 0:4, 0:3", "0:4, 0:3", lambda s: s[2]),
        ("const_middle", [4, 5, 3], [4, 3], "0:4, 2, 0:3", "0:4, 0:3", lambda s: s[:, 2, :]),
        # ...and volume-equal reshapes take the MappedTasklet rank-mismatch path.
        ("rank_change", [2, 3, 4], [8, 3], "0:2, 0:3, 0:4", "0:8, 0:3", lambda s: s.reshape(8, 3)),
        ("flatten", [4, 3], [12], "0:4, 0:3", "0:12", lambda s: s.reshape(12)),
    ],
)
def test_iec_array_to_array_rank_mismatch(name, src_shape, dst_shape, subset, other_subset, expected):
    """Rank-mismatched copies (constant-index collapse or volume-equal reshape) copy correctly."""
    default = dace.StorageType.Default
    sdfg, _, _, _ = _build_copy_sdfg(
        f"a2a_{name}",
        [("src", src_shape, default), ("dst", dst_shape, default)],
        Memlet(data="src", subset=subset, other_subset=other_subset),
    )
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()
    src = np.copy(np.arange(int(np.prod(src_shape)), dtype=np.float64).reshape(src_shape))
    dst = np.zeros(dst_shape, dtype=np.float64)
    sdfg(src=src, dst=dst)
    assert np.array_equal(dst, expected(src))


@dace.program
def _iec_pin_reshape_rank_change(A: dace.float64[2, 3, 4], B: dace.float64[8, 3]):
    C = np.reshape(A, [8, 3])
    B[:] += C


def test_iec_reshape_does_not_lift_view():
    """The pass does not lift a reshape view in a real program; output stays numerically correct."""
    sdfg = _iec_pin_reshape_rank_change.to_sdfg(simplify=True)
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()
    A = np.random.rand(2, 3, 4)
    B = np.random.rand(8, 3)
    expected = np.reshape(A, [8, 3]) + B
    sdfg(A=A, B=B)
    assert np.allclose(B, expected)


@dace.program
def _iec_pin_reinterpret_dtype(A: dace.int32[_N]):
    C = A.view(dace.int16)
    C[:] += 1


def test_iec_reinterpret_does_not_lift_view():
    """The pass does not lift a dtype-reinterpret view; output stays numerically correct."""
    sdfg = _iec_pin_reinterpret_dtype.to_sdfg(simplify=True)
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()
    A = np.random.randint(0, 262144, size=[10], dtype=np.int32)
    expected = np.copy(A)
    expected.view(np.int16)[:] += 1
    sdfg(A=A, _N=10)
    assert np.array_equal(A, expected)


# Map-staging lift: AN -> MapEntry/MapExit -> AN copies put a CopyLibraryNode INSIDE the map
# scope, wired directly to the map connector; outer-side Views stay in place; chained
# MapEntries/MapExits are followed via memlet_path; generated code emits no CopyND.

_CPU = dace.dtypes.StorageType.CPU_Heap
_N_STAGE = 128
_TILE = 32


def _build_stage_in_sdfg(name: str, with_view: bool = False) -> dace.SDFG:
    """Build ``A -> MapEntry -> local -> inner work -> B``, optionally with a View aliasing ``A``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("B", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("local", [_TILE], dace.float64, storage=_CPU, transient=True)
    if with_view:
        sdfg.add_view("Av", [_N_STAGE], dace.float64, storage=_CPU)

    state = sdfg.add_state("s")
    a = state.add_access("A")
    b = state.add_access("B")
    local = state.add_access("local")
    me, mx = state.add_map("tile", {"bi": f"0:{_N_STAGE}:{_TILE}"})

    if with_view:
        av = state.add_access("Av")
        state.add_edge(a, None, av, None, Memlet(f"A[0:{_N_STAGE}]"))
        state.add_memlet_path(av, me, local, memlet=Memlet(f"Av[bi:bi+{_TILE}]"))
    else:
        state.add_memlet_path(a, me, local, memlet=Memlet(f"A[bi:bi+{_TILE}]"))

    ime, imx = state.add_map("inner", {"ti": f"0:{_TILE}"})
    t = state.add_tasklet("incr", {"_in"}, {"_out"}, "_out = _in + 1.0")
    state.add_memlet_path(local, ime, t, dst_conn="_in", memlet=Memlet("local[ti]"))
    state.add_memlet_path(t, imx, mx, b, src_conn="_out", memlet=Memlet("B[bi+ti]"))
    return sdfg


def _build_stage_out_sdfg(name: str, with_view: bool = False) -> dace.SDFG:
    """Build ``A -> inner work -> local -> MapExit -> B``, optionally with a View aliasing ``B``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("B", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("local", [_TILE], dace.float64, storage=_CPU, transient=True)
    if with_view:
        sdfg.add_view("Bv", [_N_STAGE], dace.float64, storage=_CPU)

    state = sdfg.add_state("s")
    a = state.add_access("A")
    b = state.add_access("B")
    local = state.add_access("local")
    me, mx = state.add_map("tile", {"bi": f"0:{_N_STAGE}:{_TILE}"})

    ime, imx = state.add_map("inner", {"ti": f"0:{_TILE}"})
    t = state.add_tasklet("incr", {"_in"}, {"_out"}, "_out = _in + 1.0")
    state.add_memlet_path(a, me, ime, t, dst_conn="_in", memlet=Memlet("A[bi+ti]"))
    state.add_memlet_path(t, imx, local, src_conn="_out", memlet=Memlet("local[ti]"))

    if with_view:
        bv = state.add_access("Bv")
        state.add_memlet_path(local, mx, bv, memlet=Memlet(f"Bv[bi:bi+{_TILE}]"))
        state.add_edge(bv, None, b, None, Memlet(f"B[0:{_N_STAGE}]"))
    else:
        state.add_memlet_path(local, mx, b, memlet=Memlet(f"B[bi:bi+{_TILE}]"))
    return sdfg


def _find_libnode_and_scope(state):
    libnodes = [n for n in state.nodes() if _is_copy(n)]
    assert len(libnodes) == 1, f"expected exactly one copy, got {len(libnodes)}"
    cn = libnodes[0]
    return cn, state.entry_node(cn)


def _assert_lifted_libnode(state, side: str, expected_scope=None):
    """Assert exactly one libnode in ``state`` is inside a map scope and wired directly to it.

    :param side: ``'in'`` for stage-in (libnode input edge from MapEntry) or
        ``'out'`` for stage-out (libnode output edge to MapExit).
    :param expected_scope: optional MapEntry to require for the libnode's
        enclosing scope; when ``None``, any MapEntry passes.
    :returns: ``(libnode, enclosing_map_entry)``.
    """
    cn, parent = _find_libnode_and_scope(state)
    assert isinstance(parent, nodes.MapEntry), f"libnode parent scope is {type(parent).__name__}, expected MapEntry"
    if expected_scope is not None:
        assert parent is expected_scope, "libnode must sit in the expected (innermost) map scope"
    if side == "in":
        in_edges = [e for e in state.in_edges(cn) if e.dst_conn == CopyLibraryNode.INPUT_CONNECTOR_NAME]
        assert len(in_edges) == 1 and in_edges[0].src is parent, (
            "libnode's input must wire directly to the MapEntry connector"
        )
    else:
        out_edges = [e for e in state.out_edges(cn) if e.src_conn == CopyLibraryNode.OUTPUT_CONNECTOR_NAME]
        assert len(out_edges) == 1 and isinstance(out_edges[0].dst, nodes.MapExit), (
            "libnode's output must wire directly to the MapExit connector"
        )
    return cn, parent


def _run_and_check(sdfg: dace.SDFG, expected_b):
    A = np.arange(_N_STAGE, dtype=np.float64)
    B = np.zeros(_N_STAGE, dtype=np.float64)
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B, expected_b(A))


def test_lift_stage_in_copy():
    """``A -> MapEntry -> local`` lifts to a libnode INSIDE the map scope, wired directly to MapEntry."""
    sdfg = _build_stage_in_sdfg("stage_in")
    InsertExplicitCopies().apply_pass(sdfg, {})

    _assert_lifted_libnode(sdfg.start_state, side="in")
    _assert_no_copynd(sdfg)
    _run_and_check(sdfg, lambda A: A + 1.0)


def test_lift_stage_out_copy():
    """``local -> MapExit -> B`` lifts to a libnode INSIDE the map scope, wired directly to MapExit."""
    sdfg = _build_stage_out_sdfg("stage_out")
    InsertExplicitCopies().apply_pass(sdfg, {})

    _assert_lifted_libnode(sdfg.start_state, side="out")
    _assert_no_copynd(sdfg)
    _run_and_check(sdfg, lambda A: A + 1.0)


def test_a_container_passing_through_a_map_exit_is_not_a_copy():
    """The array a kernel writes slice by slice is the one its exit hands on; a copy of it onto itself would cover
    the whole array from one thread's slice."""
    sdfg = dace.SDFG("same_container_through_exit")
    sdfg.add_array("A", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("B", [_N_STAGE], dace.float64, storage=_CPU)
    state = sdfg.add_state("s")
    me, mx = state.add_map("tile", {"bi": f"0:{_N_STAGE}:{_TILE}"})
    ime, imx = state.add_map("inner", {"ti": f"0:{_TILE}"})
    t = state.add_tasklet("incr", {"_in"}, {"_out"}, "_out = _in + 1.0")
    written = state.add_access("B")
    state.add_memlet_path(state.add_access("A"), me, ime, t, dst_conn="_in", memlet=Memlet("A[bi+ti]"))
    state.add_memlet_path(t, imx, written, src_conn="_out", memlet=Memlet("B[bi+ti]"))
    state.add_memlet_path(written, mx, state.add_access("B"), memlet=Memlet(f"B[bi:bi+{_TILE}]"))
    sdfg.validate()

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert not [n for n in state.nodes() if isinstance(n, CopyLibraryNode)]
    assert not [e for e in state.edges() if isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.MapExit)], (
        "the renaming access node is dropped, not left as an implicit copy edge for codegen to read the far side of"
    )
    sdfg.validate()
    # Nor does the CPU code generator copy it: a copy would write the whole of B from each tile's slice
    _assert_no_copynd(sdfg)
    _run_and_check(sdfg, lambda A: A + 1.0)


def build_pass_through_with_second_reader_sdfg(name: str) -> dace.SDFG:
    """``B`` is written slice by slice and handed to the exit as the same container, but a tasklet also reads the
    slice, so the access node carrying it cannot be dropped."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("B", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("C", [_N_STAGE], dace.float64, storage=_CPU)
    state = sdfg.add_state("s")
    me, mx = state.add_map("tile", {"bi": f"0:{_N_STAGE}:{_TILE}"})
    ime, imx = state.add_map("inner", {"ti": f"0:{_TILE}"})
    incr = state.add_tasklet("incr", {"_in"}, {"_out"}, "_out = _in + 1.0")
    twice = state.add_tasklet("twice", {"_in"}, {"_out"}, "_out = 2.0 * _in")
    written = state.add_access("B")
    state.add_memlet_path(state.add_access("A"), me, ime, incr, dst_conn="_in", memlet=Memlet("A[bi+ti]"))
    state.add_memlet_path(incr, imx, written, src_conn="_out", memlet=Memlet("B[bi+ti]"))
    state.add_memlet_path(written, twice, dst_conn="_in", memlet=Memlet("B[bi]"))
    state.add_memlet_path(twice, mx, state.add_access("C"), src_conn="_out", memlet=Memlet("C[bi]"))
    state.add_memlet_path(written, mx, state.add_access("B"), memlet=Memlet(f"B[bi:bi+{_TILE}]"))
    sdfg.validate()
    return sdfg


def test_a_pass_through_that_is_read_again_copies_nothing():
    """A container handed on through the map exit as itself moves nothing, also when the access node carrying it
    cannot be dropped: a lifted copy would copy the iteration's slice onto itself every iteration."""
    sdfg = build_pass_through_with_second_reader_sdfg("same_container_through_exit_read_again")
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()

    assert not [n for n in sdfg.start_state.nodes() if isinstance(n, CopyLibraryNode)]

    A = np.arange(_N_STAGE, dtype=np.float64)
    B = np.zeros(_N_STAGE)
    C = np.zeros(_N_STAGE)
    sdfg(A=A, B=B, C=C)
    np.testing.assert_array_equal(B, A + 1.0)
    expected_c = np.zeros(_N_STAGE)
    expected_c[::_TILE] = 2.0 * (A[::_TILE] + 1.0)
    np.testing.assert_array_equal(C, expected_c)


def build_pass_through_into_another_array_sdfg(name: str) -> dace.SDFG:
    """``A`` passes through the map entry as itself and goes straight on through the exit into a row of ``B``, so
    the access node carrying it cannot be dropped."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [_TILE], dace.float64, storage=_CPU)
    sdfg.add_array("B", [_TILE, _TILE], dace.float64, storage=_CPU)
    state = sdfg.add_state("s")
    me, mx = state.add_map("rows", {"i": f"0:{_TILE}"})
    carried = state.add_access("A")
    state.add_memlet_path(state.add_access("A"), me, carried, memlet=Memlet(f"A[0:{_TILE}]"))
    state.add_memlet_path(
        carried, mx, state.add_access("B"), memlet=Memlet(data="B", subset=f"i, 0:{_TILE}", other_subset=f"0:{_TILE}")
    )
    sdfg.validate()
    return sdfg


def test_a_stage_in_pass_through_that_cannot_be_dropped_copies_nothing():
    """A container handed in through the map entry as itself moves nothing, also when the access node carrying it
    cannot be dropped: a lifted copy would copy the container onto itself in every iteration."""
    sdfg = build_pass_through_into_another_array_sdfg("same_container_through_entry_into_b")
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()

    copies = [n for n in sdfg.start_state.nodes() if isinstance(n, CopyLibraryNode)]
    assert [
        (sdfg.start_state.in_edges(n)[0].data.data, sdfg.start_state.out_edges(n)[0].data.data) for n in copies
    ] == [("A", "B")]
    A = np.arange(_TILE, dtype=np.float64)
    B = np.zeros((_TILE, _TILE))
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B, np.broadcast_to(A, (_TILE, _TILE)))


def build_stage_out_from_a_view_inside_the_map_sdfg(name: str) -> dace.SDFG:
    """A view of ``A``'s tile, bound by its edge from the map entry, is staged out through the exit into ``B``
    (stockham_fft's reshaped ``tmp`` copied into a slice of the next stage)."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("B", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_view("tile", [_TILE], dace.float64, storage=_CPU)
    state = sdfg.add_state("s")
    me, mx = state.add_map("tiles", {"bi": f"0:{_N_STAGE}:{_TILE}"})
    view = state.add_access("tile")
    state.add_memlet_path(state.add_access("A"), me, view, memlet=Memlet(f"A[bi:bi+{_TILE}]"))
    state.add_memlet_path(
        view, mx, state.add_access("B"), memlet=Memlet(data="B", subset=f"bi:bi+{_TILE}", other_subset=f"0:{_TILE}")
    )
    sdfg.validate()
    return sdfg


def test_a_copy_out_of_a_view_bound_on_its_other_side_is_lifted():
    """The view's edge from the map entry binds it and moves nothing; its copy into ``B`` is a copy like any other
    and is lifted, so no ``dace::CopyND`` is emitted for it."""
    sdfg = build_stage_out_from_a_view_inside_the_map_sdfg("stage_out_from_a_view_inside_the_map")
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()

    state = sdfg.start_state
    copies = [n for n in state.nodes() if isinstance(n, CopyLibraryNode)]
    assert [(state.in_edges(n)[0].src.data, state.out_edges(n)[0].data.data) for n in copies] == [("tile", "B")]
    _assert_no_copynd(_copy.deepcopy(sdfg))
    A = np.arange(_N_STAGE, dtype=np.float64)
    B = np.zeros(_N_STAGE)
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B, A)


def _view_an_names(sdfg, state):
    return [
        n.data
        for n in state.nodes()
        if isinstance(n, nodes.AccessNode) and isinstance(sdfg.arrays[n.data], dace.data.View)
    ]


def test_lift_stage_in_copy_through_view():
    """``A -> A_view -> MapEntry -> local``: View stays in place; libnode placed between MapEntry and inner AN."""
    sdfg = _build_stage_in_sdfg("stage_in_view", with_view=True)
    InsertExplicitCopies().apply_pass(sdfg, {})

    _assert_lifted_libnode(sdfg.start_state, side="in")
    assert _view_an_names(sdfg, sdfg.start_state) == ["Av"]
    _assert_no_copynd(sdfg)
    _run_and_check(sdfg, lambda A: A + 1.0)


def test_lift_stage_out_copy_through_view():
    """``local -> MapExit -> B_view -> B``: View stays in place; libnode placed between local and MapExit."""
    sdfg = _build_stage_out_sdfg("stage_out_view", with_view=True)
    InsertExplicitCopies().apply_pass(sdfg, {})

    _assert_lifted_libnode(sdfg.start_state, side="out")
    assert _view_an_names(sdfg, sdfg.start_state) == ["Bv"]
    _assert_no_copynd(sdfg)
    _run_and_check(sdfg, lambda A: A + 1.0)


def _build_chained_stage_sdfg(name, *, stage_in):
    """2-level tiled map nest with a chained stage-in (``A -> ME1 -> ME2 -> local``) or
    stage-out (``local -> MX2 -> MX1 -> B``) copy through the inner-block scope.

    :returns: ``(sdfg, state, inner_block_entry)`` -- the inner-block map (ME2), where the
        lifted libnode is expected to land.
    """
    N, TILE, INNER = 64, 16, 4
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64, storage=_CPU)
    sdfg.add_array("B", [N], dace.float64, storage=_CPU)
    sdfg.add_array("local", [INNER], dace.float64, storage=_CPU, transient=True)
    state = sdfg.add_state("s")
    a, b, local = state.add_access("A"), state.add_access("B"), state.add_access("local")
    me1, mx1 = state.add_map("outer", {"bi": f"0:{N}:{TILE}"})
    me2, mx2 = state.add_map("inner_block", {"si": f"0:{TILE}:{INNER}"})
    ime, imx = state.add_map("inner", {"ti": f"0:{INNER}"})
    t = state.add_tasklet("incr", {"_in"}, {"_out"}, "_out = _in + 1.0")
    if stage_in:
        state.add_memlet_path(a, me1, me2, local, memlet=Memlet(f"A[bi+si:bi+si+{INNER}]"))
        state.add_memlet_path(local, ime, t, dst_conn="_in", memlet=Memlet("local[ti]"))
        state.add_memlet_path(t, imx, mx2, mx1, b, src_conn="_out", memlet=Memlet("B[bi+si+ti]"))
    else:
        state.add_memlet_path(a, me1, me2, ime, t, dst_conn="_in", memlet=Memlet("A[bi+si+ti]"))
        state.add_memlet_path(t, imx, local, src_conn="_out", memlet=Memlet("local[ti]"))
        state.add_memlet_path(local, mx2, mx1, b, memlet=Memlet(f"B[bi+si:bi+si+{INNER}]"))
    return sdfg, state, me2


def test_lift_stage_in_copy_chained_map_entries():
    """``A -> ME1 -> ME2 -> local``: lift through nested MapEntries; libnode at innermost scope."""
    sdfg, state, me2 = _build_chained_stage_sdfg("stage_in_nested", stage_in=True)
    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_lifted_libnode(state, side="in", expected_scope=me2)
    _assert_no_copynd(sdfg)
    A = np.arange(64, dtype=np.float64)
    B = np.zeros(64, dtype=np.float64)
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B, A + 1.0)


def test_lift_stage_out_copy_chained_map_exits():
    """Symmetric: ``local -> MX2 -> MX1 -> B`` -- libnode at innermost scope, wired directly to MX2."""
    sdfg, state, me2 = _build_chained_stage_sdfg("stage_out_nested", stage_in=False)
    InsertExplicitCopies().apply_pass(sdfg, {})
    _assert_lifted_libnode(state, side="out", expected_scope=me2)
    _assert_no_copynd(sdfg)
    A = np.arange(64, dtype=np.float64)
    B = np.zeros(64, dtype=np.float64)
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B, A + 1.0)


def _make_inner_nested_sdfg(body_name: str, inout_name: str, size: int, op: str) -> dace.SDFG:
    """Tiny NestedSDFG: ``inout[i] = op(inout[i])`` over ``i = 0:size``."""
    nsdfg = dace.SDFG(body_name)
    nsdfg.add_array(inout_name, [size], dace.float64)
    st = nsdfg.add_state("body")
    a = st.add_access(inout_name)
    b = st.add_access(inout_name)
    me, mx = st.add_map("inner", {"ti": f"0:{size}"})
    t = st.add_tasklet("op", {"_in"}, {"_out"}, f"_out = {op}")
    st.add_memlet_path(a, me, t, dst_conn="_in", memlet=Memlet(f"{inout_name}[ti]"))
    st.add_memlet_path(t, mx, b, src_conn="_out", memlet=Memlet(f"{inout_name}[ti]"))
    return nsdfg


def test_lift_stage_in_copy_with_nested_sdfg_consumer():
    """``A -> MapEntry -> local`` where ``local`` feeds a NestedSDFG inside the map: lift unaffected."""
    sdfg = dace.SDFG("stage_in_nsdfg")
    sdfg.add_array("A", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("B", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_array("local", [_TILE], dace.float64, storage=_CPU, transient=True)
    state = sdfg.add_state("s")
    a = state.add_access("A")
    b = state.add_access("B")
    local = state.add_access("local")
    me, mx = state.add_map("tile", {"bi": f"0:{_N_STAGE}:{_TILE}"})
    state.add_memlet_path(a, me, local, memlet=Memlet(f"A[bi:bi+{_TILE}]"))

    nsdfg = _make_inner_nested_sdfg("inner_body", "buf", _TILE, "_in + 1.0")
    nnode = state.add_nested_sdfg(nsdfg, {"buf"}, {"buf"})
    state.add_edge(local, None, nnode, "buf", Memlet(f"local[0:{_TILE}]"))
    out_local = state.add_access("local")
    state.add_edge(nnode, "buf", out_local, None, Memlet(f"local[0:{_TILE}]"))
    state.add_memlet_path(out_local, mx, b, memlet=Memlet(f"B[bi:bi+{_TILE}]"))

    InsertExplicitCopies().apply_pass(sdfg, {})
    state = sdfg.start_state
    # Both the stage-in and stage-out edges lift.
    libnodes = [n for n in state.nodes() if isinstance(n, CopyLibraryNode)]
    assert len(libnodes) == 2
    for cn in libnodes:
        assert isinstance(state.entry_node(cn), nodes.MapEntry)

    _assert_no_copynd(sdfg)
    A = np.arange(_N_STAGE, dtype=np.float64)
    B = np.zeros(_N_STAGE, dtype=np.float64)
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B, A + 1.0)


# Polybench-derived tests: the pass must preserve numerical output on real programs.
# Init wrappers allocate the arrays and delegate to the canonical programs' ``init_array``.


def _run_and_compare(program, init_fn, check_arrays, sizes, name):
    """Run a program before and after InsertExplicitCopies, asserting numerical correctness."""
    sdfg_ref = program.to_sdfg(simplify=True)
    ref_exe = sdfg_ref.compile()
    ref_arrays = init_fn(**sizes)
    ref_exe(**dict(ref_arrays.items()), **sizes)
    ref_values = {k: ref_arrays[k].copy() for k in check_arrays}

    sdfg_pass = _copy.deepcopy(sdfg_ref)
    InsertExplicitCopies().apply_pass(sdfg_pass, {})
    _assert_no_other_subset(sdfg_pass)
    sdfg_pass.expand_library_nodes()
    pass_exe = sdfg_pass.compile()
    pass_arrays = init_fn(**sizes)
    pass_exe(**dict(pass_arrays.items()), **sizes)

    for arr_name in check_arrays:
        np.testing.assert_allclose(
            pass_arrays[arr_name],
            ref_values[arr_name],
            rtol=1e-10,
            atol=1e-12,
            err_msg=f"{name}: array '{arr_name}' mismatch after pass",
        )


def _init_fdtd2d(NX, NY, TMAX):
    ex = np.zeros((NX, NY), dtype=np.float64)
    ey = np.zeros((NX, NY), dtype=np.float64)
    hz = np.zeros((NX, NY), dtype=np.float64)
    fict = np.zeros(TMAX, dtype=np.float64)
    _fdtd2d_init_array(ex, ey, hz, fict, NX, NY, TMAX)
    return {"ex": ex, "ey": ey, "hz": hz, "_fict_": fict}


def _init_correlation(N, M):
    data = np.zeros((N, M), dtype=np.float64)
    corr = np.zeros((M, M), dtype=np.float64)
    mean = np.zeros(M, dtype=np.float64)
    stddev = np.zeros(M, dtype=np.float64)
    _correlation_init_array(data, corr, mean, stddev, N, M)
    return {"data": data, "corr": corr, "mean": mean, "stddev": stddev}


def _init_covariance(N, M):
    data = np.zeros((N, M), dtype=np.float64)
    cov = np.zeros((M, M), dtype=np.float64)
    mean = np.zeros(M, dtype=np.float64)
    _covariance_init_array(data, cov, mean, N, M)
    return {"data": data, "cov": cov, "mean": mean}


def test_polybench_fdtd2d():
    """``InsertExplicitCopies`` preserves fdtd2d output versus the untransformed reference."""
    _run_and_compare(fdtd2d, _init_fdtd2d, ["ex", "ey", "hz"], {"NX": 20, "NY": 30, "TMAX": 10}, "fdtd2d")


def test_polybench_correlation():
    """``InsertExplicitCopies`` preserves correlation output versus the untransformed reference."""
    _run_and_compare(correlation, _init_correlation, ["corr"], {"N": 32, "M": 28}, "correlation")


def test_polybench_covariance():
    """``InsertExplicitCopies`` preserves covariance output versus the untransformed reference."""
    _run_and_compare(covariance, _init_covariance, ["cov"], {"N": 32, "M": 28}, "covariance")


def test_iec_lifts_a_dtype_converting_copy():
    """A direct copy between different dtypes is a cast, and it is lifted like any other copy.

    It used to be skipped, on the grounds that a memcpy cannot convert -- but nothing downstream
    picked it up: the classic generator lowered the surviving edge to a CopyND template
    instantiated on one element type and handed it a pointer of the other, which does not compile.
    The copy node carries the cast now, so the pass hands it over instead of leaving it behind."""
    cpu = dace.StorageType.CPU_Heap
    sdfg = dace.SDFG("iec_dtype_convert")
    sdfg.add_array("A", [64], dace.float32, cpu)
    sdfg.add_array("B", [64], dace.float64, cpu)
    st = sdfg.add_state("s")
    a = st.add_access("A")
    b = st.add_access("B")
    st.add_edge(a, None, b, None, Memlet("A[0:64]"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert _count_copy_nodes(sdfg) == 1, "the dtype-converting copy must reach a CopyLibraryNode"
    assert _count_direct_copy_edges(sdfg) == 0, "the dtype-converting edge must not be left behind"


def test_iec_skips_reference_set_edge():
    """A ``set`` edge binds a POINTER, it does not move data. Rewriting it into a ``CopyLibraryNode``
    drops the ``set`` connector, so the Reference is never bound and validation rejects the SDFG.
    Regression: both the direct-copy and the map-staging path lifted reference-set edges."""
    sdfg = dace.SDFG("iec_reference_set")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_reference("ref", [20], dace.float64)
    setstate = sdfg.add_state("set_ref")
    setstate.add_edge(setstate.add_read("A"), None, setstate.add_write("ref"), "set", Memlet("A[0:20]"))
    usestate = sdfg.add_state_after(setstate, "use_ref")
    t = usestate.add_tasklet("one", {}, {"o"}, "o = 1.0")
    usestate.add_edge(t, "o", usestate.add_write("ref"), None, Memlet("ref[3]"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert _count_copy_nodes(sdfg) == 0, "a reference-set edge must not be lowered to CopyLibraryNode"
    assert [e for e in setstate.edges() if e.dst_conn == "set"], "the reference-set edge must survive the pass"
    sdfg.validate()
    A = np.zeros(20, dtype=np.float64)
    sdfg(A=A)
    assert A[3] == 1.0, "the write through the Reference must land in the aliased array"


def test_iec_skips_reference_set_edge_through_map():
    """Same guard on the map-staging path: ``A -> MapEntry -> ref[set]`` must not be lifted."""
    sdfg = dace.SDFG("iec_reference_set_staged")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_reference("ref", [4], dace.float64)
    state = sdfg.add_state("s")
    me, mx = state.add_map("m", {"i": "0:20:4"}, schedule=dace.dtypes.ScheduleType.Sequential)
    ref = state.add_access("ref")
    state.add_memlet_path(state.add_read("A"), me, ref, dst_conn="set", memlet=Memlet("A[i:i+4]"))
    t = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_edge(ref, None, t, None, Memlet())
    state.add_memlet_path(t, mx, state.add_write("A"), src_conn="o", memlet=Memlet("A[i]"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert _count_copy_nodes(sdfg) == 0, "a reference-set edge must not be lifted through a MapEntry"
    assert [e for e in state.edges() if e.dst_conn == "set"], "the reference-set edge must survive the pass"
    sdfg.validate()


def test_iec_staging_keeps_memlet_named_inner_subset():
    """When a staging memlet names BOTH sides, that mapping IS the copy. Deriving the inner subset
    from the outer one instead silently retargets the access: ``B[1, i] -> [i + 2, 3]`` copied
    ``A[1, i]``, a wrong-address copy that still validates and still runs."""
    sdfg = dace.SDFG("iec_staging_two_sided")
    sdfg.add_array("B", [4, 4], dace.float64, storage=_CPU)
    sdfg.add_array("A", [4, 4], dace.float64, storage=_CPU, transient=True)
    state = sdfg.add_state("s")
    a = state.add_access("A")
    me, mx = state.add_map("outer", {"i": "0:2"}, schedule=dace.dtypes.ScheduleType.Sequential)
    ime, imx = state.add_map("fill", {"r": "0:4", "c": "0:4"}, schedule=dace.dtypes.ScheduleType.Sequential)
    t = state.add_tasklet("fill", {}, {"_out"}, "_out = 10.0 * r + c")
    state.add_edge(me, None, ime, None, Memlet())
    state.add_edge(ime, None, t, None, Memlet())
    state.add_memlet_path(t, imx, a, src_conn="_out", memlet=Memlet("A[r, c]"))
    mx.add_in_connector("IN_b")
    mx.add_out_connector("OUT_b")
    state.add_edge(a, None, mx, "IN_b", Memlet(data="B", subset="1, i", other_subset="i + 2, 3"))
    state.add_edge(mx, "OUT_b", state.add_write("B"), None, Memlet(data="B", subset="1, i"))

    assert InsertExplicitCopies().apply_pass(sdfg, {}) == 1

    cn, _ = _find_libnode_and_scope(state)
    in_edges = [e for e in state.in_edges(cn) if e.dst_conn == CopyLibraryNode.INPUT_CONNECTOR_NAME]
    assert str(in_edges[0].data.subset) == "i + 2, 3", (
        f"inner subset must keep the mapping the memlet named, got {in_edges[0].data.subset}"
    )

    # A[r, c] == 10 * r + c, so the named mapping yields A[2, 3] and A[3, 3]; the derived one gave A[1, 0:2].
    B = np.zeros((4, 4), dtype=np.float64)
    sdfg(B=B)
    np.testing.assert_array_equal(B[1], np.array([23.0, 33.0, 0.0, 0.0]))


def test_iec_symbolic_reshape_targets_the_whole_destination():
    """``A[1:N-1, 0:M]`` into a transient shaped ``[N-2, M]`` moves the whole destination, so the
    derived side must be the destination's full range. The element counts are equal but come from
    two symbol instances of the same name, so a cancel-based comparison answers None; taking
    ``src_subset`` then wrote one row past the end of the transient. Equalizing first keeps the
    comparison conclusive, so this passes on the strict ``is True`` gate rather than depending on
    a loose gate to paper over an unresolved symbol identity."""
    N = dace.symbol("N", dtype=dace.int64)
    M = dace.symbol("M", dtype=dace.int64)
    sdfg = dace.SDFG("iec_symbolic_reshape")
    sdfg.add_array("A", [N, M], dace.float32)
    sdfg.add_transient("At", [N - 2, M], dace.float32)
    st = sdfg.add_state("s")
    st.add_edge(st.add_access("A"), None, st.add_access("At"), None, Memlet("A[1:N-1, 0:M]"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert _count_copy_nodes(sdfg) == 1
    out_edges = [e for state in sdfg.states() for e in state.edges() if e.data.data == "At"]
    assert len(out_edges) == 1
    assert str(out_edges[0].data.subset) == "0:N - 2, 0:M"


def test_iec_skips_multi_element_wcr_staging_edge():
    """A multi-element WCR edge is a reduction, not a copy. ``Auto`` picks a memcpy expansion for a
    contiguous multi-element copy, and a memcpy stores unconditionally, so lifting the tile-merge
    edge AccumulateTransient produces turns ``out[j] += tile[j]`` into ``out[j] = tile[j]`` --
    silently, with a valid SDFG and a wrong answer."""
    sdfg = dace.SDFG("iec_wcr_staging")
    sdfg.add_array("A", [8, 4], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_transient("tile", [4], dace.float64)
    state = sdfg.add_state("s")

    me, mx = state.add_map("m", {"i": "0:8"}, schedule=dace.dtypes.ScheduleType.Sequential)
    ime, imx = state.add_map("inner", {"j": "0:4"}, schedule=dace.dtypes.ScheduleType.Sequential)
    t = state.add_tasklet("copy", {"inp"}, {"o"}, "o = inp")
    tile = state.add_access("tile")
    state.add_memlet_path(state.add_read("A"), me, ime, t, dst_conn="inp", memlet=Memlet("A[i, j]"))
    state.add_memlet_path(t, imx, tile, src_conn="o", memlet=Memlet("tile[j]"))
    # The merge back out of the map scope accumulates -- this is the edge that must not be lifted.
    state.add_memlet_path(tile, mx, state.add_write("out"), memlet=Memlet("out[0:4]", wcr="lambda a, b: a + b"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert _count_copy_nodes(sdfg) == 0, "a multi-element WCR edge must not be lowered to CopyLibraryNode"
    wcr_edges = [e for _, e in _wcr_edges(sdfg)]
    assert wcr_edges, "the accumulate must survive the pass"
    sdfg.validate()

    A = np.arange(32, dtype=np.float64).reshape(8, 4)
    out = np.zeros(4, dtype=np.float64)
    sdfg(A=A, out=out)
    np.testing.assert_array_equal(out, A.sum(axis=0))


def test_iec_lifts_single_element_wcr_staging_edge():
    """The one WCR shape that IS lifted. ``Auto`` can only pick ``Tasklet`` for a single-element
    host copy, and a tasklet keeps the WCR on its output edge, so the accumulate is still an
    accumulate. Left implicit the readable generator has no explicit form for it and falls back to
    ``dace::CopyND::Accumulate``, which a self-contained rendering cannot contain."""
    sdfg = dace.SDFG("iec_wcr_staging_scalar")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("tile", [1], dace.float64)
    state = sdfg.add_state("s")

    me, mx = state.add_map("m", {"i": "0:8"}, schedule=dace.dtypes.ScheduleType.Sequential)
    t = state.add_tasklet("copy", {"inp"}, {"o"}, "o = inp")
    tile = state.add_access("tile")
    state.add_memlet_path(state.add_read("A"), me, t, dst_conn="inp", memlet=Memlet("A[i]"))
    state.add_edge(t, "o", tile, None, Memlet("tile[0]"))
    state.add_memlet_path(tile, mx, state.add_write("out"), memlet=Memlet("out[0]", wcr="lambda a, b: a + b"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert _count_copy_nodes(sdfg) == 1, "a single-element WCR stage-out must become an explicit copy"
    cn, _ = _find_libnode_and_scope(state)
    assert isinstance(cn, nodes.Tasklet), "one element on the host is the assignment the selector would pick"
    out_edges = [e for e in state.out_edges(cn) if e.src_conn == CopyLibraryNode.OUTPUT_CONNECTOR_NAME]
    assert out_edges[0].data.wcr is not None, "the accumulate must move onto the copy node's output"
    sdfg.validate()

    A = np.arange(8, dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    sdfg(A=A, out=out)
    assert out[0] == A.sum(), f"expected the accumulate {A.sum()}, got {out[0]} (an overwrite keeps only the last)"


def test_iec_keeps_the_ordering_edge_on_the_node_that_writes():
    """An empty memlet is a happens-before edge, and lifting a copy moves the read it constrained.

    A VALID data-parallel map (every access at ``[i]``, all arrays distinct): each iteration writes
    ``C[i]`` from ``tmp_B`` and reads ``A[i]`` into ``tmp_A``, with an ordering edge saying the read
    happens after that write. Left on the access node, the constraint no longer reaches the node
    that performs the read once the copy is lifted -- it must move onto the ``CopyLibraryNode``.
    """
    sdfg = dace.SDFG("iec_ordering_edge")
    sdfg.add_array("A", [2], dace.int32)
    sdfg.add_array("B", [2], dace.int32)
    sdfg.add_array("C", [2], dace.int32)
    sdfg.add_array("D", [2], dace.int32)
    sdfg.add_transient("tmp_A", [1], dace.int32)
    sdfg.add_transient("tmp_B", [1], dace.int32)
    state = sdfg.add_state("s")

    me, mx = state.add_map("m", {"i": "0:2"})
    for conn in ("IN_A", "IN_B"):
        me.add_in_connector(conn)
    for conn in ("OUT_A", "OUT_B"):
        me.add_out_connector(conn)
    for conn in ("IN_C", "IN_D"):
        mx.add_in_connector(conn)
    for conn in ("OUT_C", "OUT_D"):
        mx.add_out_connector(conn)

    c_write, d_write = state.add_write("C"), state.add_write("D")
    tmp_a, tmp_b = state.add_write("tmp_A"), state.add_write("tmp_B")
    state.add_edge(state.add_read("A"), None, me, "IN_A", Memlet("A[0:2]"))
    state.add_edge(state.add_read("B"), None, me, "IN_B", Memlet("B[0:2]"))
    state.add_edge(me, "OUT_A", tmp_a, None, Memlet("A[i]"))
    state.add_edge(me, "OUT_B", tmp_b, None, Memlet("B[i]"))
    state.add_edge(tmp_b, None, c_write, None, Memlet("tmp_B[0] -> [i]"))
    state.add_edge(c_write, None, mx, "IN_C", Memlet("C[0:2]"))
    state.add_edge(c_write, None, tmp_a, None, Memlet())  # the ordering edge
    state.add_edge(tmp_a, None, d_write, None, Memlet("tmp_A[0] -> [i]"))
    state.add_edge(d_write, None, mx, "IN_D", Memlet("D[0:2]"))
    state.add_edge(mx, "OUT_C", state.add_write("C"), None, Memlet("C[0:2]"))
    state.add_edge(mx, "OUT_D", state.add_write("D"), None, Memlet("D[0:2]"))
    sdfg.validate()

    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.validate()

    state = next(iter(sdfg.states()))
    writers = [e.src for e in state.in_edges(tmp_a) if _is_copy(e.src)]
    assert len(writers) == 1, "the stage-in copy of tmp_A was not lifted"
    ordered_after = [e.src for e in state.in_edges(writers[0]) if e.data.is_empty()]
    assert c_write in ordered_after, "the copy that now writes tmp_A is not ordered after the write it followed"


def competing_direct_copy_sdfg() -> dace.SDFG:
    """``B <- A`` as a copy edge, while a tasklet fed by ``A`` also writes ``B[0]``."""
    sdfg = dace.SDFG("competing_writer")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    a = state.add_access("A")
    b = state.add_access("B")
    tasklet = state.add_tasklet("supersede", {"i"}, {"o"}, "o = i + 1.0")
    state.add_nedge(a, b, Memlet("A[0:4] -> [0:4]"))
    state.add_edge(a, None, tasklet, "i", Memlet("A[0]"))
    state.add_edge(tasklet, "o", b, None, Memlet("B[0]"))
    sdfg.validate()
    return sdfg


def competing_stage_in_sdfg() -> dace.SDFG:
    """``local <- A[tile]`` staged in through a map entry, while a tasklet of the scope overwrites ``local[0]``."""
    sdfg = _build_stage_in_sdfg("competing_stage_in")
    state = sdfg.start_state
    local = next(n for n in state.data_nodes() if n.data == "local")
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.label == "tile")
    patch = state.add_tasklet("patch", {}, {"o"}, "o = -1.0")
    state.add_nedge(entry, patch, Memlet())
    state.add_edge(patch, "o", local, None, Memlet("local[0]"))
    sdfg.validate()
    return sdfg


def competing_stage_out_sdfg() -> dace.SDFG:
    """``B[tile] <- local`` staged out through a map exit, while a tasklet reading ``local`` overwrites ``B[bi]``."""
    sdfg = _build_stage_out_sdfg("competing_stage_out")
    state = sdfg.start_state
    local = next(n for n in state.data_nodes() if n.data == "local")
    exit_node = next(n for n in state.nodes() if isinstance(n, nodes.MapExit) and n.map.label == "tile")
    scale = state.add_tasklet("scale", {"i"}, {"o"}, "o = i * 10.0")
    state.add_edge(local, None, scale, "i", Memlet("local[0]"))
    state.add_memlet_path(scale, exit_node, state.add_write("B"), src_conn="o", memlet=Memlet("B[bi]"))
    sdfg.validate()
    return sdfg


def concat_where_sdfg(copies: int) -> dace.SDFG:
    """``S[Max(K, 0):N]`` copied into ``copies`` arrays, each also written over ``0:Min(K, N)`` by a map.

    Reduced from GT4Py ``concat_where`` over a dynamic domain: the two write regions are disjoint but bounded by
    ``Min``/``Max`` expressions that ``subsets.intersects`` cannot decide.
    """
    sdfg = dace.SDFG(f"concat_where_{copies}")
    names = "DE"[:copies]
    for name in "AS" + names:
        sdfg.add_array(name, ["N"], dace.float64)
    sdfg.add_symbol("K", dace.int64)
    state = sdfg.add_state("main")
    source = state.add_read("S")
    for name in names:
        dst = state.add_write(name)
        entry, exit_node = state.add_map(f"k_{name}", dict(i="0:Min(K, N)"))
        tasklet = state.add_tasklet(f"double_{name}", {"a"}, {"o"}, "o = a * 2.0")
        state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="a", memlet=Memlet("A[i]"))
        state.add_memlet_path(tasklet, exit_node, dst, src_conn="o", memlet=Memlet(f"{name}[i]"))
        state.add_nedge(source, dst, Memlet("S[Max(K, 0):N] -> [Max(K, 0):N]"))
    sdfg.validate()
    return sdfg


def copy_edges_remaining(sdfg: dace.SDFG) -> list:
    """Edges that still move data as a plain memlet: between two access nodes, or staging through a scope."""
    remaining = []
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.is_empty() or edge.data.wcr is not None:
                continue
            access_to_access = isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
            stage_in = isinstance(edge.src, nodes.MapEntry) and isinstance(edge.dst, nodes.AccessNode)
            stage_out = isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.MapExit)
            if access_to_access or stage_in or stage_out:
                remaining.append(f"{edge.src} -> {edge.dst}")
    return remaining


def lifted_copy_orders_before(sdfg: dace.SDFG, tasklet_label: str) -> bool:
    """Whether a lifted copy structurally orders before the tasklet or its scope entry."""
    state = sdfg.start_state
    tasklet = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == tasklet_label)
    scopes = {tasklet, state.entry_node(tasklet)}
    for target in scopes:
        if target is None:
            continue
        for edge in state.in_edges(target):
            if isinstance(edge.src, CopyLibraryNode) and edge.data.is_empty():
                return True
    return False


def test_a_copy_competing_with_another_write_is_lifted_and_ordered_before_it():
    """Copy-edge codegen emitted the copy when its SOURCE access node was visited, so it landed before the tasklet
    that supersedes it; the lifted copy keeps that order with an edge, or it could be re-sorted after the tasklet."""
    sdfg = competing_direct_copy_sdfg()

    assert InsertExplicitCopies().apply_pass(sdfg, {}) == 1

    assert len([n for n in sdfg.start_state.nodes() if isinstance(n, CopyLibraryNode)]) == 1
    assert lifted_copy_orders_before(sdfg, "supersede")
    a, b = np.arange(1.0, 5.0), np.zeros(4)
    sdfg(A=a, B=b)
    np.testing.assert_array_equal(b, [2.0, 2.0, 3.0, 4.0])


# Reproducer (never remove): the order "read B, then overwrite it" ran through the tasklet's own write into the target,
# and the lifted copy lost it (order check of 1.2.2, InsertExplicitCopies on jfnk_bratu)
def test_a_lifted_copy_follows_a_read_that_reaches_its_target_through_another_writer():
    sdfg = dace.SDFG("copy_after_an_earlier_read")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    old, new = state.add_access("B"), state.add_access("B")
    keep = state.add_tasklet("keep", {"i"}, {"o"}, "o = i + 1.0")
    state.add_edge(old, None, keep, "i", Memlet("B[0]"))
    state.add_edge(keep, "o", new, None, Memlet("B[3]"))
    state.add_nedge(state.add_access("A"), new, Memlet("A[0:2] -> [0:2]"))
    sdfg.validate()

    assert InsertExplicitCopies().apply_pass(sdfg, {}) == 1

    (copied,) = [n for n in state.nodes() if isinstance(n, CopyLibraryNode)]
    assert [e.src for e in state.in_edges(copied) if e.data.is_empty()] == [keep]
    b = np.arange(4.0) + 10.0
    sdfg(A=np.array([1.0, 2.0]), B=b)
    np.testing.assert_array_equal(b, [1.0, 2.0, 12.0, 11.0])


def test_a_stage_in_copy_competing_with_a_write_is_lifted_and_ordered_before_it():
    """The staged-in tile lands before the scope's own write to the same element, as the implicit copy did."""
    sdfg = competing_stage_in_sdfg()

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert lifted_copy_orders_before(sdfg, "patch")
    a, b = np.arange(_N_STAGE, dtype=np.float64), np.zeros(_N_STAGE)
    sdfg(A=a, B=b)
    expected = a + 1.0
    expected[::_TILE] = 0.0
    np.testing.assert_array_equal(b, expected)


def test_a_stage_out_copy_competing_with_a_write_is_lifted_and_ordered_before_it():
    """The staged-out tile lands before the tasklet that reads the same ``local`` and overwrites ``B[bi]``."""
    sdfg = competing_stage_out_sdfg()

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert lifted_copy_orders_before(sdfg, "scale")
    a, b = np.arange(_N_STAGE, dtype=np.float64), np.zeros(_N_STAGE)
    sdfg(A=a, B=b)
    expected = a + 1.0
    expected[::_TILE] = (a[::_TILE] + 1.0) * 10.0
    np.testing.assert_array_equal(b, expected)


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("k", [0, 3, 8, 11])
def test_concat_where_copies_are_lifted_and_compute_the_concatenation(copies, k):
    """The write regions ``[0, Min(K, N))`` and ``[Max(K, 0), N)`` are disjoint: every element takes its own source."""
    n = 8
    sdfg = concat_where_sdfg(copies)

    InsertExplicitCopies().apply_pass(sdfg, {})

    a, s = np.arange(1.0, n + 1), np.arange(100.0, 100.0 + n)
    outputs = {name: np.full(n, -1.0) for name in "DE"[:copies]}
    sdfg(A=a, S=s, N=n, K=k, **outputs)
    expected = np.concatenate([a[: min(k, n)] * 2.0, s[max(k, 0) :]])
    for name, out in outputs.items():
        np.testing.assert_array_equal(out, expected, err_msg=name)


@pytest.mark.parametrize(
    "build",
    [
        competing_direct_copy_sdfg,
        competing_stage_in_sdfg,
        competing_stage_out_sdfg,
        lambda: concat_where_sdfg(1),
        lambda: concat_where_sdfg(2),
        lambda: _build_stage_in_sdfg("plain_stage_in"),
        lambda: _build_stage_out_sdfg("plain_stage_out"),
    ],
    ids=["direct", "stage_in", "stage_out", "concat_where", "concat_where_two", "plain_in", "plain_out"],
)
def test_no_copy_stays_implicit(build):
    """After the pass every data-moving copy of the standard storages is a ``CopyLibraryNode``, competing or not."""
    sdfg = build()
    assert copy_edges_remaining(sdfg), "the fixture has no copy to lift"

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert copy_edges_remaining(sdfg) == []


def test_zero_element_copy_is_not_lifted():
    """A copy that moves nothing needs no node: plain copy-edge codegen emits nothing for it."""
    sdfg = dace.SDFG("zero_element_copy")
    for name in "AB":
        sdfg.add_array(name, [20, 20], dace.float64, transient=True)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_nedge(state.add_access("A"), state.add_access("B"), Memlet("A[2:17, 2:2] -> [2:18, 3:3]"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert state.number_of_nodes() == 2
    assert not [n for n in state.nodes() if isinstance(n, CopyLibraryNode)]


def test_lifted_copy_inherits_the_state_instrumentation():
    """Providers read a copy edge's instrumentation off the state it lives in (``on_copy_begin``);
    as a node the copy carries its own setting, or it drops out of the report."""
    sdfg = dace.SDFG("instrumented_copy")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.instrument = dace.InstrumentationType.GPU_TX_MARKERS
    state.add_nedge(state.add_access("A"), state.add_access("B"), Memlet("A[0:4] -> [0:4]"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    lifted = [n for n in state.nodes() if isinstance(n, CopyLibraryNode)]
    assert len(lifted) == 1
    assert lifted[0].instrument == dace.InstrumentationType.GPU_TX_MARKERS

    sdfg.expand_library_nodes()
    expanded = [n for n in state.nodes() if isinstance(n, (nodes.Tasklet, nodes.NestedSDFG))]
    assert len(expanded) == 1
    assert expanded[0].instrument == dace.InstrumentationType.GPU_TX_MARKERS


@pytest.mark.parametrize("instrument", [dace.InstrumentationType.Timer, dace.InstrumentationType.GPU_Events])
def test_a_timed_state_does_not_time_its_lifted_copies(instrument):
    """No timer measures a copy edge, so the node it becomes adds none inside the measured state."""
    sdfg = dace.SDFG("timed_state")
    sdfg.add_array("A", [64, 8], dace.float64)
    sdfg.add_array("B", [64, 8], dace.float64)
    sdfg.add_array("C", [64, 8], dace.float64)
    sdfg.add_transient("row", [8], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.instrument = instrument
    entry, exit_ = state.add_map("rows", {"i": "0:64"})
    row, target = state.add_access("row"), state.add_access("B")
    state.add_memlet_path(state.add_access("A"), entry, row, memlet=Memlet("A[i, 0:8] -> [0:8]"))
    state.add_memlet_path(row, exit_, target, memlet=Memlet(data="B", subset="i, 0:8", other_subset="0:8"))
    state.add_nedge(target, state.add_access("C"), Memlet("B[0:64, 0:8] -> [0:64, 0:8]"))

    InsertExplicitCopies().apply_pass(sdfg, {})

    lifted = [n for n in state.nodes() if isinstance(n, CopyLibraryNode)]
    assert len(lifted) == 3
    assert all(n.instrument == dace.InstrumentationType.No_Instrumentation for n in lifted)


def test_a_stage_in_of_a_container_into_itself_is_not_a_copy():
    """``s -> MapEntry -> s`` names ONE container on both sides of the scope: nothing moves. Lifting it
    anyway emitted ``s = s;`` inside the kernel, which fails to compile once ``s`` is a ``const`` kernel
    argument (CloudSC's hoisted ``nested_sdfg_neg_zrg_r_*`` under VectorizeGPU)."""
    sdfg = dace.SDFG("stage_in_same_container")
    sdfg.add_array("B", [_N_STAGE], dace.float64, storage=_CPU)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state("s")
    init = state.add_tasklet("init", {}, {"_out"}, "_out = 3.0")
    outer = state.add_access("s")
    state.add_edge(init, "_out", outer, None, Memlet("s[0]"))
    me, mx = state.add_map("m", {"i": f"0:{_N_STAGE}"})
    inner = state.add_access("s")
    state.add_memlet_path(outer, me, inner, memlet=Memlet("s[0]"))
    t = state.add_tasklet("use", {"_in"}, {"_out"}, "_out = _in + i")
    state.add_edge(inner, None, t, "_in", Memlet("s[0]"))
    state.add_memlet_path(t, mx, state.add_write("B"), src_conn="_out", memlet=Memlet("B[i]"))
    sdfg.validate()

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert _count_copy_nodes(sdfg) == 0, [
        n.label for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CopyLibraryNode)
    ]
    _assert_no_copynd(sdfg)
    B = np.zeros(_N_STAGE)
    sdfg(B=B)
    np.testing.assert_array_equal(B, 3.0 + np.arange(_N_STAGE))


def test_a_copy_lifted_beside_a_view_named_like_its_connector_validates():
    """An expanded and inlined copy leaves its wrapper views behind under the copy connector names; a copy
    lifted next to them must not share a name with them."""
    sdfg = dace.SDFG("copy_beside_cpy_named_data")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("b", [8], dace.float64)
    sdfg.add_array(CopyLibraryNode.INPUT_CONNECTOR_NAME, [8], dace.float64, transient=True)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("a"), state.add_access(CopyLibraryNode.INPUT_CONNECTOR_NAME), Memlet("a[0:8]"))
    state.add_nedge(
        state.add_access(CopyLibraryNode.INPUT_CONNECTOR_NAME),
        state.add_write("b"),
        Memlet(f"{CopyLibraryNode.INPUT_CONNECTOR_NAME}[0:8]"),
    )

    InsertExplicitCopies().apply_pass(sdfg, {})

    assert CopyLibraryNode.INPUT_CONNECTOR_NAME not in sdfg.arrays
    assert _count_copy_nodes(sdfg) == 2
    sdfg.validate()
    a = np.arange(8, dtype=np.float64)
    b = np.zeros(8)
    sdfg(a=a, b=b)
    assert np.array_equal(a, b)


def test_freeing_a_copy_connector_name_renames_the_nested_connector_too():
    """A nested SDFG's NON-transient ``_cpy_in`` is also its node's connector: renaming the data alone left the
    parent wiring a connector the nest no longer declared (fuse_physics_into_scan on the GPU)."""
    name = CopyLibraryNode.INPUT_CONNECTOR_NAME
    inner = dace.SDFG("inner")
    inner.add_array(name, [4], dace.float64)
    inner.add_array("y", [4], dace.float64)
    inner.add_state("s").add_mapped_tasklet(
        "twice",
        dict(i="0:4"),
        {"a": dace.Memlet(f"{name}[i]")},
        "b = 2 * a",
        {"b": dace.Memlet("y[i]")},
        external_edges=True,
    )
    sdfg = dace.SDFG("free_a_connector_named_copy_input")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {name}, {"y"})
    state.add_edge(state.add_read("A"), None, node, name, dace.Memlet("A[0:4]"))
    state.add_edge(node, "y", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    sdfg.validate()

    InsertExplicitCopies.free_copy_connector_names(inner)
    sdfg.validate()
    assert name not in inner.arrays and name not in node.in_connectors

    a, b = np.arange(4.0), np.zeros(4)
    sdfg(A=a, B=b)
    assert np.allclose(b, 2 * a)


def test_a_self_copy_naming_one_side_moves_nothing():
    """``a[i] -> a`` between two nodes of the same container names one side; the other is the same cells. It was
    widened to the whole array (``a[0:N] -> a[i:i + N]``, writing past the end) because ``1 == N`` is unprovable."""
    N = dace.symbol("N")
    sdfg = dace.SDFG("self_copy_one_side")
    sdfg.add_array("a", [N], dace.float64)
    state = sdfg.add_state()
    _, me, mx = state.add_mapped_tasklet(
        "double", {"i": "0:N"}, {"inp": Memlet("a[i]")}, "out = 2 * inp", {"out": Memlet("a[i]")}, external_edges=True
    )
    # An inner access node of ``a`` between the tasklet and the exit, as an inlined body leaves it
    (write_edge,) = state.in_edges(mx)
    tasklet = write_edge.src
    inner = state.add_access("a")
    state.remove_edge(write_edge)
    state.add_edge(tasklet, "out", inner, None, Memlet("a[i]"))
    state.add_edge(inner, None, mx, write_edge.dst_conn, Memlet("a[i]"))
    from dace.transformation.helpers import nest_state_subgraph

    nest_state_subgraph(sdfg, state, state.scope_subgraph(me, include_entry=False, include_exit=False))
    sdfg.validate()
    InsertExplicitCopies().apply_pass(sdfg, {})
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CopyLibraryNode)]
    a = np.arange(7.0)
    sdfg(a=a, N=7)
    assert np.allclose(a, 2 * np.arange(7.0))


def test_a_one_element_copy_is_an_assignment_tasklet():
    """One element moving on the host side is ``_cpy_out = _cpy_in``, not a copy node; the rest stays a copy node,
    and so does a one-element copy onto the GPU."""
    sdfg = dace.SDFG("one_element_copy")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("b", [8], dace.float32)
    sdfg.add_array("c", [8], dace.float64)
    state = sdfg.add_state()
    a = state.add_read("a")
    state.add_nedge(a, state.add_write("b"), Memlet("a[3] -> [5]"))
    state.add_nedge(a, state.add_write("c"), Memlet("a[0:8] -> [0:8]"))
    InsertExplicitCopies().apply_pass(sdfg, {})
    (copied,) = [state.out_edges(n)[0].data.data for n in state.nodes() if isinstance(n, CopyLibraryNode)]
    assert copied == "c"
    (tasklet,) = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    assert "_cpy_out = dace.float32(_cpy_in)" in tasklet.code.as_string
    a_val, b_val, c_val = np.arange(8.0), np.zeros(8, np.float32), np.zeros(8)
    sdfg(a=a_val, b=b_val, c=c_val)
    assert b_val[5] == 3.0 and np.array_equal(c_val, a_val)

    device = dace.SDFG("one_element_copy_to_gpu")
    device.add_array("a", [8], dace.float64)
    device.add_array("g", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    state = device.add_state()
    state.add_nedge(state.add_read("a"), state.add_write("g"), Memlet("a[2] -> [2]"))
    InsertExplicitCopies().apply_pass(device, {})
    assert _count_copy_nodes(device) == 1


@dace.program
def patched_copy_per_row(x: dace.float64[10], y: dace.float64[3, 10]):
    tmp = np.copy(x)
    for k in range(3):
        tmp[0] = k + 100.0
        y[k, :] = tmp


# Reproducer (never remove): the copy into the map named only y[k, 0:10], and those indices were used for x: no code
@pytest.mark.parametrize("simplify", [False, True])
def test_a_copy_into_a_map_that_names_its_target_reads_the_source_from_its_start(simplify: bool) -> None:
    sdfg = patched_copy_per_row.to_sdfg(simplify=simplify)
    canonicalize(sdfg)
    x, y = np.arange(1.0, 11.0), np.zeros((3, 10))
    sdfg(x=x, y=y)
    expected = np.tile(x, (3, 1))
    expected[:, 0] = [100.0, 101.0, 102.0]
    np.testing.assert_array_equal(y, expected)


if __name__ == "__main__":
    test_a_self_copy_naming_one_side_moves_nothing()
    test_a_copy_lifted_beside_a_view_named_like_its_connector_validates()
    test_insert_cpu_to_cpu_1d()
    test_insert_cpu_to_cpu_2d_slice()
    for sdfg_name, memlet in [
        ("insert_other_dst", Memlet(data="B", subset="0:8", other_subset="2:10")),
        ("insert_other_src", Memlet(data="A", subset="2:10", other_subset="0:8")),
    ]:
        test_insert_other_subset_data_convention(sdfg_name, memlet)
    test_insert_cpu_to_cpu_full_array()
    test_insert_multiple_copies_same_state()
    test_insert_empty_memlet_skipped()
    test_insert_no_copies_returns_none()
    test_insert_nested_sdfg()
    test_single_element_copies_expand_to_tasklets_no_nested_sdfg()
    test_insert_validates_after_pass()
    test_insert_view_src_round_trip_lifts_movement_edge()
    test_insert_view_src_round_trip_numerical()
    test_insert_view_dst_round_trip_numerical()
    for memlet in ["[0:4, 3] -> p[0:4, 4]", "p[0:4, 3] -> [0:4, 4]"]:
        test_insert_self_copy_direction(memlet)
    for src_shape, dst_shape in [
        ([8, 12, 5, 3], [96, 5, 3]),
        ([8, 10, 12], [80, 12]),
        ([8, 12, 5, 3], [8, 60, 3]),
        ([2, 3, 4, 5], [6, 20]),
        ([8, 12, 5, 3], [1440]),
    ]:
        test_insert_consecutive_collapse_reshape(src_shape, dst_shape)
    for src_shape, dst_shape in [
        ([80, 12], [8, 10, 12]),
        ([96, 5, 3], [8, 12, 5, 3]),
        ([1440], [8, 12, 5, 3]),
        ([6, 20], [2, 3, 4, 5]),
    ]:
        test_insert_consecutive_split_reshape(src_shape, dst_shape)
    for src_shape, dst_shape in [([8, 1, 12], [8, 12]), ([8, 12, 1, 5], [96, 5]), ([1, 96, 5, 3], [8, 12, 5, 3])]:
        test_insert_reshape_with_squeezed_ones(src_shape, dst_shape)
    test_insert_view_rewrite_is_idempotent_under_repeated_apply()
    test_iec_skips_array_to_view_edge()
    test_iec_round_trip_view_lifts_one_copy()
    test_iec_view_multiple_consumers_each_lifted()
    test_iec_skips_reshape_view_edge()
    for name, src_shape, dst_shape, subset, other_subset, expected in [
        ("const_first", [5, 4, 3], [4, 3], "2, 0:4, 0:3", "0:4, 0:3", lambda s: s[2]),
        ("const_middle", [4, 5, 3], [4, 3], "0:4, 2, 0:3", "0:4, 0:3", lambda s: s[:, 2, :]),
        ("rank_change", [2, 3, 4], [8, 3], "0:2, 0:3, 0:4", "0:8, 0:3", lambda s: s.reshape(8, 3)),
        ("flatten", [4, 3], [12], "0:4, 0:3", "0:12", lambda s: s.reshape(12)),
    ]:
        test_iec_array_to_array_rank_mismatch(name, src_shape, dst_shape, subset, other_subset, expected)
    test_iec_reshape_does_not_lift_view()
    test_iec_reinterpret_does_not_lift_view()
    test_lift_stage_in_copy()
    test_lift_stage_out_copy()
    test_a_container_passing_through_a_map_exit_is_not_a_copy()
    test_a_pass_through_that_is_read_again_copies_nothing()
    test_a_stage_in_pass_through_that_cannot_be_dropped_copies_nothing()
    test_a_copy_out_of_a_view_bound_on_its_other_side_is_lifted()
    test_lift_stage_in_copy_through_view()
    test_lift_stage_out_copy_through_view()
    test_lift_stage_in_copy_chained_map_entries()
    test_lift_stage_out_copy_chained_map_exits()
    test_lift_stage_in_copy_with_nested_sdfg_consumer()
    test_polybench_fdtd2d()
    test_polybench_correlation()
    test_polybench_covariance()
    test_iec_lifts_a_dtype_converting_copy()
    test_iec_skips_reference_set_edge()
    test_iec_skips_reference_set_edge_through_map()
    test_iec_staging_keeps_memlet_named_inner_subset()
    test_iec_symbolic_reshape_targets_the_whole_destination()
    test_iec_skips_multi_element_wcr_staging_edge()
    test_iec_lifts_single_element_wcr_staging_edge()
    test_iec_keeps_the_ordering_edge_on_the_node_that_writes()
    test_a_copy_competing_with_another_write_is_lifted_and_ordered_before_it()
    test_a_stage_in_copy_competing_with_a_write_is_lifted_and_ordered_before_it()
    test_a_stage_out_copy_competing_with_a_write_is_lifted_and_ordered_before_it()
    for k in [0, 3, 8, 11]:
        for copies in [1, 2]:
            test_concat_where_copies_are_lifted_and_compute_the_concatenation(copies, k)
    for build in [
        competing_direct_copy_sdfg,
        competing_stage_in_sdfg,
        competing_stage_out_sdfg,
        lambda: concat_where_sdfg(1),
        lambda: concat_where_sdfg(2),
        lambda: _build_stage_in_sdfg("plain_stage_in"),
        lambda: _build_stage_out_sdfg("plain_stage_out"),
    ]:
        test_no_copy_stays_implicit(build)
    test_zero_element_copy_is_not_lifted()
    test_lifted_copy_inherits_the_state_instrumentation()
    test_a_timed_state_does_not_time_its_lifted_copies(dace.InstrumentationType.Timer)
    test_a_timed_state_does_not_time_its_lifted_copies(dace.InstrumentationType.GPU_Events)
    for sdfg_name, src_name, src_storage, dst_name, dst_storage, size in [
        ("insert_cpu_gpu", "H", dace.StorageType.CPU_Heap, "G", dace.StorageType.GPU_Global, 64),
        ("insert_gpu_cpu", "G", dace.StorageType.GPU_Global, "H", dace.StorageType.CPU_Heap, 64),
        ("insert_gpu_gpu", "A", dace.StorageType.GPU_Global, "B", dace.StorageType.GPU_Global, 128),
    ]:
        test_insert_cross_storage_transfer(sdfg_name, src_name, src_storage, dst_name, dst_storage, size)
    test_freeing_a_copy_connector_name_renames_the_nested_connector_too()
    test_a_one_element_copy_is_an_assignment_tasklet()
    test_insert_self_copy_subset_is_src_side()
    test_a_lifted_copy_follows_a_read_that_reaches_its_target_through_another_writer()
    test_a_stage_in_of_a_container_into_itself_is_not_a_copy()
    for simplify in (False, True):
        test_a_copy_into_a_map_that_names_its_target_reads_the_source_from_its_start(simplify)
