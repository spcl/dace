# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import warnings

import numpy as np
import pytest

import dace
from dace import Memlet, data, nodes
from dace.libraries.standard.nodes.reduce import Reduce
from dace.transformation.passes.remove_views import RemoveViews


def dangling_connectors(sdfg: dace.SDFG):
    """Every connector in the SDFG that has no edge attached to it, as ``(state, node, side, conn)``.

    ``validate`` reports the first one it meets, but only after ``scope_dict`` has succeeded -- a
    graph whose scopes are already broken never reaches that check. Listing them directly keeps the
    assertion about the connectors themselves.
    """
    rows = []
    for parent in sdfg.all_sdfgs_recursive():
        for state in parent.states():
            for node in state.nodes():
                wired_in = {e.dst_conn for e in state.in_edges(node)}
                wired_out = {e.src_conn for e in state.out_edges(node)}
                rows += [(state.label, str(node), "in", c) for c in node.in_connectors if c not in wired_in]
                rows += [(state.label, str(node), "out", c) for c in node.out_connectors if c not in wired_out]
    return rows


def _count_views(sdfg: dace.SDFG) -> int:
    num = 0
    for n, parent in sdfg.all_nodes_recursive():
        if isinstance(n, nodes.AccessNode) and isinstance(parent.sdfg.arrays[n.data], data.View):
            num += 1
    return num


# Tests


def test_view_array_array():
    """Reshape view (2x10 -> flat 20)"""
    sdfg = dace.SDFG("redarrtest")
    sdfg.add_view("v", [2, 10], dace.float64)
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_transient("tmp", [20], dace.float64)

    state = sdfg.add_state()
    t = state.add_tasklet("something", {}, {"out"}, "out[1, 1] = 6")
    v = state.add_access("v")
    tmp = state.add_access("tmp")
    w = state.add_write("A")
    state.add_edge(t, "out", v, None, Memlet("v[0:2, 0:10]"))
    state.add_nedge(v, tmp, Memlet("tmp[0:20]"))
    state.add_nedge(tmp, w, Memlet("A[0:20]"))

    sdfg.validate()
    num_before = _count_views(sdfg)
    assert num_before == 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is not None

    num_after = _count_views(sdfg)
    assert num_after == 0
    sdfg.validate()


def test_view_slice_detect_simple():
    """Squeeze view: A[1,1] -> V[1], map writes through V to A mapping [0] to [0, 0]."""
    sdfg = dace.SDFG("view_squeeze_test")
    sdfg.add_array("A", [1, 1], dace.float64)
    sdfg.add_view("V", [1], dace.float64)

    state = sdfg.add_state()
    a = state.add_write("A")
    v = state.add_access("V")

    state.add_edge(v, "views", a, None, Memlet(data="A", subset="0, 0:1", other_subset="0:1"))

    state.add_mapped_tasklet(
        "produce",
        {"i": "0:1"},
        {},
        "out = 42.0",
        {"out": Memlet("V[i]")},
        output_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A_ref = np.zeros((1, 1), dtype=np.float64)
    sdfg(A=A_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})

    num_after = _count_views(sdfg)
    assert num_after == 0
    assert result is not None
    sdfg.validate()

    A_new = np.zeros((1, 1), dtype=np.float64)
    sdfg(A=A_new)
    np.testing.assert_allclose(A_new, A_ref)
    assert A_new[0, 0] == 42.0


@dace.program
def jacobi1d_half(TMAX: dace.int32, A: dace.float32[12], B: dace.float32[12]):
    for _ in range(TMAX):
        B[1:-1] = 0.3333 * (A[:-2] + A[1:-1] + A[2:])


def test_read_slice():
    """Three read-slice views from jacobi1d (A[:-2], A[1:-1], A[2:]) should be removed."""
    sdfg = jacobi1d_half.to_sdfg(simplify=False)

    num_before = _count_views(sdfg)
    if num_before != 3:
        warnings.warn("Unexpected number of Views; test may need updating for this DaCe version.")

    A = np.arange(12, dtype=np.float32)
    B_ref = np.zeros(12, dtype=np.float32)
    sdfg(TMAX=1, A=A.copy(), B=B_ref)

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})

    num_after = _count_views(sdfg)
    assert num_after == 0
    assert result is not None
    sdfg.validate()

    B_new = np.zeros(12, dtype=np.float32)
    sdfg(TMAX=1, A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref, rtol=1e-5)


def test_simple_slice_view():
    """1D contiguous slice: A[10] -> V[6] via A[2:8]."""
    sdfg = dace.SDFG("test_simple_slice")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [6], dace.float64)
    sdfg.add_view("V", [6], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")

    state.add_edge(a, None, v, "views", Memlet(data="A", subset="2:8", other_subset="0:6"))

    state.add_mapped_tasklet(
        "copy",
        {"i": "0:6"},
        {"inp": Memlet("V[i]")},
        "out = inp * 2.0",
        {"out": Memlet("B[i]")},
        input_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A = np.arange(10, dtype=np.float64)
    B_ref = np.zeros(6, dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is not None
    assert _count_views(sdfg) == 0

    sdfg.validate()

    B_new = np.zeros(6, dtype=np.float64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref)
    np.testing.assert_allclose(B_new, A[2:8] * 2.0)


def test_reshape_view():
    """Dense reshape via numpy frontend: A[9] -> tmp[3,3]."""

    @dace.program
    def reshape_prog(A: dace.float64[9], B: dace.float64[3, 3]):
        tmp = np.reshape(A, (3, 3))
        B[:] = tmp + 1.0

    sdfg = reshape_prog.to_sdfg(simplify=False)
    sdfg.validate()

    A = np.arange(9, dtype=np.float64)
    B_ref = np.zeros((3, 3), dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref)

    num_before = _count_views(sdfg)

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})

    num_after = _count_views(sdfg)
    assert num_after == 0
    assert result is not None

    sdfg.validate()

    B_new = np.zeros((3, 3), dtype=np.float64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref)


def test_squeeze_view():
    """Squeeze: A[1, N] -> V[N], map writes through V."""
    N = 8
    sdfg = dace.SDFG("test_squeeze")
    sdfg.add_array("A", [1, N], dace.float64)
    sdfg.add_view("V", [N], dace.float64)

    state = sdfg.add_state()
    v = state.add_access("V")
    a = state.add_write("A")

    state.add_edge(v, "views", a, None, Memlet(data="A", subset=f"0, 0:{N}", other_subset=f"0:{N}"))

    state.add_mapped_tasklet(
        "produce",
        {"i": f"0:{N}"},
        {},
        "out = double(i)",
        {"out": Memlet("V[i]")},
        output_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A_ref = np.zeros((1, N), dtype=np.float64)
    sdfg(A=A_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is not None
    assert _count_views(sdfg) == 0

    sdfg.validate()

    A_new = np.zeros((1, N), dtype=np.float64)
    sdfg(A=A_new)
    np.testing.assert_allclose(A_new, A_ref)


def test_view_chain():
    """Chained views: A[4:12] -> V1[8], V1[1:7] -> V2[6]; fixpoint collapses both."""
    sdfg = dace.SDFG("test_chain")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [6], dace.float64)
    sdfg.add_view("V1", [8], dace.float64)
    sdfg.add_view("V2", [6], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    v1 = state.add_access("V1")
    v2 = state.add_access("V2")

    state.add_edge(a, None, v1, "views", Memlet(data="A", subset="4:12", other_subset="0:8"))
    state.add_edge(v1, None, v2, "views", Memlet(data="V1", subset="1:7", other_subset="0:6"))

    state.add_mapped_tasklet(
        "copy",
        {"i": "0:6"},
        {"inp": Memlet("V2[i]")},
        "out = inp",
        {"out": Memlet("B[i]")},
        input_nodes={"V2": v2},
        external_edges=True,
    )

    sdfg.validate()

    A = np.arange(20, dtype=np.float64)
    B_ref = np.zeros(6, dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref)

    num_before = _count_views(sdfg)
    assert num_before == 2

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is not None
    assert _count_views(sdfg) == 0

    sdfg.validate()

    B_new = np.zeros(6, dtype=np.float64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref)
    np.testing.assert_allclose(B_new, A[5:11])


def test_noop_no_views():
    """No views present; pass returns None."""
    sdfg = dace.SDFG("test_noop")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    state = sdfg.add_state()
    a = state.add_read("A")
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:10"},
        {"inp": Memlet("A[i]")},
        "out = inp",
        {"out": Memlet("B[i]")},
        input_nodes={"A": a},
        external_edges=True,
    )

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is None


def test_unsqueeze_view():
    """Unsqueeze: A[N] -> V[1, N, 1], map writes through V."""
    N = 8
    sdfg = dace.SDFG("test_unsqueeze")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_view("V", [1, N, 1], dace.float64)

    state = sdfg.add_state()
    v = state.add_access("V")
    a = state.add_write("A")

    state.add_edge(v, "views", a, None, Memlet(data="A", subset=f"0:{N}", other_subset=f"0, 0:{N}, 0"))

    state.add_mapped_tasklet(
        "produce",
        {"i": f"0:{N}"},
        {},
        "out = double(i) + 1.0",
        {"out": Memlet("V[0, i, 0]")},
        output_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A_ref = np.zeros(N, dtype=np.float64)
    sdfg(A=A_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})

    num_after = _count_views(sdfg)
    assert num_after == 0
    assert result is not None
    sdfg.validate()

    A_new = np.zeros(N, dtype=np.float64)
    sdfg(A=A_new)
    np.testing.assert_allclose(A_new, A_ref)


def test_multiple_views_same_state():
    """Two independent views of the same array in one state."""
    sdfg = dace.SDFG("test_multi")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [5], dace.float64)
    sdfg.add_array("C", [5], dace.float64)
    sdfg.add_view("V1", [5], dace.float64)
    sdfg.add_view("V2", [5], dace.float64)

    state = sdfg.add_state()
    a1 = state.add_read("A")
    a2 = state.add_read("A")
    v1 = state.add_access("V1")
    v2 = state.add_access("V2")

    state.add_edge(a1, None, v1, "views", Memlet(data="A", subset="0:5", other_subset="0:5"))
    state.add_edge(a2, None, v2, "views", Memlet(data="A", subset="10:15", other_subset="0:5"))

    state.add_mapped_tasklet(
        "map1",
        {"i": "0:5"},
        {"inp": Memlet("V1[i]")},
        "out = inp + 1.0",
        {"out": Memlet("B[i]")},
        input_nodes={"V1": v1},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "map2",
        {"i": "0:5"},
        {"inp": Memlet("V2[i]")},
        "out = inp + 2.0",
        {"out": Memlet("C[i]")},
        input_nodes={"V2": v2},
        external_edges=True,
    )

    sdfg.validate()

    A = np.arange(20, dtype=np.float64)
    B_ref = np.zeros(5, dtype=np.float64)
    C_ref = np.zeros(5, dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref, C=C_ref)

    num_before = _count_views(sdfg)
    assert num_before == 2

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is not None
    assert _count_views(sdfg) == 0

    sdfg.validate()

    B_new = np.zeros(5, dtype=np.float64)
    C_new = np.zeros(5, dtype=np.float64)
    sdfg(A=A.copy(), B=B_new, C=C_new)
    np.testing.assert_allclose(B_new, B_ref)
    np.testing.assert_allclose(C_new, C_ref)


def test_write_view():
    """Write-side view: map -> V[6] -> A[3:9]."""
    sdfg = dace.SDFG("test_write_view")
    sdfg.add_array("A", [12], dace.float64)
    sdfg.add_view("V", [6], dace.float64)

    state = sdfg.add_state()
    v = state.add_access("V")
    a = state.add_write("A")

    state.add_edge(v, "views", a, None, Memlet(data="A", subset="3:9", other_subset="0:6"))

    state.add_mapped_tasklet(
        "produce",
        {"i": "0:6"},
        {},
        "out = double(i) * 3.0",
        {"out": Memlet("V[i]")},
        output_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A_ref = np.zeros(12, dtype=np.float64)
    sdfg(A=A_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is not None
    assert _count_views(sdfg) == 0

    sdfg.validate()

    A_new = np.zeros(12, dtype=np.float64)
    sdfg(A=A_new)
    np.testing.assert_allclose(A_new, A_ref)


# Column views, strided views, flatten


def test_column_view():
    """Column extraction: A[M,N] row-major -> V[M] via A[:,COL], stride N."""
    M, N, COL = 6, 8, 2
    sdfg = dace.SDFG("test_column_view")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("B", [M], dace.float64)
    sdfg.add_view("V", [M], dace.float64, strides=[N])

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")

    state.add_edge(a, None, v, "views", Memlet(data="A", subset=f"0:{M}, {COL}", other_subset=f"0:{M}"))

    state.add_mapped_tasklet(
        "add_one",
        {"i": f"0:{M}"},
        {"inp": Memlet("V[i]")},
        "out = inp + 1.0",
        {"out": Memlet("B[i]")},
        input_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A = np.arange(M * N, dtype=np.float64).reshape(M, N)
    B_ref = np.zeros(M, dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    sdfg.validate()

    assert _count_views(sdfg) == 0

    B_new = np.zeros(M, dtype=np.float64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref)
    np.testing.assert_allclose(B_new, A[:, COL] + 1.0)


def test_column_view_w_offset():
    """Column extraction with row offset: A[2:M, COL] -> V[M-2], stride N."""
    M, N, COL = 6, 8, 2
    sdfg = dace.SDFG("test_column_view_w_offset")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("B", [M], dace.float64)
    sdfg.add_view("V", [M - 2], dace.float64, strides=[N])

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")

    state.add_edge(a, None, v, "views", Memlet(data="A", subset=f"2:{M}, {COL}", other_subset=f"0:{M - 2}"))

    state.add_mapped_tasklet(
        "add_one",
        {"i": f"0:{M - 2}"},
        {"inp": Memlet("V[i]")},
        "out = inp + 1.0",
        {"out": Memlet("B[i]")},
        input_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A = np.arange(M * N, dtype=np.float64).reshape(M, N)
    B_ref = np.zeros(M, dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    sdfg.validate()

    assert _count_views(sdfg) == 0

    B_new = np.zeros(M, dtype=np.float64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref)
    np.testing.assert_allclose(B_new[0:4], A[2:6, COL] + 1.0)


def test_strided_column_view():
    """Strided column: A[0:M:2, COL] -> V[M//2], stride 2*N."""
    M, N, COL = 8, 6, 3
    HALF = M // 2
    sdfg = dace.SDFG("test_strided_column_view")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("B", [HALF], dace.float64)
    sdfg.add_view("V", [HALF], dace.float64, strides=[N * 2])

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")

    state.add_edge(a, None, v, "views", Memlet(data="A", subset=f"0:{M}:2, {COL}", other_subset=f"0:{HALF}"))

    state.add_mapped_tasklet(
        "add_one",
        {"i": f"0:{HALF}"},
        {"inp": Memlet("V[i]")},
        "out = inp + 1.0",
        {"out": Memlet("B[i]")},
        input_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A = np.arange(M * N, dtype=np.float64).reshape(M, N)
    B_ref = np.zeros(HALF, dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is not None
    assert _count_views(sdfg) == 0

    sdfg.validate()

    B_new = np.zeros(HALF, dtype=np.float64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref)
    np.testing.assert_allclose(B_new, A[0:M:2, COL] + 1.0)


def test_flatten_view():
    """Dense flatten: A[M,N] row-major -> V[M*N], linearize/delinearize path."""
    M, N = 4, 5
    MN = M * N
    sdfg = dace.SDFG("test_flatten_view")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("B", [MN], dace.float64)
    sdfg.add_view("V", [MN], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")

    state.add_edge(a, None, v, "views", Memlet(data="A", subset=f"0:{M}, 0:{N}", other_subset=f"0:{MN}"))

    state.add_mapped_tasklet(
        "copy",
        {"i": f"0:{MN}"},
        {"inp": Memlet("V[i]")},
        "out = inp",
        {"out": Memlet("B[i]")},
        input_nodes={"V": v},
        external_edges=True,
    )

    sdfg.validate()

    A = np.arange(MN, dtype=np.float64).reshape(M, N)
    B_ref = np.zeros(MN, dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref)

    num_before = _count_views(sdfg)
    assert num_before >= 1

    p = RemoveViews()
    result = p.apply_pass(sdfg, {})

    num_after = _count_views(sdfg)
    assert num_after == 0
    sdfg.validate()

    B_new = np.zeros(MN, dtype=np.float64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref)
    np.testing.assert_allclose(B_new, A.ravel())

    if result is not None:
        assert num_after < num_before


# Reproducer: Extents compared by value at every view and transient removal site; counterexamples fixed;... (cc45541710)
def test_flatten_of_an_extent_spelled_floor_is_linearized():
    """``A``'s rows declared with Python's ``//`` (``floor``), the view edge written ``py_floor``: the edge covers
    ``A``, so the flat View is linearized away."""
    S = dace.symbol("S")
    rows = (S - 7) // 2 + 1
    sdfg = dace.SDFG("test_flatten_view_floor_spelling")
    sdfg.add_symbol("S", dace.int32)
    sdfg.add_array("A", [rows, 5], dace.float64)
    sdfg.add_array("B", [5 * rows], dace.float64)
    sdfg.add_view("V", [5 * rows], dace.float64)
    state = sdfg.add_state()
    v = state.add_access("V")
    state.add_edge(
        state.add_read("A"),
        None,
        v,
        "views",
        Memlet(data="A", subset="0:py_floor(S - 7, 2) + 1, 0:5", other_subset="0:5 * (py_floor(S - 7, 2) + 1)"),
    )
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:5 * (py_floor(S - 7, 2) + 1)"},
        {"inp": Memlet("V[i]")},
        "out = inp",
        {"out": Memlet("B[i]")},
        external_edges=True,
        input_nodes={"V": v},
    )
    sdfg.validate()
    assert RemoveViews().apply_pass(sdfg, {}) == {"V"}
    assert _count_views(sdfg) == 0
    sdfg.validate()
    A = np.random.default_rng(8).random(((21 - 7) // 2 + 1, 5))
    B = np.zeros(A.size)
    sdfg(A=A.copy(), B=B, S=21)
    np.testing.assert_allclose(B, A.ravel())


def test_view_in_interstate_edge():
    """View referenced from an interstate-edge assignment, consumed later via a symbol.

    Flow: state1 holds ``A -> V`` (flat reshape of A[M,N]). The interstate edge
    assigns ``s = V[7]``. state2 writes ``B[0] = s``. After RemoveViews runs,
    V must be folded into A and the interstate edge's RHS must be rewritten
    to ``A[1, 2]`` (for M=4, N=5: 7 // 5 = 1, 7 % 5 = 2).
    """
    M, N = 4, 5
    MN = M * N

    sdfg = dace.SDFG("view_in_interstate_edge")
    sdfg.add_array("A", [M, N], dace.int64)
    sdfg.add_array("B", [1], dace.int64)
    sdfg.add_view("V", [MN], dace.int64)

    state1 = sdfg.add_state("entry")
    a1 = state1.add_read("A")
    v1 = state1.add_access("V")
    state1.add_edge(a1, None, v1, "views", Memlet(data="A", subset=f"0:{M}, 0:{N}", other_subset=f"0:{MN}"))

    state2 = sdfg.add_state("consume")
    sdfg.add_edge(state1, state2, dace.InterstateEdge(assignments={"s": "V[7]"}))

    t = state2.add_tasklet("write", {}, {"out"}, "out = s")
    b = state2.add_write("B")
    state2.add_edge(t, "out", b, None, Memlet("B[0]"))

    sdfg.validate()

    A = np.arange(MN, dtype=np.int64).reshape(M, N)
    B_ref = np.zeros(1, dtype=np.int64)
    sdfg(A=A.copy(), B=B_ref)
    assert B_ref[0] == A.ravel()[7]

    assert _count_views(sdfg) == 1
    p = RemoveViews()
    result = p.apply_pass(sdfg, {})
    assert result is not None

    assert _count_views(sdfg) == 0
    sdfg.validate()

    # Every interstate edge must now reference A, not V.
    for e in sdfg.all_interstate_edges():
        for rhs in e.data.assignments.values():
            assert "V[" not in rhs

    B_new = np.zeros(1, dtype=np.int64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, B_ref)


def test_view_edge_from_map_entry():
    """Read view staged in through a Map: ``A -> MapEntry -> V -> tasklet``.

    The view's defining edge starts at the MapEntry, not at the viewed AccessNode (which sits at
    the far end of the memlet path, outside the scope). Splicing the view out must leave the
    MapEntry on the path -- reattaching the consumer to the outer AccessNode instead drops the
    scope node's outgoing edge and leaves its ``IN_1``/``OUT_1`` pair dangling.
    """
    sdfg = dace.SDFG("view_edge_from_map_entry")
    sdfg.add_array("A", [4, 3], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_view("vrow", [3], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    b = state.add_write("B")
    entry, exit_node = state.add_map("rows", {"i": "0:4"})
    v = state.add_access("vrow")
    t = state.add_tasklet("pick", {"inp"}, {"out"}, "out = inp")

    state.add_memlet_path(a, entry, v, memlet=Memlet(data="A", subset="i, 0:3"))
    state.add_edge(v, None, t, "inp", Memlet(data="vrow", subset="1"))
    state.add_memlet_path(t, exit_node, b, src_conn="out", memlet=Memlet(data="B", subset="i"))

    sdfg.validate()
    assert _count_views(sdfg) == 1

    assert RemoveViews().apply_pass(sdfg, {}) is not None
    assert _count_views(sdfg) == 0
    assert dangling_connectors(sdfg) == []
    sdfg.validate()
    # The consumer must still hang off the MapEntry, not off the outer AccessNode.
    assert state.scope_dict()[t] is entry

    a_arr = np.arange(12, dtype=np.float64).reshape(4, 3).copy()
    b_arr = np.zeros(4, dtype=np.float64)
    sdfg(A=a_arr, B=b_arr)
    np.testing.assert_allclose(b_arr, a_arr[:, 1])


def test_view_edge_into_map_exit():
    """Write view staged out through a Map: ``tasklet -> V -> MapExit -> B``.

    Mirror of :func:`test_view_edge_from_map_entry`: the defining edge ends at the MapExit, so
    reattaching the producer to the outer AccessNode leaves the MapExit's ``IN_1`` dangling.
    """
    sdfg = dace.SDFG("view_edge_into_map_exit")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4, 3], dace.float64)
    sdfg.add_view("vrow", [3], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    b = state.add_write("B")
    entry, exit_node = state.add_map("rows", {"i": "0:4"})
    v = state.add_access("vrow")
    t = state.add_tasklet("spread", {"inp"}, {"out"}, "out = inp + 1.0")

    state.add_memlet_path(a, entry, t, dst_conn="inp", memlet=Memlet(data="A", subset="i"))
    state.add_edge(t, "out", v, None, Memlet(data="vrow", subset="1"))
    state.add_memlet_path(v, exit_node, b, memlet=Memlet(data="B", subset="i, 0:3"))

    sdfg.validate()
    assert _count_views(sdfg) == 1

    assert RemoveViews().apply_pass(sdfg, {}) is not None
    assert _count_views(sdfg) == 0
    assert dangling_connectors(sdfg) == []
    sdfg.validate()
    assert state.scope_dict()[t] is entry

    a_arr = np.arange(4, dtype=np.float64)
    b_arr = np.zeros((4, 3), dtype=np.float64)
    sdfg(A=a_arr, B=b_arr)
    np.testing.assert_allclose(b_arr[:, 1], a_arr + 1.0)


def test_plane_view_copied_by_dst_keyed_memlet():
    """A plane view read by a COPY whose memlet names the destination must keep its plane.

    ``data_col = np.array(dcol[:, :, K-1])`` (npbench vadv) lands as ``V -> B`` with the memlet
    keyed to ``B``, so the view side is unspelled -- and splicing the view out used to rewire the
    edge to the 3-D ``A`` with that side STILL unspelled, dropping which plane is copied. Nothing
    rejected the result: ``B`` is 2-D and the memlet names ``B``, so validation checked the only
    side that was spelled, and the plane was lost silently until a later pass materialised the copy.
    """
    M, N, K, PLANE = 4, 5, 3, 2
    sdfg = dace.SDFG("test_plane_view_dst_keyed")
    sdfg.add_array("A", [M, N, K], dace.float64)
    sdfg.add_array("B", [M, N], dace.float64)
    sdfg.add_view("V", [M, N], dace.float64, strides=[N * K, K])

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")
    b = state.add_write("B")

    state.add_edge(a, None, v, "views", Memlet(data="A", subset=f"0:{M}, 0:{N}, {PLANE}", other_subset=f"0:{M}, 0:{N}"))
    # Keyed to the DESTINATION, with no other_subset: the shape the numpy frontend emits for a copy.
    state.add_edge(v, None, b, None, Memlet(data="B", subset=f"0:{M}, 0:{N}"))

    sdfg.validate()

    A = np.arange(M * N * K, dtype=np.float64).reshape(M, N, K)
    B_ref = np.zeros((M, N), dtype=np.float64)
    sdfg(A=A.copy(), B=B_ref)
    np.testing.assert_allclose(B_ref, A[:, :, PLANE])

    assert _count_views(sdfg) == 1
    assert RemoveViews().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert _count_views(sdfg) == 0

    # STRUCTURAL: the surviving A -> B edge must still say WHICH plane it reads. An unspelled
    # source side here is the silent miscompile this test exists for, so assert the subset text.
    copy_edges = [
        e for s in sdfg.states() for e in s.edges() if isinstance(e.dst, nodes.AccessNode) and e.dst.data == "B"
    ]
    assert len(copy_edges) == 1
    src_subset = copy_edges[0].data.get_src_subset(copy_edges[0], next(iter(sdfg.states())))
    assert src_subset is not None, "RemoveViews dropped the view plane from the copy memlet"
    assert src_subset.dims() == 3
    assert str(src_subset) == f"0:{M}, 0:{N}, {PLANE}"

    B_new = np.zeros((M, N), dtype=np.float64)
    sdfg(A=A.copy(), B=B_new)
    np.testing.assert_allclose(B_new, A[:, :, PLANE])


def _empty_edges(state):
    """``(src.data, dst.data)`` for every ordering (empty-memlet) edge in ``state``."""
    return [(e.src.data, e.dst.data) for e in state.edges() if e.data.is_empty()]


def test_read_view_keeps_ordering_edge():
    """An ordering edge into a read view must survive the view's removal.

    ``X --(empty)--> V`` says X runs before whoever reads V. ``_reconnect_edges`` only re-homes
    the view's OUT-edges for a read view, so the in-edge was left on the node and destroyed by
    ``remove_node`` -- and nothing rejected the result, because X keeps its other edges and the
    graph stays valid. The constraint just disappeared, so the writer of X could be scheduled
    after the read of A.
    """
    N = 8
    sdfg = dace.SDFG("read_view_ordering")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("X", [N], dace.float64)
    sdfg.add_view("V", [N], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")
    b = state.add_write("B")
    x = state.add_access("X")
    # X is produced here, so dropping the ordering edge leaves a VALID graph: silent misordering.
    t = state.add_tasklet("produce", {}, {"o"}, "o = 1.0")
    state.add_edge(t, "o", x, None, Memlet(data="X", subset="0"))
    state.add_edge(a, None, v, "views", Memlet(data="A", subset=f"0:{N}"))
    state.add_nedge(x, v, Memlet())
    state.add_nedge(v, b, Memlet(data="V", subset=f"0:{N}"))
    sdfg.validate()

    assert _count_views(sdfg) == 1
    assert RemoveViews().apply_pass(sdfg, {}) is not None
    assert _count_views(sdfg) == 0
    sdfg.validate()

    state = next(iter(sdfg.states()))
    # STRUCTURAL: the constraint now lands on the view's READER, which is what X preceded.
    assert _empty_edges(state) == [("X", "B")]
    # ... and NOT on the viewed array, which would be a strictly stronger claim.
    assert not state.edges_between(x, a)
    assert dangling_connectors(sdfg) == []


def test_write_view_keeps_ordering_edge():
    """Mirror of :func:`test_read_view_keeps_ordering_edge` for a write view.

    ``V --(empty)--> Y`` says whoever writes V runs before Y. For a write view
    ``_reconnect_edges`` only re-homes IN-edges, so this one was dropped with the node.
    """
    N = 8
    sdfg = dace.SDFG("write_view_ordering")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("Y", [N], dace.float64)
    sdfg.add_view("V", [N], dace.float64)

    state = sdfg.add_state()
    b = state.add_read("B")
    v = state.add_access("V")
    a = state.add_write("A")
    y = state.add_access("Y")
    # Y is consumed here, so dropping the ordering edge leaves a VALID graph.
    t = state.add_tasklet("consume", {"i"}, {}, "pass")
    state.add_edge(y, None, t, "i", Memlet(data="Y", subset="0"))
    state.add_nedge(b, v, Memlet(data="B", subset=f"0:{N}"))
    state.add_edge(v, "views", a, None, Memlet(data="A", subset=f"0:{N}"))
    state.add_nedge(v, y, Memlet())
    sdfg.validate()

    assert _count_views(sdfg) == 1
    assert RemoveViews().apply_pass(sdfg, {}) is not None
    assert _count_views(sdfg) == 0
    sdfg.validate()

    state = next(iter(sdfg.states()))
    # STRUCTURAL: the constraint lands on the view's WRITER, not on the viewed array A.
    assert _empty_edges(state) == [("B", "Y")]
    assert not state.edges_between(a, y)
    assert dangling_connectors(sdfg) == []


def test_ordering_edge_never_rehomed_onto_the_viewed_array():
    """The ordering edge goes to the view's readers, because the viewed array can CYCLE.

    Here ``A -> X`` already exists, so re-homing ``X --(empty)--> V`` onto the view edge's
    neighbour ``A`` would mint ``X -> A`` and close ``A -> X -> A``. Re-homing onto the reader
    ``B`` cannot: ``X -> V -> B`` already made B reachable from X, so ``X -> B`` adds no
    reachability and no cycle the graph did not already have.
    """
    N = 8
    sdfg = dace.SDFG("ordering_cycle_risk")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("X", [N], dace.float64)
    sdfg.add_view("V", [N], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")
    b = state.add_write("B")
    x = state.add_access("X")
    state.add_nedge(a, x, Memlet(data="A", subset=f"0:{N}"))
    state.add_edge(a, None, v, "views", Memlet(data="A", subset=f"0:{N}"))
    state.add_nedge(x, v, Memlet())
    state.add_nedge(v, b, Memlet(data="V", subset=f"0:{N}"))
    sdfg.validate()

    assert RemoveViews().apply_pass(sdfg, {}) is not None
    assert _count_views(sdfg) == 0

    state = next(iter(sdfg.states()))
    assert not state.has_cycles()
    assert not state.edges_between(x, a)
    assert _empty_edges(state) == [("X", "B")]
    # ``validate`` rejects a cyclic state, so this is the end-to-end check on the choice.
    sdfg.validate()


def test_view_with_ordering_edge_and_no_reader_is_kept():
    """With no reader to carry the constraint, the view is KEPT rather than removed.

    ``A -> V`` plus ``X --(empty)--> V`` and nothing else: there is no successor of V to re-home
    ``X -> V`` onto, and ``X -> A`` is the strictly stronger claim this pass must not invent.
    Refusing the removal is the only choice that neither drops nor strengthens the constraint.
    """
    N = 8
    sdfg = dace.SDFG("ordering_no_reader")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("X", [N], dace.float64)
    sdfg.add_view("V", [N], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    v = state.add_access("V")
    x = state.add_access("X")
    t = state.add_tasklet("produce", {}, {"o"}, "o = 1.0")
    state.add_edge(t, "o", x, None, Memlet(data="X", subset="0"))
    state.add_edge(a, None, v, "views", Memlet(data="A", subset=f"0:{N}"))
    state.add_nedge(x, v, Memlet())

    assert _count_views(sdfg) == 1
    RemoveViews().apply_pass(sdfg, {})
    assert _count_views(sdfg) == 1, "RemoveViews must refuse a view whose ordering edge has no home"

    state = next(iter(sdfg.states()))
    assert _empty_edges(state) == [("X", "V")]
    assert len(state.edges_between(a, v)) == 1


def _add_flat_view_read(sdfg, name, viewed, rows, cols, entry_label, consume_label, symbol, index):
    """``viewed -> name`` flat reshape in one state, read by an interstate assignment into ``symbol``."""
    sdfg.add_view(name, [rows * cols], dace.int64)
    entry = sdfg.add_state(entry_label)
    entry.add_edge(
        entry.add_read(viewed),
        None,
        entry.add_access(name),
        "views",
        Memlet(data=viewed, subset=f"0:{rows}, 0:{cols}", other_subset=f"0:{rows * cols}"),
    )
    consume = sdfg.add_state(consume_label)
    sdfg.add_edge(entry, consume, dace.InterstateEdge(assignments={symbol: f"{name}[{index}]"}))
    return entry, consume


def test_interstate_edge_table_is_rebuilt_per_run():
    """The per-run interstate-edge table may not survive its run, or a later run rewrites nothing.

    RemoveViews derives the interstate edges and their condition text once per ``apply_pass``
    because it neither adds nor removes an edge and never rewrites a condition. That is a
    per-RUN invariant, not a per-INSTANCE one: an edge added between two runs of the same
    instance must be seen by the second one.
    """
    M, N = 4, 5
    sdfg = dace.SDFG("view_table_per_run")
    sdfg.add_array("A", [M, N], dace.int64)
    sdfg.add_array("B", [1], dace.int64)
    _, consume = _add_flat_view_read(sdfg, "V1", "A", M, N, "entry", "consume", "s", 7)
    t = consume.add_tasklet("write", {}, {"out"}, "out = s")
    consume.add_edge(t, "out", consume.add_write("B"), None, Memlet("B[0]"))
    sdfg.validate()

    xform = RemoveViews()
    assert xform.apply_pass(sdfg, {}) == {"V1"}
    assert xform.interstate_edges == [], "the table outlived the run that built it"

    # A second view, and a second interstate edge, added AFTER the first run.
    second, consume2 = _add_flat_view_read(sdfg, "V2", "A", M, N, "entry2", "consume2", "u", 13)
    sdfg.add_edge(consume, second, dace.InterstateEdge())
    t2 = consume2.add_tasklet("write2", {}, {"out"}, "out = u")
    consume2.add_edge(t2, "out", consume2.add_write("B"), None, Memlet("B[0]"))
    sdfg.validate()

    assert xform.apply_pass(sdfg, {}) == {"V2"}
    assert _count_views(sdfg) == 0
    rewritten = [rhs for e in sdfg.all_interstate_edges() for rhs in e.data.assignments.values()]
    assert rewritten and all("V1[" not in rhs and "V2[" not in rhs for rhs in rewritten), rewritten
    sdfg.validate()


def test_view_named_in_a_condition_keeps_the_view():
    """A conditional edge that mentions the view refuses the fold -- so the condition TEXT is
    load-bearing in the prefilter, which is what the cached text has to reproduce."""
    M, N = 4, 5
    sdfg = dace.SDFG("view_in_condition")
    sdfg.add_array("A", [M, N], dace.int64)
    sdfg.add_array("B", [1], dace.int64)
    entry, consume = _add_flat_view_read(sdfg, "V", "A", M, N, "entry", "consume", "s", 7)
    t = consume.add_tasklet("write", {}, {"out"}, "out = s")
    consume.add_edge(t, "out", consume.add_write("B"), None, Memlet("B[0]"))

    skip = sdfg.add_state("skip")
    guard = dace.InterstateEdge(condition="V[0] > 0")
    sdfg.add_edge(entry, skip, guard)
    condition_before = guard.condition.as_string
    sdfg.validate()

    xform = RemoveViews()
    assert xform.apply_pass(sdfg, {}) is None
    assert _count_views(sdfg) == 1
    assert guard.condition.as_string == condition_before, "RemoveViews rewrote a condition"


def _reduce_into_view(view_shape, view_subset, out_shape):
    """``A[4, 5] -> Reduce(axis 1) -> V -> out[view_subset]``: a sum written through a View of ``out``."""
    sdfg = dace.SDFG("reduce_into_view")
    sdfg.add_array("A", [4, 5], dace.float64)
    sdfg.add_array("out", out_shape, dace.float64)
    sdfg.add_view("V", view_shape, dace.float64)
    state = sdfg.add_state()
    red = state.add_reduce("lambda a, b: a + b", axes=[1], identity=0)
    v = state.add_access("V")
    state.add_edge(state.add_read("A"), None, red, "_in", Memlet("A[0:4, 0:5]"))
    state.add_edge(red, "_out", v, None, Memlet(data="V", subset=",".join(f"0:{n}" for n in view_shape)))
    state.add_edge(v, "views", state.add_write("out"), None, Memlet(data="out", subset=view_subset))
    sdfg.validate()
    return sdfg


def test_reduce_output_slice_view_is_removed():
    """A Reduce writing a same-rank slice of an array through a View writes the slice directly: the View
    reshapes nothing, and a Reduce reads its output extent off the memlet. Kept, it blocks MapReduceFusion
    (which cannot initialize a View), so the reduced operand stays a full-size transient (gem's per-block sum)."""
    sdfg = _reduce_into_view([4], "2:6", [8])
    A = np.random.default_rng(0).random((4, 5))
    ref = np.zeros(8)
    ref[2:6] = A.sum(axis=1)

    assert RemoveViews().apply_pass(sdfg, {}) == {"V"}
    assert _count_views(sdfg) == 0
    sdfg.validate()
    out = np.zeros(8)
    sdfg(A=A.copy(), out=out)
    np.testing.assert_allclose(out, ref)


@pytest.mark.parametrize("implementation", ["pure", "sequential", "pure-seq", "CPU"])
def test_reduce_output_squeeze_view_is_removed(implementation):
    """A View that drops a dimension of the viewed array is no output the Reduce needs: it writes the slice."""
    sdfg = _reduce_into_view([4], "1, 0:4", [2, 4])
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, Reduce):
            node.implementation = implementation
    A = np.random.default_rng(0).random((4, 5))
    ref = np.zeros((2, 4))
    ref[1] = A.sum(axis=1)

    assert RemoveViews().apply_pass(sdfg, {}) == {"V"}
    assert _count_views(sdfg) == 0
    sdfg.validate()
    out = np.zeros((2, 4))
    sdfg(A=A.copy(), out=out)
    np.testing.assert_allclose(out, ref)


def _symbolic_reshape(view_shape: str, array_shape: str, read: bool, tasklet_subscript: bool = False) -> dace.SDFG:
    """``out[i, j] = V[i, j]`` (read) or ``V[i, j] = inp[i, j]`` (write) over the 2-D view ``V`` of ``A``, sizes
    symbolic in ``N`` and ``B``; ``tasklet_subscript`` reads ``V`` through a whole-view connector instead."""
    sdfg = dace.SDFG(f"symbolic_reshape_{'read' if read else 'write'}{'_sub' if tasklet_subscript else ''}")
    vshape = [dace.symbolic.pystr_to_symbolic(s) for s in view_shape.split(",")]
    sdfg.add_array("A", [dace.symbolic.pystr_to_symbolic(s) for s in array_shape.split(",")], dace.float64)
    sdfg.add_array("other", vshape, dace.float64)
    sdfg.add_view("V", vshape, dace.float64)
    state = sdfg.add_state()
    a, v = state.add_access("A"), state.add_access("V")
    full = ", ".join(f"0:{s}" for s in array_shape.split(","))
    rng = {"i": f"0:{view_shape.split(',')[0]}", "j": f"0:{view_shape.split(',')[1]}"}
    if not read:
        outputs = {"y": Memlet("V[i, j]")}
        state.add_mapped_tasklet(
            "w", rng, {"x": Memlet("other[i, j]")}, "y = x", outputs, output_nodes={"V": v}, external_edges=True
        )
        state.add_edge(v, "views", a, None, Memlet(f"A[{full}]"))
        return sdfg
    state.add_edge(a, None, v, "views", Memlet(f"A[{full}]"))
    if tasklet_subscript:
        inputs, code = {"x": Memlet.from_array("V", sdfg.arrays["V"])}, "y = x[i, j]"
    else:
        inputs, code = {"x": Memlet("V[i, j]")}, "y = x"
    outputs = {"y": Memlet("other[i, j]")}
    state.add_mapped_tasklet("r", rng, inputs, code, outputs, input_nodes={"V": v}, external_edges=True)
    return sdfg


def _array_reads(sdfg: dace.SDFG, name: str) -> list[str]:
    """The subsets of ``name`` on the edges into tasklets."""
    return [
        str(e.data.subset)
        for st in sdfg.states()
        for e in st.edges()
        if e.data.data == name and isinstance(e.dst, nodes.Tasklet)
    ]


def test_symbolic_split_view_copied_whole():
    """A ``(N, B*B)`` view of ``(N, B, B)`` copied whole is the array copied whole: no index needs a division."""
    N, B = 5, 3
    sdfg = dace.SDFG("symbolic_split_copy")
    sdfg.add_array("A", [dace.symbol("N"), dace.symbol("B"), dace.symbol("B")], dace.float64)
    sdfg.add_array("other", [dace.symbol("N"), dace.symbolic.pystr_to_symbolic("B**2")], dace.float64)
    sdfg.add_view("V", [dace.symbol("N"), dace.symbolic.pystr_to_symbolic("B**2")], dace.float64)
    state = sdfg.add_state()
    a, v, o = state.add_access("A"), state.add_access("V"), state.add_access("other")
    state.add_edge(a, None, v, "views", Memlet("A[0:N, 0:B, 0:B]"))
    state.add_nedge(v, o, Memlet("V[0:N, 0:B**2] -> [0:N, 0:B**2]"))
    assert RemoveViews().apply_pass(sdfg, {}) == {"V"}
    assert _count_views(sdfg) == 0
    sdfg.validate()
    A = np.random.default_rng(1).random((N, B, B))
    out = np.zeros((N, B * B))
    sdfg(A=A.copy(), other=out, N=N, B=B)
    np.testing.assert_allclose(out, A.reshape(N, B * B))


def test_symbolic_split_view_element_access_keeps_view():
    """``V[i, j]`` of a ``(N, B*B)`` view of ``(N, B, B)`` would read ``A[i, j // B, j % B]``: a division by the
    run-time ``B`` per element, slower than the View it replaces. Kept, through a memlet or a tasklet subscript."""
    for tasklet_subscript in (False, True):
        sdfg = _symbolic_reshape("N, B**2", "N, B, B", read=True, tasklet_subscript=tasklet_subscript)
        assert RemoveViews().apply_pass(sdfg, {}) is None
        assert _count_views(sdfg) == 1


def test_symbolic_merge_view_reads_and_writes():
    """``(3*N, B)`` view of ``(N, 3, B)``: ``V[i, j]`` is ``A[i // 3, i % 3, j]``, as a read and as a write (a constant
    divisor is a multiply and a shift)."""
    N, B = 4, 5
    rng = np.random.default_rng(2)
    sdfg = _symbolic_reshape("3*N, B", "N, 3, B", read=True)
    assert RemoveViews().apply_pass(sdfg, {}) == {"V"}
    sdfg.validate()
    A = rng.random((N, 3, B))
    out = np.zeros((3 * N, B))
    sdfg(A=A.copy(), other=out, N=N, B=B)
    np.testing.assert_allclose(out, A.reshape(3 * N, B))

    sdfg = _symbolic_reshape("3*N, B", "N, 3, B", read=False)
    assert RemoveViews().apply_pass(sdfg, {}) == {"V"}
    sdfg.validate()
    inp = rng.random((3 * N, B))
    A = np.zeros((N, 3, B))
    sdfg(A=A, other=inp.copy(), N=N, B=B)
    np.testing.assert_allclose(A, inp.reshape(N, 3, B))


def test_symbolic_merged_row_is_one_range():
    """A row ``V[i, 0:B]`` of a ``(N, B)`` view of the flat ``(N*B,)`` is the one range ``A[B*i : B*i + B]``."""
    N, B = 4, 3
    sdfg = dace.SDFG("symbolic_merged_row")
    sdfg.add_array("A", [dace.symbolic.pystr_to_symbolic("N*B")], dace.float64)
    sdfg.add_array("out", [dace.symbol("N")], dace.float64)
    sdfg.add_view("V", [dace.symbol("N"), dace.symbol("B")], dace.float64)
    state = sdfg.add_state()
    a, v = state.add_access("A"), state.add_access("V")
    state.add_edge(a, None, v, "views", Memlet("A[0:N*B]"))
    me, mx = state.add_map("rows", {"i": "0:N"})
    t = state.add_tasklet("sum", {"row"}, {"y"}, "y = row[0] + row[B - 1]")
    o = state.add_write("out")
    state.add_memlet_path(v, me, t, dst_conn="row", memlet=Memlet("V[i, 0:B]"))
    state.add_memlet_path(t, mx, o, src_conn="y", memlet=Memlet("out[i]"))
    assert RemoveViews().apply_pass(sdfg, {}) == {"V"}
    sdfg.validate()
    A = np.random.default_rng(4).random(N * B)
    out = np.zeros(N)
    sdfg(A=A.copy(), out=out, N=N, B=B)
    np.testing.assert_allclose(out, A.reshape(N, B)[:, 0] + A.reshape(N, B)[:, B - 1])


def test_symbolic_reshape_across_groups_is_kept():
    """``(N*B, C)`` of ``(N, B*C)`` splits no dimension group cleanly (``N*B`` is neither ``N`` nor ``N*B*C``)."""
    sdfg = _symbolic_reshape("N*B, C", "N, B*C", read=True)
    assert RemoveViews().apply_pass(sdfg, {}) is None
    assert _count_views(sdfg) == 1


def test_symbolic_reshape_of_a_slab_reads_the_slab():
    """``V[i, j]`` of a ``(N, M)`` view of the row ``A[k, 0:N*M]`` is ``A[k, M*i + j]`` (qe_vexx_k's
    ``exxbuff[ikq, buf, :].reshape((npol, nrxxs))``): affine, so the View goes."""
    K, N, M, k = 3, 4, 5, 1
    sdfg = dace.SDFG("symbolic_slab_reshape")
    sdfg.add_array("A", [K, dace.symbolic.pystr_to_symbolic("N*M")], dace.float64)
    sdfg.add_array("out", [dace.symbol("N"), dace.symbol("M")], dace.float64)
    sdfg.add_view("V", [dace.symbol("N"), dace.symbol("M")], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    state = sdfg.add_state()
    a, v = state.add_access("A"), state.add_access("V")
    state.add_edge(a, None, v, "views", Memlet("A[k, 0:N*M]"))
    state.add_mapped_tasklet(
        "r",
        {"i": "0:N", "j": "0:M"},
        {"x": Memlet("V[i, j]")},
        "y = x",
        {"y": Memlet("out[i, j]")},
        input_nodes={"V": v},
        external_edges=True,
    )
    assert RemoveViews().apply_pass(sdfg, {}) == {"V"}
    assert _count_views(sdfg) == 0
    sdfg.validate()
    A = np.random.default_rng(5).random((K, N * M))
    out = np.zeros((N, M))
    sdfg(A=A.copy(), out=out, N=N, M=M, k=k)
    np.testing.assert_allclose(out, A[k].reshape(N, M))


# Reproducer: tactics conv2d_gn_scale_maxpool_clamp: RemoveViews kept the reshape ``(B, C, H) -> (B, 2, C // 2, H)``
# because no sign of ``C`` proves ``2 * (C // 2) == C``; the reshape now records that 2 divides ``C``.
def test_reshape_view_with_floor_extent_is_removed_under_reshape_divisibility():
    B, C, H = (dace.symbol(s, positive=True) for s in "BCH")

    @dace.program
    def group_sum(x: dace.float64[B, C, H], out: dace.float64[B, 2, H]):
        y = x.reshape((B, 2, C // 2, H))
        for b, t, c, h in dace.map[0:B, 0:2, 0 : C // 2, 0:H]:
            out[b, t, h] += y[b, t, c, h]

    sdfg = group_sum.to_sdfg(simplify=True)
    divides = dace.symbolic.Relation(dace.symbolic.RelationKind.DIVIDES, 2, dace.symbolic.pystr_to_symbolic("C"))
    assert divides in sdfg.facts().relations
    RemoveViews().apply_pass(sdfg, {})
    assert _count_views(sdfg) == 0
    x = np.random.rand(3, 6, 5)
    out = np.zeros((3, 2, 5))
    sdfg(x=x, out=out, B=3, C=6, H=5)
    assert np.allclose(out, x.reshape(3, 2, 3, 5).sum(axis=2))


# Reproducer: a reshape in a called function recorded 2 | C in the callee only; inlining dropped it and the view stayed.
def test_reshape_view_in_a_callee_is_removed_after_inlining():
    B, C, H = (dace.symbol(s, positive=True) for s in "BCH")

    @dace.program
    def group_sum(x: dace.float64[B, C, H], out: dace.float64[B, 2, H]):
        y = x.reshape((B, 2, C // 2, H))
        for b, t, c, h in dace.map[0:B, 0:2, 0 : C // 2, 0:H]:
            out[b, t, h] += y[b, t, c, h]

    @dace.program
    def caller(x: dace.float64[B, C, H], out: dace.float64[B, 2, H]):
        group_sum(x, out)

    sdfg = caller.to_sdfg(simplify=True)
    RemoveViews().apply_pass(sdfg, {})
    assert _count_views(sdfg) == 0
    x = np.random.rand(3, 6, 5)
    out = np.zeros((3, 2, 5))
    sdfg(x=x, out=out, B=3, C=6, H=5)
    assert np.allclose(out, x.reshape(3, 2, 3, 5).sum(axis=2))


# Reproducer: a reshape into G groups of C // G kept its view: RemoveViews refused C // G as a per-access division.
def test_reshape_view_into_symbolic_groups_is_removed():
    B, C, H, G = (dace.symbol(s, positive=True) for s in "BCHG")

    @dace.program
    def group_sum(x: dace.float64[B, C, H], out: dace.float64[B, G, H]):
        y = x.reshape((B, G, C // G, H))
        for b, t, c, h in dace.map[0:B, 0:G, 0 : C // G, 0:H]:
            out[b, t, h] += y[b, t, c, h]

    sdfg = group_sum.to_sdfg(simplify=True)
    RemoveViews().apply_pass(sdfg, {})
    assert _count_views(sdfg) == 0
    x = np.random.rand(3, 12, 5)
    out = np.zeros((3, 3, 5))
    sdfg(x=x, out=out, B=3, C=12, H=5, G=3)
    assert np.allclose(out, x.reshape(3, 3, 4, 5).sum(axis=2))


# Reproducer: a reshape view feeding np.sum stayed: the Reduce expansion binds it to a two-state nested SDFG, which
# RemoveViews would not rebind and InlineMultistateSDFG would not inline over a View.
def test_reshape_view_bound_to_an_expanded_reduce_is_removed():
    B, C, H = (dace.symbol(s, positive=True) for s in "BCH")

    @dace.program
    def group_sum(x: dace.float64[B, C, H], out: dace.float64[B, 2, H]):
        y = x.reshape((B, 2, C // 2, H))
        out[:] = np.sum(y, axis=2)

    sdfg = group_sum.to_sdfg(simplify=True)
    sdfg.expand_library_nodes()
    sdfg.simplify()
    RemoveViews().apply_pass(sdfg, {})
    assert _count_views(sdfg) == 0
    x = np.random.rand(3, 6, 5)
    out = np.zeros((3, 2, 5))
    sdfg(x=x, out=out, B=3, C=6, H=5)
    assert np.allclose(out, x.reshape(3, 2, 3, 5).sum(axis=2))


if __name__ == "__main__":
    test_symbolic_reshape_of_a_slab_reads_the_slab()
    test_symbolic_split_view_copied_whole()
    test_symbolic_split_view_element_access_keeps_view()
    test_symbolic_merge_view_reads_and_writes()
    test_symbolic_merged_row_is_one_range()
    test_symbolic_reshape_across_groups_is_kept()
    test_view_array_array()
    test_view_slice_detect_simple()
    test_read_slice()
    test_simple_slice_view()
    test_reshape_view()
    test_squeeze_view()
    test_view_chain()
    test_noop_no_views()
    test_unsqueeze_view()
    test_multiple_views_same_state()
    test_write_view()
    test_column_view()
    test_column_view_w_offset()
    test_strided_column_view()
    test_flatten_view()
    test_flatten_of_an_extent_spelled_floor_is_linearized()
    test_view_in_interstate_edge()
    test_view_edge_from_map_entry()
    test_view_edge_into_map_exit()
    test_plane_view_copied_by_dst_keyed_memlet()
    test_read_view_keeps_ordering_edge()
    test_write_view_keeps_ordering_edge()
    test_ordering_edge_never_rehomed_onto_the_viewed_array()
    test_view_with_ordering_edge_and_no_reader_is_kept()
    test_interstate_edge_table_is_rebuilt_per_run()
    test_view_named_in_a_condition_keeps_the_view()
    test_reduce_output_slice_view_is_removed()
    for reduce_implementation in ("pure", "sequential", "pure-seq", "CPU"):
        test_reduce_output_squeeze_view_is_removed(reduce_implementation)
    test_reshape_view_with_floor_extent_is_removed_under_reshape_divisibility()
    test_reshape_view_in_a_callee_is_removed_after_inlining()
    test_reshape_view_into_symbolic_groups_is_removed()
    test_reshape_view_bound_to_an_expanded_reduce_is_removed()
