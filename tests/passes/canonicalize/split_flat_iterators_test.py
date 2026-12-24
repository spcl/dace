# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A flat View of a C-contiguous N-D array read at a ``0:size`` iterator goes once the iterator is split."""

import math

import numpy as np
import pytest

import dace
from dace import Memlet
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.normalization.iteration_domains import NormalizeIterationDomains
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.remove_views import RemoveViews


def flat_view_sdfg(kind: str, extent: str, dims: str = "PQ") -> dace.SDFG:
    """``B[i] = 2 * V[i] + i`` for ``i`` in ``0:extent``, ``V`` the flat View of ``A``, in a map or a loop."""
    sdfg = dace.SDFG(f"split_flat_{kind}_{dims}")
    shape = [dace.symbol(d) for d in dims]
    sdfg.add_array("A", shape, dace.float64)
    sdfg.add_array("B", [math.prod(shape)], dace.float64)
    sdfg.add_view("V", [math.prod(shape)], dace.float64)
    if kind == "map":
        state = sdfg.add_state(is_start_block=True)
    else:
        loop = LoopRegion("flat", f"i < {extent}", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop, is_start_block=True)
        state = loop.add_state("body", is_start_block=True)
    array, view, out = state.add_read("A"), state.add_access("V"), state.add_write("B")
    whole = ", ".join(f"0:{d}" for d in dims)
    state.add_edge(array, None, view, "views", Memlet(f"A[{whole}] -> [0:{'*'.join(dims)}]"))
    if kind == "map":
        state.add_mapped_tasklet(
            "scale",
            {"i": f"0:{extent}"},
            {"x": Memlet("V[i]")},
            "y = 2 * x + i",
            {"y": Memlet("B[i]")},
            input_nodes={"V": view},
            output_nodes={"B": out},
            external_edges=True,
        )
    else:
        tasklet = state.add_tasklet("scale", {"x"}, {"y"}, "y = 2 * x + i")
        state.add_edge(view, None, tasklet, "x", Memlet("V[i]"))
        state.add_edge(tasklet, "y", out, None, Memlet("B[i]"))
    return sdfg


def views_left(sdfg: dace.SDFG) -> list[str]:
    return [n.data for n, owner in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.AccessNode) and n.data == "V"]


def run(sdfg: dace.SDFG, rows: int, cols: int, **sizes: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.random.default_rng(0).random((rows, cols, *sizes.values()))
    b = np.zeros(a.size)
    sdfg(A=a, B=b, P=rows, Q=cols, **sizes)
    return a, b


@pytest.mark.parametrize("kind", ["map", "loop"])
@pytest.mark.parametrize("dims", ["PQ", "PQR"])
def test_flat_view_iterator_split_removes_view(kind: str, dims: str):
    sdfg = flat_view_sdfg(kind, "*".join(dims), dims)
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1
    RemoveViews().apply_pass(sdfg, {})
    assert views_left(sdfg) == []
    a, b = run(sdfg, 3, 5, **({"R": 2} if dims == "PQR" else {}))
    assert np.allclose(b, 2 * a.ravel() + np.arange(a.size))


def nested_flat_view_sdfg(inner_it: str) -> dace.SDFG:
    """A map over ``it`` in ``0:N*X*Y*Z`` around a nested SDFG that reads ``V[inner_it]`` of a flat View ``V`` of the
    4-D ``A``, ``inner_it`` the nested symbol mapped from ``it``: ``B[it] = 2 * A.ravel()[it] + it``."""
    sizes = {d: dace.symbol(d) for d in "NXYZ"}
    shape, total = list(sizes.values()), math.prod(sizes.values())
    inner = dace.SDFG("split_flat_inner")
    inner.add_symbol(inner_it, dace.int64)
    for d in sizes:
        inner.add_symbol(d, dace.int64)
    inner.add_array("A", shape, dace.float64)
    inner.add_array("B", [total], dace.float64)
    inner.add_view("V", [total], dace.float64)
    istate = inner.add_state(is_start_block=True)
    array, view, out = istate.add_read("A"), istate.add_access("V"), istate.add_write("B")
    istate.add_edge(array, None, view, "views", Memlet("A[0:N, 0:X, 0:Y, 0:Z] -> [0:N*X*Y*Z]"))
    tasklet = istate.add_tasklet("scale", {"x"}, {"y"}, f"y = 2 * x + {inner_it}")
    istate.add_edge(view, None, tasklet, "x", Memlet(f"V[{inner_it}]"))
    istate.add_edge(tasklet, "y", out, None, Memlet(f"B[{inner_it}]"))

    sdfg = dace.SDFG(f"split_flat_nested_{inner_it}")
    sdfg.add_array("A", shape, dace.float64)
    sdfg.add_array("B", [total], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    mapping = {inner_it: "it", **{d: d for d in sizes}}
    nsdfg = state.add_nested_sdfg(inner, {"A"}, {"B"}, mapping)
    entry, exit_node = state.add_map("flat", {"it": "0:N*X*Y*Z"})
    state.add_memlet_path(state.add_read("A"), entry, nsdfg, dst_conn="A", memlet=Memlet("A[0:N, 0:X, 0:Y, 0:Z]"))
    state.add_memlet_path(nsdfg, exit_node, state.add_write("B"), src_conn="B", memlet=Memlet("B[0:N*X*Y*Z]"))
    return sdfg


@pytest.mark.parametrize("inner_it", ["it", "i"])
def test_flat_view_nested_sdfg_iterator_split_removes_view(inner_it: str):
    sdfg = nested_flat_view_sdfg(inner_it)
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1
    RemoveViews().apply_pass(sdfg, {})
    sdfg.validate()
    assert views_left(sdfg) == []
    a = np.random.default_rng(0).random((2, 3, 4, 5))
    b = np.zeros(a.size)
    sdfg(A=a, B=b, N=2, X=3, Y=4, Z=5)
    assert np.allclose(b, 2 * a.ravel() + np.arange(a.size))


def row_flat_view_sdfg(kind: str) -> dace.SDFG:
    """``B[r, c] = 2 * V[r, c]`` for ``c`` in ``0:Q*R``, ``V`` the ``(P, Q*R)`` View of ``A[P, Q, R]``: the rows stay,
    the blocks are flat (cp2k_density_matrix_trs4's ``x_blocks``)."""
    sdfg = dace.SDFG(f"split_row_flat_{kind}")
    P, Q, R = (dace.symbol(d) for d in "PQR")
    sdfg.add_array("A", [P, Q, R], dace.float64)
    sdfg.add_array("B", [P, Q * R], dace.float64)
    sdfg.add_view("V", [P, Q * R], dace.float64)
    if kind == "map":
        state = sdfg.add_state(is_start_block=True)
    else:
        loop = LoopRegion("flat", "c < Q * R", "c", "c = 0", "c = c + 1")
        sdfg.add_node(loop, is_start_block=True)
        state = loop.add_state("body", is_start_block=True)
    array, view, out = state.add_read("A"), state.add_access("V"), state.add_write("B")
    state.add_edge(array, None, view, "views", Memlet("A[0:P, 0:Q, 0:R] -> [0:P, 0:Q*R]"))
    if kind == "map":
        state.add_mapped_tasklet(
            "scale",
            {"r": "0:P", "c": "0:Q*R"},
            {"x": Memlet("V[r, c]")},
            "y = 2 * x",
            {"y": Memlet("B[r, c]")},
            input_nodes={"V": view},
            output_nodes={"B": out},
            external_edges=True,
        )
    else:
        state.add_mapped_tasklet(
            "scale",
            {"r": "0:P"},
            {"x": Memlet("V[r, c]")},
            "y = 2 * x",
            {"y": Memlet("B[r, c]")},
            input_nodes={"V": view},
            output_nodes={"B": out},
            external_edges=True,
        )
    return sdfg


@pytest.mark.parametrize("kind", ["map", "loop"])
def test_a_view_flat_in_its_trailing_dimension_takes_its_array_shape(kind: str):
    # Reproducer (cp2k_density_matrix_trs4): a (rows, B*B) View of (rows, B, B) kept its shape, and the Triton
    # kernel refused the View
    sdfg = row_flat_view_sdfg(kind)
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1
    RemoveViews().apply_pass(sdfg, {})
    assert views_left(sdfg) == []
    a = np.random.default_rng(1).random((3, 4, 5))
    b = np.zeros((3, 20))
    sdfg(A=a, B=b, P=3, Q=4, R=5)
    assert np.allclose(b, 2 * a.reshape(3, 20))


def test_flat_view_partial_iterator_keeps_view():
    sdfg = flat_view_sdfg("map", "P*Q - 1")
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is None
    RemoveViews().apply_pass(sdfg, {})
    assert views_left(sdfg) == ["V"]
    a, b = run(sdfg, 3, 5)
    assert np.allclose(b[:-1], 2 * a.ravel()[:-1] + np.arange(14))


P, Q, K = (dace.symbol(s) for s in "PQK")


@dace.program
def flat_gather(table: dace.float64[K], idx: dace.int64[P, Q], scale: dace.float64[P, Q], out: dace.float64[P, Q]):
    flat = idx.reshape(P * Q)
    picked = table[flat]
    out[:] = picked.reshape(P, Q) * scale


def test_a_gather_through_a_flat_index_view_fuses_with_its_reader():
    """``table[idx.reshape(P * Q)]`` runs over ``0:P*Q`` and its reader over ``0:P, 0:Q``. Lowered to a loop
    first, the gather's body is a nested SDFG reading the View, and the iterator never split."""
    sdfg = flat_gather.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    maps = [n.map for n, owner in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert [len(m.params) for m in maps] == [2]
    rng = np.random.default_rng(0)
    table, idx, scale, out = rng.random(9), rng.integers(0, 9, (3, 5)), rng.random((3, 5)), np.zeros((3, 5))
    sdfg(table=table, idx=idx, scale=scale, out=out, P=3, Q=5, K=9)
    assert np.allclose(out, table[idx] * scale)


if __name__ == "__main__":
    test_flat_view_iterator_split_removes_view("map", "PQ")
    test_flat_view_iterator_split_removes_view("loop", "PQ")
    test_flat_view_iterator_split_removes_view("map", "PQR")
    test_flat_view_iterator_split_removes_view("loop", "PQR")
    test_flat_view_nested_sdfg_iterator_split_removes_view("it")
    test_flat_view_nested_sdfg_iterator_split_removes_view("i")
    test_flat_view_partial_iterator_keeps_view()
    test_a_view_flat_in_its_trailing_dimension_takes_its_array_shape("map")
    test_a_view_flat_in_its_trailing_dimension_takes_its_array_shape("loop")
    test_a_gather_through_a_flat_index_view_fuses_with_its_reader()
