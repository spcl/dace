# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A flat ``(P*Q,)`` View of a ``(P, Q)`` array read at a ``0:P*Q`` iterator goes once the iterator is split."""

import numpy as np
import pytest

import dace
from dace import Memlet
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.split_flat_iterators import SplitFlatIterators
from dace.transformation.passes.remove_views import RemoveViews


def flat_view_sdfg(kind: str, extent: str) -> dace.SDFG:
    """``B[i] = 2 * V[i] + i`` for ``i`` in ``0:extent``, ``V`` the flat View of ``A``, in a map or a loop."""
    sdfg = dace.SDFG(f"split_flat_{kind}")
    rows, cols = dace.symbol("P"), dace.symbol("Q")
    sdfg.add_array("A", [rows, cols], dace.float64)
    sdfg.add_array("B", [rows * cols], dace.float64)
    sdfg.add_view("V", [rows * cols], dace.float64)
    if kind == "map":
        state = sdfg.add_state(is_start_block=True)
    else:
        loop = LoopRegion("flat", f"i < {extent}", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop, is_start_block=True)
        state = loop.add_state("body", is_start_block=True)
    array, view, out = state.add_read("A"), state.add_access("V"), state.add_write("B")
    state.add_edge(array, None, view, "views", Memlet("A[0:P, 0:Q] -> [0:P*Q]"))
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


def run(sdfg: dace.SDFG, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.random.default_rng(0).random((rows, cols))
    b = np.zeros(rows * cols)
    sdfg(A=a, B=b, P=rows, Q=cols)
    return a, b


@pytest.mark.parametrize("kind", ["map", "loop"])
def test_flat_view_iterator_split_removes_view(kind: str):
    sdfg = flat_view_sdfg(kind, "P*Q")
    assert SplitFlatIterators().apply_pass(sdfg, {}) == 1
    RemoveViews().apply_pass(sdfg, {})
    assert views_left(sdfg) == []
    a, b = run(sdfg, 3, 5)
    assert np.allclose(b, 2 * a.ravel() + np.arange(15))


def test_flat_view_partial_iterator_keeps_view():
    sdfg = flat_view_sdfg("map", "P*Q - 1")
    assert SplitFlatIterators().apply_pass(sdfg, {}) is None
    RemoveViews().apply_pass(sdfg, {})
    assert views_left(sdfg) == ["V"]
    a, b = run(sdfg, 3, 5)
    assert np.allclose(b[:-1], 2 * a.ravel()[:-1] + np.arange(14))


if __name__ == "__main__":
    test_flat_view_iterator_split_removes_view("map")
    test_flat_view_iterator_split_removes_view("loop")
    test_flat_view_partial_iterator_keeps_view()
