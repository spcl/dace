# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""EliminateDeadStores drops the zeros of an array when the several stores of one map body together write every element
that is read afterwards: a small matrix per grid point, assembled entry by entry (CloudSC's implicit solver)."""

import itertools

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
S = dace.symbol("S")
T = dace.symbol("T")

CORNERS = tuple(itertools.product(range(2), range(2)))


def matrix_per_point(
    stored=CORNERS,
    read_rows: str = "T:N",
    body_reads: str = "a[1, 0, i]",
    dynamic: bool = False,
    fill_map: bool = False,
) -> dace.SDFG:
    """``a = 0; for i in T:N: a[r, c, i] = b[r, c, i] for the stored corners, a[1, 1, i] += body_reads``, then
    ``out[i] = sum(a[:2, :2, i])`` for ``i`` in ``read_rows``. The matrix has the symbolic extent ``S``."""
    sdfg = dace.SDFG("matrix_per_point")
    sdfg.add_array("b", [2, 2, N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("a", [S, S, N], dace.float64)
    sdfg.add_symbol("T", dace.int64)
    state = sdfg.add_state()
    zeroed = state.add_access("a")
    if fill_map:
        ranges = {"p": "0:S", "q": "0:S", "k": "0:N"}
        zeros = {"z": dace.Memlet("a[p, q, k]")}
        state.add_mapped_tasklet("zeros", ranges, {}, "z = 0.0", zeros, output_nodes={"a": zeroed}, external_edges=True)
    else:
        fill = FillLibraryNode("memset_a", value=0)
        state.add_node(fill)
        whole = dace.Memlet("a[0:S, 0:S, 0:N]")
        state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, zeroed, None, whole)

    entry, exit_node = state.add_map("assemble", {"i": "T:N"})
    state.add_nedge(zeroed, entry, dace.Memlet())
    b, assembled = state.add_read("b"), state.add_access("a")
    for r, c in stored:
        copy = state.add_tasklet(f"store_{r}{c}", {"x"}, {"y"}, "y = x")
        state.add_memlet_path(b, entry, copy, dst_conn="x", memlet=dace.Memlet(f"b[{r}, {c}, i]"))
        state.add_edge(copy, "y", assembled, None, dace.Memlet(data="a", subset=f"{r}, {c}, i", dynamic=dynamic))
    pivot = state.add_tasklet("pivot", {"old", "x"}, {"y"}, "y = old + x")
    state.add_edge(assembled, None, pivot, "old", dace.Memlet("a[1, 1, i]"))
    state.add_edge(assembled, None, pivot, "x", dace.Memlet(body_reads))
    factored, matrix = state.add_access("a"), state.add_access("a")
    state.add_edge(pivot, "y", factored, None, dace.Memlet("a[1, 1, i]"))
    state.add_memlet_path(assembled, exit_node, matrix, memlet=dace.Memlet("a[0:2, 0:2, i]"))
    state.add_memlet_path(factored, exit_node, matrix, memlet=dace.Memlet("a[1, 1, i]"))

    solve_entry, solve_exit = state.add_map("solve", {"i": read_rows})
    total = state.add_tasklet("total", {f"x{r}{c}" for r, c in CORNERS}, {"y"}, "y = x00 + x01 + x10 + x11")
    for r, c in CORNERS:
        state.add_memlet_path(matrix, solve_entry, total, dst_conn=f"x{r}{c}", memlet=dace.Memlet(f"a[{r}, {c}, i]"))
    state.add_memlet_path(total, solve_exit, state.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def zeroes(sdfg: dace.SDFG) -> int:
    """The fill nodes of ``sdfg`` and its maps that read nothing."""
    return sum(
        isinstance(node, FillLibraryNode)
        or (isinstance(node, nodes.MapEntry) and all(e.data.is_empty() for e in state.in_edges(node)))
        for node, state in sdfg.all_nodes_recursive()
    )


@pytest.mark.parametrize("fill_map", [False, True], ids=["fill_node", "fill_map"])
def test_zeros_under_a_matrix_that_the_body_stores_entry_by_entry_are_dropped(fill_map: bool):
    sdfg = matrix_per_point(fill_map=fill_map)
    assert EliminateDeadStores().apply_pass(sdfg, {})
    assert zeroes(sdfg) == 0
    sdfg.validate()
    b, out = np.random.default_rng(1).random((2, 2, 9)), np.full(9, -1.0)
    sdfg(b=b, out=out, N=9, S=3, T=2)
    np.testing.assert_allclose(out[2:], (b.sum(axis=(0, 1)) + b[1, 0])[2:])
    np.testing.assert_array_equal(out[:2], -1.0)


@pytest.mark.parametrize(
    "still_read",
    [
        {"stored": CORNERS[:1] + CORNERS[2:]},
        {"read_rows": "0:N"},
        {"body_reads": "a[2, 0, i]"},
        {"body_reads": "a[1, 0, i - 1]"},
        {"dynamic": True},
    ],
    ids=["entry_not_stored", "earlier_rows", "body_reads_beyond", "body_reads_another_row", "store_may_not_happen"],
)
@pytest.mark.parametrize("fill_map", [False, True], ids=["fill_node", "fill_map"])
def test_zeros_that_something_still_reads_are_kept(still_read: dict, fill_map: bool):
    sdfg = matrix_per_point(**still_read, fill_map=fill_map)
    EliminateDeadStores().apply_pass(sdfg, {})
    assert zeroes(sdfg) == 1


@dace.program
def solver(b: dace.float64[2, 2, N], rhs: dace.float64[2, N], x: dace.float64[2, N], first: dace.int64):
    a = np.zeros((S, S, N))
    for i in range(first, N):
        a[0, 0, i] = 1.0 + b[0, 0, i] + b[0, 1, i]
        a[0, 1, i] = -b[0, 1, i]
        a[1, 1, i] = 1.0 + b[1, 0, i] + b[1, 1, i]
        a[1, 0, i] = -b[1, 0, i]
    for i in range(first, N):
        a[0, 1, i] = a[0, 1, i] / a[0, 0, i]
        a[1, 1, i] = a[1, 1, i] - a[0, 1, i] * a[1, 0, i]
    for i in range(first, N):
        x[1, i] = (rhs[1, i] - a[0, 1, i] * rhs[0, i]) / a[1, 1, i]
        x[0, i] = (rhs[0, i] - a[1, 0, i] * x[1, i]) / a[0, 0, i]


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_the_canonical_solver_zeroes_no_matrix(target: str):
    sdfg = solver.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target=target)
    assert zeroes(sdfg) == 0
