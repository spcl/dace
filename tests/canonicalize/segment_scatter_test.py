# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scatter whose rows segments of its iteration space own: ``x[k]`` lies in the block row ``k // 9`` (three rows
``3 * (k // 9) .. + 2``, built from ``repeat(arange(n), 3)`` and an argmax over three) or in a dump row nothing reads.
The CPU form shares out the segments with the nine offsets of each in order inside: no atomic, no private rows."""

import copy

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.passes.analysis.element_ranges import scatter_rows, segment_rows
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.helpers.premises import nonnegative

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def block_row_scatter(hit: dace.int64[3 * N, 3, 3], v: dace.float64[9 * N, 4], c: dace.float64[3 * N, 4]):
    row_of = np.zeros(3 * N, dtype=np.int64)
    row_of[:] = np.repeat(np.arange(N, dtype=np.int64), 3)
    valid = np.empty((3 * N, 3), np.bool_)
    for a in range(3 * N):
        for h in range(3):
            valid[a, h] = False
            for j in range(3):
                if hit[a, h, j] > 0:
                    valid[a, h] = True
    # The first of three hits (cp2k_trs4's first_hit): 0, 1 or 2
    first = np.where(hit[:, :, 0] > 0, 0, np.where(hit[:, :, 1] > 0, 1, 2))
    c_pos = row_of[:, None] * 3 + first
    sink = np.zeros((3 * N + 1, 4), dtype=np.float64)
    sink[0 : 3 * N] = c
    x0 = np.where(valid.ravel(), c_pos.ravel(), 3 * N)
    for i in range(9 * N):
        for t in range(4):
            sink[x0[i], t] = sink[x0[i], t] + v[i, t]
    c[:] = sink[0 : 3 * N]


def reference(hit: np.ndarray, v: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = c.shape[0] // 3
    first = np.argmax(hit > 0, axis=-1)
    valid = hit.max(axis=-1) > 0
    c_pos = np.repeat(np.arange(n), 3)[:, None] * 3 + first
    sink = np.zeros((3 * n + 1, 4))
    sink[: 3 * n] = c
    np.add.at(sink, np.where(valid.ravel(), c_pos.ravel(), 3 * n), v)
    return sink[: 3 * n]


def test_the_scatter_rows_are_confined_to_block_row_segments():
    """``scatter_rows`` reads off the stores that nine consecutive ``k`` update three rows of one block row: the dump
    row ``3N`` drops out behind its guard, and ``segment_rows`` finds segments of nine rows three apart."""
    sdfg = block_row_scatter.to_sdfg(simplify=True)
    canonicalize(nonnegative(sdfg, ["N"]), target="cpu")
    found = []
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapExit) and len(state.entry_node(node).map.params) == 1:
            entry = state.entry_node(node)
            if str(entry.map.range[0][1]) != "9*N - 1":
                continue
            found.extend(
                (entry.map.params[0], scatter_rows(state, edge))
                for edge in state.out_edges(node)
                if edge.data.wcr is not None and edge.data.data == "sink"
            )
    assert len(found) == 1
    param, rows = found[0]
    assert rows is not None and len(rows) == 3 and not any("N" in str(r) for r in rows)
    assert segment_rows(rows, dace.symbol(param)) == (9, 3)


def test_a_block_row_scatter_shares_out_its_segments_without_atomics():
    # Reproducer: cp2k_density_matrix_trs4's block product scatter sink[x0[k]] += prod[k] range-privatized its rows
    # per thread although the nine products of a block row update that block row's three rows alone
    sdfg = block_row_scatter.to_sdfg(simplify=True)
    canonicalize(nonnegative(sdfg, ["N"]), target="cpu")
    fin = finalize_for_target(copy.deepcopy(sdfg), "cpu")
    owners = [
        (n, st)
        for n, st in fin.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and any(p.endswith("_segment") for p in n.map.params)
    ]
    assert owners, "the scatter map is split into segments"
    scatters = [e for n, st in owners for e in st.out_edges(st.exit_node(n)) if e.data.wcr is not None]
    assert scatters and all(e.data.wcr_nonatomic for e in scatters)
    rng = np.random.default_rng(7)
    n = 5
    hit = rng.integers(0, 2, (3 * n, 3, 3)).astype(np.int64)
    v = rng.random((9 * n, 4))
    c = rng.random((3 * n, 4))
    want = reference(hit, v, c.copy())
    fin.name = "block_row_scatter_segments_test"
    fin(hit=hit, v=v, c=c, N=n)
    assert np.allclose(c, want)


if __name__ == "__main__":
    test_the_scatter_rows_are_confined_to_block_row_segments()
    test_a_block_row_scatter_shares_out_its_segments_without_atomics()
