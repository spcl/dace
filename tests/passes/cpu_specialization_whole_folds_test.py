# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CPU decides the axes of a fold on the whole fold, apart from the zero fill it was fused with."""

import numpy as np

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.split_seeded_folds import SplitSeededFolds
from dace.transformation.passes.finalize.finalize import finalize_for_target

M, N = (dace.symbol(s, dtype=dace.int64) for s in "MN")
SUM = "lambda a, b: a + b"


def seeded_row_sum(name: str, strides: list) -> dace.SDFG:
    """``map i: { y[i] = 0; map j: y[i] += A[i, j] }`` over an ``A`` of the given strides."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [M, N], dace.float64, strides=strides)
    sdfg.add_array("y", [M], dace.float64)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("rows", {"i": "0:M"}, schedule=dtypes.ScheduleType.Default)
    inner, inner_exit = state.add_map("columns", {"j": "0:N"}, schedule=dtypes.ScheduleType.Default)
    seed = state.add_tasklet("seed", {}, {"o"}, "o = 0.0")
    fold = state.add_tasklet("fold", {"v"}, {"o"}, "o = v")
    state.add_nedge(outer, seed, dace.Memlet())
    state.add_nedge(seed, inner, dace.Memlet())
    state.add_memlet_path(seed, outer_exit, state.add_write("y"), src_conn="o", memlet=dace.Memlet("y[i]"))
    state.add_memlet_path(state.add_read("A"), outer, inner, fold, dst_conn="v", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(
        fold, inner_exit, outer_exit, state.add_write("y"), src_conn="o", memlet=dace.Memlet("y[i]", wcr=SUM)
    )
    sdfg.validate()
    return sdfg


def innermost_maps(sdfg: dace.SDFG) -> list[tuple[nodes.MapEntry, dace.SDFGState]]:
    """Every map that holds no other map, with its state."""
    return [
        (entry, state)
        for entry, state in sdfg.all_nodes_recursive()
        if isinstance(entry, nodes.MapEntry)
        and not any(isinstance(n, nodes.MapEntry) for n in state.scope_children()[entry])
    ]


def test_a_fold_across_the_layout_leaves_its_fill_and_still_runs_after_it():
    sdfg = seeded_row_sum("whole_folds_columns", [1, M])
    assert SplitSeededFolds().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    maps = sorted(tuple(n.map.params) for n, state in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert maps == [("i",), ("i", "j")]
    a, y = np.asfortranarray(np.random.default_rng(0).random((37, 11))), np.full(37, np.nan)
    sdfg(A=a, y=y, M=37, N=11)
    np.testing.assert_allclose(y, a.sum(axis=1), rtol=1e-12)


def test_a_fold_along_the_layout_keeps_its_register_sum():
    sdfg = seeded_row_sum("whole_folds_rows", [N, 1])
    assert SplitSeededFolds().apply_pass(sdfg, {}) is None


def test_the_contiguous_axis_of_a_column_major_row_sum_goes_innermost():
    @dace.program
    def whole_folds_rowsum(A: dace.float64[M, N], y: dace.float64[M]):
        for i in range(M):
            y[i] = 0.0
            for j in range(N):
                y[i] += abs(A[i, j])

    sdfg = whole_folds_rowsum.to_sdfg(simplify=True)
    sdfg.arrays["A"].strides = [1, M]
    canonicalize(sdfg, target="cpu")
    fold = [n.map.params[-1] for n, state in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    finalize_for_target(sdfg, "cpu", validate=True)
    assert len(fold) == 2 and fold[1] not in {m.map.params[-1] for m, state in innermost_maps(sdfg)}, (
        "no map walks the columns innermost"
    )
    for rows, columns in ((3000, 7), (5, 900)):
        a, y = np.asfortranarray(np.random.default_rng(1).random((rows, columns))), np.full(rows, np.nan)
        sdfg(A=a, y=y, M=rows, N=columns)
        np.testing.assert_allclose(y, a.sum(axis=1), rtol=1e-12)


# Reproducer: conv_3d, 2.1 times slower than 1.1.10. N against the box width 2 R + 1 is undecided for the outer axes
def test_a_box_sum_folds_a_line_of_cells_at_a_time():
    n, r = dace.symbol("N", dtype=dace.int64, positive=True), dace.symbol("R", dtype=dace.int64, positive=True)

    @dace.program
    def whole_folds_box(x: dace.float64[n, n], w: dace.float64[2 * r + 1, 2 * r + 1], y: dace.float64[n, n]):
        for i in range(n):
            for j in range(n):
                y[i, j] = 0.0
                for a in range(2 * r + 1):
                    for b in range(2 * r + 1):
                        y[i, j] += w[a, b] * x[min(n - 1, max(0, i + a - r)), min(n - 1, max(0, j + b - r))]

    sdfg = whole_folds_box.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)
    folds = [
        e.data.subset
        for m, state in innermost_maps(sdfg)
        for e in state.in_edges(state.exit_node(m))
        if e.data.wcr is not None and m.map.params[-1] in {str(s) for s in e.data.subset[-1][0].free_symbols}
    ]
    assert folds, "no map folds along the last dimension of y innermost"
    rng = np.random.default_rng(4)
    x, w, y, expected = rng.random((9, 9)), rng.random((5, 5)), np.full((9, 9), np.nan), np.zeros((9, 9))
    for a in range(5):
        for b in range(5):
            rows, columns = (np.clip(np.arange(9) + d - 2, 0, 8) for d in (a, b))
            expected += w[a, b] * x[np.ix_(rows, columns)]
    sdfg(x=x, w=w, y=y, N=9, R=2)
    np.testing.assert_allclose(y, expected, rtol=1e-12)


if __name__ == "__main__":
    test_a_fold_across_the_layout_leaves_its_fill_and_still_runs_after_it()
    test_a_fold_along_the_layout_keeps_its_register_sum()
    test_the_contiguous_axis_of_a_column_major_row_sum_goes_innermost()
    test_a_box_sum_folds_a_line_of_cells_at_a_time()
