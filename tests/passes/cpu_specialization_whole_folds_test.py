# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CPU decides the axes of a fold on the whole fold, apart from the zero fill it was fused with."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.split_seeded_folds import SplitSeededFolds, seeded_fold
from dace.transformation.passes.finalize.finalize import finalize_for_target

M, N = (dace.symbol(s, dtype=dace.int64) for s in "MN")
SUM = "lambda a, b: a + b"


def seeded_row_sum(name: str, strides: list, blocks: int = 0) -> dace.SDFG:
    """``map i: { y[i] = 0; map j: y[i] += A[i, j] }`` over an ``A`` of the given strides, block ``t`` of ``blocks``."""
    lead, first = ([blocks], "t, ") if blocks else ([], "")
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [*lead, M, N], dace.float64, strides=strides)
    sdfg.add_array("y", [*lead, M], dace.float64)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("rows", {"i": "0:M"}, schedule=dtypes.ScheduleType.Default)
    inner, inner_exit = state.add_map("columns", {"j": "0:N"}, schedule=dtypes.ScheduleType.Default)
    seed = state.add_tasklet("seed", {}, {"o"}, "o = 0.0")
    fold = state.add_tasklet("fold", {"v"}, {"o"}, "o = v")
    state.add_nedge(outer, seed, dace.Memlet())
    state.add_nedge(seed, inner, dace.Memlet())
    out = state.add_write("y")
    state.add_memlet_path(seed, outer_exit, out, src_conn="o", memlet=dace.Memlet(f"y[{first}i]"))
    state.add_memlet_path(state.add_read("A"), outer, inner, fold, dst_conn="v", memlet=dace.Memlet(f"A[{first}i, j]"))
    state.add_memlet_path(fold, inner_exit, outer_exit, out, src_conn="o", memlet=dace.Memlet(f"y[{first}i]", wcr=SUM))
    sdfg.validate()
    return sdfg


def innermost_maps(sdfg: dace.SDFG) -> list[tuple[nodes.MapEntry, dace.SDFGState]]:
    """Every map that holds no other map, also in a nested SDFG, with its state."""

    def holds_map(node: nodes.Node) -> bool:
        inner = node.sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG) else [(node, None)]
        return any(isinstance(n, nodes.MapEntry) for n, unused in inner)

    return [
        (entry, state)
        for entry, state in sdfg.all_nodes_recursive()
        if isinstance(entry, nodes.MapEntry) and not any(map(holds_map, state.scope_children()[entry]))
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


# Reproducer: ICON's cell gathers, 1.4 to 1.8 times slower than 1.1.10 once their fill was split off
@pytest.mark.parametrize("named_after", ["table", "value"])
def test_a_fold_that_reads_through_an_index_table_stays_with_its_fill(named_after):
    """Also when the memlet of the read names the value it goes into (icon_gather)."""
    k = dace.symbol("K", dtype=dace.int64)

    @dace.program
    def whole_folds_gather(x: dace.float64[N], w: dace.float64[k, N], idx: dace.int64[k, N], y: dace.float64[N]):
        for i in range(N):
            y[i] = 0.0
            for n in range(k):
                y[i] += w[n, i] * x[idx[n, i]]

    sdfg = whole_folds_gather.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert any(
        isinstance(n, nodes.MapEntry) and seeded_fold(state, n) is not None for n, state in sdfg.all_nodes_recursive()
    ), "the canonical form holds no fill beside a fold"
    if named_after == "value":
        gathers = [
            (nested, state, edge)
            for nested in sdfg.all_sdfgs_recursive()
            if nested.parent_nsdfg_node is not None
            for state in nested.states()
            for node in state.data_nodes()
            if node.data in nested.parent_nsdfg_node.in_connectors
            for edge in state.out_edges(node)
        ]
        assert gathers, "no nested body gathers"
        for nested, state, edge in gathers:
            name, unused = nested.add_scalar("gathered", dace.float64, transient=True, find_new_name=True)
            value = state.add_access(name)
            state.add_nedge(edge.src, value, dace.Memlet(data=name, subset="0", other_subset=edge.data.subset))
            state.add_edge(value, None, edge.dst, edge.dst_conn, dace.Memlet(data=name, subset="0"))
            state.remove_edge(edge)
        sdfg.validate()
    assert SplitSeededFolds().apply_pass(sdfg, {}) is None
    finalize_for_target(sdfg, "cpu", validate=True)
    rng = np.random.default_rng(3)
    x, w, idx, y = rng.random(50), rng.random((3, 50)), rng.integers(0, 50, (3, 50)), np.full(50, np.nan)
    sdfg(x=x, w=w, idx=idx, y=y, K=3, N=50)
    np.testing.assert_allclose(y, (w * x[idx]).sum(axis=0), rtol=1e-12)


# Reproducer (never remove): a row sum inside a map kept the loop over the rows inside the one over the elements,
# which then neither vectorized nor read the array along its layout (qe_vexx_k, one thread 1.8x)
def test_a_column_sum_inside_a_map_walks_the_contiguous_axis_innermost():
    sdfg = dace.SDFG("whole_folds_enclosed")
    sdfg.add_array("A", [3, M, N], dace.float64, strides=[M * N, 1, M])
    sdfg.add_array("y", [3, M], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"t": "0:3"})
    body = seeded_row_sum("row_sum", [M * N, 1, M], blocks=3)
    nest = state.add_nested_sdfg(body, {"A"}, {"y"}, symbol_mapping={"M": M, "N": N, "t": "t"})
    state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="A", memlet=dace.Memlet("A[t, 0:M, 0:N]"))
    state.add_memlet_path(nest, exit_node, state.add_write("y"), src_conn="y", memlet=dace.Memlet("y[t, 0:M]"))
    sdfg.validate()
    assert SplitSeededFolds().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    maps = [n.map.params for n, unused in body.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert sorted(maps) == [["i"], ["j", "i"]]
    # Code generation makes an add atomic where two maps write the node it ends in
    adds = [
        state.in_degree(edge.dst)
        for edge, state in body.all_edges_recursive()
        if isinstance(edge.src, nodes.MapExit) and isinstance(edge.dst, nodes.AccessNode) and edge.data.wcr
    ]
    assert adds == [1]
    a = np.random.default_rng(4).random((3, 11, 37))  # block, column, row: the rows are contiguous
    y = np.full((3, 37), np.nan)
    sdfg(A=a, y=y, M=37, N=11)
    np.testing.assert_allclose(y, a.sum(axis=1), rtol=1e-12)


if __name__ == "__main__":
    test_a_column_sum_inside_a_map_walks_the_contiguous_axis_innermost()
    test_a_fold_across_the_layout_leaves_its_fill_and_still_runs_after_it()
    test_a_fold_along_the_layout_keeps_its_register_sum()
    test_the_contiguous_axis_of_a_column_major_row_sum_goes_innermost()
    for side in ("table", "value"):
        test_a_fold_that_reads_through_an_index_table_stays_with_its_fill(side)
