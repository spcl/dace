# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ForwardToElement``: a map sum staged in a zero-seeded scalar and added to one element sums into it, so the
outer map collapses into one map with a reduction axis."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.forward_to_element import ForwardToElement, MapSum
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = (dace.symbol(s, dace.int64, positive=True) for s in "NM")


@dace.program
def row_dot_update(a: dace.float64[N, M], b: dace.float64[M], idx: dace.int64[N], out: dace.float64[N]):
    for i in range(N):
        acc = 0.0
        for j in range(M):
            acc = acc + a[idx[i], j] * b[j]
        out[i] = out[i] + acc


@dace.program
def row_dot_seeded(a: dace.float64[N, M], b: dace.float64[M], idx: dace.int64[N], out: dace.float64[N]):
    for i in range(N):
        acc = 1.0
        for j in range(M):
            acc = acc + a[idx[i], j] * b[j]
        out[i] = out[i] + acc


@dace.program
def row_dot_scaled_update(a: dace.float64[N, M], b: dace.float64[M], idx: dace.int64[N], out: dace.float64[N]):
    for i in range(N):
        acc = 0.0
        for j in range(M):
            acc = acc + a[idx[i], j] * b[j]
        out[i] = 2.0 * out[i] + acc


@dace.program
def window_sums(a: dace.float64[N, M], first: dace.int64, last: dace.int64, out: dace.float64[2]):
    total = 0.0
    squares = 0.0
    for i in range(first, last + 1):
        for j in range(M):
            value = a[i, j]
            total = total + value
            squares = squares + value * value
    out[0] = total
    out[1] = squares


def privatized_sum_in_two_maps() -> dace.SDFG:
    """``out[i, j]`` copied into ``acc``, ``acc += a[i, j, k]`` over a map on ``k``, ``out[i, j] = acc``, inside a map on
    ``i`` and a map on ``j``: the element reaches the copy through two map entries."""
    sdfg = dace.SDFG("privatized_sum_in_two_maps")
    sdfg.add_array("a", [N, M, 3], dace.float64)
    sdfg.add_array("out", [N, M], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:N"})
    inner_entry, inner_exit = state.add_map("inner", {"j": "0:M"})
    sum_entry, sum_exit = state.add_map("sum", {"k": "0:3"})
    seed, summed = state.add_access("acc"), state.add_access("acc")
    term = state.add_tasklet("term", {"__in"}, {"__out"}, "__out = __in")
    state.add_memlet_path(
        state.add_read("out"), outer_entry, inner_entry, seed, memlet=dace.Memlet("out[i, j]", other_subset="0")
    )
    state.add_nedge(seed, sum_entry, dace.Memlet())
    state.add_memlet_path(
        state.add_read("a"),
        outer_entry,
        inner_entry,
        sum_entry,
        term,
        dst_conn="__in",
        memlet=dace.Memlet("a[i, j, k]"),
    )
    state.add_memlet_path(
        term, sum_exit, summed, src_conn="__out", memlet=dace.Memlet("acc[0]", wcr="lambda x, y: x + y")
    )
    state.add_memlet_path(
        summed, inner_exit, outer_exit, state.add_write("out"), memlet=dace.Memlet("out[i, j]", other_subset="0")
    )
    return sdfg


def maps(sdfg: dace.SDFG) -> list[dace.nodes.MapEntry]:
    return [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]


def operands() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The rows are read through an index, as QE's ``ijtoh``: no product lift takes the loop."""
    rng = np.random.default_rng(0)
    return rng.random((6, 5)), rng.random(5), rng.permutation(6), rng.random(6)


def test_a_row_sum_added_to_its_element_is_one_map_with_a_reduction_axis():
    """Reproducer (QE newdxx): the staged ``acc`` kept the row sum in a nested map, so GPU ran one thread per row
    and the long axis in order."""
    sdfg = row_dot_update.to_sdfg()
    canonicalize(sdfg, target="gpu")
    found = maps(sdfg)
    assert len(found) == 1 and len(found[0].map.params) == 2, [m.map.params for m in found]
    assert not any(name.startswith("acc") for name in sdfg.arrays)
    sdfg = row_dot_update.to_sdfg()
    canonicalize(sdfg)
    a, b, idx, out = operands()
    ref = out + a[idx] @ b
    sdfg(a=a, b=b, idx=idx, out=out, N=6, M=5)
    assert np.allclose(out, ref)


def test_a_nonzero_seed_keeps_its_value():
    sdfg = row_dot_seeded.to_sdfg()
    canonicalize(sdfg)
    a, b, idx, out = operands()
    ref = out + a[idx] @ b + 1.0
    sdfg(a=a, b=b, idx=idx, out=out, N=6, M=5)
    assert np.allclose(out, ref)


def test_an_update_that_scales_the_element_is_not_a_sum_into_it():
    sdfg = row_dot_scaled_update.to_sdfg()
    canonicalize(sdfg)
    a, b, idx, out = operands()
    ref = 2.0 * out + a[idx] @ b
    sdfg(a=a, b=b, idx=idx, out=out, N=6, M=5)
    assert np.allclose(out, ref)


def test_a_privatized_element_read_through_two_map_entries_leaves_no_dangling_connector():
    """Reproducer (icon_scatter's symmetric gather): the dropped read of ``out`` freed only the innermost map entry's
    connectors, so the outer entry kept a dangling ``OUT_out`` and validation failed after fusion."""
    sdfg = privatized_sum_in_two_maps()
    sdfg.validate()
    assert ForwardToElement().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "acc" not in sdfg.arrays
    rng = np.random.default_rng(0)
    a, out = rng.random((4, 5, 3)), rng.random((4, 5))
    ref = out + a.sum(axis=2)
    sdfg(a=a, out=out, N=4, M=5)
    assert np.allclose(out, ref)


def test_dropping_the_seed_read_drops_its_source_node_kept_in_scope_by_an_empty_memlet():
    """Reproducer (qe_regterg GPU, zero premises): the element a privatized accumulator was seeded from stayed as an
    access node with only the empty memlet that held it in the outer map; block tiling later nested that scope,
    dropped the memlet, and validation refused the isolated node."""
    sdfg = dace.SDFG("seed_read_anchor")
    sdfg.add_array("X", [N], dace.float64)
    sdfg.add_array("Y", [N], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:N"})
    inner_entry, inner_exit = state.add_map("inner", {"j": "0:1"})
    tasklet = state.add_tasklet("seed", {"x"}, {"y"}, "y = x")
    source = state.add_access("X")
    state.add_nedge(outer_entry, source, dace.Memlet())
    state.add_memlet_path(source, inner_entry, tasklet, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("Y"), src_conn="y", memlet=dace.Memlet("Y[i]")
    )
    read = next(e for e in state.in_edges(tasklet))
    MapSum.drop_read(state, read)
    assert source not in state.nodes()


def test_a_row_sum_folded_by_the_outer_map_is_one_map_over_both_axes():
    """Reproducer (Rodinia srad's sums over its region): NormalizeWCR's private kept the sum of a row in a nested map, so
    a GPU thread took a whole row and only the rows were shared out."""
    sdfg = window_sums.to_sdfg()
    canonicalize(sdfg, target="gpu")
    nests = [n.map for n in maps(sdfg) if n.map.get_param_num() == 1 and n.map.range.num_elements() != 1]
    assert not nests, nests
    assert any(n.map.get_param_num() == 2 for n in maps(sdfg)), maps(sdfg)
    for rows, columns, first, last in ((1, 1, 0, 0), (9, 13, 2, 7), (4, 3, 2, 1)):
        a, out = np.random.default_rng(1).random((rows, columns)), np.zeros(2)
        sdfg(a=a, first=first, last=last, out=out, N=rows, M=columns)
        window = a[first : last + 1]
        np.testing.assert_allclose(out, [window.sum(), (window * window).sum()], rtol=1e-12)


# Reproducer (never remove): a float sum added to an integer element moved onto the element, truncating every term.
def test_a_sum_of_another_type_is_not_added_term_by_term():
    sdfg = dace.SDFG("sum_into_integer")
    sdfg.add_array("a", [3, 8], dace.float64)
    sdfg.add_array("out", [3], dace.int64)
    sdfg.add_scalar("acc", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:3"})
    sum_entry, sum_exit = state.add_map("sum", {"k": "0:8"})
    seed, summed = state.add_access("acc"), state.add_access("acc")
    zero = state.add_tasklet("zero", {}, {"__out"}, "__out = 0")
    state.add_nedge(entry, zero, dace.Memlet())
    state.add_edge(zero, "__out", seed, None, dace.Memlet("acc[0]"))
    state.add_nedge(seed, sum_entry, dace.Memlet())
    term = state.add_tasklet("term", {"__in"}, {"__out"}, "__out = __in")
    state.add_memlet_path(state.add_read("a"), entry, sum_entry, term, dst_conn="__in", memlet=dace.Memlet("a[i, k]"))
    state.add_memlet_path(
        term, sum_exit, summed, src_conn="__out", memlet=dace.Memlet("acc[0]", wcr="lambda x, y: x + y")
    )
    add = state.add_tasklet("add", {"x", "s"}, {"__out"}, "__out = x + s")
    state.add_memlet_path(state.add_read("out"), entry, add, dst_conn="x", memlet=dace.Memlet("out[i]"))
    state.add_edge(summed, None, add, "s", dace.Memlet("acc[0]"))
    state.add_memlet_path(add, exit_node, state.add_write("out"), src_conn="__out", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    ForwardToElement().apply_pass(sdfg, {})
    out = np.full(3, 5, dtype=np.int64)
    sdfg(a=np.full((3, 8), 0.75), out=out)
    assert np.all(out == 11)


if __name__ == "__main__":
    test_a_row_sum_folded_by_the_outer_map_is_one_map_over_both_axes()
    test_a_privatized_element_read_through_two_map_entries_leaves_no_dangling_connector()
    test_a_row_sum_added_to_its_element_is_one_map_with_a_reduction_axis()
    test_a_nonzero_seed_keeps_its_value()
    test_an_update_that_scales_the_element_is_not_a_sum_into_it()
    test_dropping_the_seed_read_drops_its_source_node_kept_in_scope_by_an_empty_memlet()
    test_a_sum_of_another_type_is_not_added_term_by_term()
