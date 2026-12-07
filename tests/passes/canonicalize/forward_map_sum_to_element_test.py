# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``ForwardMapSumToElement``: a map sum staged in a zero-seeded scalar and added to one element sums into it, so the
outer map collapses into one map with a reduction axis."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.forward_map_sum_to_element import ForwardMapSumToElement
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
    ForwardMapSumToElement.drop_read(state, read)
    assert source not in state.nodes()


if __name__ == "__main__":
    test_a_row_sum_added_to_its_element_is_one_map_with_a_reduction_axis()
    test_a_nonzero_seed_keeps_its_value()
    test_an_update_that_scales_the_element_is_not_a_sum_into_it()
    test_dropping_the_seed_read_drops_its_source_node_kept_in_scope_by_an_empty_memlet()
