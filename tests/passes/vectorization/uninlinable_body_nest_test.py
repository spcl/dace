# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map whose body keeps a nested SDFG fed a body value or indexing by the lane stays scalar.

The walker never descends into a nested SDFG inside a tile body. When body flattening cannot inline one (CloudSC's
third ``loop_body`` in ``single_state_body_42_map``, which ``isolate_nested_sdfg`` refuses), the body value it reads
is widened to a tile around it and the exit gate refused the whole SDFG after tiling had begun.
"""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.utils.map_predicates import NO_VECTORIZE_MARKER
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")


def accumulate_nest() -> dace.SDFG:
    """``for k in range(3): o[i] += s * k``, reading the body scalar ``s``."""
    inner = dace.SDFG("accumulate_inner")
    inner.add_symbol("i", dace.int64)
    inner.add_scalar("s", dace.float64)
    inner.add_array("o", [N], dace.float64)
    loop = LoopRegion("acc", "k < 3", "k", "k = 0", "k = k + 1")
    inner.add_node(loop, is_start_block=True)
    state = loop.add_state("acc_body", is_start_block=True)
    tasklet = state.add_tasklet("acc", {"a", "c"}, {"b"}, "b = c + a * k")
    state.add_edge(state.add_read("s"), None, tasklet, "a", dace.Memlet("s[0]"))
    state.add_edge(state.add_read("o"), None, tasklet, "c", dace.Memlet("o[i]"))
    state.add_edge(tasklet, "b", state.add_write("o"), None, dace.Memlet("o[i]"))
    return inner


def body_scalar_into_nest() -> dace.SDFG:
    """``for i in map(0:N): d = A[i] - B[i]; C[i] += 3 * d`` with the accumulation in a nest inlining cannot take."""
    sdfg = dace.SDFG("body_scalar_into_nest")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_scalar("d", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    sub = state.add_tasklet("sub", {"a", "b"}, {"c"}, "c = a - b")
    state.add_memlet_path(state.add_read("A"), entry, sub, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(state.add_read("B"), entry, sub, dst_conn="b", memlet=dace.Memlet("B[i]"))
    d = state.add_access("d")
    state.add_edge(sub, "c", d, None, dace.Memlet("d[0]"))
    nest = state.add_nested_sdfg(accumulate_nest(), {"s", "o"}, {"o"}, symbol_mapping={"N": "N", "i": "i"})
    # Stands in for CloudSC's nest that isolate_nested_sdfg refuses
    nest.no_inline = True
    state.add_edge(d, None, nest, "s", dace.Memlet("d[0]"))
    state.add_memlet_path(state.add_read("C"), entry, nest, dst_conn="o", memlet=dace.Memlet("C[i]"))
    state.add_memlet_path(nest, exit_, state.add_write("C"), src_conn="o", memlet=dace.Memlet("C[i]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): CloudSC's GPU vectorize legs raised "nested SDFG collapses the tile to one lane ...
# __map_fusion_zdqs (2,) through single-element connector" after tiling had begun
def test_a_map_feeding_a_body_value_to_a_nest_that_stays_stays_scalar_and_correct():
    sdfg = body_scalar_into_nest()

    with pytest.warns(UserWarning, match=r"leaving map 'm__tile_main' un-tiled: nested SDFG 'accumulate_inner'"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})

    labels = [node.map.label for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    assert labels and all(label.endswith(NO_VECTORIZE_MARKER) for label in labels), labels
    n = 13
    rng = np.random.default_rng(0)
    a, b, c = rng.random(n), rng.random(n), rng.random(n)
    expected = c + 3 * (a - b)
    sdfg(A=a, B=b, C=c, N=n)
    np.testing.assert_allclose(c, expected)


def lane_indexed_nest(reads: bool) -> dace.SDFG:
    """``b[i] = 2 * a[i] + i``, or ``b[i] = 3`` without ``reads``, on whole global arrays."""
    inner = dace.SDFG("lane_indexed_inner")
    inner.add_symbol("N", dace.int64)
    inner.add_symbol("i", dace.int64)
    inner.add_array("b", [N], dace.float64)
    state = inner.add_state()
    if reads:
        inner.add_array("a", [N], dace.float64)
        tasklet = state.add_tasklet("lane", {"x"}, {"y"}, "y = 2 * x + i")
        state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet("a[i]"))
    else:
        tasklet = state.add_tasklet("lane", {}, {"y"}, "y = 3.0")
    state.add_edge(tasklet, "y", state.add_write("b"), None, dace.Memlet("b[i]"))
    return inner


def global_lane_access_in_nest(reads: bool) -> dace.SDFG:
    """``for i in map(0:N): B[i] = nest(A, i); C[i] = A[i] + 1`` with a nest inlining cannot take."""
    sdfg = dace.SDFG(f"global_lane_access_in_nest_{int(reads)}")
    sdfg.add_symbol("N", dace.int64)
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    nest = state.add_nested_sdfg(
        lane_indexed_nest(reads), {"a"} if reads else set(), {"b"}, symbol_mapping={"N": "N", "i": "i"}
    )
    nest.no_inline = True
    if reads:
        state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="a", memlet=dace.Memlet("A[0:N]"))
    else:
        state.add_nedge(entry, nest, dace.Memlet())
    state.add_memlet_path(nest, exit_, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[0:N]"))
    # The sibling makes phase 2 nest the body, so the kept nest sits inside it where the walker does not descend
    sibling = state.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1.0")
    state.add_memlet_path(state.add_read("A"), entry, sibling, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(sibling, exit_, state.add_write("C"), src_conn="y", memlet=dace.Memlet("C[i]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): a kept nest indexing a global array by the lane ran once per tile, so B was written
# only at lanes 0, 4, 8, 12 with no warning or error
@pytest.mark.parametrize("reads", [True, False])
def test_a_map_whose_kept_nest_indexes_a_global_by_the_lane_stays_scalar_and_correct(reads: bool):
    sdfg = global_lane_access_in_nest(reads)

    with pytest.warns(UserWarning, match=r"leaving map 'm__tile_main' un-tiled: nested SDFG 'lane_indexed_inner'"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})

    labels = [node.map.label for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    assert labels and all(label.endswith(NO_VECTORIZE_MARKER) for label in labels), labels
    n = 13
    a, b, c = np.random.default_rng(0).random(n), np.zeros(n), np.zeros(n)
    lane = np.arange(n, dtype=np.float64)
    expected_b = 2 * a + lane if reads else np.full(n, 3.0)
    sdfg(A=a, B=b, C=c, N=n)
    np.testing.assert_allclose(b, expected_b)
    np.testing.assert_allclose(c, a + 1)


if __name__ == "__main__":
    test_a_map_feeding_a_body_value_to_a_nest_that_stays_stays_scalar_and_correct()
    test_a_map_whose_kept_nest_indexes_a_global_by_the_lane_stays_scalar_and_correct(True)
    test_a_map_whose_kept_nest_indexes_a_global_by_the_lane_stays_scalar_and_correct(False)
