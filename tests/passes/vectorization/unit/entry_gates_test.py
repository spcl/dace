# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The vectorizer's entry gates leave a map scalar BEFORE any tile pass mutates, so a whole run never raises.

Each shape below used to be found only after tiling began (an access with no tile-op lowering) and was undone by
restoring a snapshot of the SDFG. They are now found on the graph as it enters, and the run keeps the kernel correct.
"""

import numpy as np
import pytest

import dace
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.utils.map_predicates import NO_VECTORIZE_MARKER
from dace.transformation.passes.vectorization.vectorize_multi_dim import (
    AssertNoUnsplattableAccesses,
    VectorizeCPUMultiDim,
)

N = dace.symbol("N")


def lane_id_store() -> dace.SDFG:
    """``for i in map(0:N): B[i] = i``: a zero-input tasklet whose value differs per lane."""
    sdfg = dace.SDFG("lane_id_store")
    sdfg.add_array("B", [N], dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    tasklet = state.add_tasklet("iota", set(), {"o"}, "o = i")
    state.add_nedge(entry, tasklet, dace.Memlet())
    state.add_memlet_path(tasklet, exit_, state.add_access("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    return sdfg


def indexed_arm() -> dace.SDFG:
    """``for i in map(0:N): B[i] = A[i] if C[i] > 0 else V[K[i]]``: an array subscript inside a conditional arm."""
    sdfg = dace.SDFG("indexed_arm")
    for name, dtype in (("A", dace.float64), ("B", dace.float64), ("C", dace.float64), ("K", dace.int64)):
        sdfg.add_array(name, [N], dtype)
    sdfg.add_array("V", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    tasklet = state.add_tasklet(
        "pick", {"a", "c", "v", "k"}, {"o"}, "o = (a if (c > 0) else v[k])", language=dace.Language.Python
    )
    for name, conn, memlet in (
        ("A", "a", "A[i]"),
        ("C", "c", "C[i]"),
        ("K", "k", "K[i]"),
        ("V", "v", "V[0:N]"),
    ):
        state.add_memlet_path(state.add_access(name), entry, tasklet, dst_conn=conn, memlet=dace.Memlet(memlet))
    state.add_memlet_path(tasklet, exit_, state.add_access("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    return sdfg


@pytest.mark.parametrize("build", [lane_id_store, indexed_arm])
def test_the_gate_marks_the_map_scalar_before_tiling(build):
    sdfg = build()
    with pytest.warns(UserWarning, match=r"leaving map\(s\) \['m'\] .* un-tiled"):
        assert AssertNoUnsplattableAccesses(widths=(4,)).apply_pass(sdfg, {}) is None
    labels = {n.map.label for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)}
    assert labels == {"m" + NO_VECTORIZE_MARKER}


def test_a_lane_id_store_runs_correct_through_the_vectorizer():
    sdfg = lane_id_store()
    with pytest.warns(UserWarning, match="un-tiled"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    b = np.zeros(13, dtype=np.int64)
    sdfg(B=b, N=13)
    np.testing.assert_array_equal(b, np.arange(13))


def test_an_indexed_arm_runs_correct_through_the_vectorizer():
    sdfg = indexed_arm()
    with pytest.warns(UserWarning, match="un-tiled"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    n = 13
    rng = np.random.default_rng(0)
    a, c, v = rng.random(n), rng.random(n) - 0.5, rng.random(n)
    k = rng.integers(0, n, n)
    b = np.zeros(n)
    sdfg(A=a, B=b, C=c, K=k, V=v, N=n)
    np.testing.assert_array_equal(b, np.where(c > 0, a, v[k]))


if __name__ == "__main__":
    test_the_gate_marks_the_map_scalar_before_tiling(lane_id_store)
    test_the_gate_marks_the_map_scalar_before_tiling(indexed_arm)
    test_a_lane_id_store_runs_correct_through_the_vectorizer()
    test_an_indexed_arm_runs_correct_through_the_vectorizer()
