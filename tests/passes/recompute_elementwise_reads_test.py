# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""An elementwise intermediate that nested SDFGs read one element at a time is recomputed at each read."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.recompute_elementwise_reads import RecomputeElementwiseReads

T, K, M, N = (dace.symbol(name, dace.int64, positive=True) for name in ("T", "K", "M", "N"))


@dace.program
def viterbi_steps(
    V: dace.float64[K],
    log_trans: dace.float64[K, K],
    log_emit: dace.float64[K, M],
    obs: dace.int64[T],
    back: dace.int64[T, K],
):
    for t in range(1, T):
        scores = V[:, None] + log_trans
        best_row = np.empty((scores.shape[1],), np.int64)
        for k in range(scores.shape[1]):
            best = scores[0, k]
            best_row[k] = 0
            for r in range(1, scores.shape[0]):
                if best == best and (scores[r, k] != scores[r, k] or scores[r, k] > best):
                    best = scores[r, k]
                    best_row[k] = r
        back[t] = best_row
        V[:] = np.max(scores, axis=0) + log_emit[:, obs[t]]


def reference(V: np.ndarray, log_trans: np.ndarray, log_emit: np.ndarray, obs: np.ndarray) -> np.ndarray:
    back = np.zeros((obs.size, V.size), np.int64)
    for t in range(1, obs.size):
        scores = V[:, None] + log_trans
        back[t] = np.argmax(scores, axis=0)
        V = np.max(scores, axis=0) + log_emit[:, obs[t]]
    return back


def first_row(overwrite: bool) -> dace.SDFG:
    """``X = A[:, None] + B``; optionally ``A[:] = 0``; then a nested SDFG per column reads ``out[j] = X[0, j]``."""
    sdfg = dace.SDFG("first_row")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N, K], dace.float64)
    sdfg.add_array("out", [K], dace.float64)
    sdfg.add_transient("X", [N, K], dace.float64)
    produce = sdfg.add_state("produce", is_start_block=True)
    produce.add_mapped_tasklet(
        "add",
        {"i": "0:N", "j": "0:K"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i, j]")},
        "x = a + b",
        {"x": dace.Memlet("X[i, j]")},
        external_edges=True,
    )
    last = produce
    if overwrite:
        last = sdfg.add_state_after(produce, "overwrite")
        last.add_mapped_tasklet("zero", {"i": "0:N"}, {}, "a = 0", {"a": dace.Memlet("A[i]")}, external_edges=True)
    read = sdfg.add_state_after(last, "read")
    body = dace.SDFG("body")
    body.add_array("X", [N, K], dace.float64)
    body.add_array("out", [K], dace.float64)
    body.add_symbol("j", dace.int64)
    inner = body.add_state("copy")
    inner.add_edge(
        inner.add_read("X"), None, inner.add_write("out"), None, dace.Memlet(data="X", subset="0, j", other_subset="j")
    )
    entry, exit_node = read.add_map("columns", {"j": "0:K"})
    nsdfg = read.add_nested_sdfg(body, {"X": None}, {"out": None}, symbol_mapping={"N": N, "K": K, "j": "j"})
    read.add_memlet_path(read.add_read("X"), entry, nsdfg, memlet=dace.Memlet("X[0:N, 0:K]"), dst_conn="X")
    read.add_memlet_path(nsdfg, exit_node, read.add_write("out"), memlet=dace.Memlet("out[0:K]"), src_conn="out")
    return sdfg


def run_first_row(overwrite: bool) -> int | None:
    sdfg = first_row(overwrite)
    applied = RecomputeElementwiseReads().apply_pass(sdfg, {})
    rng = np.random.default_rng(11)
    A, B, out = rng.random(5), rng.random((5, 6)), np.zeros(6)
    want = A[0] + B[0]
    sdfg(A=A, B=B, out=out, N=5, K=6)
    np.testing.assert_array_equal(out, want)
    return applied


def run(program: dace.frontend.python.parser.DaceProgram) -> list[str]:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    rng = np.random.default_rng(7)
    V, log_trans, log_emit = rng.random(30), rng.random((30, 30)), rng.random((30, 4))
    obs = rng.integers(0, 4, 6).astype(np.int64)
    back = np.zeros((6, 30), np.int64)
    sdfg(V=V.copy(), log_trans=log_trans, log_emit=log_emit, obs=obs, back=back, T=6, K=30, M=4)
    np.testing.assert_array_equal(back, reference(V, log_trans, log_emit, obs))
    return [
        name for sd in sdfg.all_sdfgs_recursive() for name, d in sd.arrays.items() if d.transient and len(d.shape) == 2
    ]


# Reproducer: viterbi stored scores = V[:, None] + log_trans, 512 MiB written and read every step, for an argmax fold
# that reads it one element at a time (viterbi, XL, ault19 vit2 927325)
def test_an_elementwise_intermediate_read_by_elements_is_not_stored():
    assert not run(viterbi_steps), "the intermediate is still materialized"


def test_an_intermediate_read_in_a_later_nested_sdfg_is_recomputed_there():
    assert run_first_row(overwrite=False) == 1


def test_an_intermediate_whose_input_changes_before_its_read_is_stored():
    assert run_first_row(overwrite=True) is None, "the read would see the overwritten input"


if __name__ == "__main__":
    test_an_elementwise_intermediate_read_by_elements_is_not_stored()
    test_an_intermediate_read_in_a_later_nested_sdfg_is_recomputed_there()
    test_an_intermediate_whose_input_changes_before_its_read_is_stored()
