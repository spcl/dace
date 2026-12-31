# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An elementwise intermediate that nested SDFGs read one element at a time is recomputed at each read."""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.recompute_elementwise_reads import RecomputeElementwiseReads
from dace.transformation.passes.finalize.finalize import finalize_for_target

T, K, M, N = (dace.symbol(name, dace.int64, positive=True) for name in ("T", "K", "M", "N"))
R, C = dace.symbol("R", dace.int64, positive=True), dace.symbol("C", dace.int64, positive=True)
Z = dace.symbol("Z", dace.int64, nonnegative=True)


@dace.program
def zero_trip_product(a: dace.float64[Z], b: dace.float64[Z], out: dace.float64[1]):
    prod = a * b
    flat = prod.reshape((Z,))
    scan = np.ones(Z + 1, dtype=np.float64)
    acc = 7.0
    for i in range(Z):
        acc = acc + flat[i]
        scan[i + 1] = acc
    out[0] = scan[Z]


def ordered_program(overwrite: bool = False, extra_read: bool = False) -> dace.frontend.python.parser.DaceProgram:
    @dace.program
    def products(a: dace.float64[3, R, C, C], b: dace.float64[3, R, C, C], out: dace.float64[3]):
        residual = b - a
        prod_rr = residual * residual
        prod_xx = a * a
        prod_xp = b * (4.0 * a - 3.0 * b)
        flat_rr = prod_rr.reshape((3 * R * C * C,))
        flat_xx = prod_xx.reshape((3 * R * C * C,))
        flat_xp = prod_xp.reshape((3 * R * C * C,))
        if overwrite:
            a[0, 0, 0, 0] = a[0, 0, 0, 0] + 1.0
        scan_rr = np.zeros(3 * R * C * C, dtype=np.float64)
        scan_xx = np.zeros(3 * R * C * C, dtype=np.float64)
        scan_xp = np.zeros(3 * R * C * C, dtype=np.float64)
        acc_rr, acc_xx, acc_xp = 0.0, 0.0, 0.0
        for i in range(3 * R * C * C):
            acc_rr = acc_rr + flat_rr[i]
            acc_xx = acc_xx + flat_xx[i]
            acc_xp = acc_xp + flat_xp[i]
            scan_rr[i] = acc_rr
            scan_xx[i] = acc_xx
            scan_xp[i] = acc_xp
        out[0] = scan_rr[3 * R * C * C - 1]
        out[1] = scan_xx[3 * R * C * C - 1]
        out[2] = scan_xp[3 * R * C * C - 1]
        if extra_read:
            out[0] = out[0] + prod_xx[0, 0, 0, 0]

    return products


ordered_products = ordered_program()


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


def run_ordered(sdfg: dace.SDFG, extra_read: bool = False) -> None:
    rng = np.random.default_rng(29)
    a, b = rng.random((3, 2, 3, 3)), rng.random((3, 2, 3, 3))
    rr = (b - a) ** 2
    xx = a * a
    xp = b * (4.0 * a - 3.0 * b)
    expected = np.zeros(3)
    for values in zip(rr.flat, xx.flat, xp.flat):
        for k, value in enumerate(values):
            expected[k] = expected[k] + value
    if extra_read:
        expected[0] = expected[0] + xx[0, 0, 0, 0]
    args = dace.Config.get("compiler", "cpu", "args") + " -fno-fast-math -ffp-contract=off"
    with dace.config.set_temporary("compiler", "cpu", "args", value=args):
        out = np.zeros(3)
        sdfg(a=a, b=b, out=out, R=2, C=3)
    np.testing.assert_array_equal(out, expected)


def test_full_products_read_by_a_pinned_sequential_fold_are_recomputed():
    sdfg = ordered_products.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    # The reshaped fold is a loop nest now; the sunk scans pin the whole nest
    pinned = [r for r in sdfg.nodes() if isinstance(r, dace.sdfg.state.LoopRegion) and r.pinned_by]
    assert len(pinned) == 1
    assert all(r.pinned_by for r in pinned[0].all_control_flow_regions() if isinstance(r, LoopRegion))
    assert not any(name.startswith(("prod_", "residual", "__tmp")) for name in sdfg.arrays)
    assert not any(d.transient and len(d.shape) == 4 for d in sdfg.arrays.values())
    recomputed = {name for name in sdfg.arrays if name.startswith("recomputed_")}
    input_reads = [
        edge
        for state in sdfg.states()
        for tasklet in state.nodes()
        if isinstance(tasklet, dace.sdfg.nodes.Tasklet)
        and any(edge.data.data in recomputed for edge in state.out_edges(tasklet))
        for edge in state.in_edges(tasklet)
        if edge.data.data not in recomputed
    ]
    assert input_reads
    # The recomputation reads the inputs at the nest's iterators: no division or modulo rebuilds an address
    assert all(
        edge.data.data in ("a", "b")
        and "py_floor" not in str(edge.data.subset)
        and "py_mod" not in str(edge.data.subset)
        for edge in input_reads
    ), [(edge.data.data, str(edge.data.subset)) for edge in input_reads]
    finalize_for_target(sdfg, "cpu")
    assert pinned[0].pinned_by
    run_ordered(sdfg)


def test_zero_trip_recomputed_fold_keeps_the_unwritten_scan_value():
    sdfg = zero_trip_product.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert "prod" not in sdfg.arrays
    finalize_for_target(sdfg, "cpu")
    out = np.zeros(1)
    sdfg(a=np.empty(0), b=np.empty(0), out=out, Z=0)
    np.testing.assert_array_equal(out, np.ones(1))


def test_a_product_read_outside_the_pinned_fold_stays_materialized():
    sdfg = ordered_program(extra_read=True).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert "prod_xx" in sdfg.arrays
    assert not any(name.startswith("recomputed_prod_xx") for name in sdfg.arrays)
    finalize_for_target(sdfg, "cpu")
    run_ordered(sdfg, extra_read=True)


def test_recomputation_does_not_read_an_overwritten_input():
    sdfg = ordered_program(overwrite=True).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert "prod_xx" in sdfg.arrays
    assert not any(name.startswith("recomputed_prod_xx") for name in sdfg.arrays)
    finalize_for_target(sdfg, "cpu")
    run_ordered(sdfg)


# Reproducer: viterbi stored scores = V[:, None] + log_trans, 512 MiB written and read every step, for an argmax fold
# that reads it one element at a time (viterbi, XL, ault19 vit2 927325)
def test_an_elementwise_intermediate_read_by_elements_is_not_stored():
    assert not run(viterbi_steps), "the intermediate is still materialized"


def test_viterbi_max_propagates_nan_like_numpy():
    sdfg = viterbi_steps.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    rng = np.random.default_rng(7)
    V, log_trans, log_emit = rng.random(30), rng.random((30, 30)), rng.random((30, 4))
    log_trans[5, 3] = np.nan
    obs = rng.integers(0, 4, 6).astype(np.int64)
    back = np.zeros((6, 30), np.int64)
    sdfg(V=V.copy(), log_trans=log_trans, log_emit=log_emit, obs=obs, back=back, T=6, K=30, M=4)
    np.testing.assert_array_equal(back, reference(V, log_trans, log_emit, obs))


def test_an_intermediate_read_in_a_later_nested_sdfg_is_recomputed_there():
    assert run_first_row(overwrite=False) == 1


def test_an_intermediate_whose_input_changes_before_its_read_is_stored():
    assert run_first_row(overwrite=True) is None, "the read would see the overwritten input"


if __name__ == "__main__":
    test_full_products_read_by_a_pinned_sequential_fold_are_recomputed()
    test_zero_trip_recomputed_fold_keeps_the_unwritten_scan_value()
    test_a_product_read_outside_the_pinned_fold_stays_materialized()
    test_recomputation_does_not_read_an_overwritten_input()
    test_an_elementwise_intermediate_read_by_elements_is_not_stored()
    test_viterbi_max_propagates_nan_like_numpy()
    test_an_intermediate_read_in_a_later_nested_sdfg_is_recomputed_there()
    test_an_intermediate_whose_input_changes_before_its_read_is_stored()
