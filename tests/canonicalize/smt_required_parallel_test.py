# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loops that ARE parallel but that affine / polyhedral analysis cannot prove.

Each kernel here is genuinely parallelizable, and each is out of reach of the dependence
analysis canonicalize ships today -- non-linear subscripts, array indirection, or a fact that
lives in a programmer assertion rather than in the index expressions. They are the target set
for an SMT-backed dependence oracle.

Every case is asserted twice:

* **numerics** -- unconditionally. Canonicalize is value-preserving, so whatever it decides,
  the kernel must still compute the reference. These assertions guard against the far worse
  outcome than "left sequential": wrongly parallelizing one of these shapes.
* **parallelism** -- a plain assertion: the oracle reaches every case, and ``z3-solver`` is a
  hard project dependency, so each case runs unconditionally.

The negative case must stay refused forever; it is a plain assertion because no solver should
ever certify it.

Sources: cases 1-4 are the SMT-required shapes from the parallelization paper (guarded
polynomial indirection, asserted unique scatter, hybrid sparse partitioning, and the CLOUDSC
triangular nest where the solver found 6 reducible loops DaCe's heuristics missed).

A solver proving a loop parallel only UNDER an assumption (case 2's uniqueness precondition is
the archetype) must not silently assume it: the assumption is a CONTRACT and belongs in the
machinery that already exists for this --
:func:`~dace.transformation.tracked_assumptions.record_assumption` plus the
runtime trap emitted by ``AssumeSymbolConstraints``, the same way ``ScatterToGuardedMaps``
(``assume_no_conflicts``) and ``VersionUnderConstraintPremises`` (``assume_constraints``) already
turn an unprovable precondition into a checked one.
"""

import re

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
K = dace.symbol("K")


def cpu_canon(sdfg: dace.SDFG) -> dace.SDFG:
    canonicalize(
        sdfg,
        target="cpu",
        interchange_carry_with_map=True,
        validate_all=False,
    )
    return sdfg


def residual_loops(sdfg: dace.SDFG) -> int:
    """Sequential LoopRegions, counted across nested SDFGs (Maps live there too)."""
    return sum(
        1
        for sd in sdfg.all_sdfgs_recursive()
        for cfr in sd.all_control_flow_regions()
        if isinstance(cfr, LoopRegion) and cfr.loop_variable
    )


# #
# Case 1 -- guarded polynomial indirection.                                    #
# #
# ``A[i] = A[IDX[i] * IDX[i-1]] + 1`` under the guard ``IDX[i]*IDX[i-1] > i``. Affine analysis
# sees a non-linear product feeding an indirect read and must assume a loop-carried RAW for
# every iteration. The solver asks whether the write at k can be the read at k+1: a real
# dependence needs ``P == k`` while the guard forces ``P > k+1``, i.e. ``k > k+1`` -- UNSAT, so
# the sequential chain provably breaks.


@dace.program
def guarded_poly_indirection(A: dace.float64[N], IDX: dace.int64[N]):
    for i in range(1, N):
        if IDX[i] * IDX[i - 1] > i:
            A[i] = A[IDX[i] * IDX[i - 1]] + 1.0
        else:
            A[i] = 0.0


def reference_guarded_poly(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = a.copy()
    for i in range(1, a.shape[0]):
        p = int(idx[i]) * int(idx[i - 1])
        out[i] = out[p] + 1.0 if p > i else 0.0
    return out


def test_guarded_poly_indirection_is_value_preserving():
    n = 16
    rng = np.random.default_rng(1)
    a = rng.random(n)
    # Keep every guarded product in range so the reference and the SDFG read the same slots.
    idx = np.ones(n, dtype=np.int64) * 3
    expected = reference_guarded_poly(a, idx)

    sdfg = cpu_canon(guarded_poly_indirection.to_sdfg(simplify=True))
    got = a.copy()
    sdfg(A=got, IDX=idx.copy(), N=n)
    assert np.allclose(got, expected), "canonicalize must preserve the guarded indirection"


def test_guarded_poly_indirection_parallelizes():
    """The oracle closes this one in ``BreakAntiDependence``, not in ``LoopToMap``: the guard
    ``P > i`` refutes a read-BEHIND, which leaves a pure anti-dependence (iteration ``i`` reads
    ``A[P]`` with ``P > i``, written later), and a pre-loop snapshot of ``A`` breaks it. The
    affine matcher cannot even phrase the question -- the frontend hands the branch condition
    and the subscript two DIFFERENT copies of ``IDX[i]``, so the guard has to be resolved back
    through its interstate bindings before it says anything about the read."""
    sdfg = cpu_canon(guarded_poly_indirection.to_sdfg(simplify=True))
    assert residual_loops(sdfg) == 0


@dace.program
def conditionally_staged_guard(A: dace.float64[N], IDX: dace.int64[N], C: dace.int64[N]):
    g = 10.0
    for i in range(1, N):
        if C[i] > 0:
            g = IDX[i]
        if g > i:
            A[i] = A[IDX[i]] + 1.0


def reference_conditionally_staged_guard(a: np.ndarray, idx: np.ndarray, c: np.ndarray) -> np.ndarray:
    out = a.copy()
    g = 10.0
    for i in range(1, a.shape[0]):
        if c[i] > 0:
            g = idx[i]
        if g > i:
            out[i] = out[idx[i]] + 1.0
    return out


def test_a_conditionally_staged_guard_is_not_bound_to_the_loop_read():
    """Reproducer: ``g`` is written only inside a branch, so its live value is carried; binding
    ``g`` to ``IDX[i]`` made the solver prove a read-ahead the loop does not have and snapshot
    ``A``, dropping the prior iteration's update."""
    a0 = np.array([5.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    idx = np.array([0, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
    c = np.zeros(8, dtype=np.int64)
    expected = reference_conditionally_staged_guard(a0, idx, c)
    sdfg = cpu_canon(conditionally_staged_guard.to_sdfg(simplify=True))
    got = a0.copy()
    sdfg(A=got, IDX=idx.copy(), C=c.copy(), N=8)
    assert np.allclose(got, expected)


# #
# Case 2 -- asserted unique scatter.                                           #
# #
# ``A[IDX[k]] += B[k]``. Whether this is parallel depends on a fact no compiler can read off
# the code: that IDX holds no duplicates. Under the programmer assertion
# ``forall i<j: IDX[i] != IDX[j]`` the solver (LIA + theory of arrays) certifies no two
# iterations collide. Without it the WAW must be assumed. This is the case that MUST come out
# as a contract plus a runtime check, never a silent assumption.


@dace.program
def unique_scatter(A: dace.float64[N], B: dace.float64[N], IDX: dace.int64[N]):
    for k in range(N):
        A[IDX[k]] = A[IDX[k]] + B[k]


@dace.program
def overwriting_scatter(A: dace.float64[N], B: dace.float64[N], IDX: dace.int64[N]):
    """The same indirect write with no accumulation, which is what the runtime contract is about.

    ``forward_store_to_load`` rewrites the accumulating form above into a WCR that lowers to
    ``reduce_atomic``, and an atomic combine is order-independent -- so duplicates in IDX are
    correct there and the guard rightly exempts it. This form defines the element instead of
    combining into it, so two iterations landing on one index is a genuine race and the guard has
    something to catch.
    """
    for k in range(N):
        A[IDX[k]] = B[k]


def test_unique_scatter_is_value_preserving():
    n = 12
    rng = np.random.default_rng(2)
    a, b = rng.random(n), rng.random(n)
    idx = rng.permutation(n).astype(np.int64)  # the uniqueness precondition holds
    expected = a.copy()
    for k in range(n):
        expected[idx[k]] += b[k]

    sdfg = cpu_canon(unique_scatter.to_sdfg(simplify=True))
    got = a.copy()
    sdfg(A=got, B=b.copy(), IDX=idx.copy(), N=n)
    assert np.allclose(got, expected), "canonicalize must preserve the scatter"


def test_unique_scatter_already_parallelizes_under_a_runtime_contract():
    """MEASURED: this one needs no solver. ``ScatterToGuardedMaps`` already lifts it to a Map
    guarded by a runtime duplicate-index check, which is precisely the "prove it under a
    precondition, then check the precondition at runtime" contract an SMT oracle would feed.
    Recorded here so the SMT work does not re-solve a solved case."""
    sdfg = cpu_canon(unique_scatter.to_sdfg(simplify=True))
    assert residual_loops(sdfg) == 0, "the guarded-scatter path should already parallelize this"


def test_duplicate_indices_take_the_sequential_fallback():
    """The other half of the contract: indices that VIOLATE uniqueness must not race. The guard
    dispatches to the original loop, so a colliding index array computes the sequential answer --
    the last write to each slot wins -- instead of aborting the program.

    Runs the OVERWRITING scatter. The accumulating form is exempt, and correctly so:
    ``forward_store_to_load`` turns it into a WCR that lowers to ``reduce_atomic``, which gives the
    sequential answer under duplicates at any thread count (measured).
    """
    sdfg = cpu_canon(overwriting_scatter.to_sdfg(simplify=True))
    idx = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    b = np.arange(1.0, 9.0)
    a = np.zeros(8)
    sdfg(A=a, B=b, IDX=idx, N=8)
    want = np.zeros(8)
    for k in range(8):
        want[idx[k]] = b[k]
    assert np.array_equal(a, want), (a, want)


def guard_check_nodes(sdfg: dace.SDFG) -> list:
    """Every ``ScatterConflictCheck`` libnode in the tree -- the guard's compute half."""
    from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck

    return [
        n
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for n in st.nodes()
        if isinstance(n, ScatterConflictCheck)
    ]


def guard_trap_tasklets(sdfg: dace.SDFG) -> list:
    """Every trap tasklet -- the guard's abort half, keyed on the count symbol it reads.

    Matched on the count symbol rather than on ``std::abort``, which the unrelated
    nonnegative-symbol assumption tasklet also emits."""
    return [
        n
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for n in st.nodes()
        if isinstance(n, nodes.Tasklet) and "__scatter_guard_check_" in n.code.as_string
    ]


def test_overwriting_scatter_keeps_the_whole_guard():
    """A plain indirect overwrite keeps its conflict check, and the check picks between the parallel
    Map and the original loop, pinned sequential, at run time: no trap, no ``std::abort``."""
    sdfg = cpu_canon(overwriting_scatter.to_sdfg(simplify=True))
    loops = [
        cfr
        for sd in sdfg.all_sdfgs_recursive()
        for cfr in sd.all_control_flow_regions()
        if isinstance(cfr, LoopRegion) and cfr.loop_variable
    ]
    assert loops and all(loop.pinned_by for loop in loops), (
        "every loop left must be the pinned fallback; any other would make the guard vacuous"
    )
    checks = guard_check_nodes(sdfg)
    assert len(checks) == 1, f"expected one conflict check, got {[n.label for n in checks]}"
    assert not guard_trap_tasklets(sdfg), "a collision takes the fallback, it must not abort"
    code = "\n".join(c.code for c in sdfg.generate_code())
    assert re.search(r"if \(\(?__scatter_guard_check_\w+ > 0\)?\)", code), (
        "the dispatch must survive to codegen, not just to the SDFG"
    )


def test_accumulating_scatter_is_versioned_and_stays_right_under_duplicates():
    """``A[IDX[k]] = A[IDX[k]] + B[k]`` lifts as a WCR map: the race-free combine is correct for any index array, so
    no conflict check or fallback is needed. The reduction form is asserted in the emitted text because the map rests
    on it, and the numbers are asserted against the duplicate-index reference."""
    sdfg = cpu_canon(unique_scatter.to_sdfg(simplify=True))
    assert not guard_check_nodes(sdfg), "a WCR accumulation needs no conflict check"
    assert not guard_trap_tasklets(sdfg), "an accumulation must not be able to abort"
    code = "\n".join(c.code for c in sdfg.generate_code())
    assert "reduce_atomic" in code or re.search(r"reduction\(\+:A\[", code), (
        "the WCR form is sound only while the combine is race-free"
    )

    n = 8
    idx = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)  # deliberately NOT a permutation
    b = np.arange(1.0, 9.0)
    expected = np.zeros(n)
    for k in range(n):
        expected[idx[k]] += b[k]
    got = np.zeros(n)
    sdfg(A=got, B=b.copy(), IDX=idx.copy(), N=n)
    assert np.allclose(got, expected), "every duplicate must still fold into its slot"


# #
# Case 3 -- hybrid sparse kernel, conditional recurrence.                      #
# #
# A sparse row product feeding a CONDITIONAL recurrence: ``y[i] = sum[i]`` for ``i < K`` (no
# carried dependence) and ``y[i] = sum[i] + y[i-1]`` beyond. Seeing ``y[i-1]`` anywhere in the
# body, affine analysis serializes the whole iteration space. The solver refutes FULL
# sequentiality, which lets the loop be PARTITIONED at ``i == K``: ``[0,K)`` parallel,
# ``[K,N)`` a genuine recurrence.


@dace.program
def hybrid_sparse(
    y: dace.float64[N], val: dace.float64[N], x: dace.float64[N], col: dace.int64[N], row_ptr: dace.int64[N + 1]
):
    for i in range(N):
        acc = 0.0
        for k in range(row_ptr[i], row_ptr[i + 1]):
            acc = acc + val[k] * x[col[k]]
        if i < K:
            y[i] = acc
        else:
            y[i] = acc + y[i - 1]


def test_hybrid_sparse_is_value_preserving():
    n, ksplit = 10, 4
    rng = np.random.default_rng(3)
    row_ptr = np.arange(n + 1, dtype=np.int64)  # one nonzero per row
    col = rng.integers(0, n, size=n).astype(np.int64)
    val, x = rng.random(n), rng.random(n)

    expected = np.zeros(n)
    for i in range(n):
        acc = sum(val[k] * x[col[k]] for k in range(row_ptr[i], row_ptr[i + 1]))
        expected[i] = acc if i < ksplit else acc + expected[i - 1]

    sdfg = cpu_canon(hybrid_sparse.to_sdfg(simplify=True))
    got = np.zeros(n)
    sdfg(y=got, val=val.copy(), x=x.copy(), col=col.copy(), row_ptr=row_ptr.copy(), N=n, K=ksplit)
    assert np.allclose(got, expected), "the conditional recurrence must be preserved"


def test_hybrid_sparse_partitions_at_k():
    """The ``[0,K)`` half is parallel and the ``[K,N)`` half a scan: no loop remains.

    Reached without a solver: the index-set split at ``K`` partitions the range, the
    ``[0,K)`` segment carries nothing once its branch is specialized, and the ``[K,N)``
    segment is ``y[i] = s + y[i - 1]``, which the re-lift after the split turns into a
    ``Scan``. Flipped from ``xfail`` to a plain assertion per this file's contract when
    it started passing.
    """
    sdfg = cpu_canon(hybrid_sparse.to_sdfg(simplify=True))
    assert residual_loops(sdfg) == 0


# #
# Case 4 -- CLOUDSC triangular nest.                                           #
# #
# ``j`` ranges over ``[i+1, M)`` and every ``(i, j)`` reads ``(i,i)`` and ``(j,i)`` to update
# ``(j,i)``. Writes land strictly in the lower triangle, so the diagonal stays read-only and
# the nest is reducible -- but only once ``i < j`` is modelled formally. This is the shape
# where the solver found 6 reducible loops that the shipped heuristics missed.

M = dace.symbol("M")


@dace.program
def triangular_update(A: dace.float64[M, M]):
    for i in range(M):
        for j in range(i + 1, M):
            A[j, i] = A[j, i] - A[i, i] * A[j, i]


def test_triangular_update_is_value_preserving():
    m = 8
    rng = np.random.default_rng(4)
    a = rng.random((m, m))
    expected = a.copy()
    for i in range(m):
        for j in range(i + 1, m):
            expected[j, i] = expected[j, i] - expected[i, i] * expected[j, i]

    sdfg = cpu_canon(triangular_update.to_sdfg(simplify=True))
    got = a.copy()
    sdfg(A=got, M=m)
    assert np.allclose(got, expected), "the triangular update must be preserved"


def test_triangular_update_already_parallelizes():
    """MEASURED: DaCe already reduces this nest (0 residual loops, 2 Maps). The paper reports
    the solver finding 6 such loops that the *published* heuristics missed; this shape is not
    one of the gaps in the current tree. Pinned so a future change cannot silently lose it."""
    sdfg = cpu_canon(triangular_update.to_sdfg(simplify=True))
    assert residual_loops(sdfg) == 0


# #
# Case 5 -- non-linear injective subscript.                                    #
# #
# ``A[i*i]`` is injective on ``[0, N)``, so the writes never collide, but the subscript is
# quadratic and outside affine reach. The solver discharges
# ``i1*i1 == i2*i2 AND 0 <= i1 < i2 < N`` as UNSAT.


@dace.program
def quadratic_scatter(A: dace.float64[N * N], B: dace.float64[N]):
    for i in range(N):
        A[i * i] = B[i]


def test_quadratic_scatter_is_value_preserving():
    n = 8
    rng = np.random.default_rng(5)
    b = rng.random(n)
    expected = np.zeros(n * n)
    for i in range(n):
        expected[i * i] = b[i]

    sdfg = cpu_canon(quadratic_scatter.to_sdfg(simplify=True))
    got = np.zeros(n * n)
    sdfg(A=got, B=b.copy(), N=n)
    assert np.allclose(got, expected), "the quadratic scatter must be preserved"


def test_quadratic_scatter_parallelizes():
    """The oracle discharges ``i1*i1 == i2*i2 AND 0 <= i1 < i2 < N`` as UNSAT, so the write is
    injective and the loop lifts. ``z3-solver`` is a hard project dependency (pyproject.toml),
    never optional, so this runs unconditionally."""
    sdfg = cpu_canon(quadratic_scatter.to_sdfg(simplify=True))
    assert residual_loops(sdfg) == 0


# #
# Negative -- must stay sequential forever.                                    #
# #
# ``A[min(i, N-1-i)]`` is NOT injective: ``i`` and ``N-1-i`` collide. A solver asked the same
# question returns SAT, so this must never be parallelized. A plain assertion: the day
# this starts passing in parallel form, something is unsound.


@dace.program
def colliding_scatter(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[min(i, N - 1 - i)] = B[i]


def test_colliding_scatter_stays_sequential():
    """The refusal itself, now that the ``min()``-subscript crash is gone: the write to A stays in
    a sequential LoopRegion and no Map anywhere in the tree carries it."""
    sdfg = cpu_canon(colliding_scatter.to_sdfg(simplify=True))
    assert residual_loops(sdfg) >= 1, "a colliding scatter must never be parallelized"
    writers = [
        (sd, st, n)
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for n in st.data_nodes()
        if n.data == "A" and st.in_degree(n) > 0
    ]
    assert writers, "the scatter must still write A somewhere"
    for sd, st, node in writers:
        scopes = st.scope_dict()
        assert scopes[node] is None, f"the colliding write to A landed inside a Map scope in {sd.label}.{st.label}"
        loops = [
            cfr
            for cfr in sd.all_control_flow_regions()
            if isinstance(cfr, LoopRegion) and cfr.loop_variable and st in cfr.all_control_flow_blocks()
        ]
        assert loops, f"the colliding write in {sd.label}.{st.label} must stay under a sequential loop"


def test_colliding_scatter_is_value_preserving():
    n = 9
    rng = np.random.default_rng(6)
    b = rng.random(n)
    expected = np.zeros(n)
    for i in range(n):
        expected[min(i, n - 1 - i)] = b[i]

    sdfg = cpu_canon(colliding_scatter.to_sdfg(simplify=True))
    got = np.zeros(n)
    sdfg(A=got, B=b.copy(), N=n)
    # Pure copies: the sequential form reproduces the reference bit for bit, and any racing
    # reorder of the colliding slots would show up here as a wrong-but-close value.
    assert np.array_equal(got, expected), "last write must win, in iteration order"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
