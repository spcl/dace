# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Comprehensive symbol-lifting / promotion behaviour under ``canonicalize``.

The Python frontend promotes non-symbol expressions that appear in loop
ranges (``range(0, N + 1)``), array subscript bounds (``a[0:K + 1]``) and
similar positions to auxiliary symbols (``N_plus_1``, ``K_plus_1`` etc.,
per the ``get_target_name`` heuristic in ``newast.py``). After
canonicalization with ``UniqueLoopIterators``, these promoted symbols
must:

1. Stay declared (not be lost on the NSDFG boundaries that ``LoopToMap``
   / ``MoveIfIntoLoop`` introduce).
2. Stay at the *outermost* scope where they are invariant -- they should
   not be re-materialised inside a loop body that uses them in its range,
   because that creates a body-assigns-loop-range-symbol shape that
   ``LoopToMap`` then has to refuse.
3. Not be unnecessarily duplicated across canonicalize iterations (a
   per-loop ``N_plus_1_<N>`` snowball would otherwise grow on every call).

The tests below exercise the cases that exercise different parts of that
invariant:

* **Outer-only invariant** -- the promoted expression depends only on
  SDFG-level symbols; canonicalize keeps it at SDFG scope.
* **Loop-variable-dependent** -- the promoted expression reads the loop
  iterator; it CANNOT be lifted past the loop and must stay inside.
* **Data-dependent** -- the value comes from an array read (an interstate-
  edge assignment ``sym = arr[i]`` style); must stay where the read is.
* **Mixed (outer + loop-var)** -- only the outer-only sub-expression can
  be lifted; the combined expression stays.
* **Transitive lift** -- a chain ``s1 = K + 1; s2 = 2 * s1`` where both
  values are loop-invariant; both should remain SDFG-scoped.
* **Irrelevant clutter** -- additional SDFG-declared symbols that play
  no role in the loop must not interfere with canonicalize.
* **Reductions / boundary accesses** -- common cloudsc-style shape.

Several scenarios are *known not yet supported* under the current pipeline
(notably reductions whose inner accumulator triggers a ``j`` leak through
NSDFG boundaries); they are documented here with a precise xfail reason
linking to the ``HoistInterstateAssignments`` design
work that targets them.
"""

import re

import numpy as np
import pytest
from ordered_set import OrderedSet

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")
K = dace.symbol("K")


def _all_symbols(sdfg):
    """Every declared symbol across the SDFG and its NestedSDFGs, in a stable order."""
    return OrderedSet(name for nested in sdfg.all_sdfgs_recursive() for name in nested.symbols)


def assignment_sites(sdfg):
    """``(is_root_sdfg, region_label, {sym: rhs})`` per interstate edge that assigns anything.

    Where a symbol is materialised is the contract these tests are about: an invariant promotion
    belongs at SDFG scope, a per-iteration one under the scope that varies it, and the difference is
    invisible to a symbol COUNT.
    """
    return [
        (region.sdfg is sdfg, region.label, dict(e.data.assignments))
        for region in sdfg.all_control_flow_regions(recursive=True)
        for e in region.edges()
        if e.data.assignments
    ]


def _count_promoted(sdfg, base: str) -> int:
    """Number of ``<base>_(plus|minus|times|div)_<digits>(_<digits>)?`` symbols
    declared anywhere in the SDFG hierarchy. SSA renaming may add a trailing
    ``_<n>`` suffix, so the regex tolerates one extra disambiguation suffix."""
    pat = re.compile(rf"^{re.escape(base)}_(plus|minus|times|div)_\d+(_\d+)?$")
    return sum(1 for s in _all_symbols(sdfg) if pat.match(s))


def _nmaps(sdfg):
    return len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)])


def _nloops(sdfg):
    return sum(1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))


# Outer-only invariant promotions (the canonical "lift-able" cases)


@dace.program
def outer_only_promoted_bound(a: dace.float64[N], b: dace.float64[N]):
    """``range(0, N - 1)`` -- the ``N - 1`` is loop-invariant; promotion
    must stay at SDFG scope and the resulting loop's range may safely
    reference it from outside."""
    for i in range(0, N - 1):
        b[i] = a[i] + a[i + 1]


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_outer_only_promoted_bound_value_preserving():
    rng = np.random.default_rng(42)
    n = 10
    a = rng.random(n)
    sdfg = outer_only_promoted_bound.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, N=n)
    exp = np.zeros(n)
    for i in range(0, n - 1):
        exp[i] = a[i] + a[i + 1]
    assert np.allclose(out, exp)


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_outer_only_promoted_bound_idempotent_symbol_count():
    """Re-running canonicalize must not snowball the promoted-bound count."""
    sdfg = outer_only_promoted_bound.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    before = _count_promoted(sdfg, "N")
    canonicalize(sdfg, validate=True)
    after = _count_promoted(sdfg, "N")
    assert before == after, f"canonicalize duplicated N_minus symbols: {before} -> {after}"


@dace.program
def two_loops_share_promoted_bound(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    """Two loops over ``range(0, N - 1)``. The frontend promotes ``N - 1``
    once per loop (the SSA suffix may differ); after canonicalize the
    declared symbol count must remain small."""
    for i in range(0, N - 1):
        b[i] = a[i] + 1.0
    for i in range(0, N - 1):
        c[i] = a[i] * 2.0


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_two_loops_share_promoted_bound_no_runaway():
    sdfg = two_loops_share_promoted_bound.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    # Two source-program uses of ``N - 1``: at most a handful of declared
    # ``N_minus_<n>`` instances (each loop gets its own SSA), but the count
    # must not grow per canonicalize iteration.
    cnt = _count_promoted(sdfg, "N")
    assert cnt <= 4, f"unexpected N_minus duplication: {cnt} (all symbols: {sorted(_all_symbols(sdfg))})"


@dace.program
def transitive_invariant_chain(a: dace.float64[N], b: dace.float64[N]):
    """Two-step invariant chain: an intermediate value (``K + 1``) is then
    fed into ``range``. Both promotions are loop-invariant; both must stay
    at SDFG scope."""
    kp1 = K + 1
    for i in range(0, kp1):
        b[i] = a[i] - 0.5


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_transitive_invariant_chain_value_preserving():
    rng = np.random.default_rng(42)
    n, k = 12, 7
    a = rng.random(n)
    sdfg = transitive_invariant_chain.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, N=n, K=k)
    exp = np.zeros(n)
    for i in range(0, k + 1):
        exp[i] = a[i] - 0.5
    assert np.allclose(out, exp)


@dace.program
def multiple_distinct_outer_bounds(a: dace.float64[N], b: dace.float64[N]):
    """Two loops with DIFFERENT promoted bounds (``N - 1`` vs ``N - 2``).
    Each must be promoted once and used by its respective loop; neither
    should accidentally collapse the other."""
    for i in range(0, N - 1):
        b[i] = a[i] + 1.0
    for i in range(0, N - 2):
        b[i] += a[i + 1] - a[i]


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_multiple_distinct_outer_bounds_value_preserving():
    rng = np.random.default_rng(42)
    n = 14
    a = rng.random(n)
    sdfg = multiple_distinct_outer_bounds.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, N=n)
    exp = np.zeros(n)
    for i in range(0, n - 1):
        exp[i] = a[i] + 1.0
    for i in range(0, n - 2):
        exp[i] += a[i + 1] - a[i]
    assert np.allclose(out, exp)


# Loop-variable-dependent expressions (must NOT lift)


@dace.program
def loop_var_dependent_inner_bound(a: dace.float64[N, M], b: dace.float64[N]):
    """``range(0, i + 1)`` -- the inner loop's bound depends on the outer
    loop variable. The promotion is per-outer-iteration; canonicalize
    must leave the materialisation inside the outer loop scope (not at
    SDFG top level)."""
    for i in dace.map[0:N]:
        s = 0.0
        for j in range(0, i + 1):
            s += a[i, j]
        b[i] = s


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_loop_var_dependent_inner_bound_value_preserving():
    rng = np.random.default_rng(42)
    n, m = 6, 8
    a = rng.random((n, m))
    sdfg = loop_var_dependent_inner_bound.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, N=n, M=m)
    exp = np.zeros(n)
    for i in range(n):
        s = 0.0
        for j in range(0, i + 1):
            s += a[i, j]
        exp[i] = s
    assert np.allclose(out, exp)
    # ``i + 1`` varies per outer iteration, so nothing derived from it may reach SDFG scope: the
    # root symbol table must still carry exactly the program's own two extents.
    assert list(_all_symbols(sdfg)) and set(sdfg.symbols) == {"M", "N"}, (
        f"a per-iteration bound was lifted to SDFG scope: {sorted(sdfg.symbols)}"
    )
    assert all(not is_root for is_root, _label, _asg in assignment_sites(sdfg)), (
        f"the ragged bound is materialised at SDFG scope: {assignment_sites(sdfg)}"
    )


@dace.program
def mixed_outer_plus_loop_var(a: dace.float64[N, M], b: dace.float64[N], k: dace.int32):
    """Index ``a[i, k + 1]`` mixes outer constant ``k`` with the loop
    variable ``i``. Only the constant sub-expression ``k + 1`` is lift-
    able; canonicalize must keep that piece at SDFG scope and weave it
    with the per-iteration ``i`` correctly."""
    for i in dace.map[0:N]:
        b[i] = a[i, k + 1] + a[i, k]


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_mixed_outer_plus_loop_var_value_preserving():
    rng = np.random.default_rng(42)
    n, m, k = 8, 11, 4
    a = rng.random((n, m))
    sdfg = mixed_outer_plus_loop_var.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, k=k, N=n, M=m)
    exp = np.zeros(n)
    for i in range(n):
        exp[i] = a[i, k + 1] + a[i, k]
    assert np.allclose(out, exp)
    # ``k + 1`` is invariant, so it folds into the memlet at SDFG scope: the whole nest is one map
    # and nothing is re-materialised per iteration.
    assert (_nmaps(sdfg), _nloops(sdfg)) == (1, 0), f"expected one map, got {_nmaps(sdfg)}/{_nloops(sdfg)}"
    assert assignment_sites(sdfg) == [], f"the invariant offset is recomputed per iteration: {assignment_sites(sdfg)}"


# Data-dependent symbols (read from arrays at runtime)


@dace.program
def data_dependent_index(a: dace.float64[N], idx: dace.int32[N], b: dace.float64[N]):
    """Indirect access ``a[idx[i]]`` -- the index value is data-dependent
    on the loop iteration. The auxiliary symbol the frontend coins for
    ``idx[i]`` (interstate-edge assignment) must stay scoped under the
    enclosing iteration; it cannot be lifted out of the loop."""
    for i in dace.map[0:N]:
        b[i] = a[idx[i]] * 2.0


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_data_dependent_index_value_preserving():
    rng = np.random.default_rng(42)
    n = 12
    a = rng.random(n)
    idx = rng.integers(0, n, size=n).astype(np.int32)
    sdfg = data_dependent_index.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a.copy(), idx=idx.copy(), b=out, N=n)
    assert np.allclose(out, a[idx] * 2.0)
    # ``idx[i]`` is read per lane, so its symbol must be assigned INSIDE the map body and must not
    # appear in the root symbol table, which would make one lane's index the whole map's.
    sites = assignment_sites(sdfg)
    assert len(sites) == 1 and not sites[0][0], f"the gathered index escaped the map scope: {sites}"
    assert set(sdfg.symbols) == {"N"}, f"a per-lane index reached SDFG scope: {sorted(sdfg.symbols)}"


@dace.program
def data_dependent_bound(a: dace.float64[N], lengths: dace.int32[N], b: dace.float64[N, M]):
    """Per-row inner-loop bound read from an array (``range(0, lengths[i])``).
    The bound symbol is data-dependent: it depends on the outer loop var
    AND on a memory load; it must remain scoped under the outer loop and
    not lift to SDFG scope."""
    for i in dace.map[0:N]:
        for j in range(0, lengths[i]):
            b[i, j] = a[i] + j


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_data_dependent_bound_value_preserving():
    rng = np.random.default_rng(42)
    n, m = 7, 10
    a = rng.random(n)
    lengths = rng.integers(0, m, size=n).astype(np.int32)
    sdfg = data_dependent_bound.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros((n, m))
    sdfg(a=a.copy(), lengths=lengths.copy(), b=out, N=n, M=m)
    exp = np.zeros((n, m))
    for i in range(n):
        for j in range(0, lengths[i]):
            exp[i, j] = a[i] + j
    assert np.allclose(out, exp)
    # The per-row bound is a memory load, so it cannot be hoisted to SDFG scope.
    assert set(sdfg.symbols) == {"M", "N"}, f"a data-dependent bound reached SDFG scope: {sorted(sdfg.symbols)}"
    assert all(not is_root for is_root, _label, _asg in assignment_sites(sdfg)), (
        f"the per-row bound is materialised at SDFG scope: {assignment_sites(sdfg)}"
    )


# Clutter / robustness


@dace.program
def irrelevant_outer_symbol_clutter(a: dace.float64[N], b: dace.float64[N]):
    """Outer SDFG declares many symbols (``K, M, N``); the loop body only
    actually reads ``N``. Canonicalize must leave the unused symbol
    declarations alone (they may be runtime-supplied) and not duplicate or
    promote them."""
    for i in dace.map[0:N]:
        b[i] = a[i] + 1.0


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_irrelevant_outer_symbol_clutter_robust_to_unused_symbols():
    """Dead-symbol cleanup REMOVES a declared symbol the program never reads, so the compiled
    signature drops it and the program keeps its meaning. Pinned rather than tolerated: whether a
    symbol survives decides what the caller has to pass."""
    rng = np.random.default_rng(42)
    n = 9
    a = rng.random(n)
    sdfg = irrelevant_outer_symbol_clutter.to_sdfg(simplify=True)
    sdfg.add_symbol("UNUSED_A", dace.int32)
    sdfg.add_symbol("UNUSED_B", dace.int32)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    assert set(sdfg.symbols) == {"N"}, f"dead-symbol cleanup kept an unread symbol: {sorted(sdfg.symbols)}"
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, N=n)
    assert np.allclose(out, a + 1.0)


# Combined patterns

_kidia = dace.symbol("kidia")
_kfdia = dace.symbol("kfdia")


@dace.program
def cloudsc_style_range_plus_one(a: dace.float64[N], b: dace.float64[N]):
    """The cloudsc shape: ``range(kidia, kfdia + 1)`` -- the upper bound
    is a promoted-expression symbol (``kfdia_plus_1``). With the
    canonicalize-pipeline knob-off the promotion must NOT end up
    re-assigned inside the loop body (the shape ``LoopToMap`` refuses).
    Uses ``dace.symbol`` bounds (the cloudsc-equivalent style); scalar
    array bounds would surface as ``kidia[0]`` indexed accesses in the
    range expression and trip the C++ compiler."""
    for i in range(_kidia, _kfdia + 1):
        b[i] = a[i] * 3.0


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_cloudsc_style_range_plus_one_value_preserving():
    rng = np.random.default_rng(42)
    n = 12
    a = rng.random(n)
    kidia, kfdia = 2, 8  # half-open: range(2, 9) -> i in 2..8
    sdfg = cloudsc_style_range_plus_one.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    # The promoted ``kfdia_plus_1`` must not be re-assigned inside the loop body -- the shape
    # ``LoopToMap`` refuses -- and a second run must mint nothing new.
    assert assignment_sites(sdfg) == [], f"the bound is materialised inside the body: {assignment_sites(sdfg)}"
    promoted_before, symbols_before = _count_promoted(sdfg, "kfdia"), list(_all_symbols(sdfg))
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    assert _count_promoted(sdfg, "kfdia") == promoted_before, "a second run duplicated the promoted bound"
    assert list(_all_symbols(sdfg)) == symbols_before, (
        f"the second run grew the symbol table: {symbols_before} -> {list(_all_symbols(sdfg))}"
    )
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, kidia=kidia, kfdia=kfdia, N=n)
    exp = np.zeros(n)
    for i in range(kidia, kfdia + 1):
        exp[i] = a[i] * 3.0
    assert np.allclose(out, exp)


@dace.program
def guarded_promoted_bound(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1]):
    """Guard around a loop whose bound is a promoted expression. After
    ``MoveIfIntoLoop`` runs in the canonicalize pipeline, the bound
    promotion must end up at the parent scope (not duplicated per
    iteration inside the new loop body)."""
    if c[0] > 0:
        for i in range(0, N - 1):
            b[i] = a[i] + 1.0


@pytest.mark.parametrize("cv", [1, 0])
# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_guarded_promoted_bound_value_preserving(cv):
    rng = np.random.default_rng(42)
    n = 10
    a = rng.random(n)
    sdfg = guarded_promoted_bound.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    # The guard reads data, so it is a scalar (design doc section 2). It is loaded once, outside the map, not per
    # iteration inside the loop ``MoveIfIntoLoop`` leaves behind.
    assert "c_index" in sdfg.arrays and "c_index" not in sdfg.symbols
    loads = [
        (node, parent)
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.AccessNode) and node.data == "c_index" and parent.in_degree(node) > 0
    ]
    state = loads[0][1] if len(loads) == 1 else None
    assert state is not None and state.sdfg is sdfg and state.entry_node(loads[0][0]) is None, loads
    assert (_nmaps(sdfg), _nloops(sdfg)) == (1, 0), f"expected one map, got {_nmaps(sdfg)}/{_nloops(sdfg)}"

    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, c=np.array([cv], np.int32), N=n)
    exp = np.zeros(n)
    exp[0 : n - 1] = (a[0 : n - 1] + 1.0) if cv > 0 else 0.0
    assert np.allclose(out, exp), f"value mismatch for c={cv}"


# Deferred: reduction-with-inner-accumulator (known failing shape)


@dace.program
def reduction_with_inner_accumulator(a: dace.float64[N, M], b: dace.float64[N]):
    """Per-row reduction with an inner-loop scalar accumulator.

    The accumulator ``s`` is a scalar carried across the inner ``for j``
    loop, so the outer ``i`` iteration must be a sequential ``range`` loop,
    not a ``dace.map``: scalars are not map-local in DaCe, so a shared ``s``
    under a parallel map would race. Canonicalize is free to parallelize the
    row-independent work (the ``i`` loop becomes a map) while keeping the
    loop-carried reduction over ``j`` sequential (``LoopToMap`` refuses it on
    the write-pattern check), and must preserve the result."""
    for i in range(0, N):
        s = a[i, 0] + a[i, M - 1]
        for j in range(1, M - 1):
            s += a[i, j - 1] + a[i, j] + a[i, j + 1]
        b[i] = s


# Reproducer: canonicalize: lock UniqueLoopIterators postamble OFF + fix dead-symbol cleanup gate (0303c21e07)
def test_reduction_with_inner_accumulator_value_preserving():
    rng = np.random.default_rng(42)
    n, m = 6, 9
    a = rng.random((n, m))
    sdfg = reduction_with_inner_accumulator.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, N=n, M=m)
    exp = np.zeros(n)
    for i in range(n):
        s = a[i, 0] + a[i, m - 1]
        for j in range(1, m - 1):
            s += a[i, j - 1] + a[i, j] + a[i, j + 1]
        exp[i] = s
    assert np.allclose(out, exp)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
