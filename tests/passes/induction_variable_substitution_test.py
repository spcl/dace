# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for ``ClosedFormSubstitution``."""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow.trivial_tasklet_elimination import TrivialTaskletElimination
from dace.transformation.passes.canonicalize.induction_variable_substitution import ClosedFormSubstitution
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators

N = dace.symbol("N")


def _prep_and_run(prog) -> dace.SDFG:
    """Build simplified SDFG, run ``TrivialTaskletElim`` (matches canon order), then IV substitution."""
    sdfg = prog.to_sdfg(simplify=True)
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    ClosedFormSubstitution().apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def _n_loops(sdfg: dace.SDFG) -> int:
    return sum(1 for c in sdfg.all_control_flow_regions() if isinstance(c, LoopRegion))


# Arithmetic IV: ``s[0] += c`` -> ``s[0] += c*N``


@dace.program
def _sum_iv_scalar_slot(s: dace.float64[1]):
    for i in range(N):
        s[0] = s[0] + 2.5


def test_arithmetic_iv_scalar_slot_collapses_to_closed_form():
    """``for i in range(N): s[0] += 2.5`` keeps its loop: the float Add closed form
    (``s[0] = s[0] + 2.5*N``, loop eliminated) reassociates, so the pass declines it.

    Counterfactual: before the inexact-Add refusal this returned 1 with 0 loops left.
    The kept loop still computes the sequential value.
    """
    sdfg = _prep_and_run(_sum_iv_scalar_slot)
    assert _n_loops(sdfg) == 1

    before = sdfg.to_json()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    sdfg.validate()

    s = np.array([1.0])
    sdfg(s=s, N=10)
    assert np.isclose(s[0], 1.0 + 2.5 * 10)
    sequential = 1.0
    for _ in range(10):
        sequential = sequential + 2.5
    assert s[0] == sequential


# Geometric IV: ``q[0] *= c`` -> ``q[0] *= c**N`` (TSVC s317)


@dace.program
def _mult_iv_scalar_slot(q: dace.float64[1]):
    for i in range(50):
        q[0] = q[0] * 0.99


def test_geometric_iv_scalar_slot_collapses_to_closed_form():
    """A bounded, non-growing recurrence becomes ``q[0] *= 0.99**50``."""
    sdfg = _prep_and_run(_mult_iv_scalar_slot)
    assert _n_loops(sdfg) == 0

    q = np.array([1.0])
    sdfg(q=q)
    expected = 1.0 * 0.99**50
    assert np.isclose(q[0], expected)


@dace.program
def _mult_iv_unbounded(q: dace.float64[1]):
    for i in range(N):
        q[0] = q[0] * 0.99


def test_geometric_iv_with_unbounded_trip_count_is_refused():
    sdfg = _prep_and_run(_mult_iv_unbounded)
    assert _n_loops(sdfg) == 1
    q = np.array([1.0])
    sdfg(q=q, N=50)
    assert np.isclose(q[0], 0.99**50)


@dace.program
def _mult_iv_may_overflow(q: dace.int64[1]):
    for i in range(4):
        q[0] = q[0] * 2


def test_geometric_iv_that_may_overflow_is_refused():
    sdfg = _prep_and_run(_mult_iv_may_overflow)
    assert _n_loops(sdfg) == 1
    q = np.array([1], dtype=np.int64)
    sdfg(q=q)
    assert q[0] == 16


# Array-slot accumulator on a multi-element array: the IV touches only [0]


@dace.program
def _mult_iv_array_slot(q: dace.float64[N]):
    for i in range(50):
        q[0] = q[0] * 0.99


def test_geometric_iv_array_slot_collapses_to_closed_form():
    """Accumulator descriptor is ``float64[N]`` but only ``[0]`` is touched.

    Mirrors the chase-forward path that ``LoopToReduce`` also uses: the IV pass
    must accept an array-slot accumulator (not just a scalar-like descriptor).
    """
    sdfg = _prep_and_run(_mult_iv_array_slot)
    assert _n_loops(sdfg) == 0

    n = 100
    q = np.zeros(n)
    q[0] = 1.0
    sdfg(q=q, N=n)
    expected = 1.0 * 0.99 ** (n // 2)
    assert np.isclose(q[0], expected)
    # The rest of ``q`` should be untouched (still zeros).
    assert np.allclose(q[1:], 0.0)


# Negative cases: the pass MUST refuse these (they are NOT IV recurrences).


@dace.program
def _not_iv_input_is_array(s: dace.float64[1], a: dace.float64[N]):
    for i in range(N):
        s[0] = s[0] + a[i]


def test_array_indexed_input_is_not_lifted():
    """``s += a[i]`` is a fold over ``a``, not an IV. Must be left for LoopToReduce."""
    sdfg = _prep_and_run(_not_iv_input_is_array)
    assert _n_loops(sdfg) == 1


@dace.program
def _not_iv_write_index_uses_loop_var(a: dace.float64[N]):
    for i in range(N):
        a[i] = a[i] * 0.5


def test_loop_indexed_write_is_not_lifted():
    """``a[i] *= 0.5`` is a per-element map, not an accumulator IV. Must be left for LoopToMap."""
    sdfg = _prep_and_run(_not_iv_write_index_uses_loop_var)
    assert _n_loops(sdfg) == 1


@dace.program
def _not_iv_non_const_operand(s: dace.float64[1], k: dace.float64[N]):
    for i in range(N):
        s[0] = s[0] * k[0]


def test_non_const_operand_is_not_lifted():
    """``s *= k[0]`` may look like an IV but the operand is a (loop-invariant) DATA read,
    not a numeric constant. Today's pass refuses; an extension could accept loop-invariant
    array-slot operands (mark as TODO if useful in the corpus)."""
    sdfg = _prep_and_run(_not_iv_non_const_operand)
    assert _n_loops(sdfg) == 1


# Symbolic loop-invariant operand: ``s[0] += step`` with ``step`` a SDFG symbol.
# Closed form ``s[0] = s[0] + step * N`` is computable; the pass should lift it.

step = dace.symbol("step")


@dace.program
def _sum_iv_scalar_slot_symbolic(s: dace.float64[1]):
    for i in range(N):
        s[0] = s[0] + step


def test_arithmetic_iv_symbolic_operand_collapses_to_closed_form():
    """``s[0] += step`` (``step`` a SDFG int symbol; frontend wraps it in
    ``dace.float64(step)`` for type-consistency, which the matcher unwraps) keeps its
    loop: the float64 accumulator makes the closed form (``s[0] = s[0] + step * N``)
    a reassociation, so the pass declines it.

    Counterfactual: before the inexact-Add refusal this returned 1 with 0 loops left.
    The kept loop still computes the sequential value.
    """
    sdfg = _prep_and_run(_sum_iv_scalar_slot_symbolic)
    assert _n_loops(sdfg) == 1

    before = sdfg.to_json()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    sdfg.validate()

    s = np.array([3.0])
    sdfg(s=s, N=8, step=2)
    assert np.isclose(s[0], 3.0 + 2 * 8)
    sequential = 3.0
    for _ in range(8):
        sequential = sequential + 2
    assert s[0] == sequential


# Symbolic stride: ``for i in range(0, N, stride): s[0] += c`` over a symbolic
# step. Trip count uses ``stride`` -- ``s[0] = s[0] + c * trip``. The closed
# form is identical to the unit-stride case; only the trip count differs.

stride_sym = dace.symbol("stride_sym", positive=True)


@dace.program
def _sum_iv_scalar_slot_symbolic_stride(s: dace.float64[1]):
    for i in range(0, N, stride_sym):
        s[0] = s[0] + 1.5


def test_arithmetic_iv_symbolic_stride_collapses_to_closed_form():
    """``for i in range(0, N, stride): s[0] += 1.5`` keeps its loop: the float Add
    closed form (``s[0] = s[0] + 1.5 * trip``) reassociates, so the pass declines it.

    Counterfactual: before the inexact-Add refusal this returned 1 with 0 loops left.
    The kept loop still computes the sequential value.
    """
    sdfg = _prep_and_run(_sum_iv_scalar_slot_symbolic_stride)
    assert _n_loops(sdfg) == 1

    before = sdfg.to_json()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    sdfg.validate()

    s = np.array([0.0])
    N_v, stride_v = 20, 4
    sdfg(s=s, N=N_v, stride_sym=stride_v)
    trip = (N_v + stride_v - 1) // stride_v  # ceil division for range(0, N, stride)
    assert np.isclose(s[0], 1.5 * trip)
    sequential = 0.0
    for _ in range(trip):
        sequential = sequential + 1.5
    assert s[0] == sequential


# Iedge-IV substitution: ``k := k + literal_const`` on an interstate edge
# inside a multi-statement body. Substitute reads of ``k`` with the closed
# form; surviving loop becomes parallelisable.


@dace.program
def _iedge_iv_counter_in_inner_loop(
    flat: dace.float64[N * N], a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N, N]
):
    """TSVC ``s125`` minimal repro: scalar counter ``k`` incremented each
    inner iter, indexing a flat output array. After IV substitution the
    inner-body reference to ``k`` becomes ``k + (loop_var - start + 1)``
    (a per-iter affine expression) so the inner loop is parallelisable.
    """
    k = -1
    for i in range(N):
        for j in range(N):
            k = k + 1
            flat[k] = a[i, j] + b[i, j] * c[i, j]


def test_iedge_iv_counter_in_inner_loop_substitution():
    """``k := k + 1`` on an inner-loop iedge gets substituted; the inner-
    body reference ``flat[k]`` becomes ``flat[k + (i+1)]`` (loop-var
    affine). Numerics match the row-major flatten of ``a + b*c``."""
    sdfg = _prep_and_run(_iedge_iv_counter_in_inner_loop)
    sdfg.validate()
    # The inner loop survives but its body is no longer carrying ``k``;
    # downstream LoopToMap (run separately) would lift it.
    n = 6
    rng = np.random.default_rng(125)
    a = rng.standard_normal((n, n))
    b = rng.standard_normal((n, n))
    c = rng.standard_normal((n, n))
    flat = np.zeros(n * n)
    sdfg(flat=flat, a=a, b=b, c=c, N=n)
    expected = (a + b * c).ravel(order="C")
    assert np.allclose(flat, expected), f"got {flat}, expected {expected}"


@dace.program
def _iedge_iv_counter_step_two(flat: dace.float64[2 * N], a: dace.float64[N]):
    """Iedge IV with step != 1: ``k := k + 2``. Closed-form must use the
    actual step value when substituting reads."""
    k = 0
    for i in range(N):
        k = k + 2
        flat[k - 2] = a[i]
        flat[k - 1] = a[i]


def test_iedge_iv_counter_step_two_substitution():
    """``k := k + 2`` -- closed form must scale by 2 in the substituted
    references."""
    sdfg = _prep_and_run(_iedge_iv_counter_step_two)
    sdfg.validate()
    n = 5
    a = np.arange(n, dtype=np.float64) + 1.0
    flat = np.zeros(2 * n)
    sdfg(flat=flat, a=a, N=n)
    expected = np.repeat(a, 2)
    assert np.allclose(flat, expected), f"got {flat}, expected {expected}"


@dace.program
def _iedge_iv_post_loop_value_consumed(out: dace.float64[1], a: dace.float64[N]):
    """``k`` is updated in the loop AND read after the loop via an
    interstate-edge symbol use. The substitution must materialise the
    post-loop value of ``k`` so the read after the loop sees the right
    value."""
    k = 10
    for i in range(N):
        k = k + 3
        a[i] = a[i] + 1.0
    out[0] = k


def test_iedge_iv_post_loop_value_materialised():
    """After substitution, the post-loop read of ``k`` must equal the
    closed-form final value (init + N*step)."""
    sdfg = _prep_and_run(_iedge_iv_post_loop_value_consumed)
    sdfg.validate()
    n = 7
    a = np.zeros(n)
    out = np.array([0.0])
    sdfg(out=out, a=a, N=n)
    # k starts at 10, +3 each iter, N iters -> final k = 10 + 3*N
    assert np.isclose(out[0], 10 + 3 * n), f"post-loop k mismatch: got {out[0]}"
    # And the array writes happened correctly.
    assert np.allclose(a, 1.0)


@dace.program
def _iedge_iv_two_assignments_on_same_edge(flat: dace.float64[N], a: dace.float64[N]):
    """An iedge with TWO assignments (only one is the IV) -- v1 refuses
    because the pass requires the IV iedge to carry ONLY the IV
    assignment. The loop stays sequential, numerics still correct."""
    k = 0
    j = 0
    for i in range(N):
        k = k + 1
        j = j + 2
        flat[i] = a[i] + j


def test_iedge_iv_refuses_when_iedge_has_other_assignments():
    """When the IV iedge carries multiple assignments, v1 refuses and the
    loop stays carried. Numerics still match (the refusal is conservative,
    not incorrect)."""
    sdfg = _prep_and_run(_iedge_iv_two_assignments_on_same_edge)
    sdfg.validate()
    n = 5
    a = np.zeros(n)
    flat = np.zeros(n)
    sdfg(flat=flat, a=a, N=n)
    # j starts at 0, becomes 2, 4, 6, ... -- flat[i] = a[i] + (2*(i+1)) = 2*(i+1)
    expected = 2.0 * (np.arange(n) + 1)
    assert np.allclose(flat, expected), f"got {flat}, expected {expected}"


# Iedge-IV: symbolic step + update position (TOP vs BOTTOM). Hand-built so the
# update position and the symbolic step are controlled exactly. The body reads
# the IV symbol ``k`` through a gather iedge ``g := a[k]``; after substitution
# that read carries the closed form. TSVC s318's secondary IV is the BOTTOM +
# symbolic-step case.

from dace import symbolic  # noqa: E402


def _build_iedge_iv_loop(label, step_rhs, at_bottom, extra_body_iv=None):
    """Loop ``for i in 0:N`` with a gather ``g := a[k]`` and an IV update
    ``k := <step_rhs>``. ``at_bottom`` puts the update on the body's unique empty
    sink (gather reads pre-increment ``k``); else on the empty start block
    (gather reads post-increment ``k``). ``extra_body_iv`` optionally adds a
    second IV ``(sym, rhs)`` on another edge (for the loop-variant-step refusal)."""
    sdfg = dace.SDFG(label)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("g", dace.float64)
    for s in set(symbolic.pystr_to_symbolic(step_rhs).free_symbols) - {symbolic.pystr_to_symbolic("k")}:
        if str(s) not in sdfg.symbols and str(s) not in ("N", "i"):
            sdfg.add_symbol(str(s), dace.int64)
    if extra_body_iv is not None and extra_body_iv[0] not in sdfg.symbols:
        sdfg.add_symbol(extra_body_iv[0], dace.int64)

    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label + "_lp", initialize_expr="i = 0", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    seed = {"k": "0"}
    if extra_body_iv is not None:
        seed[extra_body_iv[0]] = "0"
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments=seed))

    start = loop.add_state("start", is_start_block=True)
    mid = loop.add_state("mid")
    sink = loop.add_state("sink")
    if at_bottom:
        loop.add_edge(start, mid, dace.InterstateEdge(assignments={"g": "a[k]"}))  # gather (pre-increment)
        loop.add_edge(mid, sink, dace.InterstateEdge(assignments={"k": step_rhs}))  # IV update at bottom (sink)
    else:
        loop.add_edge(start, mid, dace.InterstateEdge(assignments={"k": step_rhs}))  # IV update at top (start)
        loop.add_edge(mid, sink, dace.InterstateEdge(assignments={"g": "a[k]"}))  # gather (post-increment)
    if extra_body_iv is not None:
        # A second IV on the gather edge's successor -- makes ``extra_body_iv[0]``
        # loop-variant; if ``step_rhs`` references it the closed form is invalid.
        loop.add_edge(
            sink, loop.add_state("sink2"), dace.InterstateEdge(assignments={extra_body_iv[0]: extra_body_iv[1]})
        )
    return sdfg, loop


def _gather_rhs(loop):
    for e in loop.all_interstate_edges():
        if "g" in (e.data.assignments or {}):
            return str(e.data.assignments["g"])
    return None


def test_iedge_iv_bottom_symbolic_step():
    """Update-at-bottom + symbolic step ``k := k + inc``: the gather ``a[k]`` is
    closed to ``a[k + (i-0)*inc]`` (pre-increment, offset ``i``). TSVC s318 shape."""
    sdfg, loop = _build_iedge_iv_loop("iv_bot_sym", "k + inc", at_bottom=True)
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    # a[k + i*inc]: subtract expected -> 0.
    got = symbolic.pystr_to_symbolic(_gather_rhs(loop).split("[", 1)[1].rsplit("]", 1)[0])
    expected = symbolic.pystr_to_symbolic("k + i*inc")
    assert symbolic.simplify(got - expected) == 0, f"gather index {got}, expected {expected}"


def test_iedge_iv_top_symbolic_step():
    """Update-at-top + symbolic step: the gather reads post-increment ``k``, so
    the closed form is ``a[k + (i+1)*inc]`` (offset ``i+1``)."""
    sdfg, loop = _build_iedge_iv_loop("iv_top_sym", "k + inc", at_bottom=False)
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    got = symbolic.pystr_to_symbolic(_gather_rhs(loop).split("[", 1)[1].rsplit("]", 1)[0])
    expected = symbolic.pystr_to_symbolic("k + (i + 1)*inc")
    assert symbolic.simplify(got - expected) == 0, f"gather index {got}, expected {expected}"


def test_iedge_iv_bottom_literal_step():
    """Update-at-bottom + literal step ``k := k + 3`` -> ``a[k + 3*i]``."""
    sdfg, loop = _build_iedge_iv_loop("iv_bot_lit", "k + 3", at_bottom=True)
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    got = symbolic.pystr_to_symbolic(_gather_rhs(loop).split("[", 1)[1].rsplit("]", 1)[0])
    assert symbolic.simplify(got - symbolic.pystr_to_symbolic("k + 3*i")) == 0


def test_iedge_iv_whose_step_is_another_counter_is_summed():
    """``k := k + m`` where ``m`` is itself a counter (``m := m+1``, after ``k``'s update): once ``m`` is closed to
    ``m + i``, ``k``'s step is linear in ``i`` and sums to ``k + i*m + i*(i - 1)/2``, exact for odd ``i`` too."""
    sdfg, loop = _build_iedge_iv_loop("iv_variant", "k + m", at_bottom=True, extra_body_iv=("m", "m + 1"))
    sdfg.validate()
    ClosedFormSubstitution().apply_pass(sdfg, {})
    sdfg.validate()
    got = symbolic.pystr_to_symbolic(_gather_rhs(loop).split("[", 1)[1].rsplit("]", 1)[0])
    i, k, m = (symbolic.pystr_to_symbolic(name) for name in ("i", "k", "m"))
    for trip in range(7):
        expected = 5 + trip * 3 + trip * (trip - 1) // 2
        assert int(got.subs({i: trip, k: 5, m: 3})) == expected, f"gather index {got} at i={trip}"


# Between-blocks IV: the increment sits between content blocks (neither the empty
# start nor the empty sink). Substitutable with a single offset iff every use is
# on one consistent side -- pre-increment (before) / post-increment (after);
# mixed uses are refused. This is the generalization s128 needs.
def _build_between_blocks_iv(label, use_before, use_after, step_rhs="k + 1"):
    sdfg = dace.SDFG(label)
    sdfg.add_array("a", [4 * N], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("g", dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label + "_lp", initialize_expr="i = 0", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"k": "0"}))
    s = loop.add_state("s", is_start_block=True)
    m1 = loop.add_state("m1")
    m2 = loop.add_state("m2")
    snk = loop.add_state("snk")
    loop.add_edge(s, m1, dace.InterstateEdge(assignments={"g": "a[k]"} if use_before else {}))
    loop.add_edge(m1, m2, dace.InterstateEdge(assignments={"k": step_rhs}))  # IV, strictly between blocks
    loop.add_edge(m2, snk, dace.InterstateEdge(assignments={"g": "a[k]"} if use_after else {}))
    return sdfg, loop


def _idx(loop):
    return symbolic.pystr_to_symbolic(_gather_rhs(loop).split("[", 1)[1].rsplit("]", 1)[0])


def test_between_blocks_iv_pre_increment():
    """Update between content blocks, used only BEFORE it -> pre-increment closed
    form ``a[k + i]`` (offset i)."""
    sdfg, loop = _build_between_blocks_iv("bb_pre", use_before=True, use_after=False)
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert symbolic.simplify(_idx(loop) - symbolic.pystr_to_symbolic("k + i")) == 0, f"got {_idx(loop)}"


def test_between_blocks_iv_post_increment():
    """Update between content blocks, used only AFTER it -> post-increment closed
    form ``a[k + i + 1]`` (offset i+1)."""
    sdfg, loop = _build_between_blocks_iv("bb_post", use_before=False, use_after=True)
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert symbolic.simplify(_idx(loop) - symbolic.pystr_to_symbolic("k + i + 1")) == 0, f"got {_idx(loop)}"


def test_between_blocks_iv_mixed_uses_take_their_own_offsets():
    """Used both before AND after the increment -> each side keeps its own offset.

    The update moves to the bottom of the body and the reads after it see ``k + 1``, so the read before the
    increment closes to ``a[k + i]`` and the read after it to ``a[k + i + 1]``. This is an unrolled body's
    counter (``k = k + 1`` before each copy), which used to stay a carried symbol."""
    sdfg, loop = _build_between_blocks_iv("bb_mixed", use_before=True, use_after=True)
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert not [e for e in loop.edges() if "k" in (e.data.assignments or {})], "the carried update must be gone"
    reads = [e.data.assignments["g"] for e in loop.edges() if "g" in (e.data.assignments or {})]
    offsets = sorted(
        symbolic.simplify(
            symbolic.pystr_to_symbolic(r.split("[", 1)[1].rsplit("]", 1)[0]) - symbolic.pystr_to_symbolic("k + i")
        )
        for r in reads
    )
    assert offsets == [0, 1], f"got {reads}"


# Derived symbol: defined purely by a loop-var expression (no self-reference) ->
# inlined into its uses. This is what a primary-IV substitution frees (s128's
# ``k := 2*i``), resolved within IV-subst's fixed point.
def _build_derived_symbol_loop(label):
    sdfg = dace.SDFG(label)
    sdfg.add_array("a", [8 * N], dace.float64)
    sdfg.add_symbol("m", dace.int64)
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_symbol("g", dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label + "_lp", initialize_expr="i = 0", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    s = loop.add_state("s", is_start_block=True)
    mid = loop.add_state("mid")
    snk = loop.add_state("snk")
    loop.add_edge(s, mid, dace.InterstateEdge(assignments={"m": "2*i + c"}))  # derived: loop-var + invariant
    loop.add_edge(mid, snk, dace.InterstateEdge(assignments={"g": "a[m]"}))  # use after the definition
    return sdfg, loop


def test_derived_symbol_inlined():
    """``m := 2*i + c`` (no self-reference) is inlined into ``a[m]`` -> ``a[2*i + c]``."""
    sdfg, loop = _build_derived_symbol_loop("derived")
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert symbolic.simplify(_idx(loop) - symbolic.pystr_to_symbolic("2*i + c")) == 0, f"got {_idx(loop)}"


def test_derived_symbol_self_reference_is_not_derived():
    """A self-referential ``k := k + 1`` is a recurrence, NOT a derived symbol --
    it must go through the IV path (closed form), not be inlined verbatim."""
    sdfg, loop = _build_iedge_iv_loop("dsym_selfref", "k + 1", at_bottom=True)
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    # closed form (pre-increment offset i), not the verbatim ``k + 1``.
    assert symbolic.simplify(_idx(loop) - symbolic.pystr_to_symbolic("k + i")) == 0, f"got {_idx(loop)}"


def test_derived_symbol_rewritten_in_nested_loop_not_inlined():
    """A symbol that looks derived at the outer level (``k := 2*i``) but is
    RE-ASSIGNED inside a NESTED loop (``k := k + 1``) must NOT be inlined -- the
    nested write makes it a live counter, not a pure derived value. Regression for
    TSVC s141, where inlining the outer init corrupted the inner-loop counter.

    The inner counter itself IS closed: it is stepped only by the loop that owns it, so the body
    reads ``k + jj`` and the loop materialises ``k + N`` on the way out. That leaves the outer init
    exactly as it was, which is the property this pins."""
    sdfg = dace.SDFG("nested_rewrite")
    sdfg.add_array("a", [8 * N], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("g", dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    outer = LoopRegion("outer", initialize_expr="i = 0", condition_expr="i < N", update_expr="i = i + 1", loop_var="i")
    sdfg.add_node(outer)
    sdfg.add_edge(init, outer, dace.InterstateEdge())
    o0 = outer.add_state("o0", is_start_block=True)
    inner = LoopRegion(
        "inner", initialize_expr="jj = 0", condition_expr="jj < N", update_expr="jj = jj + 1", loop_var="jj"
    )
    outer.add_node(inner)
    outer.add_edge(o0, inner, dace.InterstateEdge(assignments={"k": "2*i"}))  # looks derived at the outer level
    i0 = inner.add_state("i0", is_start_block=True)
    i1 = inner.add_state("i1")
    i2 = inner.add_state("i2")
    inner.add_edge(i0, i1, dace.InterstateEdge(assignments={"g": "a[k]"}))  # uses k
    inner.add_edge(i1, i2, dace.InterstateEdge(assignments={"k": "k + 1"}))  # inner counter update
    sdfg.validate()

    ClosedFormSubstitution().apply_pass(sdfg, {})
    sdfg.validate()
    init_k = [e for e in outer.edges() if e.dst is inner and "k" in (e.data.assignments or {})]
    assert len(init_k) == 1, "the outer k-init must survive -- k is re-written in the nested loop"
    assert (
        symbolic.simplify(
            symbolic.pystr_to_symbolic(init_k[0].data.assignments["k"]) - symbolic.pystr_to_symbolic("2*i")
        )
        == 0
    ), "outer k-init must not be inlined/altered"
    assert not [e for e in inner.edges() if "k" in (e.data.assignments or {})], (
        "the inner counter is stepped only by the loop that owns it, so it closes"
    )
    reads = [e.data.assignments["g"] for e in inner.edges() if "g" in (e.data.assignments or {})]
    assert (
        len(reads) == 1
        and symbolic.simplify(symbolic.pystr_to_symbolic(reads[0].strip("a[]")) - symbolic.pystr_to_symbolic("k + jj"))
        == 0
    ), f"the body must read the closed form a[k + jj], got {reads}"
    exit_k = [e for e in outer.edges() if e.src is inner and "k" in (e.data.assignments or {})]
    assert (
        len(exit_k) == 1
        and symbolic.simplify(
            symbolic.pystr_to_symbolic(exit_k[0].data.assignments["k"]) - symbolic.pystr_to_symbolic("k + N")
        )
        == 0
    ), "the inner loop must hand the outer one the counter value it would have had"


# Array-dependent symbol is NOT an induction variable
#
# An interstate load ``idx := A[jl, jm]`` (a data gather) must NOT be inlined
# into the loop body: its per-iteration value is read from memory, not a closed
# form of the loop variable. Inlining it bakes a nested array subscript
# ``B[jl, A[jl, jm]]`` into the memlet subset -- a ``Subscript`` the codegen
# lowers to an invalid ``A[std::make_tuple(...)]``. Regression for the cloudsc
# ``LLINDEX1(JL, IORDER(JL, JM)) = .FALSE.`` indirect scatter.


def _subset_reads_array(sdfg: dace.SDFG) -> bool:
    """True iff any memlet subset embeds a data-array access (a nested Subscript)."""
    return any(
        e.data is not None and e.data.subset is not None and symbolic.arrays(str(e.data.subset))
        for state in sdfg.states()
        for e in state.edges()
    )


@dace.program
def _indirect_scatter(A: dace.int64[N, 5], B: dace.float64[N, 5]):
    for jm in range(5):  # outer -> loop-invariant to the inner loop (as cloudsc JM)
        for jl in range(N):
            idx = A[jl, jm]  # a data gather promoted to an interstate load
            B[jl, idx] = 1.0  # idx used as a subset index -- must STAY a symbol


# Reproducer: fix(canonicalize): data-dep + arithmetic array-index lowering hardening (8ed33033c9)
def test_array_load_not_inlined_as_iv_program():
    """Frontend shape: ``idx = A[jl, jm]`` inside a loop must not be dissolved into the
    ``B[jl, idx]`` subset by IV substitution -- no array-dependent symbol is an IV."""
    sdfg = _prep_and_run(_indirect_scatter)
    assert not _subset_reads_array(sdfg), (
        "IV substitution inlined an array load into a memlet subset (nested Subscript)"
    )
    # Codegen must succeed with no un-lowerable ``std::make_tuple`` subscript.
    assert "make_tuple" not in "\n".join(c.clean_code for c in sdfg.generate_code())

    A = np.zeros((6, 5), np.int64)  # every gather index -> column 0
    B = np.zeros((6, 5), np.float64)
    sdfg(A=A, B=B, N=6)
    expected = np.zeros((6, 5))
    expected[:, 0] = 1.0
    assert np.array_equal(B, expected)


# Reproducer: fix(canonicalize): data-dep + arithmetic array-index lowering hardening (8ed33033c9)
def test_array_load_not_inlined_as_iv_handbuilt():
    """The exact post-promotion shape -- an interstate load ``idx := A[jl, jm]`` feeding a
    ``B[jl, idx]`` memlet -- IV substitution must leave alone (direct structural regression)."""
    sdfg = dace.SDFG("indirect_gather_iv")
    sdfg.add_array("A", [8, 5], dace.int64)
    sdfg.add_array("B", [8, 5], dace.float64)
    sdfg.add_symbol("jm", dace.int64)
    sdfg.add_symbol("idx", dace.int64)
    loop = LoopRegion(
        "jlloop", condition_expr="jl < 8", loop_var="jl", initialize_expr="jl = 0", update_expr="jl = jl + 1"
    )
    sdfg.add_node(loop, is_start_block=True)
    s_def = loop.add_state("s_def", is_start_block=True)
    s_use = loop.add_state("s_use")
    loop.add_edge(s_def, s_use, dace.InterstateEdge(assignments={"idx": "A[jl, jm]"}))
    t = s_use.add_tasklet("w", {}, {"o"}, "o = 1.0")
    b = s_use.add_access("B")
    s_use.add_edge(t, "o", b, None, dace.Memlet("B[jl, idx]"))

    ClosedFormSubstitution().apply_pass(sdfg, {})

    # ``idx`` stays a plain symbol in the subset; the load stays on the interstate edge.
    b_subsets = [
        str(e.data.subset) for st in loop.states() for e in st.edges() if e.data is not None and e.data.data == "B"
    ]
    assert b_subsets == ["jl, idx"], b_subsets
    assert any("idx" in (e.data.assignments or {}) for e in sdfg.all_interstate_edges()), (
        "the interstate load 'idx := A[jl, jm]' must survive -- it is not an IV"
    )


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_a_wcr_accumulator_is_not_an_induction_variable():
    """A WCR store is `acc = wcr(acc, rhs)`; closing it as `acc = rhs` drops the accumulation."""
    import copy

    n = 4
    sdfg = dace.SDFG("ivs_wcr")
    sdfg.add_array("acc", [1], dace.float64)
    loop = LoopRegion("loop", condition_expr=f"i < {n}", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    st = loop.add_state("body", is_start_block=True)
    t = st.add_tasklet("t", {"__in"}, {"__out"}, "__out = __in * 0.99")
    st.add_edge(st.add_access("acc"), None, t, "__in", dace.Memlet("acc[0]"))
    st.add_edge(t, "__out", st.add_access("acc"), None, dace.Memlet(data="acc", subset="0", wcr="lambda a, b: a + b"))
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()

    ref = np.array([1.0])
    copy.deepcopy(sdfg)(acc=ref)
    assert np.isclose(ref[0], 1.99**n), ref  # acc = wcr(acc, acc*0.99) = acc * 1.99

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert [type(b).__name__ for b in sdfg.nodes()] == ["LoopRegion"]
    got = np.array([1.0])
    sdfg(acc=got)
    assert np.isclose(got[0], ref[0]), (got, ref)


def counter_after_loop_sdfg(name: str, entry: str, start: str, step: str) -> dace.SDFG:
    """``k = entry; for i in range(start, n): k = step; O[0] = k``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("O", [1], dace.float64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    loop = LoopRegion("loop", "i < n", "i", f"i = {start}", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, dace.InterstateEdge(assignments={"k": entry}))
    head = loop.add_state("head", is_start_block=True)
    loop.add_edge(head, loop.add_state("tail"), dace.InterstateEdge(assignments={"k": step}))
    use = sdfg.add_state_after(loop, "use")
    tasklet = use.add_tasklet("use", {}, {"o": None}, "o = k")
    use.add_edge(tasklet, "o", use.add_write("O"), None, dace.Memlet("O[0]"))
    return sdfg


def test_a_counter_of_a_loop_that_does_not_run_keeps_its_entry_value():
    sdfg = counter_after_loop_sdfg("counter_zero_trip", "0", "3", "k + 1")
    assert ClosedFormSubstitution().apply_pass(sdfg, {})
    for n, expected in ((1, 0.0), (5, 2.0)):
        out = np.zeros(1)
        sdfg(O=out, n=n)
        assert out[0] == expected


# Reproducer: ClosedFormSubstitution: a loop that does not run leaves a derived symbol's entry value (48dce3a0fc)
def test_a_derived_symbol_of_a_loop_that_does_not_run_keeps_its_entry_value():
    sdfg = counter_after_loop_sdfg("derived_zero_trip", "5", "0", "i")
    assert ClosedFormSubstitution().apply_pass(sdfg, {})
    for n, expected in ((0, 5.0), (3, 2.0)):
        out = np.zeros(1)
        sdfg(O=out, n=n)
        assert out[0] == expected


# Reproducer: QE ylmr2 / qvan_init counters in a nested SDFG kept their loops sequential
def test_iedge_iv_inside_a_nested_sdfg_is_substituted():
    """The counter ``k`` is a symbol of the nested SDFG only: the pass must judge it against that SDFG, not the
    root, or the loop keeps its ``k := k + 3`` recurrence."""
    inner, loop = _build_iedge_iv_loop("iv_nested", "k + 3", at_bottom=True)
    outer = dace.SDFG("iv_nested_outer")
    outer.add_array("a", [N], dace.float64)
    state = outer.add_state("call", is_start_block=True)
    nested = state.add_nested_sdfg(inner, {"a"}, set(), symbol_mapping={"N": "N"})
    state.add_edge(state.add_read("a"), None, nested, "a", dace.Memlet("a[0:N]"))
    outer.validate()
    assert ClosedFormSubstitution().apply_pass(outer, {}) == 1
    outer.validate()
    got = symbolic.pystr_to_symbolic(_gather_rhs(loop).split("[", 1)[1].rsplit("]", 1)[0])
    assert symbolic.simplify(got - symbolic.pystr_to_symbolic("k + 3*i")) == 0


# Reproducer: QE ylmr2 ``lm := lm + 2*l + 1`` (its inner m loop already closed) kept the l loop sequential
def test_iedge_iv_with_a_step_linear_in_the_loop_variable_is_summed():
    """``k := k + 2*i + 1`` adds the odd numbers: the gather before the update reads ``a[k + i**2]``."""
    sdfg, loop = _build_iedge_iv_loop("iv_odd", "k + 2*i + 1", at_bottom=True)
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    got = symbolic.pystr_to_symbolic(_gather_rhs(loop).split("[", 1)[1].rsplit("]", 1)[0])
    assert symbolic.simplify(got - symbolic.pystr_to_symbolic("k + i**2")) == 0


def chain_loop_sdfg(label: str, start: str, edges: list[dict[str, str]]) -> tuple[dace.SDFG, LoopRegion]:
    """Loop ``for i in start:N`` whose body is a chain of empty states joined by ``edges``' assignments; ``k`` starts
    at 0, ``g*`` gather ``a`` and ``m`` is a plain body symbol."""
    sdfg = dace.SDFG(label)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("m", dace.int64)
    for edge in edges:
        for name in edge:
            if name not in sdfg.symbols:
                sdfg.add_symbol(name, dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label + "_lp", initialize_expr=f"i = {start}", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"k": "0"}))
    previous = loop.add_state("b0", is_start_block=True)
    for position, assignments in enumerate(edges):
        block = loop.add_state(f"b{position + 1}")
        loop.add_edge(previous, block, dace.InterstateEdge(assignments=assignments))
        previous = block
    sdfg.add_edge(loop, sdfg.add_state("done"), dace.InterstateEdge())
    return sdfg, loop


def gather_index(loop: LoopRegion, name: str):
    for edge in loop.all_interstate_edges():
        if name in edge.data.assignments:
            return symbolic.pystr_to_symbolic(edge.data.assignments[name].split("[", 1)[1].rsplit("]", 1)[0])
    return None


def counter_writers(loop: LoopRegion) -> int:
    return sum(1 for edge in loop.all_interstate_edges() if "k" in edge.data.assignments)


# Reproducer: QE ylmr2's l loop bumps lm before and after its (closed) m loop and stayed sequential
def test_a_counter_bumped_twice_per_iteration_is_merged_and_substituted():
    """``k += 1; g1 = a[k]; k += 2*i; g2 = a[k]`` over ``i`` from 1: before iteration ``i``, ``k = i**2 - 1``."""
    sdfg, loop = chain_loop_sdfg("iv_split", "1", [{"k": "k + 1"}, {"g1": "a[k]"}, {"k": "k + 2*i"}, {"g2": "a[k]"}])
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {})
    sdfg.validate()
    assert counter_writers(loop) == 0
    assert symbolic.simplify(gather_index(loop, "g1") - symbolic.pystr_to_symbolic("k + i**2")) == 0
    assert symbolic.simplify(gather_index(loop, "g2") - symbolic.pystr_to_symbolic("k + i**2 + 2*i")) == 0


# Reproducer: QE qvan_init's ijh := ijh + 1 shares its edge with mb := indv(jh, nt) and stayed sequential
def test_a_counter_on_an_edge_with_other_assignments_is_substituted():
    """``k += 3`` next to the data-dependent ``m = a[i]`` on one edge: the counter closes, ``m`` stays on the edge."""
    sdfg, loop = chain_loop_sdfg("iv_shared", "0", [{"k": "k + 3", "m": "a[i]"}, {"g": "a[k + m]"}])
    sdfg.validate()
    assert ClosedFormSubstitution().apply_pass(sdfg, {})
    sdfg.validate()
    assert counter_writers(loop) == 0
    assert any(edge.data.assignments.get("m") == "a[i]" for edge in loop.all_interstate_edges())
    assert symbolic.simplify(gather_index(loop, "g") - symbolic.pystr_to_symbolic("k + 3*i + 3 + m")) == 0


# Exit values: what an IV holds after its loop, for a reader past the loop


def exit_value_loop(name: str, steps: tuple[str, ...], reader: str) -> dace.SDFG:
    """``k = 0``, then ``for i < N: k = k + <step>`` per body edge, then ``out[0] = <reader>`` past the loop."""
    sdfg = dace.SDFG(name)
    for symbol in ("k", "step", "N"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"k": "0"}))
    previous = loop.add_state("body", is_start_block=True)
    for position, step in enumerate(steps):
        following = loop.add_state(f"body{position}")
        loop.add_edge(previous, following, dace.InterstateEdge(assignments={"k": f"k + {step}"}))
        previous = following
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    tasklet = post.add_tasklet("read", {}, {"o"}, f"o = {reader}")
    post.add_edge(tasklet, "o", post.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def test_a_counter_read_after_its_loop_holds_its_closed_form_exit_value():
    sdfg = exit_value_loop("iv_exit_value", ("step",), "k")
    ClosedFormSubstitution().apply_pass(sdfg, {})
    sdfg.validate()
    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out, N=5, step=3)
    assert out[0] == 15, out


def test_a_counter_of_a_loop_that_runs_no_iteration_keeps_its_exit_value_at_the_seed():
    sdfg = exit_value_loop("iv_exit_value_empty", ("step",), "k")
    ClosedFormSubstitution().apply_pass(sdfg, {})
    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out, N=0, step=3)
    assert out[0] == 0, out


def test_a_counter_stepped_by_an_enclosing_iterator_has_its_exit_value_read_per_outer_iteration():
    sdfg = dace.SDFG("iv_exit_value_enclosing_step")
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("out", [3], dace.int64)
    outer = LoopRegion("outer", "j < 3", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer, is_start_block=True)
    seed = outer.add_state("seed", is_start_block=True)
    inner = LoopRegion("inner", "i < N", "i", "i = 0", "i = i + 1")
    outer.add_node(inner)
    outer.add_edge(seed, inner, dace.InterstateEdge(assignments={"k": "0"}))
    body = inner.add_state("body", is_start_block=True)
    inner.add_edge(body, inner.add_state("body2"), dace.InterstateEdge(assignments={"k": "k + j"}))
    post = outer.add_state("post")
    outer.add_edge(inner, post, dace.InterstateEdge())
    tasklet = post.add_tasklet("write_k", {}, {"o"}, "o = k")
    post.add_edge(tasklet, "o", post.add_write("out"), None, dace.Memlet("out[j]"))

    ClosedFormSubstitution().apply_pass(sdfg, {})
    sdfg.validate()
    out = np.zeros(3, dtype=np.int64)
    sdfg(out=out, N=4)
    assert out.tolist() == [0, 4, 8], out


def test_an_int32_iterator_read_after_its_loop_holds_its_exit_value():
    """``for i = M32; i <= N32; i += S32`` then ``out[0] = a[i - S32]``: the last element visited."""
    sdfg = dace.SDFG("iv_iterator_exit_int32")
    for name in ("M32", "N32", "S32"):
        sdfg.add_symbol(name, dace.int32)
    sdfg.add_array("a", ["N32 + 1"], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop", "i <= N32", "i", "i = M32", "i = i + S32")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    loop.add_state("body", is_start_block=True)
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    tasklet = post.add_tasklet("read_last", {"x"}, {"o"}, "o = x")
    post.add_edge(post.add_read("a"), None, tasklet, "x", dace.Memlet("a[i - S32]"))
    post.add_edge(tasklet, "o", post.add_write("out"), None, dace.Memlet("out[0]"))

    UniqueLoopIterators().apply_pass(sdfg, {})
    sdfg.validate()
    a = np.arange(11, dtype=np.float64) * 1.5
    out = np.zeros(1, dtype=np.float64)
    sdfg(a=a, out=out, M32=1, N32=10, S32=3)
    assert out[0] == a[10]  # i visits 1, 4, 7, 10 and exits at 13


@dace.program
def count_trips(out: dace.float64[1]):
    na = 0
    for trip in range(6):
        na += 1
    out[0] = na


@dace.program
def count_trips_until_negative(a: dace.float64[N], out: dace.float64[1]):
    na = 0
    for trip in range(6):
        na += 1
        if a[na - 1] < 0.0:
            break
    out[0] = na


def test_a_counter_exit_value_counts_each_trip_once():
    """The exit value is the PRE-loop seed plus step * trips: counting the trips onto the exit value counted each twice
    (ls3df_scf)."""
    sdfg = count_trips.to_sdfg(simplify=True)
    ClosedFormSubstitution().apply_pass(sdfg, {})
    out = np.zeros(1)
    sdfg(out=out)
    assert out[0] == 6, out


def test_a_loop_left_by_break_keeps_its_counted_exit_value():
    """A break makes the trip count data-dependent: the closed form over the full range is not the exit value."""
    sdfg = count_trips_until_negative.to_sdfg(simplify=True)
    ClosedFormSubstitution().apply_pass(sdfg, {})
    out = np.zeros(1)
    sdfg(a=np.array([1.0, 2.0, -3.0, 4.0, 5.0, 6.0]), out=out, N=6)
    assert out[0] == 3, out


def test_a_loop_whose_body_moves_its_bound_keeps_its_counted_exit_value():
    """``for i < M`` with ``M = M - 1`` in the body runs half the trips the header names."""
    sdfg = dace.SDFG("iv_exit_value_moving_bound")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    loop = LoopRegion("L", "i < M", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    loop.add_edge(body, loop.add_state("bump"), dace.InterstateEdge(assignments={"M": "M - 1", "k": "k + 2"}))
    after = sdfg.add_state_after(loop, "after")
    after.add_edge(after.add_tasklet("t", {}, {"o"}, "o = k"), "o", after.add_write("out"), None, dace.Memlet("out[0]"))

    ClosedFormSubstitution().apply_pass(sdfg, {})
    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out, M=10, k=0)
    assert out[0] == 10, out


if __name__ == "__main__":
    test_arithmetic_iv_scalar_slot_collapses_to_closed_form()
    test_geometric_iv_scalar_slot_collapses_to_closed_form()
    test_geometric_iv_array_slot_collapses_to_closed_form()
    test_array_indexed_input_is_not_lifted()
    test_loop_indexed_write_is_not_lifted()
    test_non_const_operand_is_not_lifted()
    test_arithmetic_iv_symbolic_operand_collapses_to_closed_form()
    test_arithmetic_iv_symbolic_stride_collapses_to_closed_form()
    test_iedge_iv_bottom_symbolic_step()
    test_iedge_iv_top_symbolic_step()
    test_iedge_iv_bottom_literal_step()
    test_iedge_iv_whose_step_is_another_counter_is_summed()
    test_array_load_not_inlined_as_iv_program()
    test_array_load_not_inlined_as_iv_handbuilt()
    test_a_counter_of_a_loop_that_does_not_run_keeps_its_entry_value()
    test_a_derived_symbol_of_a_loop_that_does_not_run_keeps_its_entry_value()
    test_a_counter_bumped_twice_per_iteration_is_merged_and_substituted()
    test_a_counter_on_an_edge_with_other_assignments_is_substituted()
    test_a_counter_read_after_its_loop_holds_its_closed_form_exit_value()
    test_a_counter_of_a_loop_that_runs_no_iteration_keeps_its_exit_value_at_the_seed()
    test_a_counter_stepped_by_an_enclosing_iterator_has_its_exit_value_read_per_outer_iteration()
    test_an_int32_iterator_read_after_its_loop_holds_its_exit_value()
    test_a_counter_exit_value_counts_each_trip_once()
    test_a_loop_left_by_break_keeps_its_counted_exit_value()
    test_a_loop_whose_body_moves_its_bound_keeps_its_counted_exit_value()
