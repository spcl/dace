# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for :class:`AssumeSymbolConstraints`.

Canonicalization treats every free symbol as nonnegative (offset-sign reasoning);
this pass makes that contract runtime-checked by prepending a side-effecting
``std::abort`` start state that aborts when a signed-integer free symbol is
negative. The guard must be the first state, be marked side-effecting so simplify
keeps it, be a no-op when there is nothing signed to guard, and survive the full
canonicalize pipeline.
"""

import copy
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import subprocess
import sys
import textwrap

import numpy as np
import sympy

import dace
from dace import subsets
from dace.sdfg import nodes
from dace.transformation import helpers as xfh
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.premises.assume_symbol_constraints import (
    GUARD_STATE_LABEL,
    AssumeSymbolConstraints,
    declare_nonnegative_symbols,
    insert_assumption_guards,
)
from dace.transformation.passes.scalar_to_symbol import ScalarToSymbolPromotion
from dace.transformation.tracked_assumptions import record_assumption, tracked_assumptions
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


N = dace.symbol("N", dtype=dace.int64)
K = dace.symbol("K", dtype=dace.int64)


def _axpy_sdfg():

    @dace.program
    def axpy(a: dace.float64, x: dace.float64[N], y: dace.float64[N]):
        for i in dace.map[0:N]:
            y[i] = a * x[i] + y[i]

    sdfg = axpy.to_sdfg(simplify=True)
    # The caller's knowledge: ``N`` sizes the arrays
    declare_nonnegative_symbols(sdfg, {"N"})
    return sdfg


def _trap_tasklets(sdfg):
    return [
        n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.Tasklet) and "abort()" in n.code.as_string
    ]


def test_emits_guard_as_first_state():
    sdfg = _axpy_sdfg()
    assert insert_assumption_guards(sdfg) == 1
    assert sdfg.start_block.label == GUARD_STATE_LABEL
    traps = _trap_tasklets(sdfg)
    assert len(traps) == 1
    assert "N < 0" in traps[0].code.as_string
    # Must be side-effecting so DeadDataflowElimination does not prune the
    # output-less trap (and, with it, the whole guard).
    assert traps[0].side_effects is True
    sdfg.validate()


def test_a_symbol_read_only_by_a_branch_is_not_trapped():
    """fuse_move_ifs: ``if K > 0`` is written for negative ``K``; trapping ``K < 0`` aborted the
    K = -1 case although no size or index ever assumed ``K >= 0``. ``N`` sizes ``x`` and is kept."""

    @dace.program
    def branch(x: dace.float64[N], y: dace.float64[N]):
        if K > 0:
            y[:] = x
        else:
            y[:] = -x

    sdfg = branch.to_sdfg(simplify=True)
    canonicalize(sdfg, nonnegative_symbols={"N"})
    traps = " ".join(t.code.as_string for t in _trap_tasklets(sdfg))
    assert "N < 0" in traps and "K" not in traps, traps
    x = np.arange(4, dtype=np.float64)
    y = np.zeros(4)
    sdfg(x=x, y=y, N=4, K=-1)
    assert np.array_equal(y, -x)


def test_idempotent():
    sdfg = _axpy_sdfg()
    assert insert_assumption_guards(sdfg) == 1
    assert insert_assumption_guards(sdfg) is None
    assert len(_trap_tasklets(sdfg)) == 1


def test_noop_without_signed_int_symbols():

    @dace.program
    def noop(x: dace.float64[8]):
        x[:] = x + 1.0

    sdfg = noop.to_sdfg(simplify=True)
    assert sdfg.free_symbols == set()
    assert insert_assumption_guards(sdfg) is None
    assert _trap_tasklets(sdfg) == []


def test_a_nested_sdfg_runs_under_the_guard_of_its_root():
    # Reproducer: the vectorizer, run on one GPU kernel nested alone, gave the nest a copy of the root's ``KLON > 0``
    # guard state, and InlineSDFG refused the two-state nest (CloudSC species loop, f3f92e47ca).
    sdfg = _axpy_sdfg()
    insert_assumption_guards(sdfg)
    state = next(s for s in sdfg.states() if s.label != GUARD_STATE_LABEL)
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    nested = xfh.nest_state_subgraph(sdfg, state, state.scope_subgraph(entry))
    assert insert_assumption_guards(nested.sdfg) is None
    assert len(nested.sdfg.nodes()) == 1


def test_pass_wrapper_matches_helper():
    """The wrapper reports the guard state it emitted: a first application counts 1, a second changes nothing."""
    sdfg = _axpy_sdfg()
    assert AssumeSymbolConstraints().apply_pass(sdfg, {}) == 1
    assert AssumeSymbolConstraints().apply_pass(sdfg, {}) is None


def test_survives_full_canonicalize_and_runs():
    rng = np.random.default_rng(42)
    sdfg = _axpy_sdfg()
    canonicalize(sdfg)
    traps = _trap_tasklets(sdfg)
    assert len(traps) == 1
    assert traps[0].side_effects is True
    # The trap must still sit in the start block after all structural passes.
    start = sdfg.start_block
    assert any(t in start.nodes() for t in traps)
    sdfg.validate()

    a = 2.0
    x = rng.random(16)
    y = rng.random(16)
    ref = a * x + y
    sdfg(a=a, x=x, y=y, N=16)
    assert np.allclose(y, ref)


# Reproducer: fix: canonicalize's assumption guard is stable across a re-canonicalize (f6c1bd4fe1)
def test_second_canonicalize_keeps_the_guard_its_own_block():
    """The trap has to run BEFORE the computation it guards, and only its own block keeps it
    there. A re-canonicalize (the vectorizer canonicalizes at its own entry) must therefore not
    let state fusion merge the guard into the compute state."""
    sdfg = _axpy_sdfg()
    canonicalize(sdfg)
    canonicalize(sdfg)
    traps = _trap_tasklets(sdfg)
    assert len(traps) == 1
    assert sdfg.start_block.nodes() == traps
    sdfg.validate()


def _plain_map_bound_symbols(sdfg):
    """Symbol names a map range reads that the facts of its SDFG do not prove nonnegative."""
    return {
        str(s)
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for n in st.nodes()
        if isinstance(n, nodes.MapEntry)
        for rng in n.map.range.ndrange()
        for bound in rng
        if isinstance(bound, sympy.Basic)
        for s in bound.free_symbols
        if str(s) in sd.symbols and not dace.symbolic.provably_nonnegative(s, sd.facts())
    }


# Reproducer: fix: canonicalize's assumption guard is stable across a re-canonicalize (f6c1bd4fe1)
def test_map_bounds_keep_the_assumption_across_a_second_canonicalize():
    """The assumption is a fact of the SDFG, so a second canonicalize keeps it on every map bound."""
    sdfg = _axpy_sdfg()
    canonicalize(sdfg)
    assert not _plain_map_bound_symbols(sdfg)
    canonicalize(sdfg)
    assert not _plain_map_bound_symbols(sdfg)


def test_a_reparsed_map_bound_keeps_the_assumption():
    """A bound re-parsed after the pass ran is exactly what a later stage leaves behind. The assumption lives in the
    SDFG's symbol repository, not on the symbol objects, so the re-parsed bound keeps it and the pass has nothing to
    redo."""
    sdfg = _axpy_sdfg()
    canonicalize(sdfg)
    entries = [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.MapEntry)]
    assert entries
    entries[0].map.range = subsets.Range.from_string(str(entries[0].map.range))
    assert not _plain_map_bound_symbols(sdfg)
    predicates = dict(sdfg.symbol_repo.params.predicates)
    declare_nonnegative_symbols(sdfg, {"N"})
    assert dict(sdfg.symbol_repo.params.predicates) == predicates


def test_a_positive_size_stays_positive():
    """A size declared positive keeps that (stronger) assumption in every SDFG of the nesting."""
    positive = frozenset({dace.symbolic.Predicate.POSITIVE})
    size = dace.symbol("P", dace.int64)
    inner = dace.SDFG("positive_inner")
    inner.add_symbol("P", dace.int64, predicates=positive)
    inner.add_array("x", [size], dace.float64)
    inner.add_state()
    sdfg = dace.SDFG("positive_outer")
    sdfg.add_symbol("P", dace.int64, predicates=positive)
    sdfg.add_array("x", [size], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {"x"}, set(), {"P": size})
    state.add_edge(state.add_read("x"), None, node, "x", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_mapped_tasklet("touch", {"i": "0:P"}, {"a": dace.Memlet("x[i]")}, "pass", {}, external_edges=True)
    declare_nonnegative_symbols(sdfg, {"P"})
    sdfg.validate()
    assert all(g.symbol_repo.params.predicates["P"] == positive for g in sdfg.all_sdfgs_recursive())


def test_a_symbol_declared_positive_is_trapped_at_zero():
    """A size declared ``positive=True`` lets canonicalization drop empty-range guards (a kernel's ``grid <= 0``
    check), so zero must abort at the entry, not only a negative value (cegterg's ``nkb = 0``)."""
    P = dace.symbol("P", dtype=dace.int64, positive=True)

    @dace.program
    def scale(x: dace.float64[P]):
        for i in dace.map[0:P]:
            x[i] = 2.0 * x[i]

    sdfg = scale.to_sdfg(simplify=True)
    assert insert_assumption_guards(sdfg) == 1
    (trap,) = _trap_tasklets(sdfg)
    assert "P <= 0" in trap.code.as_string, trap.code.as_string


# Reproducer: fix: canonicalize's assumption guard is stable across a re-canonicalize (f6c1bd4fe1)
def test_guard_leads_the_block_list_on_every_canonicalize():
    """The guard is the start block, and it must also be block 0 of the list ``nodes()``
    reports. That list is insertion order, so the guard -- emitted by the terminal stage --
    is APPENDED on a first canonicalize while a second run inherits it already in place and
    fuses away the blocks that preceded it. Same graph, permuted node indices, different
    content digest: the position has to be pinned to the role, on both runs."""
    sdfg = _axpy_sdfg()
    canonicalize(sdfg)
    first = sdfg.nodes()
    assert first[0].label == GUARD_STATE_LABEL and first[0] is sdfg.start_block
    canonicalize(sdfg)
    second = sdfg.nodes()
    assert second[0].label == GUARD_STATE_LABEL and second[0] is sdfg.start_block
    assert len(first) == len(second)
    sdfg.validate()


# Reproducer: fix: canonicalize's assumption guard is stable across a re-canonicalize (f6c1bd4fe1)
def test_repositioning_alone_is_reported_as_a_change():
    """Moving the guard IS a rewrite, so the pass must report it -- a pass that mutates while
    returning ``None`` stalls a fixed-point pipeline. Re-applied with the guard already at the
    head it must then report nothing."""
    sdfg = _axpy_sdfg()
    canonicalize(sdfg)
    guard = sdfg.start_block
    sdfg.reorder_nodes([b for b in sdfg.nodes() if b is not guard] + [guard])
    assert sdfg.nodes()[0] is not guard
    assert insert_assumption_guards(sdfg) == 1
    assert sdfg.nodes()[0] is guard
    assert_cfg_list_matches_reset(sdfg)
    assert insert_assumption_guards(sdfg) is None


def test_guard_aborts_on_negative_symbol():
    """A negative symbol must abort the compiled program (SIGTRAP/SIGILL)."""
    script = textwrap.dedent("""
        import os
        # openmp-pin-ok: the child asserts a SIGNAL, not values -- one thread keeps the abort a
        # single report instead of a race between teammates all trapping at once.
        for k, v in dict(OMP_NUM_THREADS='1', MPI4PY_RC_INITIALIZE='0', OMPI_MCA_pml='ob1',
                         OMPI_MCA_btl='self,vader', UCX_VFS_ENABLE='n').items():
            os.environ.setdefault(k, v)
        import numpy as np
        import dace
        from dace.transformation.passes.canonicalize.pipeline import canonicalize
        N = dace.symbol('N', dtype=dace.int64)
        @dace.program
        def axpy(a: dace.float64, x: dace.float64[N], y: dace.float64[N]):
            for i in dace.map[0:N]:
                y[i] = a * x[i] + y[i]
        sdfg = axpy.to_sdfg(simplify=True)
        canonicalize(sdfg, nonnegative_symbols={"N"})
        csdfg = sdfg.compile()
        # Allocate a real buffer so only the guard (not an OOB) can fault; pass N < 0.
        x = np.ones(4); y = np.ones(4)
        csdfg(a=2.0, x=x, y=y, N=-1)
        print("NO_TRAP")
    """)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": os.path.dirname(dace.__path__[0])},
        capture_output=True,
        text=True,
    )
    # std::abort terminates via a signal -> negative returncode, and "NO_TRAP"
    # must not have been reached.
    assert "NO_TRAP" not in proc.stdout
    assert proc.returncode != 0


def _kn_sdfg():
    """An SDFG whose free symbols are ``K`` and ``N`` (both signed ints), so a
    recorded ``K < N`` relation is in scope at the entry state."""

    @dace.program
    def kn(x: dace.float64[N]):
        for i in dace.map[0:N]:
            x[i] = x[i] + K

    sdfg = kn.to_sdfg(simplify=True)
    declare_nonnegative_symbols(sdfg, {"K", "N"})
    return sdfg


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_tracked_assumption_emitted_as_own_tasklet():
    """A recorded relation becomes its own trap tasklet (guarded on its negation),
    in the single guard state alongside the one-per-symbol nonnegativity tasklets."""
    sdfg = _kn_sdfg()
    record_assumption(sdfg, K < N)
    assert insert_assumption_guards(sdfg) == 1
    traps = _trap_tasklets(sdfg)
    # One tasklet per assumption: nonneg K, nonneg N, and the tracked K < N.
    assert len(traps) == 3
    assert all(t.side_effects is True for t in traps)
    # All three tasklets live in the single guard start state.
    assert all(t in sdfg.start_block.nodes() for t in traps)
    conds = [t.code.as_string for t in traps]
    assert any("K < 0" in c for c in conds) and any("N < 0" in c for c in conds)  # nonnegativity
    assert any("K >= N" in c for c in conds)  # the tracked K < N, guarded on its negation
    sdfg.validate()


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_tracked_assumption_deduped_and_true_dropped():
    sdfg = _kn_sdfg()
    record_assumption(sdfg, K < N)
    record_assumption(sdfg, K < N)  # duplicate -> single entry
    record_assumption(sdfg, N < N + 1)  # simplifies to True -> dropped
    assert [str(r) for r in tracked_assumptions(sdfg)] == ["K < N"]


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_tracked_assumption_out_of_scope_skipped():
    """A relation over a symbol that is not an SDFG free symbol cannot be checked
    at the entry state, so it is skipped (only the nonneg tasklets remain). ``K`` is only a
    tasklet value here and in no kept relation, so it carries no nonnegativity trap either."""
    sdfg = _kn_sdfg()
    record_assumption(sdfg, dace.symbol("Q", dtype=dace.int64) < N)  # Q is not in the SDFG
    assert insert_assumption_guards(sdfg) == 1
    conds = [t.code.as_string for t in _trap_tasklets(sdfg)]
    assert all("Q" not in c for c in conds)
    assert conds == ["if (N < 0):\n    abort()"], conds


def test_a_declared_scalar_argument_promoted_to_a_symbol_is_assumed_nonnegative():
    """A scalar argument the caller declared nonnegative carries the assumption once promoted to a symbol."""

    @dace.program
    def strided(n: dace.int64, x: dace.float64[N]):
        for i in range(0, N, n):
            x[i] = 1.0

    sdfg = strided.to_sdfg(simplify=False)
    declare_nonnegative_symbols(sdfg, {"N", "n"})
    promote = ScalarToSymbolPromotion()
    promote.transients_only = False
    assert "n" in promote.apply_pass(sdfg, {})
    assert dace.symbolic.Predicate.NONNEGATIVE in sdfg.symbol_repo.params.predicates.get("n", frozenset())


if __name__ == "__main__":
    test_emits_guard_as_first_state()
    test_a_symbol_read_only_by_a_branch_is_not_trapped()
    test_idempotent()
    test_noop_without_signed_int_symbols()
    test_a_nested_sdfg_runs_under_the_guard_of_its_root()
    test_pass_wrapper_matches_helper()
    test_survives_full_canonicalize_and_runs()
    test_second_canonicalize_keeps_the_guard_its_own_block()
    test_map_bounds_keep_the_assumption_across_a_second_canonicalize()
    test_a_reparsed_map_bound_keeps_the_assumption()
    test_a_positive_size_stays_positive()
    test_a_symbol_declared_positive_is_trapped_at_zero()
    test_guard_leads_the_block_list_on_every_canonicalize()
    test_repositioning_alone_is_reported_as_a_change()
    test_guard_aborts_on_negative_symbol()
    test_tracked_assumption_emitted_as_own_tasklet()
    test_tracked_assumption_deduped_and_true_dropped()
    test_tracked_assumption_out_of_scope_skipped()
    test_a_declared_scalar_argument_promoted_to_a_symbol_is_assumed_nonnegative()
    print("OK")
