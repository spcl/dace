# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Additional end-to-end unit tests for the full ``canonicalize`` pipeline,
targeting stage paths not covered by ``canonicalize_pipeline_test.py``:
accumulator reduction, perfect-loop-nesting fission, a partially-shared
transient (partial fission), a conditional with an ``else`` branch,
indirect scatter, and a guarded multi-statement stencil (row-3 guard sink
-> fission -> fuse -> conditional recombination).

Every test asserts the canonicalized SDFG validates, reaches the
structural form its stage is named for, and is numerically identical to a
deep-copied pre-canonicalization run. The structural half is what keeps a
``canonicalize`` that returned immediately from passing: the reference run
is the same program, so numbers alone cannot tell the two apart.
"""

import copy
import warnings

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.assignment_and_copy_kernel_to_memset_and_memcpy import (
    LiftFillAndCopyMaps,
)
from dace.transformation.passes.canonicalize.expand_fill_copy import ExpandFillCopy
from dace.transformation.passes.canonicalize.fuse_scopes import FuseScopes
from dace.transformation.passes.canonicalize.guards import hoist_invariant_guards
from dace.transformation.passes.canonicalize.pipeline import (
    PhaseFixpoint,
    PropagateAndPrune,
    StructuralCleanup,
    build_stages,
    canonicalize,
    prepared,
)
from dace.transformation.passes.equalize_symbol_dtypes import EqualizeSymbolDtypes
from dace.transformation.passes.pattern_matching import PatternMatchAndApply

N = dace.symbol("N")
M = dace.symbol("M")


def nmaps(sdfg) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def nloops(sdfg) -> int:
    return sum(1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))


def nreduces(sdfg) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce))


def nwcr_edges(sdfg) -> int:
    return sum(1 for e, _ in sdfg.all_edges_recursive() if isinstance(e.data, Memlet) and e.data.wcr is not None)


def ntop_conds(sdfg) -> int:
    return sum(1 for c in sdfg.nodes() if isinstance(c, ConditionalBlock))


@dace.program
def accumulator(a: dace.float64[N], s: dace.float64[1]):
    acc = np.float64(0.0)
    for i in range(N):
        acc += a[i]
    s[0] = acc


@dace.program
def perfect_nest(a: dace.float64[N, M], b: dace.float64[N, M], c: dace.float64[N, M]):
    for i in dace.map[0:N]:
        for j in dace.map[0:M]:
            b[i, j] = a[i, j] + 1.0
        for j in dace.map[0:M]:
            c[i, j] = a[i, j] * 2.0


@dace.program
def shared_transient(a: dace.float64[N], b: dace.float64[N], d: dace.float64[N], cc: dace.float64[N]):
    for i in dace.map[0:N]:
        t = a[i] * 2.0
        b[i] = t + 1.0
        d[i] = cc[i] * 3.0


@dace.program
def cond_else(a: dace.float64[N], b: dace.float64[N], act: dace.int32[1]):
    if act[0] > 0:
        for i in dace.map[0:N]:
            b[i] = a[i] + 1.0
    else:
        for i in dace.map[0:N]:
            b[i] = a[i] - 1.0


@dace.program
def scatter(a: dace.float64[N], idx: dace.int32[N], b: dace.float64[N], cc: dace.float64[N], e: dace.float64[N]):
    # A loop: a ``dace.map`` here would declare ``idx`` injective, and need no guard
    for i in range(N):
        b[idx[i]] = a[i] * 2.0
        e[idx[i]] = cc[i] + 1.0


@dace.program
def guarded_two_stencils(
    a: dace.float64[N], b: dace.float64[N], cc: dace.float64[N], d: dace.float64[N], act: dace.int32[1]
):
    if act[0] > 0:
        for i in dace.map[1 : N - 1]:
            b[i] = a[i - 1] + a[i] + a[i + 1]
            d[i] = cc[i - 1] + cc[i] + cc[i + 1]


def copy_through_tasklet(state, read_subset):
    tasklet = state.add_tasklet("copy", {"x": None}, {"y": None}, "y = x")
    state.add_edge(state.add_read("a"), None, tasklet, "x", Memlet(f"a[{read_subset}]"))
    state.add_edge(tasklet, "y", state.add_write("b"), None, Memlet("b[0]"))


# Reproducer: PropagateAndPrune: a round that changed nothing does not report a change (eee19147e5)
def test_propagate_and_prune_leaves_a_graph_with_nothing_to_fold_and_reports_no_change():
    sdfg = dace.SDFG("nothing_to_fold")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("b", [8], dace.float64)
    state = sdfg.add_state("copy", is_start_block=True)
    copy_through_tasklet(state, "1")
    before = sdfg.to_json()

    reported = PropagateAndPrune().apply_pass(sdfg, {})

    assert reported is None
    assert sdfg.to_json() == before, "a round with nothing to fold mutated the SDFG"


def test_propagate_and_prune_folds_a_constant_bound_symbol_into_the_memlet():
    sdfg = dace.SDFG("fold_symbol")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("b", [8], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    use = sdfg.add_state("use")
    sdfg.add_edge(init, use, dace.InterstateEdge(assignments={"k": "3"}))
    copy_through_tasklet(use, "k")

    PropagateAndPrune().apply_pass(sdfg, {})

    sdfg.validate()
    reads = [e for s in sdfg.states() for e in s.edges() if e.data.data == "a"]
    assert [str(e.data.subset) for e in reads] == ["3"]


def test_canonicalize_accumulator_reduction():
    """The scalar accumulator becomes a Reduce library node with no loop left behind."""
    rng = np.random.default_rng(42)
    n = 25
    a = rng.random(n)
    ref = np.zeros(1)
    copy.deepcopy(accumulator.to_sdfg(simplify=True))(a=a.copy(), s=ref, N=n)

    sdfg = accumulator.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert nreduces(sdfg) == 1, f"the accumulator must lift to a Reduce, got {nreduces(sdfg)}"
    assert nloops(sdfg) == 0, "the reduction loop must not survive the lift"
    out = np.zeros(1)
    sdfg(a=a.copy(), s=out, N=n)
    assert np.allclose(out, ref) and np.allclose(out, a.sum())


def test_canonicalize_perfect_loop_nesting():
    """The two sibling j-nests fuse with their shared i into one collapsed 2D map."""
    rng = np.random.default_rng(42)
    n, m = 14, 10
    a = rng.random((n, m))
    ref_b, ref_c = np.zeros((n, m)), np.zeros((n, m))
    copy.deepcopy(perfect_nest.to_sdfg(simplify=True))(a=a.copy(), b=ref_b, c=ref_c, N=n, M=m)

    sdfg = perfect_nest.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert nmaps(sdfg) == 1, f"the two j-nests must fuse into one map, got {nmaps(sdfg)}"
    assert nloops(sdfg) == 0
    out_b, out_c = np.zeros((n, m)), np.zeros((n, m))
    sdfg(a=a.copy(), b=out_b, c=out_c, N=n, M=m)
    assert np.allclose(out_b, ref_b) and np.allclose(out_c, ref_c)
    assert np.allclose(out_b, a + 1.0) and np.allclose(out_c, a * 2.0)


def test_canonicalize_partially_shared_transient():
    """The partially-shared transient does not force a fission: one map survives."""
    rng = np.random.default_rng(42)
    n = 20
    a, cc = rng.random(n), rng.random(n)
    ref_b, ref_d = np.zeros(n), np.zeros(n)
    copy.deepcopy(shared_transient.to_sdfg(simplify=True))(a=a.copy(), b=ref_b, d=ref_d, cc=cc.copy(), N=n)

    sdfg = shared_transient.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert nmaps(sdfg) == 1, f"the shared transient must stay inside one map, got {nmaps(sdfg)}"
    out_b, out_d = np.zeros(n), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, d=out_d, cc=cc.copy(), N=n)
    assert np.allclose(out_b, ref_b) and np.allclose(out_d, ref_d)
    assert np.allclose(out_b, a * 2.0 + 1.0) and np.allclose(out_d, cc * 3.0)


@pytest.mark.parametrize("av", [1, 0])
def test_canonicalize_conditional_with_else(av):
    """Both arms of the guard parallelize: one map per branch under one top-level guard."""
    rng = np.random.default_rng(42)
    n = 18
    a = rng.random(n)
    ref = np.zeros(n)
    copy.deepcopy(cond_else.to_sdfg(simplify=True))(a=a.copy(), b=ref, act=np.array([av], np.int32), N=n)

    sdfg = cond_else.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert nmaps(sdfg) == 2, f"expected one map per branch, got {nmaps(sdfg)}"
    assert ntop_conds(sdfg) == 1, "the guard must survive as a single top-level ConditionalBlock"
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, act=np.array([av], np.int32), N=n)
    assert np.allclose(out, ref), f"mismatch act={av}"
    assert np.allclose(out, a + 1.0 if av > 0 else a - 1.0)


def test_canonicalize_indirect_scatter():
    """A scatter through an unproven-injective index table is parallel only behind the runtime collision guard."""
    rng = np.random.default_rng(42)
    n = 22
    a, cc = rng.random(n), rng.random(n)
    idx = rng.permutation(n).astype(np.int32)
    ref_b, ref_e = np.zeros(n), np.zeros(n)
    copy.deepcopy(scatter.to_sdfg(simplify=True))(a=a.copy(), idx=idx.copy(), b=ref_b, cc=cc.copy(), e=ref_e, N=n)

    sdfg = scatter.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    # ``b[idx[i]] = ...`` is an overwrite, not an accumulation, and ``idx`` is a runtime
    # argument: nothing proves it injective, so the map runs only when the guard finds no
    # collision, and the sequential loop stays as the fallback.
    guards = [n for n, _ in sdfg.all_nodes_recursive() if type(n).__name__ == "ScatterConflictCheck"]
    assert len(guards) == 1, f"an unproven-injective scatter needs exactly one runtime guard, got {len(guards)}"
    assert nmaps(sdfg) == 1, f"the guarded branch must hold the one map, got {nmaps(sdfg)}"
    assert nloops(sdfg) == 1, f"the sequential fallback must stay one loop, got {nloops(sdfg)}"
    assert nwcr_edges(sdfg) == 0, "an overwrite scatter must not acquire a WCR"
    out_b, out_e = np.zeros(n), np.zeros(n)
    sdfg(a=a.copy(), idx=idx.copy(), b=out_b, cc=cc.copy(), e=out_e, N=n)
    assert np.allclose(out_b, ref_b) and np.allclose(out_e, ref_e)
    exp_b, exp_e = np.zeros(n), np.zeros(n)
    exp_b[idx] = a * 2.0
    exp_e[idx] = cc + 1.0
    assert np.allclose(out_b, exp_b) and np.allclose(out_e, exp_e)


@pytest.mark.parametrize("av", [1, 0])
def test_canonicalize_guarded_two_stencils(av):
    """Guard + two independent stencils fuse to one guarded map, values preserved."""
    rng = np.random.default_rng(42)
    n = 24
    a, cc = rng.random(n), rng.random(n)
    ref_b, ref_d = np.full(n, 5.0), np.full(n, 5.0)
    copy.deepcopy(guarded_two_stencils.to_sdfg(simplify=True))(
        a=a.copy(), b=ref_b, cc=cc.copy(), d=ref_d, act=np.array([av], np.int32), N=n
    )

    sdfg = guarded_two_stencils.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    hoist_invariant_guards(
        sdfg, require_full_hoist=False
    )  # the target specialization runs it on the canonical form again
    assert nmaps(sdfg) == 1, f"the two stencils must fuse into one map, got {nmaps(sdfg)}"
    assert ntop_conds(sdfg) == 1, "the guard must survive as a single top-level ConditionalBlock"
    out_b, out_d = np.full(n, 5.0), np.full(n, 5.0)
    sdfg(a=a.copy(), b=out_b, cc=cc.copy(), d=out_d, act=np.array([av], np.int32), N=n)
    assert np.allclose(out_b, ref_b) and np.allclose(out_d, ref_d), f"mismatch act={av}"
    if av > 0:
        exp_b, exp_d = np.full(n, 5.0), np.full(n, 5.0)
        exp_b[1 : n - 1] = a[0 : n - 2] + a[1 : n - 1] + a[2:n]
        exp_d[1 : n - 1] = cc[0 : n - 2] + cc[1 : n - 1] + cc[2:n]
        assert np.allclose(out_b, exp_b) and np.allclose(out_d, exp_d)
    else:
        assert np.allclose(out_b, 5.0) and np.allclose(out_d, 5.0)


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_fill_and_copy_lift_runs_once_after_fusion(target):
    stages = [(label, type(unit)) for label, unit in build_stages(target=target)]
    (lift,) = [i for i, (_, cls) in enumerate(stages) if cls is LiftFillAndCopyMaps]
    expand = next(i for i, (_, cls) in enumerate(stages) if cls is ExpandFillCopy)
    fuse = next(i for i, (label, _) in enumerate(stages) if label == "fuse")
    assert expand < fuse < lift
    assert stages[lift][0] == "finish"


@dace.program
def fill_beside_a_scale(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        b[i] = 0.0
        c[i] = a[i] * 2.0


@dace.program
def fill_then_copy(a: dace.float64[N], b: dace.float64[N, N], c: dace.float64[N]):
    b[:, :] = 0.0
    c[:] = a


# Reproducer: lifting the fill out of the fused map walked the memory twice (13% slower on one thread, ault 944438)
def test_a_fill_fused_with_a_computation_stays_in_its_map():
    sdfg = fill_beside_a_scale.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert nmaps(sdfg) == 1
    assert not any(isinstance(n, nodes.LibraryNode) for n, _ in sdfg.all_nodes_recursive())


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_maps_that_only_move_data_become_library_nodes(target):
    sdfg = fill_then_copy.to_sdfg(simplify=True)
    canonicalize(sdfg, target=target, validate=True)
    lifted = sorted(type(n).__name__ for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode))
    assert (nmaps(sdfg), lifted) == (0, ["CopyLibraryNode", "FillLibraryNode"])


def collect_validating_units(unit: ppl.Pass) -> list[ppl.Pass]:
    found = [unit] if isinstance(unit, (PatternMatchAndApply, FuseScopes)) else []
    members = (
        unit.passes
        if isinstance(unit, ppl.Pipeline)
        else prepared(unit.factory())
        if isinstance(unit, PhaseFixpoint)
        else []
    )
    for member in members:
        found.extend(collect_validating_units(member))
    return found


def test_canonicalize_stage_units_leave_validation_to_the_pipeline():
    units = [found for _, unit in build_stages() for found in collect_validating_units(unit)]
    assert any(isinstance(unit, FuseScopes) for unit in units)
    assert all(not unit.validate and not unit.validate_all for unit in units)


class ChangesFor(ppl.Pass):
    """Reports a change in its first ``runs`` runs."""

    CATEGORY: str = "Testing"

    def __init__(self, runs: int) -> None:
        super().__init__()
        self.runs = runs

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict) -> int | None:
        self.runs -= 1
        return 1 if self.runs >= 0 else None


def test_a_fixpoint_says_that_its_round_limit_cut_it_off():
    settles, goes_on = ChangesFor(2), ChangesFor(5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert PhaseFixpoint("short", lambda: [settles], max_rounds=3).apply_pass(dace.SDFG("s"), {}) == 2
    with pytest.warns(UserWarning, match="long: round limit 3 reached, still changing: ChangesFor"):
        assert PhaseFixpoint("long", lambda: [goes_on], max_rounds=3).apply_pass(dace.SDFG("s"), {}) == 3


def test_symbols_at_another_dtype_ask_for_no_further_round():
    sdfg = dace.SDFG("retyped")
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_array("a", ["n"], dace.float64)
    state = sdfg.add_state()
    _, entry, _ = state.add_mapped_tasklet(
        "one", {"i": "0:n"}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, external_edges=True
    )
    while StructuralCleanup().apply_pass(sdfg, {}):
        pass
    entry.map.range = dace.subsets.Range([(0, dace.symbol("n", dace.int64) - 1, 1)])
    assert EqualizeSymbolDtypes().apply_pass(copy.deepcopy(sdfg), {})
    assert StructuralCleanup().apply_pass(sdfg, {}) is None
    assert {symbol.dtype for symbol in entry.map.range[0][1].free_symbols} == {dace.int32}


def guarded_level_columns() -> dace.SDFG:
    """dace-fortran's shape of ICON velocity tendencies' extra-diffusion level loop: ``for jk: if flag != 0:
    {c = lm[jk] != 0 or lm[jk + 1] != 0; if c: for je: out[jk, je] += 2 * a[jk, je]}``."""
    sdfg = dace.SDFG("guarded_level_columns")
    for name in ("N", "M", "flag", "c"):
        sdfg.add_symbol(name, dace.int32)
    sdfg.add_array("out", ["N", "M"], dace.float64)
    sdfg.add_array("a", ["N", "M"], dace.float64)
    sdfg.add_array("lm", ["N + 1"], dace.int32)
    loop = LoopRegion("levels", "jk < N", "jk", "jk = 0", "jk = jk + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    outer = ConditionalBlock("lextra", sdfg=sdfg)
    loop.add_node(outer, is_start_block=True)
    branch = ControlFlowRegion("lextra_body")
    load = branch.add_state("block_0", is_start_block=True)
    inner = ConditionalBlock("levelmask", sdfg=sdfg)
    branch.add_node(inner)
    branch.add_edge(load, inner, dace.InterstateEdge(assignments={"c": "(lm[jk] != 0) or (lm[jk + 1] != 0)"}))
    body = ControlFlowRegion("levelmask_body")
    state = body.add_state("cols", is_start_block=True)
    inner.add_branch(CodeBlock("c"), body)
    outer.add_branch(CodeBlock("flag != 0"), branch)
    sdfg.reset_cfg_list()
    state.add_mapped_tasklet(
        "col",
        {"je": "0:M"},
        {"x": Memlet("a[jk, je]"), "y": Memlet("out[jk, je]")},
        "z = y + 2 * x",
        {"z": Memlet("out[jk, je]")},
        external_edges=True,
    )
    return sdfg


# Reproducer: a level loop whose column map sat behind a config guard and a compared guard flag stayed a 1-D map over
# the levels with every thread walking all columns (velocity tendencies on A100: 72% of the time in one such kernel)
def test_a_column_map_behind_nested_guards_joins_its_level_map():
    sdfg = guarded_level_columns()
    canonicalize(sdfg, target="gpu", validate=True, validate_all=False)
    maps = [n.map.params for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert len(maps) == 1 and len(maps[0]) == 2, maps
    rng = np.random.default_rng(1)
    a, out = rng.random((7, 5)), rng.random((7, 5))
    lm = rng.integers(0, 2, 8).astype(np.int32)
    ref = out.copy()
    for jk in range(7):
        if lm[jk] or lm[jk + 1]:
            ref[jk] += 2 * a[jk]
    sdfg(out=out, a=a, lm=lm, flag=1, N=7, M=5)
    assert np.allclose(out, ref)


if __name__ == "__main__":
    test_propagate_and_prune_leaves_a_graph_with_nothing_to_fold_and_reports_no_change()
    test_propagate_and_prune_folds_a_constant_bound_symbol_into_the_memlet()
    test_canonicalize_accumulator_reduction()
    test_canonicalize_perfect_loop_nesting()
    test_canonicalize_partially_shared_transient()
    test_canonicalize_conditional_with_else(1)
    test_canonicalize_conditional_with_else(0)
    test_canonicalize_indirect_scatter()
    test_canonicalize_guarded_two_stencils(1)
    test_canonicalize_guarded_two_stencils(0)
    test_fill_and_copy_lift_runs_once_after_fusion("cpu")
    test_fill_and_copy_lift_runs_once_after_fusion("gpu")
    test_a_fill_fused_with_a_computation_stays_in_its_map()
    test_maps_that_only_move_data_become_library_nodes("cpu")
    test_maps_that_only_move_data_become_library_nodes("gpu")
    test_canonicalize_stage_units_leave_validation_to_the_pipeline()
    test_a_fixpoint_says_that_its_round_limit_cut_it_off()
    test_symbols_at_another_dtype_ask_for_no_further_round()
    test_a_column_map_behind_nested_guards_joins_its_level_map()
