# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``UNIQUE_PAIRS`` premise makes a COO scatter ``dense[rows[k], cols[k]]`` collision-free, so the loop maps with no
runtime check; without it, the joint-key check versions the loop."""

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace import symbolic
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization.contracts import guarded_scatter
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

M = dace.symbol("M")
N = dace.symbol("N")
NNZ = dace.symbol("NNZ")


def loop_variables(sdfg: dace.SDFG) -> set[str]:
    return {
        r.loop_variable
        for sd in sdfg.all_sdfgs_recursive()
        for r in sd.all_control_flow_regions()
        if isinstance(r, LoopRegion)
    }


@dace.program
def coo_to_dense(rows: dace.int64[NNZ], cols: dace.int64[NNZ], vals: dace.float64[NNZ], dense: dace.float64[M, N]):
    for k in range(NNZ):
        dense[rows[k], cols[k]] = vals[k]


@dace.program
def coo_add_to_dense(rows: dace.int64[NNZ], cols: dace.int64[NNZ], vals: dace.float64[NNZ], dense: dace.float64[M, N]):
    for k in range(NNZ):
        dense[rows[k], cols[k]] = dense[rows[k], cols[k]] + vals[k]


L = dace.symbol("L")


@dace.program
def nested_scatter_add(idx: dace.int64[NNZ], vals: dace.float64[L, NNZ], hist: dace.float64[L, N]):
    for j in range(L):
        for k in range(NNZ):
            hist[j, idx[k]] = hist[j, idx[k]] + vals[j, k]


E = dace.symbol("E")


@dace.program
def edge_laplacian(src: dace.int64[E], dst: dace.int64[E], w: dace.float64[E], x: dace.float64[N], lx: dace.float64[N]):
    flux = np.empty_like(w)
    for e in range(E):
        flux[e] = w[e] * (x[src[e]] - x[dst[e]])
    for e in range(E):
        lx[src[e]] = lx[src[e]] + flux[e]
    back = -flux
    for e in range(E):
        lx[dst[e]] = lx[dst[e]] + back[e]


def unique_pairs(partner: str) -> symbolic.Premise:
    return symbolic.Premise(symbolic.FactKind.DISTINCT, group=symbolic.DistinctGroup.COLOR, segments=partner)


def test_unique_pairs_map_a_coo_scatter():
    """No (row, col) pair repeats, so two iterations never store into one element of ``dense``, though ``rows`` and
    ``cols`` each repeat values: the loop maps without the joint-key guard."""
    sdfg = coo_to_dense.to_sdfg(simplify=True)
    sdfg.add_premise("rows", P.UNIQUE_PAIRS(second="cols"))
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "k" not in loop_variables(sdfg)
    notes = [n.specialization_hint for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert any("rows injective within each color of cols (declared)" in (n or "") for n in notes)
    rows = np.array([0, 0, 1, 2, 2, 1], dtype=np.int64)
    cols = np.array([1, 2, 0, 0, 3, 3], dtype=np.int64)
    vals = np.arange(6, dtype=np.float64) + 1
    dense = np.zeros((3, 4))
    sdfg(rows=rows, cols=cols, vals=vals, dense=dense, M=3, N=4, NNZ=6)
    ref = np.zeros((3, 4))
    ref[rows, cols] = vals
    assert np.array_equal(dense, ref)


def test_a_coo_update_mapped_on_unique_pairs_stays_a_plain_update():
    """Reproducer: SciPy's ``coo_todense`` adds ``vals[k]`` into ``dense[rows[k], cols[k]]``. The pair fact maps the
    loop with a plain read-modify-write, and the accumulator pass then made it a WCR sum anyway (the index is no affine
    function of ``k``), which the CPU lowered to range-private accumulators. The pair fact proves ``dense``
    conflict-free, so the update stays a plain store."""
    sdfg = coo_add_to_dense.to_sdfg(simplify=True)
    sdfg.add_premise("rows", P.UNIQUE_PAIRS(second="cols"))
    canonicalize(sdfg, target="cpu")
    wcr = [e.data.data for sd in sdfg.all_sdfgs_recursive() for st in sd.states() for e in st.edges() if e.data.wcr]
    assert wcr == []
    rows = np.array([0, 0, 1, 2, 2, 1], dtype=np.int64)
    cols = np.array([1, 2, 0, 0, 3, 3], dtype=np.int64)
    vals = np.arange(6, dtype=np.float64) + 1
    dense = np.ones((3, 4))
    sdfg(rows=rows, cols=cols, vals=vals, dense=dense, M=3, N=4, NNZ=6)
    ref = np.ones((3, 4))
    ref[rows, cols] += vals
    assert np.array_equal(dense, ref)


def scope_has_wcr(state: dace.SDFGState, entry: dace.nodes.MapEntry) -> bool:
    scope = state.scope_subgraph(entry)
    nested = [n.sdfg for n in scope.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    inner = [e for sd in nested for sub in sd.all_sdfgs_recursive() for st in sub.states() for e in st.edges()]
    return any(e.data.wcr for e in scope.edges() + inner)


def versioned_bodies(sdfg: dace.SDFG) -> tuple[int, int]:
    """The conditionals and conflict checks of ``sdfg``."""
    from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck

    conditionals = sum(isinstance(r, ConditionalBlock) for r in sdfg.all_control_flow_regions(recursive=True))
    checks = sum(isinstance(n, ScatterConflictCheck) for n, parent in sdfg.all_nodes_recursive())
    return conditionals, checks


REPEATED_PAIRS = (([0, 0, 1, 2, 2, 1], [1, 2, 0, 0, 3, 3]), ([0, 0, 1, 2, 0, 1], [1, 2, 0, 0, 1, 0]))


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_a_coo_update_without_the_pair_fact_is_one_wcr_map(target: str):
    """A reduction update is right for every input as one WCR map, so no key is checked and nothing is versioned."""
    sdfg = coo_add_to_dense.to_sdfg(simplify=True)
    canonicalize(sdfg, target=target)
    assert versioned_bodies(sdfg) == (0, 0) and not loop_variables(sdfg)
    wcr = {e.data.data for sd in sdfg.all_sdfgs_recursive() for st in sd.states() for e in st.edges() if e.data.wcr}
    assert "dense" in wcr
    if target == "gpu":
        return
    vals = np.arange(6, dtype=np.float64) + 1
    for rows, cols in REPEATED_PAIRS:
        dense = np.ones((3, 4))
        sdfg(rows=np.array(rows), cols=np.array(cols), vals=vals, dense=dense, M=3, N=4, NNZ=6)
        ref = np.ones((3, 4))
        np.add.at(ref, (np.array(rows), np.array(cols)), vals)
        assert np.array_equal(dense, ref)


def test_a_coo_store_without_the_pair_fact_is_versioned_on_its_joint_key():
    """A plain store needs distinct (row, col) keys to map: distinct keys take the map, a repeated one the loop."""
    sdfg = coo_to_dense.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert versioned_bodies(sdfg) == (1, 1)
    vals = np.arange(6, dtype=np.float64) + 1
    for rows, cols in REPEATED_PAIRS:
        dense = np.ones((3, 4))
        sdfg(rows=np.array(rows), cols=np.array(cols), vals=vals, dense=dense, M=3, N=4, NNZ=6)
        ref = np.ones((3, 4))
        for row, col, val in zip(rows, cols, vals):
            ref[row, col] = val
        assert np.array_equal(dense, ref)


@dace.program
def edge_store(src: dace.int64[E], dst: dace.int64[E], w: dace.float64[E], x: dace.float64[N], lx: dace.float64[N]):
    flux = np.empty_like(w)
    for e in range(E):
        flux[e] = w[e] * (x[src[e]] - x[dst[e]])
    for e in range(E):
        lx[src[e]] = flux[e]
    back = -flux
    for e in range(E):
        lx[dst[e]] = back[e]


def test_the_edge_laplacian_update_is_two_wcr_maps_without_a_check():
    sdfg = edge_laplacian.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert versioned_bodies(sdfg) == (0, 0) and not loop_variables(sdfg)
    rng = np.random.default_rng(0)
    src, dst = rng.integers(0, 8, 40), rng.integers(0, 8, 40)
    w, x, lx = rng.uniform(0.5, 1.5, 40), rng.uniform(0, 1, 8), np.zeros(8)
    sdfg(src=src, dst=dst, w=w, x=x, lx=lx, E=40, N=8)
    ref = np.zeros(8)
    np.add.at(ref, src, w * (x[src] - x[dst]))
    np.add.at(ref, dst, -w * (x[src] - x[dst]))
    assert np.allclose(lx, ref)


def test_a_checked_scatter_shares_one_conditional_with_its_producers():
    """Reproducer: edge_laplacian without facts ran 9% behind the unversioned form (Daint 5560465). Hoisting split
    each dispatch in two conditionals, the fallback with the producers and the checked map alone under the opposite
    guard, so the fallback kept storing ``-flux`` for a checked map it never runs. One conditional now holds both, and
    the fallback stores no ``back``. The scatters here are plain stores, which need the check."""
    from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck

    sdfg = edge_store.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    checks = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck)]
    fallbacks = [
        body
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, ConditionalBlock)
        for condition, body in block.branches
        if condition is not None and "> 0" in condition.as_string
    ]
    states = [
        st for body in fallbacks for st in body.all_control_flow_blocks(recursive=True) if isinstance(st, SDFGState)
    ]
    stored = {n.data for st in states for n in st.data_nodes() if st.in_degree(n)}
    assert len(checks) == 2 and len(fallbacks) == 2 and "back" not in stored, (len(checks), len(fallbacks), stored)
    rng = np.random.default_rng(0)
    for src, dst in (
        (np.array([0, 1, 2, 3], dtype=np.int64), np.array([4, 5, 6, 7], dtype=np.int64)),
        (rng.integers(0, 8, 40), rng.integers(0, 8, 40)),
    ):
        w = rng.uniform(0.5, 1.5, len(src))
        x = rng.uniform(0, 1, 8)
        lx = np.zeros(8)
        sdfg(src=src, dst=dst, w=w, x=x, lx=lx, E=len(src), N=8)
        ref = np.zeros(8)
        flux = w * (x[src] - x[dst])
        for index, values in ((src, flux), (dst, -flux)):
            for i, value in zip(index, values):
                ref[i] = value
        assert np.allclose(lx, ref)


def test_a_scatter_update_inside_another_loop_stays_one_reduction():
    """Reproducer: versioned inside the ``j`` loop, the update paid one conflict check per ``j`` (icon_scatter on the
    GPU: a host check per launch, 6400x slower), while unchecked it is a reduction anyway. Only an update whose check
    runs once per call is versioned."""
    from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck

    sdfg = nested_scatter_add.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert not [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck)]
    idx = np.array([0, 2, 0, 1], dtype=np.int64)
    vals = np.arange(8, dtype=np.float64).reshape(2, 4).copy()
    hist = np.zeros((2, 3))
    sdfg(idx=idx, vals=vals, hist=hist, L=2, N=3, NNZ=4)
    ref = np.zeros((2, 3))
    for j in range(2):
        np.add.at(ref[j], idx, vals[j])
    assert np.array_equal(hist, ref)


def test_declared_unique_pairs_need_no_joint_key_guard():
    """The guarded counterpart of the fact is the joint-key check (``scatter_joint_index_guard_test``); with the fact
    declared the loop is parallel as it stands, so the guarding pass keys nothing."""

    def keyed(declared: bool) -> bool:
        sdfg = coo_to_dense.to_sdfg(simplify=True)
        if declared:
            sdfg.add_premise("rows", P.UNIQUE_PAIRS(second="cols"))
        guarded_scatter.ScatterToGuardedMaps(emit_unparallelized_else_branch=True).apply_pass(sdfg, {})
        return any(name.startswith("_scatter_joint_key") for sd in sdfg.all_sdfgs_recursive() for name in sd.arrays)

    assert keyed(declared=False) and not keyed(declared=True)


def test_a_coo_scatter_without_the_pair_fact_stays_sequential():
    sdfg = coo_to_dense.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "k" in loop_variables(sdfg)


def test_a_pair_fact_with_another_partner_keeps_the_scatter_sequential():
    """The pair fact names its partner: stated of ``(rows, vals)`` it says nothing of ``(rows, cols)``."""
    sdfg = coo_to_dense.to_sdfg(simplify=True)
    sdfg.add_premise("rows", P.UNIQUE_PAIRS(second="vals"))
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "k" in loop_variables(sdfg)


def test_a_pair_fact_must_name_an_existing_partner():
    sdfg = coo_to_dense.to_sdfg(simplify=True)
    with pytest.raises(symbolic.InconsistentAssumptionsError):
        sdfg.add_premise("rows", P.UNIQUE_PAIRS(second="missing"))


def test_the_pair_fact_survives_serialization():
    sdfg = coo_to_dense.to_sdfg(simplify=True)
    sdfg.add_premise("rows", P.UNIQUE_PAIRS(second="cols"))
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert list(loaded.premises("rows")) == [unique_pairs("cols")]


if __name__ == "__main__":
    test_unique_pairs_map_a_coo_scatter()
    test_a_coo_update_mapped_on_unique_pairs_stays_a_plain_update()
    test_a_coo_update_without_the_pair_fact_is_one_wcr_map("cpu")
    test_a_coo_update_without_the_pair_fact_is_one_wcr_map("gpu")
    test_a_coo_store_without_the_pair_fact_is_versioned_on_its_joint_key()
    test_the_edge_laplacian_update_is_two_wcr_maps_without_a_check()
    test_a_checked_scatter_shares_one_conditional_with_its_producers()
    test_a_scatter_update_inside_another_loop_stays_one_reduction()
    test_declared_unique_pairs_need_no_joint_key_guard()
    test_a_coo_scatter_without_the_pair_fact_stays_sequential()
    test_a_pair_fact_with_another_partner_keeps_the_scatter_sequential()
    test_a_pair_fact_must_name_an_existing_partner()
    test_the_pair_fact_survives_serialization()
