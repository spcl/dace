# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The row loop of a level-scheduled sparse triangular solve lifts to a doall on a declared valid level schedule, or
behind the O(nnz) entry guard that checks it (sptrsv_level)."""

import signal

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.config import Config
from dace.sdfg import nodes
from dace.sdfg import tasklet_utils as tutil
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.helpers.isolation import exit_code

N = dace.symbol("N")
NNZ = dace.symbol("NNZ")

SCHEDULE = ("L_indptr", "L_indices", "perm", "level_ptr")


def sptrsv_level(
    L_indptr: dace.int64[N + 1],
    L_indices: dace.int64[NNZ],
    L_data: dace.float64[NNZ],
    b: dace.float64[N],
    level_ptr: dace.int64[N + 1],
    perm: dace.int64[N],
    x: dace.float64[N],
):
    for lvl in range(N):
        for idx in range(level_ptr[lvl], level_ptr[lvl + 1]):
            row = perm[idx]
            s = b[row]
            diag = 0.0
            for k in range(L_indptr[row], L_indptr[row + 1]):
                col = L_indices[k]
                if col < row:
                    s = s - L_data[k] * x[col]
                elif col == row:
                    diag = L_data[k]
            x[row] = s / diag


def inputs(n: int = 40) -> dict[str, np.ndarray]:
    """A random lower-triangular CSR matrix with a unit-dominant diagonal, and its level schedule."""
    rng = np.random.default_rng(7)
    rows = [sorted({int(j) for j in rng.integers(0, i, size=min(i, 3))} | {i}) for i in range(n)]
    indptr = np.cumsum([0] + [len(r) for r in rows]).astype(np.int64)
    indices = np.array([j for r in rows for j in r], dtype=np.int64)
    data = np.where(indices == np.repeat(np.arange(n), np.diff(indptr)), 4.0, rng.random(indices.size))
    level = np.zeros(n, np.int64)
    for i, r in enumerate(rows):
        level[i] = 1 + max((level[j] for j in r if j < i), default=-1)
    perm = np.argsort(level, kind="stable").astype(np.int64)
    level_ptr = np.searchsorted(level[perm], np.arange(n + 1)).astype(np.int64)
    return dict(
        L_indptr=indptr,
        L_indices=indices,
        L_data=data,
        b=rng.random(n),
        level_ptr=level_ptr,
        perm=perm,
        x=np.zeros(n),
    )


def reference(args: dict[str, np.ndarray]) -> np.ndarray:
    n = args["b"].size
    dense = np.zeros((n, n))
    for i in range(n):
        for k in range(args["L_indptr"][i], args["L_indptr"][i + 1]):
            dense[i, args["L_indices"][k]] = args["L_data"][k]
    return np.linalg.solve(dense, args["b"])


def canonical(facts: dict, guards: bool = True) -> dace.SDFG:
    sdfg = dace.program(facts=facts)(sptrsv_level).to_sdfg(simplify=False)
    with dace.config.set_temporary("optimizer", "canonicalization", "guards", value=guards):
        canonicalize(sdfg, target="cpu")
    return sdfg


def level_maps(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and "level-scheduled" in (node.specialization_hint or "")
    ]


def level_guards(sdfg: dace.SDFG) -> set[str]:
    return {
        node.label
        for node, parent in sdfg.all_nodes_recursive()
        if tutil.is_abort_guard(node) and node.label.startswith("check_level")
    }


def solve(sdfg: dace.SDFG, args: dict[str, np.ndarray]) -> np.ndarray:
    finalize_for_target(sdfg, "cpu")
    assert [entry.map.schedule for entry in level_maps(sdfg)] == [dace.ScheduleType.CPU_Multicore]
    sdfg(**args, N=args["b"].size, NNZ=args["L_indices"].size)
    return args["x"]


# Reproducer: level-schedule premise kind (scifix-levels)
def test_a_declared_level_schedule_is_two_facts_on_the_order_and_the_pattern():
    sdfg = dace.program(facts={"level_schedule": [SCHEDULE]})(sptrsv_level).to_sdfg(simplify=False)
    kind = symbolic.DataFactKind.LEVEL_SCHEDULE
    assert [f.segments for f in sdfg.data_assumptions("perm") if f.kind is kind] == ["level_ptr"]
    assert [f.segments for f in sdfg.data_assumptions("L_indices") if f.kind is kind] == ["L_indptr"]
    with pytest.raises(KeyError):
        dace.program(facts={"level_schedule": [("L_indptr", "L_indices", "order", "level_ptr")]})(sptrsv_level).to_sdfg(
            simplify=False
        )


# Reproducer: level-schedule premise kind (scifix-levels)
def test_a_declared_level_schedule_lifts_the_row_loop_without_a_guard():
    sdfg = canonical({"level_schedule": [SCHEDULE]})
    assert len(level_maps(sdfg)) == 1 and "declared" in level_maps(sdfg)[0].specialization_hint
    assert level_guards(sdfg) == set()
    args = inputs()
    assert np.allclose(solve(sdfg, args), reference(args))


# Reproducer: level-schedule premise kind (scifix-levels)
def test_an_undeclared_level_schedule_lifts_behind_its_entry_guard():
    sdfg = canonical({})
    assert len(level_maps(sdfg)) == 1
    assert level_guards(sdfg) == {"check_level_once", "check_level_earlier"}
    args = inputs()
    assert np.allclose(solve(sdfg, args), reference(args))


# Reproducer: level-schedule premise kind (scifix-levels)
def test_the_entry_guard_traps_on_a_row_scheduled_with_its_dependence():
    sdfg = canonical({})
    finalize_for_target(sdfg, "cpu")
    args = inputs()
    # Row perm[1] moves into level 0, beside a row it may depend on: merge the first two levels
    args["level_ptr"][1] = args["level_ptr"][2]
    assert exit_code(sdfg, {**args, "N": args["b"].size, "NNZ": args["L_indices"].size}) == -signal.SIGABRT


# Reproducer: an empty level cost its doall barrier (sptrsv_level CPU 1.5 ms -> 456 ms, GH200 job 5556811)
def test_the_row_doall_runs_only_for_a_nonempty_level():
    sdfg = canonical({"level_schedule": [SCHEDULE]})
    branches = [
        block
        for block in sdfg.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock) and block.label.endswith("_nonempty")
    ]
    assert len(branches) == 1
    inside = [n for n, parent in branches[0].all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert level_maps(sdfg)[0] in inside


# Reproducer: level-schedule premise kind (scifix-levels)
def test_without_guards_or_facts_the_row_loop_stays_sequential():
    assert level_maps(canonical({}, guards=False)) == []
    assert Config.get_bool("optimizer", "canonicalization", "guards")


if __name__ == "__main__":
    test_a_declared_level_schedule_is_two_facts_on_the_order_and_the_pattern()
    test_a_declared_level_schedule_lifts_the_row_loop_without_a_guard()
    test_an_undeclared_level_schedule_lifts_behind_its_entry_guard()
    test_the_entry_guard_traps_on_a_row_scheduled_with_its_dependence()
    test_the_row_doall_runs_only_for_a_nonempty_level()
    test_without_guards_or_facts_the_row_loop_stays_sequential()
