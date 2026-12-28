# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The row loop of a level-scheduled sparse triangular solve is versioned: a doall when the levels hold enough rows
and the schedule is valid (declared, or checked once at run time), else the sequential loop (sptrsv_level)."""

import copy

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.parallelization.contracts.versioning import ROWS_PER_LEVEL
from tests.helpers.isolation import exit_code

N = dace.symbol("N")
NNZ = dace.symbol("NNZ")
L = dace.symbol("L")
P_ = dace.symbol("P")

SCHEDULE = P.LEVEL_SCHEDULE(levels="level_ptr", indptr="L_indptr", indices="L_indices")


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


def inputs(n: int = 40, width: int = 0) -> dict[str, np.ndarray]:
    """A random lower-triangular CSR matrix with a dominant diagonal, and its level schedule. With ``width``, row ``i``
    depends on rows of block ``i // width - 1`` only, so every level holds ``width`` rows."""
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        low, high = (0, i) if not width else (max(0, (i // width - 1) * width), (i // width) * width)
        rows.append(sorted({int(j) for j in rng.integers(low, high, size=min(high - low, 3))} | {i}))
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


def canonical(premises: dict) -> dace.SDFG:
    sdfg = dace.program(premises=premises)(sptrsv_level).to_sdfg(simplify=False)
    canonicalize(sdfg, target="cpu")
    return sdfg


def level_maps(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and "level-scheduled" in (node.specialization_hint or "")
    ]


def checks(sdfg: dace.SDFG) -> set[str]:
    """The tasklets of the run-time checks the row doall is versioned on."""
    return {
        node.label
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.Tasklet) and node.label.startswith("lvl_")
    }


def versions(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    return [
        block
        for block in sdfg.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock) and block.label.endswith("_specialize")
    ]


def solve(sdfg: dace.SDFG, args: dict[str, np.ndarray]) -> np.ndarray:
    finalize_for_target(sdfg, "cpu")
    assert [entry.map.schedule for entry in level_maps(sdfg)] == [dace.ScheduleType.CPU_Multicore]
    sdfg(**args, N=args["b"].size, NNZ=args["L_indices"].size)
    return args["x"]


# Reproducer: level-schedule premise kind (scifix-levels)
def test_a_declared_level_schedule_is_two_facts_on_the_order_and_the_pattern():
    sdfg = dace.program(premises={"perm": [SCHEDULE]})(sptrsv_level).to_sdfg(simplify=False)
    kind = symbolic.FactKind.LEVEL_SCHEDULE
    assert [f.segments for f in sdfg.premises("perm") if f.kind is kind] == ["level_ptr"]
    assert [f.segments for f in sdfg.premises("L_indices") if f.kind is kind] == ["L_indptr"]
    with pytest.raises(KeyError):
        dace.program(premises={"order": [SCHEDULE]})(sptrsv_level).to_sdfg(simplify=False)


# Reproducer: level-schedule premise kind (scifix-levels)
def test_a_declared_level_schedule_versions_the_row_loop_on_the_cutoff_alone():
    sdfg = canonical({"perm": [SCHEDULE]})
    assert len(level_maps(sdfg)) == 1 and "declared" in level_maps(sdfg)[0].specialization_hint
    assert checks(sdfg) == {"lvl_zero", "lvl_occupied"}
    for args in (inputs(), inputs(1200, width=600)):
        assert np.allclose(solve(copy.deepcopy(sdfg), args), reference(args))


# Reproducer: level-schedule premise kind (scifix-levels)
def test_an_undeclared_level_schedule_is_checked_once_before_the_level_loop():
    sdfg = canonical({})
    assert len(level_maps(sdfg)) == 1
    assert checks(sdfg) == {
        "lvl_zero",
        "lvl_occupied",
        "lvl_falls",
        "lvl_clear",
        "lvl_spread",
        "lvl_once",
        "lvl_earlier",
    }
    args = inputs(1200, width=600)
    assert np.allclose(solve(sdfg, args), reference(args))


# Reproducer: Guarded means versioned (coordinator 12-07): a failed check runs the sequential loop, no abort
def test_an_invalid_schedule_runs_the_sequential_arm_and_matches_it():
    sdfg = canonical({})
    finalize_for_target(sdfg, "cpu")
    args = inputs(1200, width=600)
    # Merge the two levels: rows of level 1 now share a level with the rows they read. The levels still hold enough
    # rows for the doall, so only the validity check sends the run to the sequential arm, which solves in perm order.
    args["level_ptr"][1] = args["level_ptr"][2]
    run = {**args, "N": args["b"].size, "NNZ": args["L_indices"].size}
    assert exit_code(sdfg, run, [(args["x"], reference(args))]) == 0


def sequential_arm_taken(args: dict[str, np.ndarray]) -> bool:
    """Whether the canonical solve without facts runs its sequential arm on ``args``: the test marks that arm with a
    store to an extra output ``taken``."""
    sdfg = canonical({})
    [version] = versions(sdfg)
    fallback = version.branches[1][1]
    sdfg.add_array("taken", [1], dace.int64)
    mark = fallback.add_state_before(fallback.start_block, "mark_sequential_arm")
    tasklet = mark.add_tasklet("mark", {}, {"__out"}, "__out = 1")
    mark.add_edge(tasklet, "__out", mark.add_write("taken"), None, dace.Memlet("taken[0]"))
    taken = np.zeros(1, np.int64)
    solve(sdfg, {**args, "taken": taken})
    return bool(taken[0])


# Reproducer: the validity check rejects a row scheduled in two levels (coordinator 12-07)
def test_a_row_in_two_levels_sends_the_run_to_the_sequential_arm():
    args = inputs(1200, width=600)
    assert not sequential_arm_taken(copy.deepcopy(args))
    # A level-0 row no level-1 row reads also takes the first level-1 position: only the row's two levels are wrong
    first, second = args["level_ptr"][1], args["level_ptr"][2]
    read = {
        int(j)
        for r in args["perm"][first:second]
        for j in args["L_indices"][args["L_indptr"][r] : args["L_indptr"][r + 1]]
    }
    unread = next(int(r) for r in args["perm"][:first] if int(r) not in read)
    args["perm"][first] = unread
    assert sequential_arm_taken(args)


def accumulating_solve(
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
            s = x[row] + b[row]
            for k in range(L_indptr[row], L_indptr[row + 1]):
                col = L_indices[k]
                if col < row:
                    s = s - L_data[k] * x[col]
            x[row] = s


def listed_twice_solve(
    L_indptr: dace.int64[N + 1],
    L_indices: dace.int64[NNZ],
    L_data: dace.float64[NNZ],
    b: dace.float64[N],
    level_ptr: dace.int64[L + 1],
    perm: dace.int64[P_],
    x: dace.float64[N],
):
    for lvl in range(L):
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


# Reproducer (never remove): the check sized its per-position array by the rows, so an order array listing more
# positions than rows wrote past it and crashed a valid program (review versioning-scatter-4)
def test_an_order_listing_two_sweeps_is_checked_within_bounds():
    sdfg = dace.program(listed_twice_solve).to_sdfg(simplify=False)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    args = inputs(40000, width=1000)
    n, level_ptr = args["b"].size, args["level_ptr"]
    levels = int(np.argmax(level_ptr == n))
    args["level_ptr"] = np.concatenate([level_ptr[: levels + 1], level_ptr[1 : levels + 1] + n])
    args["perm"] = np.concatenate([args["perm"], args["perm"]])
    expected = args["x"].copy()
    for row in args["perm"]:
        entries = slice(args["L_indptr"][row], args["L_indptr"][row + 1])
        columns, values = args["L_indices"][entries], args["L_data"][entries]
        below = columns < row
        expected[row] = (args["b"][row] - values[below] @ expected[columns[below]]) / values[columns == row][0]
    run = {**args, "N": n, "NNZ": args["L_indices"].size, "L": 2 * levels, "P": 2 * n}
    assert exit_code(sdfg, run, [(args["x"], expected)]) == 0


# Reproducer (never remove): a row listed twice in one level passed the check, and a body that reads its own element
# lost updates in the doall (review versioning-scatter-5)
def test_a_row_listed_twice_in_one_level_runs_in_order():
    n = 1200
    args = inputs(n, width=600)
    args["L_indptr"] = np.arange(n + 1, dtype=np.int64)
    args["L_indices"] = np.arange(n, dtype=np.int64)
    args["L_data"] = np.ones(n)
    args["b"] = np.ones(n)
    args["x"] = np.zeros(n)
    args["perm"] = np.concatenate([np.arange(n // 2), np.arange(n // 2)]).astype(np.int64)
    args["level_ptr"] = np.minimum(np.arange(n + 1), 1) * n
    program = dace.program(accumulating_solve)
    sdfg = program.to_sdfg(simplify=False)
    canonicalize(sdfg, target="cpu")
    [version] = versions(sdfg)
    fallback = version.branches[1][1]
    sdfg.add_array("taken", [1], dace.int64)
    mark = fallback.add_state_before(fallback.start_block, "mark_sequential_arm")
    tasklet = mark.add_tasklet("mark", {}, {"__out"}, "__out = 1")
    mark.add_edge(tasklet, "__out", mark.add_write("taken"), None, dace.Memlet("taken[0]"))
    taken = np.zeros(1, np.int64)
    finalize_for_target(sdfg, "cpu")
    sdfg(**args, taken=taken, N=n, NNZ=n)
    assert taken[0] == 1
    assert np.array_equal(args["x"][: n // 2], np.full(n // 2, 2.0))


# Reproducer: CPU cut-off (sptrsv_level at S: 85 rows a level, doall 0.13x on GH200, job 5556953)
def test_the_doall_runs_only_when_the_levels_average_the_cutoff_rows():
    sdfg = canonical({"perm": [SCHEDULE]})
    [version] = versions(sdfg)
    condition = version.branches[0][0].as_string
    assert f"{ROWS_PER_LEVEL} * __lvl_nonempty" in condition
    assert level_maps(sdfg)[0] in [n for n, parent in version.branches[0][1].all_nodes_recursive()]
    fallback = [n for n, parent in version.branches[1][1].all_nodes_recursive()]
    assert version.branches[1][0] is None and not set(level_maps(sdfg)) & set(fallback)
    assert any(isinstance(n, LoopRegion) and n.pinned_by for n in version.branches[1][1].all_control_flow_regions())


# Reproducer: the O(nnz) check ran before the O(levels) cut-off rejected the doall (nofacts S 0.54x CPU, GH200 5558348)
def test_the_validity_check_runs_only_when_the_cutoff_admits_the_doall():
    sdfg = canonical({})
    [valid] = [
        b
        for b in sdfg.all_control_flow_blocks()
        if isinstance(b, ConditionalBlock) and b.label.endswith("lvl_check_valid")
    ]
    [(condition, body)] = valid.branches
    assert f"{ROWS_PER_LEVEL} * __lvl_nonempty" in condition.as_string and "__lvl_bad" not in condition.as_string
    inside = {n.label for n, parent in body.all_nodes_recursive() if isinstance(n, nodes.Tasklet)}
    assert inside == {"lvl_clear", "lvl_spread", "lvl_once", "lvl_earlier"}
    # The cut-off count runs right before the branch, outside it
    [edge] = valid.parent_graph.in_edges(valid)
    before = {n.label for n, parent in edge.src.all_nodes_recursive() if isinstance(n, nodes.Tasklet)}
    assert "lvl_occupied" in before


# Reproducer: an empty level cost its doall barrier (sptrsv_level CPU 1.5 ms -> 456 ms, GH200 job 5556811)
def test_the_row_doall_runs_only_for_a_nonempty_level():
    sdfg = canonical({"perm": [SCHEDULE]})
    branches = [
        block
        for block in sdfg.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock) and block.label.endswith("_nonempty")
    ]
    assert len(branches) == 1
    inside = [n for n, parent in branches[0].all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert level_maps(sdfg)[0] in inside


if __name__ == "__main__":
    test_a_declared_level_schedule_is_two_facts_on_the_order_and_the_pattern()
    test_a_declared_level_schedule_versions_the_row_loop_on_the_cutoff_alone()
    test_an_undeclared_level_schedule_is_checked_once_before_the_level_loop()
    test_an_invalid_schedule_runs_the_sequential_arm_and_matches_it()
    test_a_row_in_two_levels_sends_the_run_to_the_sequential_arm()
    test_an_order_listing_two_sweeps_is_checked_within_bounds()
    test_a_row_listed_twice_in_one_level_runs_in_order()
    test_the_doall_runs_only_when_the_levels_average_the_cutoff_rows()
    test_the_validity_check_runs_only_when_the_cutoff_admits_the_doall()
    test_the_row_doall_runs_only_for_a_nonempty_level()
