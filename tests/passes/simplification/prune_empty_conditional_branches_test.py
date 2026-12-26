# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import copy
import itertools

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.simplification.prune_empty_conditional_branches import PruneEmptyConditionalBranches
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


def test_prune_empty_else():
    N = dace.symbol("N")

    @dace.program
    def prune_empty_else(A: dace.int32[N]):
        A[:] = 0
        if N == 32:
            for i in range(N):
                A[i] = 1
        else:
            A[:] = 0

    sdfg = prune_empty_else.to_sdfg(simplify=False)

    conditional: ConditionalBlock = None
    for n in sdfg.nodes():
        if isinstance(n, ConditionalBlock):
            conditional = n
            break

    assert len(conditional.branches) == 2

    conditional._branches[-1][0] = None
    else_branch = conditional._branches[-1][1]
    else_branch.remove_nodes_from(else_branch.nodes())
    else_branch.add_state("empty")

    res = PruneEmptyConditionalBranches().apply_pass(sdfg, {})

    assert res[conditional.cfg_id] == 1
    assert len(conditional.branches) == 1
    assert_cfg_list_matches_reset(sdfg)

    N1 = 32
    N2 = 31
    A1 = np.zeros((N1,), dtype=np.int32)
    A2 = np.zeros((N2,), dtype=np.int32)
    verif1 = np.full((N1,), 1, dtype=np.int32)
    verif2 = np.zeros((N2,), dtype=np.int32)

    sdfg(A1, N=N1)
    sdfg(A2, N=N2)

    assert np.allclose(A1, verif1)
    assert np.allclose(A2, verif2)


def test_prune_empty_if_with_else():
    N = dace.symbol("N")

    @dace.program
    def prune_empty_if_with_else(A: dace.int32[N]):
        A[:] = 0
        if N == 32:
            for i in range(N):
                A[i] = 2
        else:
            A[:] = 1

    sdfg = prune_empty_if_with_else.to_sdfg(simplify=False)

    conditional: ConditionalBlock = None
    for n in sdfg.nodes():
        if isinstance(n, ConditionalBlock):
            conditional = n
            break

    assert len(conditional.branches) == 2

    conditional._branches[-1][0] = None
    if_branch = conditional._branches[0][1]
    if_branch.remove_nodes_from(if_branch.nodes())
    if_branch.add_state("empty")

    res = PruneEmptyConditionalBranches().apply_pass(sdfg, {})

    assert res[conditional.cfg_id] == 1
    assert len(conditional.branches) == 1
    assert conditional.branches[0][0] is not None

    N1 = 32
    N2 = 31
    A1 = np.zeros((N1,), dtype=np.int32)
    A2 = np.zeros((N2,), dtype=np.int32)
    verif1 = np.zeros((N1,), dtype=np.int32)
    verif2 = np.full((N2,), 1, dtype=np.int32)

    sdfg(A1, N=N1)
    sdfg(A2, N=N2)

    assert np.allclose(A1, verif1)
    assert np.allclose(A2, verif2)


def taken(conditional: ConditionalBlock, i: int) -> str | None:
    """The label of the branch with contents that runs for ``i``."""
    for condition, branch in conditional.branches:
        if condition is None or eval(condition.as_string, {"i": i}):
            return None if all(state.is_empty() for state in branch.nodes()) else branch.label
    return None


# Reproducer: ``if i > 0: pass`` ahead of ``elif i > -5`` left ``if i > -5``, which then ran for i = 3 as well
@pytest.mark.parametrize("has_else", [False, True])
@pytest.mark.parametrize("filled", list(itertools.product([False, True], repeat=3)))
def test_the_branches_behind_an_empty_one_run_only_where_its_condition_fails(filled, has_else):
    sdfg = dace.SDFG("prune_chain")
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_array("a", [1], dace.float64)
    conditional = ConditionalBlock("chain")
    sdfg.add_node(conditional, is_start_block=True)
    for index, (condition, contents) in enumerate(zip(["i > 0", "i > -5", None if has_else else "i > -9"], filled)):
        branch = ControlFlowRegion(f"branch_{index}", sdfg=sdfg)
        conditional.add_branch(None if condition is None else CodeBlock(condition), branch)
        state = branch.add_state(is_start_block=True)
        if contents:
            store = state.add_tasklet("store", {}, {"o"}, f"o = {index}")
            state.add_edge(store, "o", state.add_write("a"), None, dace.Memlet("a[0]"))
    values = (-20, -7, -2, 3)
    expected = [taken(conditional, i) for i in values]

    PruneEmptyConditionalBranches().apply_pass(sdfg, {})

    assert [taken(conditional, i) for i in values] == expected
    # An empty branch stays only ahead of two others
    empty = [index for index, (unused, b) in enumerate(conditional.branches) if all(s.is_empty() for s in b.nodes())]
    assert empty == ([0] if filled == (False, True, True) else [])
    sdfg.validate()


if __name__ == "__main__":
    test_prune_empty_else()
    test_prune_empty_if_with_else()
