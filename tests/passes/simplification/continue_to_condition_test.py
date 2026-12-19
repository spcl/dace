# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np

import dace
from dace import nodes
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ContinueBlock, ControlFlowRegion, LoopRegion
from dace.transformation.pass_pipeline import FixedPointPipeline
from dace.transformation.passes.simplification.continue_to_condition import ContinueToCondition
from tests.cfg_tree import assert_tree_matches_a_reset, spy_on_resets


def test_regular_loop():

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(20):
            if a[i] > 10:
                continue
            a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 0


def test_flipped():

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(20):
            if a[i] <= 10:
                a[i] = a[i] + 1
            else:
                continue

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was not removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1


def test_no_condition():

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(20):
            continue
            a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition", "EmptyLoopElimination"])
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was not removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1


def test_prev_operation():

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(20):
            if a[i] > 10:
                a[i] = a[i] + 10
                continue
            a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was not removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1


def test_succ_operation():

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(20):
            if a[i] > 10:
                continue
                a[i] = a[i] + 10
            a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 0


def test_nested_loop():

    @dace.program
    def tester(a: dace.float64[20, 10]):
        for i in range(20):
            for j in range(10):
                if i > j:
                    continue
                a[i, j] = a[i, j] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 0

    # Check correctness
    a = dace.ndarray([20, 10], dtype=dace.float64)
    a[:] = np.random.rand(20, 10).astype(dace.float64.type)
    a_copy = a.copy()
    sdfg(a=a)

    for i in range(20):
        for j in range(10):
            if i > j:
                assert a[i, j] == a_copy[i, j]
            else:
                assert a[i, j] == a_copy[i, j] + 1


def test_loop_in_nested_sdfg():
    sdfg = dace.SDFG("nested1")
    s11 = sdfg.add_state(is_start_block=True)

    sdfg2 = dace.SDFG("nested2")
    s11.add_node(nodes.NestedSDFG("n2", sdfg2, {}, {}))

    loop = LoopRegion("loop", "i < 64", "i", "i = 0", "i = i + 1")
    sdfg2.add_node(loop)
    cond = ConditionalBlock("cond", sdfg2)
    cfr = ControlFlowRegion("cfr", sdfg2)
    cont = ContinueBlock("cont", sdfg2, cfr)
    cfr.add_node(cont)
    cond.add_branch(CodeBlock("i == 0"), cfr)
    loop.add_node(cond)
    s21 = loop.add_state_after(cond)

    sdfg3 = dace.SDFG("nested3")
    s21.add_node(nodes.NestedSDFG("n3", sdfg3, {}, {}))
    sdfg3.add_state(is_start_block=True)
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 0


def test_multiple_branches():

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(20):
            if a[i] > 10:
                continue
            else:
                a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was not removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1


def test_multiple_branches2():

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(20):
            if a[i] > 10:
                continue
            elif a[i] < 5:
                continue
            elif a[i] < 8:
                a[i] = a[i] + 2
            else:
                a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly two continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 2

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue nodes were not removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 2


def test_nested_conditions():

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(20):
            if a[i] > 10:
                if a[i] < 20:
                    continue
            a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly one continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node was removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1


def test_nested_loops():

    @dace.program
    def tester(a: dace.float64[20, 20]):
        for i in range(20):
            if a[i, 0] > 10:
                continue

            for j in range(20):
                if a[i, j] > 10:
                    if a[i, j] < 20:
                        continue
                a[i, j] = a[i, j] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    # Should have exactly two continue node
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 2

    # Apply the transformation
    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Check that the continue node were removed
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 1


def test_consecutive_continues():
    """Four single-branch continues in a row -- the shape subset_sum's backtracking search has.

    Converting the first one MOVES every block after it into the conditional's branch and removes
    them from the loop region, so a candidate collected before that apply names a region that no
    longer holds it: ``outer_cfg.successors(pg)`` raised ``KeyError: ConditionalBlock`` rather than
    answering, and the whole ``to_sdfg(simplify=True)`` died with it.
    """

    @dace.program
    def tester(a: dace.int64[20], out: dace.int64[1]):
        total = 0
        for i in range(20):
            v = a[i]
            if v == 0:
                continue
            if v == 1:
                continue
            if v == 2:
                continue
            if v == 3:
                continue
            total += v
        out[0] = total

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    sdfg.validate()

    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 4

    ppl = FixedPointPipeline([ContinueToCondition()])
    ppl.apply_pass(sdfg, {})
    sdfg.validate()

    # Converting the first moves the other three into its branch, which ends the loop body, so they convert too.
    cont_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert len(cont_nodes) == 0

    a = np.arange(20, dtype=np.int64) % 7
    out = np.zeros(1, dtype=np.int64)
    sdfg(a=a, out=out)
    assert out[0] == int(a[a > 3].sum())


def test_continue_in_a_branch_that_ends_the_body():
    """The second continue sits in the branch of an if that is the last block of the loop body."""

    @dace.program
    def tester(a: dace.float64[20], b: dace.int64[20]):
        for i in range(20):
            if b[i] < 0:
                continue
            if b[i] == 3:
                continue
            a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    assert len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]) == 2

    FixedPointPipeline([ContinueToCondition()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]

    a = np.random.rand(20)
    b = np.arange(20, dtype=np.int64) % 5 - 1
    expected = a + ((b >= 0) & (b != 3))
    sdfg(a=a, b=b)
    assert np.allclose(a, expected)


def test_nested_loop_keeps_the_cfg_list_of_a_fresh_reset(monkeypatch):
    """The blocks after the ``continue`` are copied into the branch and the originals dropped, in place."""

    @dace.program
    def tester(a: dace.float64[20, 20]):
        for i in range(20):
            for j in range(20):
                if a[i, j] > 10:
                    continue
                a[i, j] = a[i, j] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    resets = spy_on_resets(monkeypatch)
    assert ContinueToCondition().apply_pass(sdfg, {}) is not None
    monkeypatch.undo()
    assert resets == []
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]
    assert_tree_matches_a_reset(sdfg)
    sdfg.validate()


def test_an_elif_chain_of_continues_becomes_one_guard():
    """qe_vexx_k skips a band with ``if b == 0: continue`` / ``elif b > m: continue``: every branch continues, so the
    chain is one ``continue`` under ``b == 0 or b > m``, and the loop has no continue left to block its analysis."""

    @dace.program
    def tester(a: dace.float64[20], b: dace.int64[20]):
        for i in range(20):
            x = int(b[i])
            if x == 0:
                continue
            elif x > 5:
                continue
            a[i] = a[i] + 1

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    assert len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]) == 2
    assert ContinueToCondition().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ContinueBlock)]

    a = np.arange(20, dtype=np.float64)
    b = np.array([0, 1, 6, 3, 0, 9, 2, 5] + [4] * 12, dtype=np.int64)
    expected = a + ((b != 0) & (b <= 5))
    sdfg(a=a, b=b)
    assert np.array_equal(a, expected)


def test_a_skip_of_an_empty_range_leaves_the_loop_unguarded():
    """qe_vexx_k skips a band with ``if jend < jstart: continue`` before ``for j in range(jstart, jend + 1)``. The loop
    runs exactly when the guard holds, so the guard goes; kept, it is copied onto every block of the loop body."""

    @dace.program
    def tester(lo: dace.int64[20], hi: dace.int64[20], v: dace.float64[30], out: dace.float64[20]):
        for i in range(20):
            jstart = int(lo[i])
            jend = int(hi[i])
            if jend < jstart:
                continue
            for j in range(jstart, jend + 1):
                out[i] = out[i] + v[j]

    sdfg = tester.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    assert ContinueToCondition().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    guarded = [
        n
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, ConditionalBlock)
        and any(isinstance(b, LoopRegion) for cond, branch in n.branches for b in branch.nodes())
    ]
    assert not guarded

    rng = np.random.default_rng(3)
    lo = rng.integers(0, 15, 20)
    hi = lo + rng.integers(-3, 10, 20)
    v = rng.random(30)
    out = np.zeros(20)
    expected = np.array([v[a : b + 1].sum() if b >= a else 0.0 for a, b in zip(lo, hi)])
    sdfg(lo=lo, hi=hi, v=v, out=out)
    assert np.allclose(out, expected)


if __name__ == "__main__":
    test_regular_loop()
    test_flipped()
    test_no_condition()
    test_prev_operation()
    test_succ_operation()
    test_nested_loop()
    test_loop_in_nested_sdfg()
    test_multiple_branches()
    test_multiple_branches2()
    test_nested_conditions()
    test_nested_loops()
    test_consecutive_continues()
    test_continue_in_a_branch_that_ends_the_body()
    test_an_elif_chain_of_continues_becomes_one_guard()
    test_a_skip_of_an_empty_range_leaves_the_loop_unguarded()
