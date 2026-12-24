# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An index guard only blocks if-conversion when the arms actually NEED it for their range.

If-conversion makes both arms' accesses unconditional, so it is unsound when the guard is what was
keeping them in bounds -- ``if i < N - 1: s += a[i + 1] * a[i + 1]`` would let lane ``i = N-1`` read
``a[N]``. But a guard that merely SELECTS a value is a different thing: TSVC s276's
``if i + 1 < N/2: a[i] = b[i] + c[i]*d[i] else: a[i] = b[i] + e[i]*d[i]`` indexes ``[i]`` in both
arms, in range for every ``i`` the map runs, so evaluating both and blending is exact.

Refusing on "the condition mentions the iteration symbol" conflates the two and leaves the second
kind scalar. :func:`arm_accesses_are_in_range_unguarded` separates them by proving the arms in
range over the FULL (unguarded) iteration range, so s276 lowers to a per-lane ``TileITE`` blend.
"""

import copy

import pytest

import dace
import tests.corpus.parallelism as mp
from dace.sdfg.state import ConditionalBlock
from dace.symbolic import provably_nonnegative
from dace.transformation.passes import contract_facts
from dace.transformation.passes.vectorization.same_write_set_if_else_to_ite_cfg import (
    arm_accesses_are_in_range_unguarded,
    condition_guards_iteration_symbol,
)

N = dace.symbol("N")
#: A shape symbol is positive.
SHAPE_FACTS = contract_facts.contract_facts(positive={"N"})


def test_nonnegativity_uses_the_positive_symbol_assumption():
    """A shape symbol is a positive integer, so the top index of an ``N``-long array is in range --
    but ``N - 2`` stays indeterminate, so the proof still fails closed."""
    assert provably_nonnegative(dace.symbolic.pystr_to_symbolic("N - 1"), SHAPE_FACTS) is True
    assert provably_nonnegative(dace.symbolic.pystr_to_symbolic("0"), SHAPE_FACTS) is True
    assert provably_nonnegative(dace.symbolic.pystr_to_symbolic("-1"), SHAPE_FACTS) is False
    assert provably_nonnegative(dace.symbolic.pystr_to_symbolic("N - 2"), SHAPE_FACTS) is False


def _guarded_map(then_index: str, else_index: str):
    """``for i: if i + 1 < N: a[i] = b[<then_index>] else: a[i] = b[<else_index>]``."""
    sdfg = dace.SDFG("guarded_guarded_map")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)

    inner = dace.SDFG("body_guarded_map")
    inner.add_symbol("i", dace.int64)
    inner.add_array("a", [N], dace.float64)
    inner.add_array("b", [N], dace.float64)
    cond = ConditionalBlock("guard", sdfg=inner)
    inner.add_node(cond, is_start_block=True)
    for label, index in (("then", then_index), ("else", else_index)):
        from dace.sdfg.state import ControlFlowRegion

        branch = ControlFlowRegion(label, sdfg=inner)
        cond.add_branch(dace.properties.CodeBlock("i + 1 < N") if label == "then" else None, branch)
        st = branch.add_state(f"{label}_body", is_start_block=True)
        t = st.add_tasklet(f"{label}_t", {"v"}, {"o"}, "o = v * 2")
        st.add_edge(st.add_access("b"), None, t, "v", dace.Memlet(f"b[{index}]"))
        st.add_edge(t, "o", st.add_access("a"), None, dace.Memlet("a[i]"))

    state = sdfg.add_state("main", is_start_block=True)
    me, mx = state.add_map("m", dict(i="0:N"))
    ns = state.add_nested_sdfg(inner, {"b"}, {"a"}, symbol_mapping={"i": "i", "N": "N"})
    state.add_memlet_path(state.add_access("b"), me, ns, dst_conn="b", memlet=dace.Memlet("b[0:N]"))
    state.add_memlet_path(ns, mx, state.add_access("a"), src_conn="a", memlet=dace.Memlet("a[0:N]"))
    return cond


def _data_dependent_guard_map(read_index: str):
    """``for i: if c[i] < 0: out[i] = a[<read_index>] * 2`` -- the guard never mentions the
    iteration symbol, but it can still be the only thing keeping the arm's load in range."""
    from dace.sdfg.state import ControlFlowRegion

    sdfg = dace.SDFG("data_dependent_guarded_map")
    for name in ("c", "a", "out"):
        sdfg.add_array(name, [N], dace.float64)

    inner = dace.SDFG("body_data_dependent_guard")
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("N", dace.int64)
    for name in ("c", "a", "out"):
        inner.add_array(name, [N], dace.float64)
    cond = ConditionalBlock("guard", sdfg=inner)
    inner.add_node(cond, is_start_block=True)
    branch = ControlFlowRegion("then", sdfg=inner)
    cond.add_branch(dace.properties.CodeBlock("c[i] < 0"), branch)
    st = branch.add_state("then_body", is_start_block=True)
    t = st.add_tasklet("then_t", {"v"}, {"o"}, "o = v * 2")
    st.add_edge(st.add_access("a"), None, t, "v", dace.Memlet(f"a[{read_index}]"))
    st.add_edge(t, "o", st.add_access("out"), None, dace.Memlet("out[i]"))

    state = sdfg.add_state("main", is_start_block=True)
    me, mx = state.add_map("m", dict(i="0:N"))
    ns = state.add_nested_sdfg(inner, {"c", "a"}, {"out"}, symbol_mapping={"i": "i", "N": "N"})
    state.add_memlet_path(state.add_access("c"), me, ns, dst_conn="c", memlet=dace.Memlet("c[0:N]"))
    state.add_memlet_path(state.add_access("a"), me, ns, dst_conn="a", memlet=dace.Memlet("a[0:N]"))
    state.add_memlet_path(ns, mx, state.add_access("out"), src_conn="out", memlet=dace.Memlet("out[0:N]"))
    return cond


def test_value_selecting_guard_is_if_convertible():
    """Both arms index ``[i]`` -- always in range, so the guard only picks a value."""
    cond = _guarded_map("i", "i")
    assert condition_guards_iteration_symbol(cond) is True, "the guard does mention the iteration symbol"
    assert arm_accesses_are_in_range_unguarded(cond) is True, "but the arms never needed it for range"


def test_range_protecting_guard_is_refused():
    """An arm reading ``b[i + 1]`` runs off the end at ``i = N-1`` without the guard."""
    cond = _guarded_map("i + 1", "i")
    assert arm_accesses_are_in_range_unguarded(cond) is False, "the guard IS the bounds check here"


def test_nonaffine_index_is_refused_not_crashed():
    """A ``b[i % 4]`` arm index is not affine in ``i``: corners cannot bound it, so the proof refuses it
    (spgemm_hash crashed with a sympy PolynomialError on ``py_mod``)."""
    cond = _guarded_map("i % 4", "i")
    assert arm_accesses_are_in_range_unguarded(cond) is False


def test_data_dependent_guard_with_oob_arm_is_refused():
    """``if c[i] < 0`` hides the load ``a[i + 1]``: if-conversion would run it on every lane and
    lane ``i = N-1`` reads ``a[N]``. The guard's data dependence must not skip the range proof."""
    cond = _data_dependent_guard_map("i + 1")
    assert condition_guards_iteration_symbol(cond) is False, "the guard never mentions the iteration symbol"
    assert arm_accesses_are_in_range_unguarded(cond) is False
    from dace.transformation.passes.vectorization.branch_normalization import BranchNormalization
    from dace.transformation.passes.vectorization.same_write_set_if_else_to_ite_cfg import (
        SameWriteSetIfElseToITECFG,
    )

    assert BranchNormalization().apply_pass(cond.sdfg, {}) is None
    assert SameWriteSetIfElseToITECFG().apply_pass(cond.sdfg, {}) is None
    assert any(b is cond for b in cond.sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock))


def test_data_dependent_value_selecting_guard_is_if_convertible():
    """The same data-dependent guard with an in-range arm (``a[i]``) only selects a value, so the
    conversion stays sound and the block flattens."""
    cond = _data_dependent_guard_map("i")
    assert arm_accesses_are_in_range_unguarded(cond) is True
    from dace.transformation.passes.vectorization.branch_normalization import BranchNormalization

    assert BranchNormalization().apply_pass(cond.sdfg, {}) is not None
    assert not any(isinstance(b, ConditionalBlock) for b in cond.sdfg.all_control_flow_blocks())


def test_s276_lowers_to_a_per_lane_blend():
    """End-to-end: s276 vectorizes (a ``TileITE`` blend) and stays value-correct."""
    from dace.libraries.tileops.nodes import TileITE
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    base, checker = mp.CORPORA["tsvc"][1]("s276_d_single")
    sd = copy.deepcopy(base)
    mp.apply_config(sd, "canon+vec")

    blends = [n for n, _ in sd.all_nodes_recursive() if isinstance(n, TileITE)]
    assert blends, "s276 must lower its value-selecting guard to a per-lane blend, not stay scalar"

    fin = finalize_for_target(copy.deepcopy(sd), "cpu")
    fin.name = "s276_index_guard_test"
    assert bool(checker(fin)), "s276 must be value-correct after if-conversion"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
