# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Comparisons only floating-point data can decide must reach run time.

A symbol stands for a finite integer, so sympy folds ``x == -inf`` and ``x != x`` to False. ``NormalizeGuards`` then
took ``if x == -inf`` and ``if y == -inf`` for the same guard and merged them.
"""

import numpy as np
import pytest
import sympy

import dace
from dace import InterstateEdge, symbolic
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.analysis.array_facts import sympy_logic
from dace.transformation.passes.canonicalize.guards import NormalizeGuards, resolve_through_mapping


@pytest.mark.parametrize("condition", ["x == (- inf)", "x != x", "x < inf", "x == x", "nan == x", "a[i] != a[i]"])
def test_a_float_comparison_survives_parsing_and_renaming(condition: str):
    parsed = symbolic.pystr_to_symbolic(condition)
    assert parsed not in (True, False)
    assert symbolic.pystr_to_symbolic(symbolic.symstr(parsed)) == parsed

    renamed = resolve_through_mapping(CodeBlock(condition), {"x": "y", "a": "b"})[0]
    assert symbolic.pystr_to_symbolic(renamed) not in (True, False)


@pytest.mark.parametrize("condition, value", [("{0} == (- inf)", -np.inf), ("{0} != {0}", np.nan)])
def test_guards_on_two_floats_stay_two_guards(condition: str, value: float):
    sdfg = dace.SDFG("two_float_guards")
    sdfg.add_array("out", [2], dace.float64)
    previous = sdfg.add_state("start", is_start_block=True)
    for i, name in enumerate(("x", "y")):
        sdfg.add_scalar(name, dace.float64)
        block = ConditionalBlock(f"if_{name}")
        body = ControlFlowRegion(f"body_{name}", sdfg=sdfg)
        state = body.add_state(f"write_{name}", is_start_block=True)
        tasklet = state.add_tasklet(f"write_{name}", {}, {"o"}, "o = 1")
        state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet(f"out[{i}]"))
        block.add_branch(CodeBlock(condition.format(name)), body)
        sdfg.add_node(block)
        sdfg.add_edge(previous, block, InterstateEdge())
        previous = block

    NormalizeGuards().apply_pass(sdfg, {})
    sdfg.reset_cfg_list()

    out = np.zeros(2)
    sdfg(out=out, x=value, y=0.0)
    np.testing.assert_array_equal(out, [1, 0])


# Reproducer: viterbi's argmax, ``best == best and (score != score or score > best)``, raised a TypeError
@pytest.mark.parametrize("condition", ["x == x and (y != y or y > x)", "k > 0 and (k < 5 or k == 7)"])
def test_sympy_logic_takes_nested_connectives(condition):
    logic = sympy_logic(symbolic.pystr_to_symbolic(condition))
    assert isinstance(logic, sympy.And) and any(isinstance(arg, sympy.Or) for arg in logic.args)


def test_sympy_logic_leaves_a_connective_over_a_number_alone():
    value = symbolic.pystr_to_symbolic("k > 0 and flag[i]")
    assert sympy_logic(value) == value
