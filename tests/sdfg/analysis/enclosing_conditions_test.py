# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""collect_enclosing_conditions conjoins the guards of every enclosing branch."""

import dace
from dace import symbolic
from dace.properties import CodeBlock
from dace.sdfg.analysis.cfg import collect_enclosing_conditions
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion


def nested_else_sdfg() -> tuple[dace.SDFG, dace.SDFGState]:
    """``if c > 0: (if p > 0 and q > 0: ... elif r > 0: ... else: <state>)``; returns the SDFG and the inner else-branch state."""
    sdfg = dace.SDFG("nested_else")
    for name in ("c", "p", "q", "r"):
        sdfg.add_symbol(name, dace.int64)
    outer = ConditionalBlock("outer")
    sdfg.add_node(outer, is_start_block=True)
    outer_then = ControlFlowRegion("outer_then", sdfg=sdfg)
    outer.add_branch(CodeBlock("c > 0"), outer_then)
    inner = ConditionalBlock("inner")
    outer_then.add_node(inner, is_start_block=True)
    inner_then = ControlFlowRegion("inner_then", sdfg=sdfg)
    inner_then.add_state("then_body", is_start_block=True)
    inner_elif = ControlFlowRegion("inner_elif", sdfg=sdfg)
    inner_elif.add_state("elif_body", is_start_block=True)
    inner_else = ControlFlowRegion("inner_else", sdfg=sdfg)
    body = inner_else.add_state("else_body", is_start_block=True)
    inner.add_branch(CodeBlock("p > 0 and q > 0"), inner_then)
    inner.add_branch(CodeBlock("r > 0"), inner_elif)
    inner.add_branch(None, inner_else)
    return sdfg, body


# Reproducer: dace-fortran CI (run 48880252589) raised "expecting bool or Boolean, not OR(...)": the else branch
# negates "p > 0 and q > 0" to DaCe's OR, and sympy.And refused it next to the negated "r > 0".
def test_an_else_branch_of_a_conjunction_conjoins_with_the_enclosing_guard():
    _, body = nested_else_sdfg()
    guard = collect_enclosing_conditions(body)
    p, q, r, c = (symbolic.pystr_to_symbolic(name) for name in ("p", "q", "r", "c"))
    for values, expected in (
        ({c: 1, p: 1, q: 0, r: 0}, True),
        ({c: 1, p: 1, q: 1, r: 0}, False),
        ({c: 1, p: 0, q: 0, r: 1}, False),
        ({c: 0, p: 0, q: 0, r: 0}, False),
    ):
        assert bool(symbolic.refold_booleans(guard.subs(values))) is expected
