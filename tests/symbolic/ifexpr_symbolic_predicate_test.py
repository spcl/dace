# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Only a literal predicate picks an ``IfExpr`` arm; a symbolic boolean one keeps both."""

import pytest

import dace
from dace import symbolic


# Reproducer: CloudSC's ``b = not llfall; if not llfall: b = iphase > 0`` folded by HoistSymbolAssignments into
# ``b = ((2 > 0) if (not llfall) else b)``, which parsed to ``True``: the flag was set for every species
@pytest.mark.parametrize("predicate", ["not x", "(not x) and y", "x or (not y)"])
def test_a_symbolic_boolean_predicate_keeps_both_arms(predicate: str):
    expr = symbolic.pystr_to_symbolic(f"(a if ({predicate}) else b)")
    assert isinstance(expr, symbolic.IfExpr), expr
    assert {"a", "b"} <= {str(s) for s in expr.free_symbols}


def test_a_literal_predicate_picks_its_arm():
    assert symbolic.pystr_to_symbolic("(a if (2 > 0) else b)") == symbolic.pystr_to_symbolic("a")
    assert symbolic.pystr_to_symbolic("(a if (0 > 0) else b)") == symbolic.pystr_to_symbolic("b")


def test_a_folded_flag_edge_reads_its_predicate_and_old_value():
    edge = dace.InterstateEdge(assignments={"b": "(((2 > 0)) if ((not llfall)) else (b))"})
    assert {"llfall", "b"} <= set(edge.read_symbols())


if __name__ == "__main__":
    test_a_symbolic_boolean_predicate_keeps_both_arms("not x")
    test_a_symbolic_boolean_predicate_keeps_both_arms("(not x) and y")
    test_a_symbolic_boolean_predicate_keeps_both_arms("x or (not y)")
    test_a_literal_predicate_picks_its_arm()
    test_a_folded_flag_edge_reads_its_predicate_and_old_value()
