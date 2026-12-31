# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A symbol named like a sympy function parses as a symbol."""

import dace
from dace import symbolic


def test_a_symbol_named_poly_parses_and_serializes():
    """crc16's ``(c >> 1) ^ poly`` made ``poly`` sympy's function, so the edge did not serialize."""
    expr = symbolic.pystr_to_symbolic("(c >> 1) ^ poly")
    assert {str(s) for s in expr.free_symbols} == {"c", "poly"}
    edge = dace.InterstateEdge(assignments={"c": "(c >> 1) ^ poly"})
    assert "poly" in edge.to_json()["attributes"]["assignments"]["c"]


# Reproducer: canonicalize_branchy_polybench_test::test_safety_guarded_divide parsed its guard ``denom > 0.0`` with
# ``denom`` as sympy's function and failed with "cannot sympify object of type NotImplementedType".
def test_a_symbol_named_denom_parses_in_a_negated_comparison():
    """A guard on a divisor named ``denom`` parses to a relation over the symbol ``denom``."""
    expr = symbolic.pystr_to_symbolic("not (denom > 0.0)")
    assert {str(s) for s in expr.free_symbols} == {"denom"}


if __name__ == "__main__":
    test_a_symbol_named_poly_parses_and_serializes()
    test_a_symbol_named_denom_parses_in_a_negated_comparison()
