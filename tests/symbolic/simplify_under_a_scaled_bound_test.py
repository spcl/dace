# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``simplify_under`` leaves no division behind that the expression did not have."""

import itertools

import pytest
import sympy

from dace import symbolic
from dace.symbolic_facts import Facts, Relation, RelationKind

NAMES = ("a", "b", "c", "d")


def parsed(text: str) -> sympy.Expr:
    return sympy.sympify(symbolic.pystr_to_symbolic(text))


# Reproducer: a random question of the review of the proof engine. ``a`` was rewritten as ``(d + 1 - slack) / 3``, and
# the result held ``d/3``, ``d/(3*c)`` and ``d*(c - 1)/(3*c)``, which are an integer together but were rounded one by one
@pytest.mark.parametrize("expression", ["int_floor(a, 2) * (b + 1) * Abs(d)", "int_floor(a, 2)", "a * b + d"])
def test_a_bound_on_a_multiple_of_a_symbol_keeps_the_value(expression: str):
    relations = [Relation(RelationKind.LT, sympy.Integer(0), parsed(name)) for name in NAMES]
    relations.append(Relation(RelationKind.DIVIDES, parsed("c"), parsed("d")))
    relations.append(Relation(RelationKind.LE, parsed("3 * a"), parsed("d + 1")))

    simplified = symbolic.simplify_under(parsed(expression), Facts(relations, frozenset(NAMES)))

    # As generated code computes them: every value here is nonnegative, where ``//`` is C's division
    before, after = (symbolic.symstr(side, cpp_mode=True) for side in (parsed(expression), simplified))
    functions = {"py_floor": lambda x, y: x // y, "abs": abs, "Abs": abs, "Max": max, "Min": min}
    checked = 0
    for a, b, c, d in itertools.product(range(1, 6), range(1, 3), range(1, 5), range(1, 15)):
        if d % c == 0 and 3 * a <= d + 1:
            values = {"a": a, "b": b, "c": c, "d": d}
            old, new = (eval(text.replace("/", "//"), functions, values) for text in (before, after))
            assert old == new, (after, values)
            checked += 1
    assert checked > 100
