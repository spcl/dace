# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the proof engine calls proven holds: random orders under random facts, checked on small integers."""

import itertools
import random

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.symbolic_facts import Facts, Relation, RelationKind, Truth, prove

NAMES = ("a", "b", "c")
#: Every assignment of -3 to 7 to the names
POINTS = dict(zip(NAMES, np.array(list(itertools.product(range(-3, 8), repeat=len(NAMES)))).T))
HOLDS = {
    RelationKind.LT: np.less,
    RelationKind.LE: np.less_equal,
    RelationKind.EQ: np.equal,
    RelationKind.NE: np.not_equal,
}
FUNCTIONS = {"py_floor": np.floor_divide, "Max": np.maximum, "Min": np.minimum}


def value(text: str) -> np.ndarray:
    return eval(text, {**FUNCTIONS, **POINTS})


def random_expression(rng: random.Random, depth: int) -> str:
    if depth == 0:
        return rng.choice([*NAMES, "1", "2", "3"])
    left, right = (random_expression(rng, depth - 1) for side in range(2))
    form = rng.choice(["({} + {})", "({} - {})", "({} * {})", "Max({}, {})", "Min({}, {})", "py_floor({}, 2) + {}"])
    return form.format(left, right)


def random_fact(rng: random.Random) -> tuple[RelationKind, str, str]:
    x, y, z = rng.sample(NAMES, 3)
    return rng.choice(
        [
            (RelationKind.LT, "0", x),
            (RelationKind.LE, "0", x),
            (RelationKind.LE, x, y),
            (RelationKind.LE, f"{x} + {y}", z),
            (RelationKind.LE, x, f"{y} - 1"),
            (RelationKind.LE, x, f"{y} * {z}"),
            (RelationKind.EQ, x, f"2 * {y}"),
        ]
    )


def relation(kind: RelationKind, left: str, right: str) -> Relation:
    return Relation(kind, *(dace.symbolic.sympy.sympify(symbolic.pystr_to_symbolic(side)) for side in (left, right)))


def test_a_proven_order_holds_wherever_the_facts_do():
    rng = random.Random(20261224)
    proven = 0
    for question in range(300):
        facts = [random_fact(rng) for fact in range(rng.randint(1, 4))]
        where = np.logical_and.reduce([HOLDS[kind](value(left), value(right)) for kind, left, right in facts])
        if not where.any():
            continue
        kind, left = rng.choice(list(HOLDS)), random_expression(rng, 2)
        right = rng.choice([random_expression(rng, 1), f"{left} + {rng.choice(NAMES)}", f"{left} - 1"])
        answer = prove(relation(kind, left, right), Facts([relation(*fact) for fact in facts], frozenset(NAMES)))
        if answer is not Truth.UNKNOWN:
            proven += 1
            holds = np.broadcast_to(HOLDS[kind](value(left), value(right)), where.shape)[where]
            assert (holds if answer is Truth.TRUE else ~holds).all(), (kind, left, right, facts, answer)
    assert proven > 60


@pytest.mark.parametrize(
    "text, sign",
    [
        ("p - 1", 1),
        ("(p - 1) * q", 1),
        ("p + q + 1", 2),
        ("-3 * p * q", -2),
        ("-r", -1),
        ("(r - p) * q", None),
        ("p - q", None),
        ("0 * p", 0),
        ("int_floor(r, p)", 1),
        ("int_floor(p - q, 2)", None),
        ("Abs(p - q) + p", 2),
        ("(p - q)**2", 1),
        ("(-p)**3", -2),
    ],
)
def test_the_sign_of_an_expression(text: str, sign: int | None):
    sympy = symbolic.sympy
    known = {
        "p": sympy.Symbol("p", integer=True, positive=True),
        "q": sympy.Symbol("q", integer=True, positive=True),
        "r": sympy.Symbol("r", integer=True, nonnegative=True),
    }
    expr = sympy.sympify(symbolic.pystr_to_symbolic(text))
    expr = expr.subs({free: known[free.name] for free in expr.free_symbols})
    proven = {
        2: symbolic.fast_positive(expr),
        1: symbolic.fast_nonnegative(expr),
        -1: symbolic.fast_nonpositive(expr),
        -2: symbolic.fast_negative(expr),
    }
    expected = {2: {2, 1}, 1: {1}, 0: {1, -1}, -1: {-1}, -2: {-1, -2}, None: set()}[sign]
    assert {name for name, holds in proven.items() if holds} == expected


def test_an_order_given_as_a_fact_proves_the_sides_unequal():
    """``0 < a`` is solved away into the other facts, which no longer bound ``a``."""
    facts = [("LE", "a", "b - 1"), ("LE", "b", "a * d"), ("LE", "a + b", "c"), ("LT", "0", "a"), ("LT", "0", "b")]
    known = Facts([relation(RelationKind[kind], left, right) for kind, left, right in facts], frozenset("abcd"))
    assert prove(relation(RelationKind.NE, "a", "0"), known) is Truth.TRUE
    assert prove(relation(RelationKind.EQ, "a", "0"), known) is Truth.FALSE
