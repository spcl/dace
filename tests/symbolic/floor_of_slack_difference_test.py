# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Proofs over floored quotients. Two nonnegative symbols become two slacks of the same name. Rebuilding an expression over integer symbols by name
merged them, so ``py_floor(t - p, 8)`` folded as an exact division (``t - p``) and facts with a nonempty solution
(``8*floor((t - p)/8) <= k <= t - p - 1``, the tail of a skewed loop in LU) were rejected as inconsistent."""

import sympy

from dace import symbolic
from dace.symbolic import Facts, Relation, RelationKind


def test_the_tail_of_a_strip_mined_loop_is_consistent_over_nonnegative_bounds():
    t, p, k = (symbolic.symbol(name) for name in "tpk")
    facts = Facts(
        (
            Relation(RelationKind.LE, 0, t),
            Relation(RelationKind.LE, 0, p),
            Relation(RelationKind.LE, 8 * symbolic.py_floor(t - p, 8), k),
            Relation(RelationKind.LE, k, t - p - 1),
        ),
        frozenset("tpk"),
    )
    assert facts.relations


def test_a_floored_quotient_over_a_symbolic_divisor_is_nonnegative():
    """``N >= 0, M > 0`` prove ``N // M >= 0``: the quotient's linear lower bound ``(N - M + 1) / M`` is no linear
    expression over a symbolic ``M``, so the proof also needs the plain ``0`` bound (TSVC read-ahead ``a[i + N // M]``)."""
    n, m = symbolic.symbol("N"), symbolic.symbol("M")
    facts = Facts((Relation(RelationKind.LE, 0, n), Relation(RelationKind.LT, 0, m)), frozenset({"N", "M"}))
    assert symbolic.provably_nonnegative(symbolic.py_floor(n, m), facts)


# Reproducer: QE newdxx_g in vexx. With the block count's symbol named twice, as in a nested SDFG, the case split of
# Min(256, n - 256*i) lost the proof, the scratch buffer read 0:Max(0, block - 1) + 1, and both block loops stayed
def test_the_last_block_of_a_blocked_loop_is_nonempty_beside_an_outer_name_of_its_size():
    n, block = symbolic.symbol("dfftt_ngm"), symbolic.symbol("newdxx_g_iblock_1")
    outer = sympy.Symbol("outer:dfftt_ngm")
    blocks = symbolic.pystr_to_symbolic("int_floor(dfftt_ngm - c_mod(dfftt_ngm + 255, 256) + 255, 256)")
    facts = Facts(
        (
            Relation(RelationKind.EQ, n, outer),
            Relation(RelationKind.LE, 0, n),
            Relation(RelationKind.LE, 0, outer),
            Relation(RelationKind.LE, 0, block),
            Relation(RelationKind.LE, block, blocks - 1),
        ),
        frozenset({n.name, block.name, outer.name}),
    )
    assert symbolic.provably_nonnegative(sympy.Min(256, n - 256 * block) - 1, facts)


if __name__ == "__main__":
    test_the_tail_of_a_strip_mined_loop_is_consistent_over_nonnegative_bounds()
    test_a_floored_quotient_over_a_symbolic_divisor_is_nonnegative()
    test_the_last_block_of_a_blocked_loop_is_nonempty_beside_an_outer_name_of_its_size()
