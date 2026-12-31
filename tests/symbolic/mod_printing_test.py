# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Mod`` is SymPy's floored modulo; C++ prints it as ``%`` only where the two agree, which the facts at the code
being generated decide. ``numpy.roll`` wraps ``psi[(i - 1) % N]``: printed as C's ``%`` it reads ``psi[-1]``."""

import numpy as np

import dace
from dace import symbolic
from dace.symbolic import Facts, Predicate, Relation, RelationKind, predicate_relation


def iterator_facts() -> Facts:
    """``0 <= i < N`` over integers, with ``N`` positive."""
    i, n = dace.symbol("i"), dace.symbol("N")
    return Facts(
        (
            predicate_relation(Predicate.POSITIVE, n),
            Relation(RelationKind.LE, 0, i),
            Relation(RelationKind.LT, i, n),
        ),
        frozenset({"i", "N"}),
    )


def printed(text: str) -> str:
    return symbolic.symstr(symbolic.pystr_to_symbolic(text), cpp_mode=True)


def test_an_unproven_modulo_prints_the_floored_helper():
    # A bare ``%`` is C's; the floored modulo is spelled ``PyMod``
    assert "py_mod" in printed("PyMod(i - 1, N)")


def test_the_facts_prove_a_nonnegative_modulo_c():
    with symbolic.printing_facts(iterator_facts):
        assert "py_mod" not in printed("(i + 1) % N")
        assert "%" in printed("(i + 1) % N")


def test_the_facts_keep_a_wrapping_modulo_floored():
    with symbolic.printing_facts(iterator_facts):
        assert "py_mod" in printed("PyMod(i - 1, N)")


# Reproducer: Registry on extended: fix the #2475 CI failures (04dbb5035f)
def test_a_modulo_proven_under_facts_is_not_served_where_they_do_not_hold():
    """The printers memoize; the facts at the code being generated have to key that memo, or a ``%`` proven inside
    one map is handed to code outside it."""
    with symbolic.printing_facts(iterator_facts):
        assert "py_mod" not in printed("PyMod(i + 2, N)")
    assert "py_mod" in printed("PyMod(i + 2, N)")
    with symbolic.printing_facts(iterator_facts):
        assert "py_mod" not in symbolic.symstr(symbolic.pystr_to_symbolic("PyMod(i + 3, N)"), cpp_mode=True)
    from dace.codegen.common import sym2cpp

    assert "py_mod" in sym2cpp(symbolic.pystr_to_symbolic("PyMod(i + 3, N)"))


# Reproducer (never remove): the bounds of an empty map read the map's own range (chunked s116 step of 4, N = 4)
def test_the_range_of_an_empty_map_proves_nothing_about_its_bounds():
    sdfg = dace.SDFG("empty_map_bounds")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "write", {"m": "Max(0, -((N - 5) // 4)):1"}, {}, "o = 1.0", {"o": dace.Memlet("a[m]")}, external_edges=True
    )
    for size, written in ((4, 0.0), (5, 1.0)):
        a = np.zeros(1)
        sdfg(a=a, N=size)
        assert a[0] == written


if __name__ == "__main__":
    test_an_unproven_modulo_prints_the_floored_helper()
    test_the_facts_prove_a_nonnegative_modulo_c()
    test_the_facts_keep_a_wrapping_modulo_floored()
    test_a_modulo_proven_under_facts_is_not_served_where_they_do_not_hold()
    test_the_range_of_an_empty_map_proves_nothing_about_its_bounds()
