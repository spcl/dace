# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A name that is used as a value is a symbol, also where SymPy has a function of that name."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.transformation.passes.canonicalize import canonicalize

N = dace.symbol("N")


@pytest.mark.parametrize("name", ["limit", "sign", "gamma", "binomial", "prime"])
def test_a_compared_name_of_a_sympy_function_is_a_symbol(name):
    parsed = symbolic.pystr_to_symbolic(f"(a_index > {name})")
    assert sorted(str(free) for free in parsed.free_symbols) == ["a_index", name]


def test_a_called_function_of_the_same_name_stays_a_function():
    assert symbolic.pystr_to_symbolic("sign(x) + 1").has(symbolic.sympy.sign)


@dace.program
def first_above(a: dace.float64[N], index: dace.int64[1], value: dace.float64[1], limit: dace.float64):
    for i in range(N):
        if a[i] > limit:
            index[0] = i
            value[0] = a[i]
            break


# Reproducer (never remove): a scalar argument named like a SymPy function made the guard NotImplemented and
# canonicalize raised AttributeError (idiom_recognition/masked.py guard_predicate, seen at aafc473b5d)
@pytest.mark.parametrize("limit, expected_index, expected_value", [(2.5, 3, 3.0), (100.0, -1, -1.0)])
def test_a_search_against_an_argument_named_limit_canonicalizes(limit, expected_index, expected_value):
    sdfg = first_above.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    index = np.full(1, -1, np.int64)
    value = np.full(1, -1.0)
    sdfg(a=np.arange(6, dtype=np.float64), index=index, value=value, limit=limit, N=6)
    assert (index[0], value[0]) == (expected_index, expected_value)


if __name__ == "__main__":
    for name in ("limit", "sign", "gamma", "binomial", "prime"):
        test_a_compared_name_of_a_sympy_function_is_a_symbol(name)
    test_a_called_function_of_the_same_name_stays_a_function()
    test_a_search_against_an_argument_named_limit_canonicalizes(2.5, 3, 3.0)
    test_a_search_against_an_argument_named_limit_canonicalizes(100.0, -1, -1.0)
