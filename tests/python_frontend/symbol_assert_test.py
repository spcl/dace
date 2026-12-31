# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A runtime ``assert`` over a program's symbols (``assert H % 16 == 0``, ``assert K <= N``) is a symbol relation:
the extent proofs use it, and the call checks it. A U-Net pools ``H`` by 16 and upsamples by 2 to meet ``H // 8``,
which is the same extent only when 16 divides ``H``."""

import warnings

import numpy as np
import pytest

import dace
from dace import symbolic

H = dace.symbol("H")
K = dace.symbol("K")
N = dace.symbol("N")
P = dace.symbol("P", positive=True)


@dace.program
def upsampled_pool(x: dace.float64[H], y: dace.float64[H // 8]):
    assert H % 16 == 0
    y[:] = np.repeat(x[: H // 16], 2)


@dace.program
def upsampled_pool_unasserted(x: dace.float64[H], y: dace.float64[H // 8]):
    y[:] = np.repeat(x[: H // 16], 2)


@dace.program
def bounded_prefix(x: dace.float64[N], y: dace.float64[K]):
    assert K <= N and 0 < K
    y[:] = x[:K]


@dace.program
def asserted_on_data(x: dace.float64[N]):
    assert x[0] > 0
    x[:] = 1.0


@dace.program
def nonempty_fill(x: dace.float64[K]):
    assert 0 < K
    x[:] = 1.0


@dace.program
def window_fill(x: dace.float64[N - H + 1]):
    nonempty_fill(x)


@dace.program
def prefix_fills(x: dace.float64[N]):
    for i in range(N):
        nonempty_fill(x[: N - i - 1])


def relations(sdfg: dace.SDFG) -> set[symbolic.Relation]:
    return set(sdfg.facts().relations)


def test_a_divisibility_assert_proves_the_extent():
    sdfg = upsampled_pool.to_sdfg(simplify=False)
    assert symbolic.Relation(symbolic.RelationKind.DIVIDES, 16, H) in relations(sdfg)
    with pytest.raises(IndexError):
        upsampled_pool_unasserted.to_sdfg(simplify=False)


def test_a_divisibility_assert_computes_what_numpy_computes():
    x = np.arange(32.0)
    y = np.zeros(4)
    upsampled_pool(x=x, y=y, H=32)
    assert np.array_equal(y, np.repeat(x[:2], 2)), y


def test_comparisons_joined_by_and_are_each_a_relation():
    facts = bounded_prefix.to_sdfg(simplify=False).facts()
    assert symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, K, N), facts)
    assert symbolic.holds(symbolic.Relation(symbolic.RelationKind.LT, 0, K), facts)


def test_an_assert_on_data_is_still_skipped():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        asserted_on_data.to_sdfg(simplify=False)
    assert any("Runtime assertion" in str(w.message) for w in caught)


# Reproducer (never remove): a call was refused at parse time for a premise over the caller's symbols (conv2d_gelu_gap)
def test_a_premise_of_a_callee_over_the_callers_symbols_is_checked_at_the_call():
    x = np.zeros(6)
    window_fill(x=x, N=8, H=3)
    assert np.array_equal(x, np.ones(6)), x
    # With ``optimizer.autooptimize`` the values are constants of the program
    with pytest.raises(ValueError, match="does not hold for (H=9, N=8|the constants of the program)"):
        window_fill(x=np.zeros(1), N=8, H=9)


@dace.program
def add_one(x: dace.float64[P]):
    x[:] = x + 1.0


@dace.program
def two_calls(x: dace.float64[P], y: dace.float64[N]):
    add_one(x)
    n = (N - 3) // 2 + 1
    if (n - 1) * 2 >= N - 2:
        n = n - 1
    part = np.zeros((n,))
    add_one(part)
    y[:n] = part


# Reproducer (never remove): a size that the caller computes may be zero, so the call was refused, and the caller could not
# declare it (squeezenet)
def test_a_premise_that_the_caller_cannot_prove_is_dropped_for_that_call():
    with pytest.warns(UserWarning, match="which its caller cannot prove"):
        sdfg = two_calls.to_sdfg(simplify=False)
    positive = symbolic.Relation(symbolic.RelationKind.LT, 0, P)
    nested = [callee for callee in sdfg.all_sdfgs_recursive() if callee is not sdfg]
    promises = [relation for callee in nested for relation in callee.symbol_repo.declared_relations()]
    assert len(nested) > 1 and promises == [positive]
    # The other call, and the program that is called, keep it
    assert positive in add_one.to_sdfg(simplify=False).symbol_repo.declared_relations()

    x, y = np.zeros(4), np.zeros(9)
    two_calls(x=x, y=y, P=4, N=9)
    assert np.array_equal(x, np.ones(4)) and np.array_equal(y, [1, 1, 1, 1, 0, 0, 0, 0, 0]), y


def test_a_premise_of_a_callee_over_an_iterator_is_dropped():
    x = np.zeros(5)
    prefix_fills(x=x, N=5)
    assert np.array_equal(x, [1, 1, 1, 1, 0]), x


@dace.program
def fill_nothing(x: dace.float64[N]):
    for i in range(3, 5):
        nonempty_fill(x[: 3 - i])


def test_a_false_premise_of_a_callee_is_an_error():
    with pytest.raises(Exception, match="the caller passes values for which"):
        fill_nothing.to_sdfg(simplify=False)


if __name__ == "__main__":
    test_a_divisibility_assert_proves_the_extent()
    test_a_divisibility_assert_computes_what_numpy_computes()
    test_comparisons_joined_by_and_are_each_a_relation()
    test_an_assert_on_data_is_still_skipped()
    test_a_premise_of_a_callee_over_the_callers_symbols_is_checked_at_the_call()
    test_a_premise_that_the_caller_cannot_prove_is_dropped_for_that_call()
    test_a_premise_of_a_callee_over_an_iterator_is_dropped()
    test_a_false_premise_of_a_callee_is_an_error()
