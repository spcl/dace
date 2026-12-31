# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for crashes in the Python frontend parse path."""

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def symbolic_or(x: dace.float64[10]):
    if N == 0 or N == 1:
        x[:] = 1.0
    else:
        x[:] = 2.0


@dace.program
def symbolic_and(x: dace.float64[10]):
    if N == 0 and N != 1:
        x[:] = 1.0
    else:
        x[:] = 2.0


@dace.program
def symbolic_ifexp(x: dace.float64[10]):
    if (N == 0) if N > 5 else (N == 1):
        x[:] = 1.0
    else:
        x[:] = 2.0


# Reproducer: Python frontend: four parse-time fixes and a nested-call state-target fix (aa9da0e7f6)
def test_symbolic_equality_in_boolop():
    """A boolean operation over symbolic equalities used to raise ``TypeError: 'Equality' object is not
    iterable`` while preprocessing, because the equality rewriter returned a sympy object where the AST
    transformer contract requires an AST node."""
    for n, expected in ((0, 1.0), (1, 1.0), (5, 2.0)):
        x = np.zeros(10, dtype=np.float64)
        symbolic_or(x, N=n)
        assert np.allclose(x, expected)

    for n, expected in ((0, 1.0), (1, 2.0), (5, 2.0)):
        x = np.zeros(10, dtype=np.float64)
        symbolic_and(x, N=n)
        assert np.allclose(x, expected)

    # The same rewrite used to plant the sympy object in the tree on single-valued fields, which the
    # unparser then tripped over with ``'ExtUnparser' object has no attribute '_Equality'``.
    for n, expected in ((0, 2.0), (1, 1.0), (6, 2.0)):
        x = np.zeros(10, dtype=np.float64)
        symbolic_ifexp(x, N=n)
        assert np.allclose(x, expected)


@dace.program
def symbolic_membership(x: dace.float64[10]):
    if N == 3:
        x[:] = 1.0
    elif N in (1, 2):
        x[:] = 2.0
    elif N not in (0, 4):
        x[:] = 3.0
    else:
        x[:] = 4.0


def test_symbolic_membership_keeps_its_branch():
    """``N in (1, 2)`` on a symbol folded to ``False`` while preprocessing, so the branch was dropped from the
    SDFG and the run took the next one (warpx_esirkepov_deposition's XZ geometry)."""
    for n, expected in ((3, 1.0), (1, 2.0), (2, 2.0), (5, 3.0), (0, 4.0), (4, 4.0)):
        x = np.zeros(10, dtype=np.float64)
        symbolic_membership(x, N=n)
        assert np.allclose(x, expected), (n, x[0])


@dace.program
def computed_index_gather(p: dace.float64[10], cols: dace.int64[5], out: dace.float64[5]):
    for i in range(5):
        out[i] = p[int(cols[i])]


@dace.program
def literal_index_list(x: dace.float64[10], out: dace.float64[3]):
    out[:] = x[[0, 2, 4]]


@dace.program
def symbolic_index_list(x: dace.float64[10], out: dace.float64[2]):
    out[:] = x[[0, N]]


# Reproducer: Python frontend: four parse-time fixes and a nested-call state-target fix (aa9da0e7f6)
def test_computed_index():
    """Indexing with a computed index used to raise ``AttributeError: 'str' object has no attribute
    '_fields'``: the name returned by the replacement was mistaken for a list literal, i.e., for
    advanced indexing."""
    p = np.arange(10, dtype=np.float64) * 1.5
    cols = np.array([4, 0, 9, 2, 7], dtype=np.int64)
    out = np.zeros(5, dtype=np.float64)

    computed_index_gather(p, cols, out)

    assert np.allclose(out, p[cols])


# Reproducer: Python frontend: four parse-time fixes and a nested-call state-target fix (aa9da0e7f6)
def test_literal_index_list():
    """A list literal index with plain numbers keeps working as advanced indexing."""
    x = np.arange(10, dtype=np.float64)
    out = np.zeros(3, dtype=np.float64)

    literal_index_list(x, out)

    assert np.allclose(out, x[[0, 2, 4]])


# Reproducer: Python frontend: four parse-time fixes and a nested-call state-target fix (aa9da0e7f6)
def test_symbolic_index_list():
    """A list literal index with a symbolic element cannot be turned into a constant index array. It used
    to raise ``AttributeError: 'symbol' object has no attribute '_fields'`` from CPython's ast module,
    and now names the offending element and the source line."""
    with pytest.raises(DaceSyntaxError, match="is not an integer known at parse time"):
        symbolic_index_list.to_sdfg(simplify=False)


@dace.program
def value_where_a_symbol_decides(x: dace.float64[10], y: dace.float64[4], out: dace.float64[4, 10], n: dace.int64):
    for b in range(4):
        low = n if b == 0 else 0
        row = x if b != 2 else y[b]
        out[b] = row + low


# Reproducer (never remove): ``n if b == 0 else 0`` with a loop variable ``b`` and data ``n`` raised KeyError: Eq(b, 0),
# as the condition was looked up among the containers
def test_a_conditional_value_on_a_symbol_picks_data():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(size=10), rng.uniform(size=4)
    out, expected = np.zeros((4, 10)), np.zeros((4, 10))
    value_where_a_symbol_decides.f(x, y, expected, 3)
    value_where_a_symbol_decides(x, y, out, 3)
    assert np.array_equal(out, expected)


if __name__ == "__main__":
    test_symbolic_equality_in_boolop()
    test_symbolic_membership_keeps_its_branch()
    test_computed_index()
    test_literal_index_list()
    test_symbolic_index_list()
    test_a_conditional_value_on_a_symbol_picks_data()
