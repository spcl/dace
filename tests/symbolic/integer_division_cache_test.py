# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SymPy re-evaluates a division on every rebuild around it: the helpers of the evaluation answer from a cache."""

from unittest import mock

import sympy

from dace import symbolic


def test_a_quotient_is_decided_once():
    n = symbolic.symbol("division_cache_n")
    with mock.patch.object(symbolic, "as_integers", wraps=symbolic.as_integers) as walked:
        verdicts = [symbolic.integral_quotient(n / 7) for _ in range(3)]
    assert verdicts == [False, False, False]
    assert walked.call_count == 1


def test_a_division_is_split_once():
    n = symbolic.symbol("division_cache_m")
    with mock.patch.object(sympy, "cancel", wraps=sympy.cancel) as cancelled:
        first = symbolic.split_divisible_terms(n + 8, sympy.Integer(7))
        calls = cancelled.call_count
        assert symbolic.split_divisible_terms(n + 8, sympy.Integer(7)) == first
    assert cancelled.call_count == calls


if __name__ == "__main__":
    test_a_quotient_is_decided_once()
    test_a_division_is_split_once()
