# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A trip count and the counter value after a loop follow only from integer loop bounds."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dace.int64)


@dace.program
def count_to_half_argument(n: dace.int64, o: dace.float64[1]):
    i = 0
    while i < n / 2:
        o[0] += 1
        i += 1


@dace.program
def count_to_half_symbol(o: dace.float64[1]):
    i = 0
    while i < N / 2:
        o[0] += 1
        i += 1


@dace.program
def counter_after_half(n: dace.int64, o: dace.float64[32]):
    i = 0
    while i < n / 2:
        o[i] = 1
        i += 1
    o[31] = i


# Reproducer (never remove): `i < n / 2` left the float scalar of the quotient as an undeclared symbol, `i < N / 2`
# counted floor(N / 2) iterations, and the counter after the loop took the value of the quotient.
@pytest.mark.parametrize("n", [-3, 0, 1, 7, 8])
@pytest.mark.parametrize(
    "program,symbol", [(count_to_half_argument, "n"), (count_to_half_symbol, "N"), (counter_after_half, "n")]
)
def test_loop_with_fractional_bound(program, symbol, n):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg)
    trips = max(0, -(-n // 2))
    result = np.zeros(32 if program is counter_after_half else 1)
    sdfg(o=result, **{symbol: n})
    if program is counter_after_half:
        assert result[31] == trips and np.all(result[:trips] == 1)
    else:
        assert result[0] == trips


if __name__ == "__main__":
    for program, symbol in [
        (count_to_half_argument, "n"),
        (count_to_half_symbol, "N"),
        (counter_after_half, "n"),
    ]:
        for n in (-3, 0, 1, 7, 8):
            test_loop_with_fractional_bound(program, symbol, n)
