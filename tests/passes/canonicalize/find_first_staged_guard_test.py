# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An early exit whose guard reads a scalar staged from ``d[i]`` lifts to a parallel search, as the symbol guard did."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.find_first import FindFirst
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


@dace.program
def exit_on_negative(a: dace.float64[N], b: dace.float64[N], d: dace.float64[N]):
    for i in range(N):
        if d[i] < 0.0:
            break
        a[i] = a[i] * b[i]


# Reproducer: canonicalize: data guards are scalars (bc41ae53ed); find-first read only symbol guards
@pytest.mark.parametrize("hit", [None, 0, 17, 63])
def test_a_break_on_a_staged_guard_lifts_to_find_first_and_keeps_the_values(hit):
    sdfg = exit_on_negative.to_sdfg(simplify=True)
    sdfg.name = f"exit_on_negative_staged_{hit}"
    canonicalize(sdfg, validate=True, nonnegative_symbols={"N"})
    assert any(isinstance(node, FindFirst) for node, _ in sdfg.all_nodes_recursive())

    rng = np.random.default_rng(7)
    a, b = rng.random(64), rng.random(64)
    d = rng.random(64) + 0.5
    if hit is not None:
        d[hit] = -1.0
    expected = a.copy()
    stop = 64 if hit is None else hit
    expected[:stop] = a[:stop] * b[:stop]
    got = a.copy()
    sdfg(a=got, b=b, d=d, N=64)
    assert np.allclose(got, expected)


if __name__ == "__main__":
    for hit in (None, 0, 17, 63):
        test_a_break_on_a_staged_guard_lifts_to_find_first_and_keeps_the_values(hit)
