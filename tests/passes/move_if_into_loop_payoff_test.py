# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""MoveIfIntoLoop's payoff test compares a guarded loop's range with the ranges of the loops beside it."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = (dace.symbol(name) for name in ("N", "M"))


@dace.program
def guard_beside_offset_loop(a: dace.float64[N], b: dace.float64[N], flag: dace.int64):
    for j in range(M, N):
        b[j] = a[j] + 1.0
    if flag > 0:
        for i in range(N):
            a[i] = a[i] * 2.0


def test_loop_bounds_compare_as_values_not_lengths():
    """Reproducer: the ranges were compared as lengths, assumed positive, and the start ``0`` against ``M`` made the
    solver raise ``Inconsistent assumptions`` (velocity_tendencies failed to canonicalize)."""
    sdfg = guard_beside_offset_loop.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    rng = np.random.default_rng(0)
    for flag in (0, 1):
        a, b = rng.random(6), np.zeros(6)
        ref_a, ref_b = a.copy(), b.copy()
        ref_b[2:] = ref_a[2:] + 1.0
        if flag:
            ref_a *= 2.0
        sdfg(a=a, b=b, flag=flag, N=6, M=2)
        assert np.allclose(a, ref_a) and np.allclose(b, ref_b)


if __name__ == "__main__":
    test_loop_bounds_compare_as_values_not_lengths()
