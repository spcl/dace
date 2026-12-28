# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loops the scan lifts read, canonicalized and compared with the same loop in NumPy."""

import numpy as np

import dace
from dace.libraries.standard.nodes.scan import Scan
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")


def check(program, reference, symbols: dict, **arrays) -> int:
    """Canonicalize ``program``, compare every array with ``reference``'s, and return how many scans it holds."""
    sdfg = program.to_sdfg(simplify=False)
    canonicalize(sdfg)
    sdfg.validate()
    expected = {name: value.copy() for name, value in arrays.items()}
    reference(**expected)
    sdfg(**arrays, **symbols)
    for name, value in arrays.items():
        assert np.allclose(value, expected[name]), name
    return sum(isinstance(found[0], Scan) for found in sdfg.all_nodes_recursive())


def random(seed: int, *shape: int) -> np.ndarray:
    return np.random.default_rng(seed).random(shape)


@dace.program
def shared_factor(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N], a: dace.float64[N], b: dace.float64[N]):
    c = x * 0.5
    for i in range(1, N):
        a[i] = c[i] * a[i - 1] + y[i]
        b[i] = c[i] * b[i - 1] + z[i]


# Reproducer (never remove): splitting two recurrences renamed a factor filled before the loop, so both read
# uninitialized memory (canonicalize review scans-0)
def test_split_recurrences_keep_a_factor_filled_before_the_loop():
    def reference(x, y, z, a, b):
        for i in range(1, len(x)):
            a[i] = 0.5 * x[i] * a[i - 1] + y[i]
            b[i] = 0.5 * x[i] * b[i - 1] + z[i]

    arrays = dict(x=random(0, 7), y=random(1, 7), z=random(2, 7), a=random(3, 7), b=random(4, 7))
    assert check(shared_factor, reference, {"N": 7}, **arrays) == 2


if __name__ == "__main__":
    test_split_recurrences_keep_a_factor_filled_before_the_loop()
