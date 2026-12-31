# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression test for the removed ``ast.Num``/``ast.Str`` (Python 3.14) code paths."""

import numpy as np

import dace


def test_matmul_expansion_runs_clean():
    @dace.program
    def kernel(A, B, C):
        C[:] = A @ B

    a = np.ones((4, 4), dtype=np.float64)
    b = np.ones((4, 4), dtype=np.float64)
    c = np.zeros((4, 4), dtype=np.float64)
    sdfg = kernel.to_sdfg(a, b, c, simplify=True)
    sdfg.compile()


if __name__ == "__main__":
    test_matmul_expansion_runs_clean()
