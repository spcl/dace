# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression test: loop-carried transients must not trigger the uninitialized-transient warning."""

import warnings

import numpy as np

import dace


def test_loop_carried_transient_no_warning():
    @dace.program
    def kernel(n, out):
        acc = dace.define_local_scalar(dace.float64)
        for i in range(n):
            acc = acc + 1.0
        out[0] = acc

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = kernel.to_sdfg(5, np.zeros(1), simplify=True)
        sdfg.validate()
    assert not [w for w in caught if "Use of uninitialized transient" in str(w.message)], [
        str(w.message) for w in caught
    ]


if __name__ == "__main__":
    test_loop_carried_transient_no_warning()
