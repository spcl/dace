# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A Python loop variable may carry a name the SDFG cannot give a symbol."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize


@dace.program
def loop_over_dace(a: dace.float64[8], b: dace.float64[8]):
    for dace in range(1, 8):  # noqa: F402 -- the name under test
        b[dace] = b[dace - 1] + a[dace] + dace


@dace.program
def loop_over_exp(a: dace.float64[8], b: dace.float64[8]):
    for exp in range(1, 8):
        b[exp] = b[exp - 1] + a[exp] + exp


@dace.program
def loop_over_abs(a: dace.float64[8], b: dace.float64[8]):
    for abs in range(1, 8):
        b[abs] = b[abs - 1] + a[abs] + abs


@dace.program
def loop_over_len(a: dace.float64[8], b: dace.float64[8]):
    for len in range(1, 8):
        b[len] = b[len - 1] + a[len] + len


@dace.program
def loop_over_min(a: dace.float64[8], b: dace.float64[8]):
    for min in range(1, 8):
        b[min] = b[min - 1] + a[min] + min


@dace.program
def loop_over_sum(a: dace.float64[8], b: dace.float64[8]):
    for sum in range(1, 8):
        b[sum] = b[sum - 1] + a[sum] + sum


@dace.program
def exp_read_after_its_loop(b: dace.float64[8]):
    for exp in range(8):
        b[exp] = 1.0
    b[0] = exp


@pytest.mark.parametrize(
    "program", [loop_over_dace, loop_over_exp, loop_over_abs, loop_over_len, loop_over_min, loop_over_sum]
)
@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_a_loop_variable_named_like_a_library_name_computes_the_loop(program, backend: str):
    a, b = np.arange(8.0), np.zeros(8)
    want = np.zeros(8)
    for i in range(1, 8):
        want[i] = want[i - 1] + a[i] + i
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"{sdfg.name}_{backend}"
    canonicalize(sdfg, target="cpu")
    with dace.config.set_temporary("compiler", "backend", value=backend):
        sdfg(a=a, b=b)
    np.testing.assert_allclose(b, want)


def test_the_value_after_such_a_loop_is_its_last_index():
    b = np.zeros(8)
    exp_read_after_its_loop(b)
    np.testing.assert_allclose(b, [7.0] + [1.0] * 7)


if __name__ == "__main__":
    for program in (loop_over_dace, loop_over_exp, loop_over_abs, loop_over_len, loop_over_min, loop_over_sum):
        for backend in ("cpp", "python"):
            test_a_loop_variable_named_like_a_library_name_computes_the_loop(program, backend)
    test_the_value_after_such_a_loop_is_its_last_index()
