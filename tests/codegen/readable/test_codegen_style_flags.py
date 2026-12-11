# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the experimental readable CPU generator's fused heap-pointer declaration and
its fixed ``<array>_idx`` helper signature. Only the experimental generator emits the qualified constructs, so
legacy output is unaffected by construction."""

import numpy

import dace
from dace.config import set_temporary

N = dace.symbol("N")


@dace.program
def scaled_twice(A: dace.float64[N], B: dace.float64[N]):
    tmp = numpy.empty(N, dace.float64)  # symbolic-size transient -> heap-allocated pointer
    for i in dace.map[0:N]:
        tmp[i] = A[i] * 2.0
    for i in dace.map[0:N]:
        B[i] = tmp[i] + 1.0


def generate():
    sdfg = scaled_twice.to_sdfg(simplify=True)
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        return "\n".join(obj.code for obj in sdfg.generate_code() if obj.language == "cpp")


def test_heap_ptr_default_emits_restrict():
    code = generate()
    # The fused heap declaration of the transient carries __restrict__.
    assert "double* __restrict__ tmp" in code


def test_index_helpers_are_int64_constexpr():
    """Every ``<array>_idx`` helper computes in ``int64_t`` and is ``static DACE_HDFI constexpr``."""
    helpers = [line for line in generate().splitlines() if "_idx(" in line and "return" in line and "{" in line]
    assert helpers
    for line in helpers:
        assert line.lstrip().startswith("static DACE_HDFI constexpr int64_t "), line


def test_default_compiles_and_runs():
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        A = numpy.random.default_rng(0).random(40)
        B = numpy.zeros(40)
        scaled_twice(A=A, B=B, N=40)
        assert numpy.allclose(B, A * 2.0 + 1.0)


if __name__ == "__main__":
    test_heap_ptr_default_emits_restrict()
    test_index_helpers_are_int64_constexpr()
    test_default_compiles_and_runs()
