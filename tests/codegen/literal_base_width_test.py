# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``1 << s`` and ``ipow(2, k)`` of a 64-bit count are computed in 64 bits, as in Python and NumPy."""

import numpy as np

import dace
from dace import symbolic
from dace.codegen.common import sym2cpp


@dace.program
def shift_by_argument(A: dace.int64[1], s: dace.int64):
    A[0] = 1 << s


# Reproducer (never remove): ``1 << s`` with an int64 s was computed in 32 bits, 1 << 40 gave 256 (1.2.1)
def test_a_literal_shifted_by_a_64_bit_count_keeps_64_bits():
    A = np.zeros(1, np.int64)
    shift_by_argument(A=A, s=40)
    assert A[0] == 1 << 40


def test_an_integer_power_of_a_literal_takes_the_type_of_its_64_bit_count():
    k = dace.symbol("k", dace.int64, nonnegative=True)
    sdfg = dace.SDFG("literal_ipow")
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("A", [1], dace.int64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "power",
        {"i": "0:1"},
        {},
        f"o = {symbolic.symstr(symbolic.ipow(2, k))}",
        {"o": dace.Memlet("A[i]")},
        external_edges=True,
    )
    A = np.zeros(1, np.int64)
    sdfg(A=A, k=40)
    assert A[0] == 1 << 40
    assert "0 * (k)" in sym2cpp(symbolic.ipow(2, k))


if __name__ == "__main__":
    test_a_literal_shifted_by_a_64_bit_count_keeps_64_bits()
    test_an_integer_power_of_a_literal_takes_the_type_of_its_64_bit_count()
