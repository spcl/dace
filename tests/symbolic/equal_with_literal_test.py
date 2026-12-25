# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``symbolic.equal`` compares lengths by default; a literal side is never asserted positive."""

import dace
from dace import symbolic

M = dace.symbol("M")


# Reproducer: equal(M, 0) asserted 0 positive and raised "Inconsistent assumptions" (velocity_tendencies, cloudsc
# tridiagonal, hybrid sparse canonicalization)
def test_a_literal_zero_or_negative_side_does_not_raise():
    for first, second in ((M, 0), (0, M), (M - 1, 0), (-1, M)):
        assert symbolic.equal(first, second) is not True


def test_equal_lengths_still_compare():
    assert symbolic.equal(M, M) is True
    assert symbolic.equal(M + 1, M) is False
    assert symbolic.equal(4, 4) is True


if __name__ == "__main__":
    test_a_literal_zero_or_negative_side_does_not_raise()
    test_equal_lengths_still_compare()


# Reproducer: provably_equal raised AttributeError on a SymExpr range extent (column_lane_kernels.lane_axis,
# block_private_scatter_test symbolic extent)
def test_provably_equal_reads_a_symexpr_by_its_main_expression():
    n = dace.symbol("N")
    extent = symbolic.SymExpr(n + 1, n + 2)
    assert symbolic.provably_equal(extent, n + 1)
    assert not symbolic.provably_equal(extent, n + 2)
