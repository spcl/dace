# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Buffer sharing compares every extent with every group's: a pair that differs at a point asks no solver."""

from unittest import mock

import dace
from dace import symbolic
from dace.transformation.passes.transient_reuse import BufferSharing


def test_unequal_extents_ask_no_solver():
    n = symbolic.symbol("extent_n", positive=True)
    halved = symbolic.py_floor(symbolic.py_floor(n - 1, 2) - 1, 2) + 1
    sharing = BufferSharing(dace.SDFG("extents"), ())
    with mock.patch.object(symbolic, "equal", wraps=symbolic.equal) as asked:
        assert not sharing.equal(64 * halved, 96 * halved)
        assert asked.call_count == 0
        assert sharing.equal(64 * halved, halved * 64)
        assert asked.call_count == 1


if __name__ == "__main__":
    test_unequal_extents_ask_no_solver()
