# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Slice objects as indices, in both frontends."""

import numpy as np
import pytest

import dace
from dace.config import set_temporary

ROWS = slice(1, 3)

both_frontends = pytest.mark.parametrize("nextgen", (False, True))


@both_frontends
def test_slice_object_keeps_its_axis(nextgen):
    def select(A: dace.float64[5, 4]):
        return A[ROWS][0] + 0.0

    def single_row(A: dace.float64[5, 4]):
        return A[slice(2, 3)][0] + A[ROWS, 1][1]

    A = np.arange(20.0).reshape(5, 4).copy()
    for function in (select, single_row):
        with set_temporary("frontend", "use_nextgen", value=nextgen):
            assert np.array_equal(dace.program(function)(A), function(A))


if __name__ == "__main__":
    pytest.main([__file__])
