# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import dace
from dace.sdfg.validation import InvalidSDFGEdgeError


@dace.program
def dace_func(
    X: dace.float32[4, 5],
    Y: dace.float32[4, 3],
    W: dace.float32[4, 3],
    S: dace.float32[1],
):
    Xt = np.transpose(X)
    YW = W * Y
    Z = Xt @ YW

    @dace.map(_[0:5, 0:3])
    def summap(i, j):
        s >> S(1, lambda x, y: x + y)[0]
        z << Z[i, j]
        s = log(z + 1)


def test_regression():
    dace_func.to_sdfg()


def test_an_index_negative_by_its_facts_never_wraps():
    """``A[-i]`` with ``i >= 1`` and ``A[-M:]`` with ``M > 0`` keep their spelling, and validation rejects them."""
    # Reproducer: the frontend rewrote both from the facts into ``A[10 - i]`` and ``A[10 - M:10]``.
    M = dace.symbol("M", dace.int64, positive=True)

    @dace.program
    def indexed(A: dace.float64[10], B: dace.float64[10]):
        for i in range(1, 5):
            B[i] = A[-i]

    @dace.program
    def sliced(A: dace.float64[10]):
        A[-M:] = 7.0

    for program, spelling in ((indexed, "A[-i]"), (sliced, "A[-M:10]")):
        sdfg = program.to_sdfg(simplify=False)
        assert [edge for edge, parent in sdfg.all_edges_recursive() if str(edge.data).startswith(spelling)]
        with pytest.raises(InvalidSDFGEdgeError, match="negative out-of-bounds"):
            sdfg.validate()


if __name__ == "__main__":
    test_regression()
    test_an_index_negative_by_its_facts_never_wraps()
