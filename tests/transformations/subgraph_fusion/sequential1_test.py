# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from util import fusion

import dace

N = dace.symbol("N")


@dace.program
def subgraph_fusion_sequential(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):

    for i in dace.map[0:N]:
        with dace.tasklet:
            in1 << A[i]
            out1 >> B[i]
            out1 = in1 + 1

    for i in dace.map[0:N]:
        with dace.tasklet:
            in1 << B[i]
            out1 >> C[i]
            out1 = in1 + 1


@pytest.mark.parametrize("transient_b", [False, True])
def test_sequential(transient_b):
    N = 1000

    sdfg = subgraph_fusion_sequential.to_sdfg()
    sdfg.name = f"subgraph_fusion_sequential_transient_{transient_b}"
    if transient_b:
        sdfg.arrays["B"].transient = True
    state = sdfg.nodes()[0]

    A = np.random.rand(N).astype(np.float64)
    B = np.random.rand(N).astype(np.float64)
    C1 = np.random.rand(N).astype(np.float64)
    C2 = np.random.rand(N).astype(np.float64)

    kwargs = {"A": A, "N": N} if transient_b else {"A": A, "B": B, "N": N}

    csdfg = sdfg.compile()
    csdfg(C=C1, **kwargs)
    del csdfg

    fusion(sdfg, state)
    csdfg = sdfg.compile()
    csdfg(C=C2, **kwargs)

    assert np.allclose(C1, C2)


if __name__ == "__main__":
    test_sequential(False)
    test_sequential(True)
