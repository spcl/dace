# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A two-dimensional arg-reduce that covers its whole array becomes one flat arg-reduce."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize import pipeline as canon

N = dace.symbol("N", dtype=dace.int64)


def test_a_two_dimensional_argmax_lifts():
    """TSVC s3110: the nest covers the whole array, so a flat arg-reduce is equivalent."""

    @dace.program
    def argmax_2d(aa: dace.float64[N, N], bb: dace.float64[1]):
        maxv = aa[0, 0]
        xindex = 0
        yindex = 0
        for i in range(N):
            for j in range(N):
                if aa[i, j] > maxv:
                    maxv = aa[i, j]
                    xindex = i
                    yindex = j
        bb[0] = maxv + float(xindex) + float(yindex)

    sdfg = argmax_2d.to_sdfg(simplify=False)
    canon.canonicalize(sdfg)
    libs = [
        type(n).__name__
        for g in sdfg.all_sdfgs_recursive()
        for st in g.states()
        for n in st.nodes()
        if isinstance(n, nodes.LibraryNode)
    ]
    loops = sum(
        1
        for g in sdfg.all_sdfgs_recursive()
        for b in g.all_control_flow_regions(recursive=True)
        if isinstance(b, LoopRegion)
    )
    assert "ArgReduce" in libs, f"the 2-D argmax stayed sequential (libs={libs}, loops={loops})"
    assert loops == 0, f"a sequential loop survived (loops={loops})"

    n = 48
    rng = np.random.default_rng(7)
    aa = rng.random((n, n))
    flat = int(np.argmax(aa))
    want = aa.max() + float(flat // n) + float(flat % n)
    got = np.zeros(1)
    sdfg(aa=aa, bb=got, N=n)
    assert np.isclose(got[0], want), f"{got[0]} != {want}"


if __name__ == "__main__":
    test_a_two_dimensional_argmax_lifts()
