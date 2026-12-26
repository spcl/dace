# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fusing a map that reads a whole array with one that writes it races: the equal-subset exemption needs the map
parameter in the subset (mg_vcycle's smoother: a stencil sweep into ``th``, then ``uh = th``)."""

import numpy as np

import dace
from dace.sdfg.graph import SubgraphView
from dace.transformation.subgraph import SubgraphFusion

N = dace.symbol("N")


@dace.program
def whole_array_read_then_write(A: dace.float64[N]):
    T = np.empty([N], dtype=np.float64)
    for i in dace.map[0:N]:
        with dace.tasklet:
            a << A[0:N]
            t >> T[i]
            t = a[(i + 1) % N]
    for i in dace.map[0:N]:
        with dace.tasklet:
            t << T[i]
            a >> A[0:N]
            a[i] = t


@dace.program
def element_read_then_write(A: dace.float64[N]):
    T = np.empty([N], dtype=np.float64)
    for i in dace.map[0:N]:
        with dace.tasklet:
            a << A[i]
            t >> T[i]
            t = a * 2
    for i in dace.map[0:N]:
        with dace.tasklet:
            t << T[i]
            a >> A[i]
            a = t + 1


def fusible(program) -> bool:
    sdfg = program.to_sdfg(simplify=True)
    state = sdfg.node(0)
    return SubgraphFusion().can_be_applied(sdfg, SubgraphView(state, state.nodes()))


def test_whole_array_read_and_write_do_not_fuse():
    assert not fusible(whole_array_read_then_write)


def test_same_element_read_and_write_fuse():
    assert fusible(element_read_then_write)


if __name__ == "__main__":
    test_whole_array_read_and_write_do_not_fuse()
    test_same_element_read_and_write_fuse()
