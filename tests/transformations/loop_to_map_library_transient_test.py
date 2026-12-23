# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A loop whose body calls a library node on a buffer of symbolic size is a map with the buffer private to each
iteration, whichever library the node lowers to."""

import numpy as np

import dace
from dace.libraries.blas import Gemm
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target

N = dace.symbol("N", dtype=dace.int64, positive=True)
B = dace.symbol("B", dtype=dace.int64, positive=True)


@dace.program
def inverses(a: dace.float64[N, B, B], b: dace.float64[N, B, B], out: dace.float64[N, B, B]):
    """The shape of an energy loop (QuaTrEx RGF): invert a block, multiply, write the point's output."""
    m = np.zeros((B, B), dtype=np.float64)
    for i in range(N):
        m[:] = a[i, :, :]
        inverse = np.linalg.inv(m)
        out[i, :, :] = inverse @ b[i, :, :]


def test_a_library_call_into_a_symbolic_size_buffer_keeps_its_loop_a_map():
    sdfg = dace.SDFG("library_buffer_in_a_loop")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("B", dace.int64)
    sdfg.add_array("a", ["N", "B", "B"], dace.float64)
    sdfg.add_array("out", ["N", "B", "B"], dace.float64)
    sdfg.add_transient("tmp", ["B", "B"], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    square = Gemm("square")
    square.implementation = "OpenBLAS"
    body.add_node(square)
    read, tmp = body.add_read("a"), body.add_access("tmp")
    for connector in ("_a", "_b"):
        body.add_edge(read, None, square, connector, dace.Memlet("a[i, 0:B, 0:B]"))
    body.add_edge(square, "_c", tmp, None, dace.Memlet("tmp[0:B, 0:B]"))
    body.add_nedge(tmp, body.add_write("out"), dace.Memlet("tmp[0:B, 0:B] -> [i, 0:B, 0:B]"))
    sdfg.validate()
    assert sdfg.apply_transformations(LoopToMap) == 1
    sdfg.validate()


def test_a_loop_of_block_inverses_shares_out_its_points():
    sdfg = inverses.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    finalize_for_target(sdfg, "cpu", validate=True)
    top = [
        n
        for state in sdfg.states()
        for n in state.scope_children()[None]
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dace.ScheduleType.CPU_Multicore
    ]
    assert [str(n.map.range.size()[0]) for n in top] == ["N"]
    rng = np.random.default_rng(0)
    n, size = 6, 5
    a = rng.random((n, size, size)) + size * np.eye(size)
    b = rng.random((n, size, size))
    out = np.zeros((n, size, size))
    sdfg(a=a, b=b, out=out, N=n, B=size)
    np.testing.assert_allclose(out, np.linalg.inv(a) @ b)


if __name__ == "__main__":
    test_a_library_call_into_a_symbolic_size_buffer_keeps_its_loop_a_map()
    test_a_loop_of_block_inverses_shares_out_its_points()
