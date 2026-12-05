# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""An interstate ``nb = (n + 255) / 256`` keeps C's truncation through canonicalization (QE newdxx's block count)."""

import numpy as np

import dace
from dace import symbolic
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.truncate_interstate_divisions import TruncateInterstateIntegerDivisions


def block_count_sdfg(dtype: dace.typeclass) -> dace.SDFG:
    """``nb = (n + 255) / 256`` on an interstate edge, then ``out[i - 1] = 1`` for ``i = 1 .. nb``."""
    sdfg = dace.SDFG("interstate_block_count_" + dtype.to_string())
    sdfg.add_symbol("n", dtype)
    sdfg.add_array("out", [8], dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("blocks", "i <= nb", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"nb": "(n + 255) / 256"}))
    body = loop.add_state("body", is_start_block=True)
    mark = body.add_tasklet("mark", {}, {"m"}, "m = 1")
    body.add_edge(mark, "m", body.add_write("out"), None, dace.Memlet("out[i - 1]"))
    return sdfg


def block_count(sdfg: dace.SDFG) -> str:
    (assignment,) = [e.data.assignments["nb"] for e in sdfg.all_interstate_edges() if "nb" in e.data.assignments]
    return assignment


def test_integer_division_on_an_edge_truncates():
    sdfg = block_count_sdfg(dace.int32)
    assert TruncateInterstateIntegerDivisions().apply_pass(sdfg, {}) == 1
    count = symbolic.pystr_to_symbolic(block_count(sdfg))
    n = symbolic.symbol("n")
    assert [count.subs(n, value) for value in (256, 300, -300)] == [1, 2, 0]


def test_float_division_on_an_edge_stays():
    sdfg = block_count_sdfg(dace.float64)
    assert TruncateInterstateIntegerDivisions().apply_pass(sdfg, {}) is None
    assert block_count(sdfg) == "(n + 255) / 256"


def test_canonicalized_block_loop_runs_its_block_count():
    sdfg = block_count_sdfg(dace.int32)
    canonicalize(sdfg)
    for count in (256, 257):
        out = np.zeros(8, np.int64)
        sdfg(n=np.int32(count), out=out)
        assert out.sum() == (count + 255) // 256, count


if __name__ == "__main__":
    test_integer_division_on_an_edge_truncates()
    test_float_division_on_an_edge_stays()
    test_canonicalized_block_loop_runs_its_block_count()
