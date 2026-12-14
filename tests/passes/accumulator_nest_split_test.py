# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Several running sums over a perfect loop nest split into one nest per sum, each a ``Reduce``.

cp2k trs4 sums three traces over a delinearized ``(3 * n_block_rows, block_size, block_size)`` nest inside its
purification loop, which breaks once converged. Left whole, the nest ran on one GPU thread.
"""

import numpy as np

import dace
from dace import memlet as mm
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions, ReductionPhase

N = dace.symbol("N")
M = dace.symbol("M")


def loop(label: str, var: str, end: str) -> LoopRegion:
    return LoopRegion(label, f"{var} < {end}", var, f"{var} = 0", f"{var} = {var} + 1")


def traces(breaks: bool) -> dace.SDFG:
    """``for it < 8: sa = sb = 0; for i, j: sa += A[i, j]; sb += B[i, j]; out[it] = sa - sb`` (``break`` at 4)."""
    sdfg = dace.SDFG(f"traces_{breaks}")
    for name in "AB":
        sdfg.add_array(name, [N, M], dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    for name in ("sa", "sb"):
        sdfg.add_array(name, [1], dace.float64, transient=True)
    outer = loop("it_loop", "it", "8")
    sdfg.add_node(outer, is_start_block=True)
    init = outer.add_state("init", is_start_block=True)
    for name in ("sa", "sb"):
        zero = init.add_tasklet(f"zero_{name}", {}, {"o"}, "o = 0.0")
        init.add_edge(zero, "o", init.add_write(name), None, mm.Memlet(f"{name}[0]"))
    rows, cols = loop("i_loop", "i", "N"), loop("j_loop", "j", "M")
    outer.add_node(rows)
    rows.add_node(cols, is_start_block=True)
    body = cols.add_state("body", is_start_block=True)
    for acc, arr in (("sa", "A"), ("sb", "B")):
        add = body.add_tasklet(f"add_{acc}", {"a", "b"}, {"o"}, "o = a + b")
        body.add_edge(body.add_read(acc), None, add, "a", mm.Memlet(f"{acc}[0]"))
        body.add_edge(body.add_read(arr), None, add, "b", mm.Memlet(f"{arr}[i, j]"))
        body.add_edge(add, "o", body.add_write(acc), None, mm.Memlet(f"{acc}[0]"))
    store = outer.add_state("store")
    sub = store.add_tasklet("sub", {"a", "b"}, {"o"}, "o = a - b")
    store.add_edge(store.add_read("sa"), None, sub, "a", mm.Memlet("sa[0]"))
    store.add_edge(store.add_read("sb"), None, sub, "b", mm.Memlet("sb[0]"))
    store.add_edge(sub, "o", store.add_write("out"), None, mm.Memlet("out[it]"))
    outer.add_edge(init, rows, dace.InterstateEdge())
    outer.add_edge(rows, store, dace.InterstateEdge())
    if breaks:
        guard = ConditionalBlock("stop")
        arm = ControlFlowRegion("stop_arm")
        arm.add_node(BreakBlock("stop_break"), is_start_block=True)
        guard.add_branch(CodeBlock("it >= 4"), arm)
        outer.add_node(guard)
        outer.add_edge(store, guard, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def reduces(sdfg: dace.SDFG) -> int:
    return sum(isinstance(node, Reduce) for node, state in sdfg.all_nodes_recursive())


def test_sums_over_a_nest_in_a_breaking_loop_become_reduces():
    sdfg = traces(breaks=True)
    LiftReductions(phase=ReductionPhase.SCALARS).apply_pass(sdfg, {})
    sdfg.validate()
    assert reduces(sdfg) == 2
    assert not any(isinstance(r, LoopRegion) and r.loop_variable == "j" for r in sdfg.all_control_flow_regions())
    rng = np.random.default_rng(0)
    a, b = rng.random((5, 7)), rng.random((5, 7))
    out = np.zeros(8)
    sdfg(A=a, B=b, out=out, N=5, M=7)
    assert np.allclose(out, [a.sum() - b.sum()] * 5 + [0.0] * 3)


def test_sums_over_a_nest_in_a_loop_that_may_be_a_map_stay_whole():
    sdfg = traces(breaks=False)
    LiftReductions(phase=ReductionPhase.SCALARS).apply_pass(sdfg, {})
    assert reduces(sdfg) == 0


def test_sums_over_a_pinned_nest_keep_their_order():
    sdfg = traces(breaks=True)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable in "ij":
            region.pinned_sequential = True
    LiftReductions(phase=ReductionPhase.SCALARS).apply_pass(sdfg, {})
    assert reduces(sdfg) == 0
    assert any(isinstance(r, LoopRegion) and r.loop_variable == "j" for r in sdfg.all_control_flow_regions())


if __name__ == "__main__":
    test_sums_over_a_nest_in_a_breaking_loop_become_reduces()
    test_sums_over_a_nest_in_a_loop_that_may_be_a_map_stay_whole()
    test_sums_over_a_pinned_nest_keep_their_order()
