# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import dace
from dace.transformation.interstate.loop_peeling import LoopPeeling
from dace.transformation.interstate.loop_unroll import LoopUnroll
from tests.sdfg.cfg_list_checks import assert_cfg_list_as_after_a_reset, loop_over_nested_sdfg, record_tree_resets


@dace.program
def tounroll(A: dace.float64[20], B: dace.float64[20]):
    for i in range(5):
        for j in dace.map[0:20]:
            with dace.tasklet:
                a << A[j]
                b_in << B[j]
                b_out >> B[j]
                b_out = b_in + a * i


def regression(A, B):
    result = np.zeros_like(B)
    result[:] = B
    for i in range(5):
        result += A * i
    return result


def test_unroll():
    sdfg: dace.SDFG = tounroll.to_sdfg()
    sdfg.simplify()
    assert len(sdfg.nodes()) == 1
    sdfg.apply_transformations(LoopUnroll)
    # LoopUnroll prepends an empty predecessor state when the unrolled loop is the graph's own
    # start block (avoids an ambiguous start block after unrolling) -- +1 past the 5*2 body nodes.
    assert len(sdfg.nodes()) == 5 * 2 + 1
    sdfg.simplify()
    assert len(sdfg.nodes()) == 1
    A = np.random.rand(20)
    B = np.random.rand(20)
    reg = regression(A, B)

    # HACK: Workaround to deal with bug in frontend (See PR #161)
    if "i" in sdfg.symbols:
        del sdfg.symbols["i"]

    sdfg(A=A, B=B)
    assert np.allclose(B, reg)


def test_peeling_start():
    sdfg: dace.SDFG = tounroll.to_sdfg()
    sdfg.simplify()
    assert len(sdfg.nodes()) == 1
    sdfg.apply_transformations(LoopPeeling, dict(count=2))
    assert len(sdfg.nodes()) == 3
    A = np.random.rand(20)
    B = np.random.rand(20)
    reg = regression(A, B)

    # HACK: Workaround to deal with bug in frontend (See PR #161)
    if "i" in sdfg.symbols:
        del sdfg.symbols["i"]

    sdfg(A=A, B=B)
    assert np.allclose(B, reg)


def test_peeling_end():
    sdfg: dace.SDFG = tounroll.to_sdfg()
    sdfg.simplify()
    assert len(sdfg.nodes()) == 1
    sdfg.apply_transformations(LoopPeeling, dict(count=2, begin=False))
    assert len(sdfg.nodes()) == 3
    A = np.random.rand(20)
    B = np.random.rand(20)
    reg = regression(A, B)

    # HACK: Workaround to deal with bug in frontend (See PR #161)
    if "i" in sdfg.symbols:
        del sdfg.symbols["i"]

    sdfg(A=A, B=B)
    assert np.allclose(B, reg)


def test_peeling_end_no_loop_symbol_leak():
    """Back-peeling must anchor each peeled iteration on the concrete loop end
    (``end``, ``end - stride``, ...) rather than the loop variable. Otherwise the
    loop-defined iteration symbol stays live in the peeled-after region, which
    blocks downstream LoopToMap. Peel a symbolic-bound loop and assert the loop
    variable does not appear in any peeled-after interstate edge or block."""
    N = dace.symbol("N")

    @dace.program
    def symbolic_loop(A: dace.float64[N], B: dace.float64[N]):
        for i in range(N):
            A[i] = B[i] * 2.0

    sdfg: dace.SDFG = symbolic_loop.to_sdfg(simplify=True)
    loop = next(n for n in sdfg.nodes() if isinstance(n, dace.sdfg.state.LoopRegion))
    loop_var = loop.loop_variable
    # Symbolic-bound loops are rejected by LoopUnroll's constant-size gate, so peel
    # directly with ``verify=False`` (the same path LoopPeelingPass uses), and
    # keep the peeled iterations as distinct regions so the symbol-leak contract is
    # inspectable.
    LoopPeeling().apply_to(
        sdfg=sdfg, loop=loop, verify=False, options={"count": 2, "begin": False, "inline_iterations": False}
    )

    # ``LoopPeeling`` now emits each peeled iter as either a ``ControlFlowRegion``
    # (multi-state body) or a flat ``SDFGState`` directly in the parent graph
    # (single-state body, the case here). Either shape must hold the
    # no-loop-symbol-leak contract.
    peeled = [
        n
        for n in sdfg.nodes()
        if isinstance(n, (dace.sdfg.state.ControlFlowRegion, dace.sdfg.state.SDFGState)) and n is not loop
    ]
    assert peeled, "back-peel must produce peeled-after regions or states"

    def _iter_interstate_edges(block):
        if isinstance(block, dace.sdfg.state.ControlFlowRegion):
            yield from block.all_interstate_edges()

    def _iter_states(block):
        if isinstance(block, dace.sdfg.state.ControlFlowRegion):
            yield from block.states()
        elif isinstance(block, dace.sdfg.state.SDFGState):
            yield block

    for region in peeled:
        for edge in _iter_interstate_edges(region):
            assert loop_var not in edge.data.free_symbols, f"peeled region {region.label} leaks loop symbol {loop_var}"
        for state in _iter_states(region):
            for e in state.edges():
                if e.data.data is not None:
                    assert loop_var not in set(map(str, e.data.subset.free_symbols)), (
                        f"peeled subset in {region.label} leaks loop symbol {loop_var}"
                    )

    A = np.random.rand(8)
    B = np.random.rand(8)
    ref = B * 2.0
    sdfg(A=A, B=B, N=8)
    assert np.allclose(A, ref)


def test_peeling_single_state_body_emits_flat_states():
    """When the loop body is a SINGLE ``SDFGState``, ``LoopPeeling`` must
    emit each peeled iteration as a flat ``SDFGState`` directly in the
    parent graph (no wrapping ``ControlFlowRegion``). Downstream
    ``StateFusionExtended`` handles fusion between the peeled state and
    the remainder via interstate edges, the same way it handles any other
    adjacent state pair."""
    N = dace.symbol("N")

    @dace.program
    def single_state_body(A: dace.float64[N], B: dace.float64[N]):
        for i in range(N):
            B[i] = A[i] * 2.0

    sdfg = single_state_body.to_sdfg(simplify=True)
    loop = next(n for n in sdfg.nodes() if isinstance(n, dace.sdfg.state.LoopRegion))
    LoopPeeling().apply_to(sdfg=sdfg, loop=loop, verify=False, options={"count": 2, "begin": True})

    peeled_states = [
        n
        for n in sdfg.nodes()
        if isinstance(n, dace.sdfg.state.SDFGState)
        and not isinstance(n, dace.sdfg.state.ControlFlowRegion)
        and n.label.startswith(loop.label + "_")
    ]
    assert len(peeled_states) == 2, f"expected 2 flat peeled SDFGStates, got {len(peeled_states)}"

    A = np.arange(8, dtype=np.float64) + 0.5
    B = np.zeros(8, dtype=np.float64)
    sdfg(A=A, B=B, N=8)
    assert np.allclose(B, A * 2.0)


def test_peeling_multi_state_body_emits_cfr_with_deepcopied_edges():
    """When the loop body has MULTIPLE states (interstate edges inside the
    body), ``LoopPeeling`` must emit each peeled iteration as a
    ``ControlFlowRegion`` (the body's internal interstate edges live with
    the iter). Cloning uses ``copy.deepcopy`` on each block and an
    ``{old: new}`` map to remap edge endpoints; the original loop body and
    the peeled-iter clones must remain disjoint graph objects."""
    sdfg = dace.SDFG("multi_state_body_peel")
    sdfg.add_symbol("N", dace.int64)
    N = dace.symbol("N")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)

    pre = sdfg.add_state("pre", is_start_block=True)
    loop = dace.sdfg.state.LoopRegion(
        "peelme", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    body1 = loop.add_state("body1", is_start_block=True)
    body2 = loop.add_state("body2")
    loop.add_edge(body1, body2, dace.InterstateEdge())
    a_r = body1.add_read("A")
    t_w = body1.add_write("t")
    cp = body1.add_tasklet("cp1", {"_in"}, {"_out"}, "_out = _in + 1.0")
    body1.add_edge(a_r, None, cp, "_in", dace.Memlet("A[i]"))
    body1.add_edge(cp, "_out", t_w, None, dace.Memlet("t[i]"))
    t_r = body2.add_read("t")
    b_w = body2.add_write("B")
    cp2 = body2.add_tasklet("cp2", {"_in"}, {"_out"}, "_out = _in * 2.0")
    body2.add_edge(t_r, None, cp2, "_in", dace.Memlet("t[i]"))
    body2.add_edge(cp2, "_out", b_w, None, dace.Memlet("B[i]"))
    sdfg.validate()

    LoopPeeling().apply_to(sdfg=sdfg, loop=loop, verify=False, options={"count": 2, "begin": True})

    peeled_cfrs = [
        n
        for n in sdfg.nodes()
        if isinstance(n, dace.sdfg.state.ControlFlowRegion) and n is not loop and n.label.startswith(loop.label + "_")
    ]
    assert len(peeled_cfrs) == 2, f"expected 2 peeled CFRs for multi-state body, got {len(peeled_cfrs)}"
    for cfr in peeled_cfrs:
        body_states = [n for n in cfr.nodes() if isinstance(n, dace.sdfg.state.SDFGState)]
        assert len(body_states) == 2, f"multi-state body must yield 2 states per peeled iter, got {len(body_states)}"
        # And no node identity is shared with the original loop body.
        loop_body_state_ids = {id(b) for b in loop.nodes()}
        for s in body_states:
            assert id(s) not in loop_body_state_ids, "peeled iter must be a deepcopy, not aliased"

    n = 6
    A = np.arange(n, dtype=np.float64) + 1.0
    B = np.zeros(n, dtype=np.float64)
    sdfg(A=A, B=B, N=n)
    # B[i] = (A[i] + 1) * 2 for each i
    assert np.allclose(B, (A + 1.0) * 2.0)


def test_peeling_preserves_map_entry_exit_identity():
    """A scope's entry and exit must keep sharing ONE Map object across a peel. Cloning the body's
    nodes against separate deepcopy memos hands them two, which validate() does not catch and
    which codegen then turns into an unbalanced map scope (a `}` with no `{`)."""
    sdfg: dace.SDFG = tounroll.to_sdfg()
    sdfg.simplify()
    sdfg.apply_transformations(LoopPeeling, dict(count=2))

    split = [
        (state.label, exit_node.map.label)
        for state in sdfg.states()
        for exit_node in state.nodes()
        if isinstance(exit_node, dace.sdfg.nodes.MapExit) and state.entry_node(exit_node).map is not exit_node.map
    ]
    assert not split, f"MapEntry.map is not MapExit.map in {split}"


def counting_loop_sdfg(name: str, init: str, condition: str, update: str, inverted: bool = False) -> dace.SDFG:
    """``A[i] += 1`` in the loop, then ``B[0] = i``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [1], dace.int64)
    loop = dace.sdfg.state.LoopRegion(
        "l", condition, "i", init, update, inverted=inverted, update_before_condition=True
    )
    first = sdfg.add_state("first", is_start_block=True)
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    add = body.add_tasklet("add", {"a"}, {"o"}, "o = a + 1")
    body.add_edge(body.add_read("A"), None, add, "a", dace.Memlet("A[i]"))
    body.add_edge(add, "o", body.add_write("A"), None, dace.Memlet("A[i]"))
    after = sdfg.add_state_after(loop, "after")
    last = after.add_tasklet("last", {}, {"o"}, "o = i")
    after.add_edge(last, "o", after.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


def run_counting_loop(sdfg: dace.SDFG) -> tuple[list, int]:
    counts, last = np.zeros(20), np.zeros(1, np.int64)
    sdfg(A=counts, B=last)
    return counts.tolist(), int(last[0])


# Reproducer (never remove): a back peel of range(0, 9, 3) ran iterate 8 instead of 6 and left the last iterate in i
@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize(
    "init, condition, update",
    [("i = 0", "i < 9", "i = i + 3"), ("i = 11", "i > 0", "i = i - 4"), ("i = 2", "i <= 6", "i = i + 1")],
)
def test_back_peeling_keeps_the_iterates_and_the_last_value(init, condition, update, count, guarded):
    want = run_counting_loop(counting_loop_sdfg("back_peel_reference", init, condition, update))
    sdfg = counting_loop_sdfg("back_peel", init, condition, update)
    applied = sdfg.apply_transformations(LoopPeeling, dict(count=count, begin=False, guarded=guarded))
    assert applied == 1
    assert run_counting_loop(sdfg) == want


# Reproducer (never remove): a peel ran iterations the loop does not have, and one more of a do-while (LoopPeeling)
@pytest.mark.parametrize("begin", [True, False])
@pytest.mark.parametrize("condition, inverted, count", [("i < 1", False, 3), ("i < 0", False, 1), ("i < 5", True, 5)])
def test_peeling_refuses_more_iterations_than_the_loop_runs(begin, condition, inverted, count):
    sdfg = counting_loop_sdfg("peel_too_many", "i = 0", condition, "i = i + 1", inverted)
    assert sdfg.apply_transformations(LoopPeeling, dict(count=count, begin=begin)) == 0


# Reproducer (never remove): a back peel of a loop whose body lowers the bound ran an iteration twice (LoopPeeling)
def test_back_peeling_refuses_a_bound_the_body_changes():
    sdfg = counting_loop_sdfg("peel_moving_bound", "i = 0", "i < n", "i = i + 1")
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, dace.sdfg.state.LoopRegion))
    sdfg.add_symbol("n", dace.int64)
    loop.add_state_after(loop.start_block, "lower", assignments={"n": "n - 1"})

    with pytest.raises(ValueError, match="changes the bound"):
        LoopPeeling().apply_to(sdfg=sdfg, loop=loop, verify=False, options={"count": 1, "begin": False})


# Reproducer (never remove): a front peel from a symbolic start raised TypeError out of apply (LoopPeeling)
def test_front_peeling_refuses_a_symbolic_start():
    sdfg = counting_loop_sdfg("peel_symbolic_start", "i = n", "i > n - 8", "i = i - 3")
    sdfg.add_symbol("n", dace.int64)
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, dace.sdfg.state.LoopRegion))

    assert sdfg.apply_transformations(LoopPeeling, dict(count=1)) == 0
    with pytest.raises(ValueError, match="not a constant"):
        LoopPeeling().apply_to(sdfg=sdfg, loop=loop, verify=False, options={"count": 1, "begin": True})


if __name__ == "__main__":
    test_peeling_preserves_map_entry_exit_identity()
    test_unroll()
    test_peeling_start()
    test_peeling_end()
    test_peeling_end_no_loop_symbol_leak()
    test_peeling_single_state_body_emits_flat_states()
    test_peeling_multi_state_body_emits_cfr_with_deepcopied_edges()


@pytest.mark.parametrize(
    "start, condition, step, expected",
    [
        (0, "i < 10", "i + 1", list(range(0, 10, 1))),
        (0, "i < 10", "i + 3", list(range(0, 10, 3))),
        (9, "i > -1", "i - 1", list(range(9, -1, -1))),
        (9, "i > -1", "i - 3", list(range(9, -1, -3))),
        (9, "i >= 0", "i - 1", list(range(9, -1, -1))),
        (5, "i <= 5", "i + 1", [5]),
    ],
)
def test_unroll_covers_every_iteration(start, condition, step, expected):
    """get_loop_end reports the last value the iterate actually takes, so the past-the-end bound
    is one step FURTHER along the direction of travel: +1 counting up, -1 counting down. A
    hardcoded +1 made every decrementing loop stop short -- `i = 9; i > -1; i -= 1` unrolled 8
    of its 10 iterations, dropping the last two silently, with a valid SDFG to show for it."""
    sdfg = dace.SDFG(f"unroll_{start}_{step.replace(' ', '').replace('-', 'm').replace('+', 'p')}")
    sdfg.add_array("A", [10], dace.float64)
    loop = dace.sdfg.state.LoopRegion("l", condition, "i", f"i = {start}", f"i = {step}")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("write", {}, {"o"}, "o = 1.0")
    body.add_edge(tasklet, "o", body.add_write("A"), None, dace.Memlet("A[i]"))

    assert sdfg.apply_transformations_repeated([LoopUnroll]) == 1

    A = np.zeros([10])
    sdfg(A=A)
    written = sorted(int(i) for i, v in enumerate(A) if v != 0)
    assert written == sorted(expected)


def test_unroll_negative_iterate_produces_valid_labels():
    """Iteration regions are named after the iterate value, and a negative int renders a bare '-',
    which is not a legal identifier -- a descending loop that crosses zero produced state names
    like 'l_i-1_body' and failed validation outright."""
    sdfg = dace.SDFG("negiter")
    sdfg.add_array("A", [9], dace.float64)
    loop = dace.sdfg.state.LoopRegion("l", "i > -5", "i", "i = 4", "i = i - 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("w", {}, {"o"}, "o = 1.0")
    body.add_edge(tasklet, "o", body.add_write("A"), None, dace.Memlet("A[i + 4]"))

    assert sdfg.apply_transformations_repeated([LoopUnroll]) == 1
    assert all(dace.dtypes.validate_name(n.label) for n in sdfg.nodes())

    A = np.zeros([9])
    sdfg(A=A)
    assert np.all(A == 1.0)


@dace.program
def unroll_view_rows(A: dace.float64[6, 8]):
    for i in range(6):
        v = A[i, :]
        v[:] = v + 1.0


def test_unroll_gives_each_copy_its_own_view():
    """A View owns no storage: codegen emits its binding once, at the descriptor's allocation site.
    Unrolled copies that share one View descriptor therefore share the FIRST iteration's binding
    and every copy reads and writes row 0 -- silent wrong numbers on a graph that validates."""
    sdfg = unroll_view_rows.to_sdfg(simplify=False)
    before = {n for n, d in sdfg.arrays.items() if isinstance(d, dace.data.View)}
    assert sdfg.apply_transformations(LoopUnroll, validate=False) == 1
    sdfg.validate()

    after = {n for n, d in sdfg.arrays.items() if isinstance(d, dace.data.View)}
    assert len(after) == 6 * len(before)
    for state in sdfg.states():
        named = {n.data for n in state.data_nodes() if isinstance(sdfg.arrays[n.data], dace.data.View)}
        assert len(named) <= len(before)

    A = np.arange(48, dtype=np.float64).reshape(6, 8).copy()
    expected = A + 1.0
    sdfg(A=A)
    assert np.allclose(A, expected)


@pytest.mark.parametrize("begin", [True, False])
@pytest.mark.parametrize("multi_state", [False, True])
def test_peeling_keeps_the_cfg_list_in_place(monkeypatch, multi_state, begin):
    """Every peeled iteration used to rebuild the CFG list of the whole tree; the graph operations keep it."""
    sdfg = loop_over_nested_sdfg(multi_state)
    loop = next(n for n in sdfg.nodes() if isinstance(n, dace.sdfg.state.LoopRegion))
    regions = len(sdfg.cfg_list)
    resets = record_tree_resets(monkeypatch, lambda root: root is sdfg)
    LoopPeeling().apply_to(sdfg=sdfg, loop=loop, verify=False, options={"count": 2, "begin": begin})
    assert resets == []
    peeled = 2 * (regions - 1) if multi_state else 2 * (regions - 2)
    assert len(sdfg.cfg_list) == regions + peeled, [r.label for r in sdfg.cfg_list]
    assert_cfg_list_as_after_a_reset(sdfg)
    sdfg.validate()
