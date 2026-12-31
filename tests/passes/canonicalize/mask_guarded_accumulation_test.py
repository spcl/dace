# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The masked-reduction row drops a guard only where the guarded body is an accumulation whose term vanishes with the
coefficient. A guarded store of another value keeps its guard."""

import numpy as np

import dace
from dace import subsets, symbolic
from dace.libraries.standard.nodes.arg_reduce import ArgReduce
from dace.properties import CodeBlock
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.masked import MaskGuards
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
K = dace.symbol("K")
M = dace.symbol("M")


@dace.program
def guarded_argmax(a: dace.float64[N], out: dace.float64[2]):
    maxv = a[0]
    index = 0
    for i in range(N):
        if a[i] > maxv:
            maxv = a[i]
            index = i
    out[0] = maxv
    out[1] = float(index)


@dace.program
def guarded_copy(a: dace.float64[N], b: dace.float64[N], x: dace.float64[4]):
    for i in range(N):
        if a[i] > 0.5:
            x[1] = a[i]
        b[i] = x[1] * 3.0


@dace.program
def guarded_carry(c: dace.float64[N], y: dace.float64[1]):
    t = 1.0
    for k in range(N):
        if c[k] > 0.5:
            y[0] += c[k] * t
            t = c[k]


def indirect_read_program(index_on_edge: bool = False) -> dace.SDFG:
    sdfg = dace.SDFG("guarded_indirect_read")
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_array("X", [1, K], dace.float64)
    sdfg.add_array("c", [K], dace.int64)
    loop = LoopRegion("k_loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    prep = loop.add_state("prep", is_start_block=True)
    cond = ConditionalBlock("guard")
    loop.add_node(cond)
    loop.add_edge(prep, cond, dace.InterstateEdge())

    branch = ControlFlowRegion("guard_body", sdfg=sdfg)
    cond.add_branch(CodeBlock("c[k] > 0"), branch)
    index_state = branch.add_state("index", is_start_block=True)
    state = branch.add_state("update")
    index_assignment = {"index": "c[k] - 1"} if index_on_edge else {}
    branch.add_edge(index_state, state, dace.InterstateEdge(assignments=index_assignment))
    task = state.add_tasklet(
        "update", {"prior": None, "coeff": None, "value": None}, {"out": None}, "out = prior - coeff * value"
    )
    state.add_edge(state.add_read("y"), None, task, "prior", dace.Memlet("y[0]"))
    state.add_edge(state.add_read("c"), None, task, "coeff", dace.Memlet("c[k]"))
    index = symbolic.pystr_to_symbolic("index" if index_on_edge else "c[k] - 1")
    bounds = [(0, 0, 1), (index, index, 1)]
    state.add_edge(state.add_read("X"), None, task, "value", dace.Memlet(data="X", subset=subsets.Range(bounds)))
    state.add_edge(task, "out", state.add_write("y"), None, dace.Memlet("y[0]"))
    return sdfg


def loaded_index_program(columns) -> dace.SDFG:
    """``kk = idx[m]; if d[kk] > 0: y[0] -= d[kk] * X[0, kk]`` with ``X`` holding ``columns`` columns and ``d``
    holding ``K`` entries: the guard reads ``d`` at the loaded index ``kk``, assigned before it (QE's ``ikb``)."""
    sdfg = dace.SDFG(f"guarded_loaded_index_{columns}")
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_array("X", [1, columns], dace.float64)
    sdfg.add_array("d", [K], dace.float64)
    sdfg.add_array("idx", [M], dace.int64)
    loop = LoopRegion("m_loop", "m < M", "m", "m = 0", "m = m + 1")
    sdfg.add_node(loop, is_start_block=True)
    load = loop.add_state("load", is_start_block=True)
    prep = loop.add_state("prep")
    loop.add_edge(load, prep, dace.InterstateEdge(assignments={"kk": "idx[m]"}))
    cond = ConditionalBlock("guard")
    loop.add_node(cond)
    loop.add_edge(prep, cond, dace.InterstateEdge())
    branch = ControlFlowRegion("guard_body", sdfg=sdfg)
    cond.add_branch(CodeBlock("d[kk] > 0"), branch)
    state = branch.add_state("update", is_start_block=True)
    task = state.add_tasklet(
        "update", {"prior": None, "coeff": None, "value": None}, {"out": None}, "out = prior - coeff * value"
    )
    state.add_edge(state.add_read("y"), None, task, "prior", dace.Memlet("y[0]"))
    state.add_edge(state.add_read("d"), None, task, "coeff", dace.Memlet("d[kk]"))
    state.add_edge(state.add_read("X"), None, task, "value", dace.Memlet("X[0, kk]"))
    state.add_edge(task, "out", state.add_write("y"), None, dace.Memlet("y[0]"))
    sdfg.add_symbol("kk", dace.int64)
    return sdfg


def test_a_read_at_the_guards_loaded_index_in_an_equal_extent_needs_no_guard():
    """Access-checked: the guard reads ``d[kk]`` on every path, so ``kk`` indexes ``X``'s ``K`` columns in range."""
    sdfg = loaded_index_program(K)
    assert MaskGuards().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    y, x, d = np.array([1.0]), np.arange(1.0, 5.0).reshape(1, 4).copy(), np.array([0.0, 2.0, -1.0, 3.0])
    idx = np.array([0, 1, 2, 3, 1], dtype=np.int64)
    sdfg(y=y, X=x, d=d, idx=idx, K=4, M=5)
    assert np.isclose(y[0], 1.0 - sum(d[k] * x[0, k] for k in idx if d[k] > 0))


def test_a_read_at_the_guards_loaded_index_in_another_extent_stays_guarded():
    """``X`` holds ``N`` columns: ``d[kk]`` in range says nothing about ``X[0, kk]``."""
    assert MaskGuards().apply_pass(loaded_index_program(N), {}) is None


def guarded_body(name: str, fill, assigned: dict[str, str] | None = None) -> dace.SDFG:
    """``for k: if c[k] > 0.5: <fill>``, where ``fill`` adds the dataflow of the guarded state and ``assigned`` holds
    the symbols set before the guard."""
    sdfg = dace.SDFG(name)
    for array in ("y", "c", "x"):
        sdfg.add_array(array, [K], dace.float64)
    sdfg.add_array("idx", [K], dace.int64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_symbol("kk", dace.int64)
    loop = LoopRegion("k_loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    prep = loop.add_state("prep", is_start_block=True)
    cond = ConditionalBlock("guard")
    loop.add_node(cond)
    loop.add_edge(prep, cond, dace.InterstateEdge(assignments=assigned))
    branch = ControlFlowRegion("guard_body", sdfg=sdfg)
    cond.add_branch(CodeBlock("c[k] > 0.5"), branch)
    fill(branch.add_state("update", is_start_block=True))
    sdfg.validate()
    return sdfg


def subtract_product(state: dace.SDFGState, coefficient: dace.Memlet, stored: str = "y[k]") -> None:
    """``t = c[..]; <stored> -= t * x[k]`` with the copy into ``t`` spelled ``coefficient``."""
    task = state.add_tasklet("update", {"prior", "coeff", "value"}, {"out"}, "out = prior - coeff * value")
    staged = state.add_access("t")
    state.add_edge(state.add_read("c"), None, staged, None, coefficient)
    state.add_edge(staged, None, task, "coeff", dace.Memlet("t[0]"))
    state.add_edge(state.add_read("y"), None, task, "prior", dace.Memlet(stored))
    state.add_edge(state.add_read("x"), None, task, "value", dace.Memlet("x[k]"))
    state.add_edge(task, "out", state.add_write("y"), None, dace.Memlet(stored))


COEFFICIENTS = np.array([0.6, 0.1, 0.4, 2.0, 0.3, -1.0])


def run_guarded(sdfg: dace.SDFG) -> np.ndarray:
    """``y``, all ones before, after ``sdfg`` with ``COEFFICIENTS`` in ``c`` and ``1, 2, ..`` in ``x``."""
    size = len(COEFFICIENTS)
    y = np.ones(size)
    sdfg(y=y, c=COEFFICIENTS.copy(), x=np.arange(1.0, size + 1), idx=np.arange(size), K=size)
    return y


# Reproducer: the check asked the unknown source subset for its bounds, "'NoneType' object has no attribute 'ndrange'"
def test_a_guarded_copy_that_does_not_say_what_it_reads_stays_guarded():
    """``c -(t[0])-> t`` names its destination only."""

    def fill(state):
        subtract_product(state, dace.Memlet("t[0]"))

    want = run_guarded(guarded_body("guarded_unknown_source", fill))
    sdfg = guarded_body("guarded_unknown_source_canonical", fill)
    assert MaskGuards().apply_pass(sdfg, {}) is None
    canonicalize(sdfg)
    np.testing.assert_allclose(run_guarded(sdfg), want)


# Reproducer: the guard went and the read stayed unmasked, so every element was updated
def test_a_coefficient_copy_named_after_its_destination_is_masked():
    sdfg = guarded_body(
        "guarded_named_destination",
        lambda state: subtract_product(state, dace.Memlet(data="t", subset="0", other_subset="k")),
    )
    assert MaskGuards().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    x = np.arange(1.0, len(COEFFICIENTS) + 1)
    np.testing.assert_allclose(run_guarded(sdfg), 1.0 - np.where(COEFFICIENTS > 0.5, COEFFICIENTS, 0.0) * x)


# Reproducer: the masked copy lost its reduction and overwrote ``y[k]``
def test_a_masked_copy_keeps_its_sum():
    def fill(state):
        added = dace.Memlet(data="c", subset="k", other_subset="k", wcr="lambda a, b: a + b")
        state.add_edge(state.add_read("c"), None, state.add_write("y"), None, added)

    sdfg = guarded_body("guarded_sum_copy", fill)
    assert MaskGuards().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    np.testing.assert_allclose(run_guarded(sdfg), 1.0 + np.where(COEFFICIENTS > 0.5, COEFFICIENTS, 0.0))


# Reproducer: only the side a copy's memlet names was checked, here the scalar's
def test_a_copy_that_scatters_through_a_loaded_index_stays_guarded():
    """``t = c[k]; y[kk] += t`` with ``kk = idx[k]``: the guard may be what keeps ``kk`` in range."""

    def fill(state):
        staged = state.add_access("t")
        state.add_edge(state.add_read("c"), None, staged, None, dace.Memlet("c[k] -> [0]"))
        scattered = dace.Memlet(data="t", subset="0", other_subset="kk", wcr="lambda a, b: a + b")
        state.add_edge(staged, None, state.add_write("y"), None, scattered)

    assert MaskGuards().apply_pass(guarded_body("guarded_scatter_copy", fill, {"kk": "idx[k]"}), {}) is None


def live_out_scalar_program() -> dace.SDFG:
    sdfg = dace.SDFG("guarded_live_out_scalar")
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)

    initial = sdfg.add_state("initial", is_start_block=True)
    initialize = initial.add_tasklet("initialize", {}, {"result": None}, "result = 3.0")
    initial.add_edge(initialize, "result", initial.add_write("t"), None, dace.Memlet("t[0]"))
    prep = sdfg.add_state("prep")
    sdfg.add_edge(initial, prep, dace.InterstateEdge())
    cond = ConditionalBlock("guard")
    sdfg.add_node(cond)
    sdfg.add_edge(prep, cond, dace.InterstateEdge())

    branch = ControlFlowRegion("guard_body", sdfg=sdfg)
    cond.add_branch(CodeBlock("c[0] > 0"), branch)
    state = branch.add_state("guarded_updates", is_start_block=True)
    coefficient = state.add_read("c")
    accumulate = state.add_tasklet(
        "accumulate", {"prior": None, "value": None}, {"result": None}, "result = prior + value"
    )
    state.add_edge(state.add_read("y"), None, accumulate, "prior", dace.Memlet("y[0]"))
    state.add_edge(coefficient, None, accumulate, "value", dace.Memlet("c[0]"))
    state.add_edge(accumulate, "result", state.add_write("y"), None, dace.Memlet("y[0]"))
    assign = state.add_tasklet("assign", {"value": None}, {"result": None}, "result = 2 * value")
    state.add_edge(coefficient, None, assign, "value", dace.Memlet("c[0]"))
    state.add_edge(assign, "result", state.add_write("t"), None, dace.Memlet("t[0]"))

    output = sdfg.add_state("output")
    sdfg.add_edge(cond, output, dace.InterstateEdge())
    copy = output.add_tasklet("copy", {"value": None}, {"result": None}, "result = value")
    output.add_edge(output.add_read("t"), None, copy, "value", dace.Memlet("t[0]"))
    output.add_edge(copy, "result", output.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def carried_scalar_program() -> dace.SDFG:
    sdfg = dace.SDFG("guarded_read_before_write")
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_array("c", [K], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)

    initial = sdfg.add_state("initial", is_start_block=True)
    initialize = initial.add_tasklet("initialize", {}, {"out": None}, "out = 3.0")
    initial.add_edge(initialize, "out", initial.add_write("t"), None, dace.Memlet("t[0]"))
    loop = LoopRegion("k_loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(initial, loop, dace.InterstateEdge())
    prep = loop.add_state("prep", is_start_block=True)
    cond = ConditionalBlock("guard")
    loop.add_node(cond)
    loop.add_edge(prep, cond, dace.InterstateEdge())

    branch = ControlFlowRegion("guard_body", sdfg=sdfg)
    cond.add_branch(CodeBlock("c[k] > 0"), branch)
    accumulate = branch.add_state("accumulate", is_start_block=True)
    task = accumulate.add_tasklet("accumulate", {"prior": None, "value": None}, {"out": None}, "out = prior + value")
    accumulate.add_edge(accumulate.add_read("y"), None, task, "prior", dace.Memlet("y[0]"))
    accumulate.add_edge(accumulate.add_read("t"), None, task, "value", dace.Memlet("t[0]"))
    accumulate.add_edge(task, "out", accumulate.add_write("y"), None, dace.Memlet("y[0]"))

    assign = branch.add_state("assign")
    task = assign.add_tasklet("assign", {"value": None}, {"out": None}, "out = 2 * value")
    assign.add_edge(assign.add_read("c"), None, task, "value", dace.Memlet("c[k]"))
    assign.add_edge(task, "out", assign.add_write("t"), None, dace.Memlet("t[0]"))
    branch.add_edge(accumulate, assign, dace.InterstateEdge())
    return sdfg


def shifted_guard_program() -> dace.SDFG:
    """``for k: if c[k] == (1 << N) - 1: y += c[k]``, an accumulation whose guard reads ``<<``."""
    sdfg = dace.SDFG("guarded_shift")
    sdfg.add_array("y", [1], dace.int64)
    sdfg.add_array("c", [K], dace.int64)
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("k_loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    prep = loop.add_state("prep", is_start_block=True)
    cond = ConditionalBlock("guard")
    loop.add_node(cond)
    loop.add_edge(prep, cond, dace.InterstateEdge())
    branch = ControlFlowRegion("guard_body", sdfg=sdfg)
    cond.add_branch(CodeBlock("c[k] == (1 << N) - 1"), branch)
    state = branch.add_state("accumulate", is_start_block=True)
    task = state.add_tasklet("accumulate", {"prior": None, "value": None}, {"out": None}, "out = prior + value")
    state.add_edge(state.add_read("y"), None, task, "prior", dace.Memlet("y[0]"))
    state.add_edge(state.add_read("c"), None, task, "value", dace.Memlet("c[k]"))
    state.add_edge(task, "out", state.add_write("y"), None, dace.Memlet("y[0]"))
    return sdfg


def canonical(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    return sdfg


def test_an_indirect_read_whose_address_depends_on_the_guard_stays_guarded():
    sdfg = indirect_read_program()
    sdfg.validate()

    assert MaskGuards().apply_pass(sdfg, {}) is None

    assert any(isinstance(block, ConditionalBlock) for block in sdfg.all_control_flow_blocks(recursive=True))
    y = np.ones(1)
    sdfg(y=y, X=np.array([[1.0, 2.0]]), c=np.array([1, 0], dtype=np.int64), K=2)
    np.testing.assert_array_equal(y, [0])


def test_an_address_symbol_assigned_inside_the_guard_stays_guarded():
    sdfg = indirect_read_program(index_on_edge=True)
    sdfg.validate()

    assert MaskGuards().apply_pass(sdfg, {}) is None

    assert any(isinstance(block, ConditionalBlock) for block in sdfg.all_control_flow_blocks(recursive=True))
    y = np.ones(1)
    sdfg(y=y, X=np.array([[1.0, 2.0]]), c=np.array([1, 0], dtype=np.int64), K=2)
    np.testing.assert_array_equal(y, [0])


def test_a_guarded_store_to_a_live_out_scalar_stays_guarded():
    sdfg = live_out_scalar_program()
    sdfg.validate()

    assert MaskGuards().apply_pass(sdfg, {}) is None

    y = np.ones(1)
    out = np.full(1, -1.0)
    sdfg(c=np.zeros(1), y=y, out=out)
    np.testing.assert_array_equal(y, [1])
    np.testing.assert_array_equal(out, [3])


def test_a_loop_carried_scalar_read_before_its_write_stays_guarded():
    sdfg = carried_scalar_program()
    sdfg.validate()

    assert MaskGuards().apply_pass(sdfg, {}) is None

    y = np.zeros(1)
    sdfg(y=y, c=np.array([1.0, 0.0]), K=2)
    np.testing.assert_array_equal(y, [3])


# Reproducer: The masked-reduction row dropped an argmax guard whose body sets maxv and index on interstate edges, so the ArgReduce lift saw no guard (tsvc s13110/s3110, CI 5b74516f70)
def test_a_body_that_assigns_symbols_keeps_its_guard():
    sdfg = canonical(guarded_argmax)
    assert any(isinstance(n, ArgReduce) for n, owner in sdfg.all_nodes_recursive()), "the argmax must lift"
    a = np.random.default_rng(0).random(50)
    out = np.zeros(2)
    sdfg(a=a, out=out, N=50)
    assert out[0] == a.max() and out[1] == float(a.argmax())


# Reproducer: The masked-reduction row read a copy x_slice[0] -> x[1] as rewriting x[1], so the guarded copy wrote zeros where the guard skipped (test_race_free_forms carried varying guard, CI 5b74516f70)
def test_a_guarded_copy_of_the_coefficient_keeps_its_guard():
    sdfg = canonical(guarded_copy)
    a = np.random.default_rng(1).random(64)
    b, x = np.zeros(64), np.arange(4.0)
    want_b, want_x = np.zeros(64), np.arange(4.0)
    for i in range(64):
        if a[i] > 0.5:
            want_x[1] = a[i]
        want_b[i] = want_x[1] * 3.0
    sdfg(a=a, b=b, x=x, N=64)
    assert np.allclose(b, want_b) and np.allclose(x, want_x)


# Reproducer: nqueens' guard ``cols[d] == (1 << N) - 1`` crashed canonicalization: SymPy's Python printer raised on
# DaCe's ``left_shift`` (canon-investigation C014, baseline afe7e0c53). The shift now prints as Python's ``<<``.
def test_a_shifted_guard_masks_the_accumulation_with_the_shift_operator():
    sdfg = shifted_guard_program()
    sdfg.validate()

    assert MaskGuards().apply_pass(sdfg, {}) is not None

    assert not any(isinstance(block, ConditionalBlock) for block in sdfg.all_control_flow_blocks(recursive=True))
    assert any(
        "<<" in node.code.as_string
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet)
    )
    y = np.zeros(1, np.int64)
    sdfg(y=y, c=np.array([7, 3, 7], np.int64), K=3, N=3)
    np.testing.assert_array_equal(y, [14])


@dace.program
def two_guarded_copies(a: dace.float64[N], b: dace.float64[N], x: dace.float64[4]):
    for i in range(N):
        if a[i] > 0.5:
            x[1] = a[i]
        b[i] = x[1] * 3.0
    for i in range(N):
        if b[i] > 0.5:
            x[2] = b[i]
        a[i] = x[2] * 3.0


def test_guards_that_stay_share_one_walk_of_the_control_flow(monkeypatch):
    sdfg = two_guarded_copies.to_sdfg(simplify=True)
    guards = [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]
    assert len(guards) == 2
    walked = []
    walk = sdutil.get_control_flow_block_dominators

    def counted(owner, *args, **kwargs):
        walked.append(owner)
        return walk(owner, *args, **kwargs)

    monkeypatch.setattr(sdutil, "get_control_flow_block_dominators", counted)
    assert MaskGuards().apply_pass(sdfg, {}) is None
    assert walked == [sdfg]


# Reproducer (never remove): a masked guard overwrote a scalar carried to the next iteration (canonicalize review)
def test_a_guarded_scalar_read_before_its_write_keeps_the_value_it_carries():
    c = np.linspace(0, 1, 16)[::-1].copy()
    expected, t = 0.0, 1.0
    for value in c[c > 0.5]:
        expected, t = expected + value * t, value
    sdfg = guarded_carry.to_sdfg(simplify=True)
    assert MaskGuards().apply_pass(sdfg, {}) is None
    y = np.zeros(1)
    sdfg(c=c, y=y, N=c.size)
    assert np.isclose(y[0], expected)


if __name__ == "__main__":
    test_a_read_at_the_guards_loaded_index_in_an_equal_extent_needs_no_guard()
    test_a_read_at_the_guards_loaded_index_in_another_extent_stays_guarded()
    test_a_guarded_copy_that_does_not_say_what_it_reads_stays_guarded()
    test_a_coefficient_copy_named_after_its_destination_is_masked()
    test_a_masked_copy_keeps_its_sum()
    test_a_copy_that_scatters_through_a_loaded_index_stays_guarded()
    test_an_indirect_read_whose_address_depends_on_the_guard_stays_guarded()
    test_an_address_symbol_assigned_inside_the_guard_stays_guarded()
    test_a_guarded_store_to_a_live_out_scalar_stays_guarded()
    test_a_loop_carried_scalar_read_before_its_write_stays_guarded()
    test_a_body_that_assigns_symbols_keeps_its_guard()
    test_a_guarded_copy_of_the_coefficient_keeps_its_guard()
    test_a_shifted_guard_masks_the_accumulation_with_the_shift_operator()
    test_a_guarded_scalar_read_before_its_write_keeps_the_value_it_carries()
