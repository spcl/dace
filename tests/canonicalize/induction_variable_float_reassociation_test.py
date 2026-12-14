# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Whole-loop float Add closed forms reassociate, so the pass must decline them.

Sequential ``acc += c`` in floating point rounds every iteration, while the closed
form ``acc + c*n`` rounds once. The two agree bit-for-bit only for exact (integer)
arithmetic: 0.1 added ten times is 0.9999999999999999, not 1.0. ``_try_substitute``
therefore refuses inexact Add and leaves the loop bit-identical. Integer Add still
collapses; float Mult keeps its bounded-trip gate.
"""

import ast
import struct
import types

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow.trivial_tasklet_elimination import TrivialTaskletElimination
from dace.transformation.passes.canonicalize.induction_variable_substitution import (
    ClosedFormSubstitution,
    _add_collapse_reassociates,
    _dtype_is_inexact,
    iedge_add_collapse_reassociates,
)
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated


def float_add_loop(name):
    """Loop ``acc += 0.1`` ten times over a float64 scalar slot."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("acc", [1], dace.float64)
    loop = LoopRegion("loop", condition_expr="i < 10", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("t", {"__in"}, {"__out"}, "__out = __in + 0.1")
    body.add_edge(body.add_access("acc"), None, tasklet, "__in", dace.Memlet("acc[0]"))
    body.add_edge(tasklet, "__out", body.add_access("acc"), None, dace.Memlet("acc[0]"))
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()
    return sdfg


def int_add_loop(name, bound):
    """Loop ``acc += 3`` over an int64 scalar slot with a literal trip count."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("acc", [1], dace.int64)
    loop = LoopRegion(
        "loop", condition_expr=f"i < {bound}", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1"
    )
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("t", {"__in"}, {"__out"}, "__out = __in + 3")
    body.add_edge(body.add_access("acc"), None, tasklet, "__in", dace.Memlet("acc[0]"))
    body.add_edge(tasklet, "__out", body.add_access("acc"), None, dace.Memlet("acc[0]"))
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()
    return sdfg


def zero_trip_int_loop(name):
    """Loop ``acc += 3`` over ``range(N)`` with a symbolic trip count."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("acc", [1], dace.int64)
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("t", {"__in"}, {"__out"}, "__out = __in + 3")
    body.add_edge(body.add_access("acc"), None, tasklet, "__in", dace.Memlet("acc[0]"))
    body.add_edge(tasklet, "__out", body.add_access("acc"), None, dace.Memlet("acc[0]"))
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()
    return sdfg


def nloops(sdfg):
    return sum(1 for c in sdfg.all_control_flow_regions() if isinstance(c, LoopRegion))


def use_site_loop(name, dtype, rhs, bound):
    """Loop with an accumulator update plus a mid-loop consumer of the accumulator.

    Single state, two tasklets: ``tiv`` carries ``acc`` (``__out = __in <rhs>``) and
    ``tuse`` reads the entry version (``__o = __x * 2.0``) into ``seen[i]``. The shape
    ``try_substitute_use_site_iv`` plans (entry reads spliced, update dropped, post-loop
    value materialized). Post-update reads are unsupported by construction:
    ``entry_value_reads`` refuses any out-edge of the written version, so only the
    pre-update entry read and the exit value are covered here.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("acc", [1], dtype)
    sdfg.add_array("seen", [bound], dtype)
    loop = LoopRegion(
        "loop", condition_expr=f"i < {bound}", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1"
    )
    body = loop.add_state("body", is_start_block=True)
    pre = body.add_access("acc")
    tiv = body.add_tasklet("tiv", {"__in"}, {"__out"}, f"__out = __in {rhs}")
    post = body.add_access("acc")
    body.add_edge(pre, None, tiv, "__in", dace.Memlet("acc[0]"))
    body.add_edge(tiv, "__out", post, None, dace.Memlet("acc[0]"))
    tuse = body.add_tasklet("tuse", {"__x"}, {"__o"}, "__o = __x * 2.0")
    body.add_edge(pre, None, tuse, "__x", dace.Memlet("acc[0]"))
    body.add_edge(tuse, "__o", body.add_write("seen"), None, dace.Memlet("seen[i]"))
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()
    return sdfg


def tasklet_code(sdfg, label):
    return next(
        node.code.as_string.strip()
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, dace.nodes.Tasklet) and node.label == label
    )


def float_bits(value):
    return struct.pack("<d", float(value)).hex()


def test_float_addition_loop_keeps_sequential_rounding():
    """A float ``acc += 0.1`` loop is not collapsed: the closed form rounds differently."""
    sdfg = float_add_loop("float_add_refuses")
    before = sdfg.to_json()

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert nloops(sdfg) == 1
    sdfg.validate()

    sequential = 0.0
    for _ in range(10):
        sequential = sequential + 0.1
    assert sequential != 1.0
    got = np.array([0.0])
    sdfg(acc=got)
    assert float_bits(got[0]) == float_bits(sequential)
    assert got[0] != 1.0


def test_integer_addition_loop_still_collapses():
    """An int ``acc += 3`` loop still closes, exactly."""
    sdfg = int_add_loop("int_add_closes", 10)

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    assert nloops(sdfg) == 0
    sdfg.validate()

    got = np.array([0], dtype=np.int64)
    sdfg(acc=got)
    assert int(got[0]) == 30


def test_float_multiplication_gate_unchanged():
    """The geometric gate is untouched: bounded Mult closes, unbounded Mult refuses."""

    @dace.program
    def bounded(q: dace.float64[1]):
        for _ in range(50):
            q[0] = q[0] * 0.99

    @dace.program
    def unbounded(q: dace.float64[1], n: dace.int64):
        for _ in range(n):
            q[0] = q[0] * 0.99

    sdfg = bounded.to_sdfg(simplify=True)
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    assert nloops(sdfg) == 0
    sdfg.validate()
    got = np.array([1.0])
    sdfg(q=got)
    assert np.isclose(got[0], 1.0 * 0.99**50)

    sdfg = unbounded.to_sdfg(simplify=True)
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert nloops(sdfg) == 1
    sdfg.validate()
    got = np.array([1.0])
    sdfg(q=got, n=50)
    assert np.isclose(got[0], 0.99**50)


def test_zero_trip_loop_materializes_seed_through_max():
    """A zero-trip integer loop closes through Max and leaves the seed untouched."""
    sdfg = zero_trip_int_loop("int_add_zero_trip")

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    codes = [
        node.code.as_string for state in sdfg.states() for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)
    ]
    assert any("Max" in code for code in codes)

    for trips, seed, expected in ((0, 7, 7), (10, 7, 37)):
        got = np.array([seed], dtype=np.int64)
        sdfg(acc=got, N=trips)
        assert int(got[0]) == expected


def test_decline_and_rewrite_are_idempotent():
    """A refusal stays a refusal and a rewrite settles after one firing."""
    sdfg = float_add_loop("float_add_idempotent")
    before = sdfg.to_json()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert nloops(sdfg) == 1

    sdfg = int_add_loop("int_add_idempotent", 10)
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    settled = sdfg.to_json()
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == settled
    assert nloops(sdfg) == 0


def test_float_addition_use_site_keeps_sequential_rounding():
    """A multi-statement float ``acc += 0.1`` loop is not spliced: neither the per-use
    expansion (``__o = ((__x + (0.1 * i)) * 2.0)``) nor the post-loop materialization
    (``__out = (__in + (0.1 * 10))``) preserves rounding.

    Counterfactual: before the use-site refusal this returned 1, spliced the consumer,
    and left ``acc`` at exactly 2.0 while the sequential sum is 2.000000000000001
    (8/10 consumer slots differed in the last bit as well).
    """
    sdfg = use_site_loop("float_add_use_site_refuses", dace.float64, "+ 0.1", 10)
    before = sdfg.to_json()

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert nloops(sdfg) == 1
    sdfg.validate()

    assert tasklet_code(sdfg, "tiv") == "__out = (__in + 0.1)"
    assert tasklet_code(sdfg, "tuse") == "__o = (__x * 2.0)"
    assert not any("_iv_use_post" in block.label for block in sdfg.all_control_flow_blocks())

    sequential = 1.0
    for _ in range(10):
        sequential = sequential + 0.1
    assert sequential != 2.0
    got = np.array([1.0])
    sdfg(acc=got, seen=np.zeros(10))
    assert float_bits(got[0]) == float_bits(sequential)


def test_integer_addition_use_site_still_closes():
    """A multi-statement int ``acc += 3`` loop still splices its reads and materializes
    the exit value; the loop itself stays (only the update is gone)."""
    sdfg = use_site_loop("int_add_use_site_closes", dace.int64, "+ 3", 10)

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    assert nloops(sdfg) == 1
    sdfg.validate()

    assert any("_iv_use_post" in block.label for block in sdfg.all_control_flow_blocks())
    got = np.array([0], dtype=np.int64)
    sdfg(acc=got, seen=np.zeros(10, dtype=np.int64))
    assert int(got[0]) == 30


def test_float_multiplication_use_site_unchanged():
    """The geometric gate is untouched on the use-site path: bounded Mult still closes."""
    sdfg = use_site_loop("float_mult_use_site_closes", dace.float64, "* 0.99", 50)

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    assert nloops(sdfg) == 1
    sdfg.validate()

    got = np.array([1.0])
    sdfg(acc=got, seen=np.zeros(50))
    assert np.isclose(got[0], 1.0 * 0.99**50)


def iedge_add_loop(name, dtype, step_rhs, seed, trips, extra_symbols=()):
    """Loop stepping interstate symbol ``s`` by an edge assignment; the post-loop value is read out."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("s", dtype)
    for sym_name, sym_dtype in extra_symbols:
        sdfg.add_symbol(sym_name, sym_dtype)
    if isinstance(trips, str):
        sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("out", [1], dtype)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        "loop", initialize_expr="i = 0", condition_expr=f"i < {trips}", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"s": seed}))
    start = loop.add_state("start", is_start_block=True)
    mid = loop.add_state("mid")
    sink = loop.add_state("sink")
    loop.add_edge(start, mid, dace.InterstateEdge())
    loop.add_edge(mid, sink, dace.InterstateEdge(assignments={"s": f"s + {step_rhs}"}))
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge())
    t = after.add_tasklet("t", {}, {"__o"}, "__o = s")
    after.add_edge(t, "__o", after.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


def test_iedge_float_addition_keeps_sequential_rounding():
    """An interstate ``s += 0.1`` loop is not collapsed: the closed form rounds once."""
    sdfg = iedge_add_loop("iedge_float_add_refuses", dace.float64, "0.1", "0.0", 10)
    before = sdfg.to_json()

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert nloops(sdfg) == 1
    sdfg.validate()

    sequential = 0.0
    for _ in range(10):
        sequential = sequential + 0.1
    assert sequential != 1.0
    got = np.array([0.0])
    sdfg(out=got, s=0.0)
    assert float_bits(got[0]) == float_bits(sequential)


def test_iedge_integer_addition_still_collapses():
    """An interstate int ``s += 3`` loop still closes, exactly."""
    sdfg = iedge_add_loop("iedge_int_add_closes", dace.int64, "3", "0", 10)

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    got = np.array([0], dtype=np.int64)
    sdfg(out=got, s=0)
    assert int(got[0]) == 30


def test_iedge_zero_trip_keeps_seed_without_new_output():
    """A zero-trip float loop keeps its seed and gains no post-loop materialization."""
    sdfg = iedge_add_loop("iedge_zero_trip_refuses", dace.float64, "0.1", "7.0", "N")
    before = sdfg.to_json()

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    sdfg.validate()

    got = np.array([0.0])
    sdfg(out=got, s=7.0, N=0)
    assert got[0] == 7.0


def test_bfloat16_iedge_addition_keeps_sequential_rounding():
    """A bfloat16 ``s += 1`` loop is not collapsed: each trip rounds back to 1000."""
    import ml_dtypes

    sdfg = iedge_add_loop("iedge_bfloat16_refuses", dace.dtypes.bfloat16, "1", "1000.0", 10)
    before = sdfg.to_json()

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert nloops(sdfg) == 1
    sdfg.validate()

    sequential = ml_dtypes.bfloat16(1000.0)
    for _ in range(10):
        sequential = ml_dtypes.bfloat16(sequential + ml_dtypes.bfloat16(1))
    assert float(sequential) == 1000.0
    got = np.zeros(1, dtype=ml_dtypes.bfloat16)
    sdfg(out=got)
    assert float(got[0]) == float(sequential)


def test_inexact_dtype_table_refuses_in_both_helpers():
    """Extension and exact dtypes classify identically in the predicate and both gates."""
    table = [
        (dace.float32, True),
        (dace.complex128, True),
        (dace.dtypes.bfloat16, True),
        (dace.dtypes.float8_e4m3fn, True),
        (dace.dtypes.float8_e5m2, True),
        (dace.int64, False),
        (dace.bool_, False),
    ]
    for index, (dtype, inexact) in enumerate(table):
        assert _dtype_is_inexact(dtype) is inexact, dtype
        sdfg = dace.SDFG(f"dtype_table_{index}")
        sdfg.add_symbol("s", dtype)
        assert iedge_add_collapse_reassociates(3, "s", sdfg) is inexact, dtype
        sdfg.add_array("a", [1], dtype)
        iv = types.SimpleNamespace(op_type=ast.Add, const_val=3, accum="a")
        assert _add_collapse_reassociates(iv, sdfg) is inexact, dtype


def test_iedge_float_symbol_step_into_int_keeps_per_trip_truncation():
    """An int ``s += inc`` loop with float64 ``inc`` is not collapsed, however exact the total."""
    sdfg = iedge_add_loop(
        "iedge_float_symbol_step_refuses", dace.int64, "inc", "0", 10, extra_symbols=(("inc", dace.float64),)
    )
    before = sdfg.to_json()

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert nloops(sdfg) == 1
    sdfg.validate()

    got = np.array([-1], dtype=np.int64)
    sdfg(out=got, s=0, inc=0.5)
    assert int(got[0]) == 0


def test_iedge_float_coefficient_step_into_int_keeps_per_trip_truncation():
    """An int ``s += 0.1*N`` loop is not collapsed: the closed form folds the truncations away."""
    sdfg = iedge_add_loop("iedge_float_coeff_step_refuses", dace.int64, "0.1*N", "0", "10")
    before = sdfg.to_json()

    assert ClosedFormSubstitution().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert nloops(sdfg) == 1
    sdfg.validate()

    got = np.array([-1], dtype=np.int64)
    sdfg(out=got, s=0, N=5)
    assert int(got[0]) == 0


if __name__ == "__main__":
    test_float_addition_loop_keeps_sequential_rounding()
    test_integer_addition_loop_still_collapses()
    test_float_multiplication_gate_unchanged()
    test_zero_trip_loop_materializes_seed_through_max()
    test_decline_and_rewrite_are_idempotent()
    test_float_addition_use_site_keeps_sequential_rounding()
    test_integer_addition_use_site_still_closes()
    test_float_multiplication_use_site_unchanged()
    test_iedge_float_addition_keeps_sequential_rounding()
    test_iedge_integer_addition_still_collapses()
    test_iedge_zero_trip_keeps_seed_without_new_output()
    test_bfloat16_iedge_addition_keeps_sequential_rounding()
    test_inexact_dtype_table_refuses_in_both_helpers()
    test_iedge_float_symbol_step_into_int_keeps_per_trip_truncation()
    test_iedge_float_coefficient_step_into_int_keeps_per_trip_truncation()
