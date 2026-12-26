# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The GF(2) proof accepts only affine steps: every acceptance is checked against the step run on all inputs."""

import itertools
import operator
import random
from collections.abc import Callable
from typing import Any

import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import carried_state, smt_body
from dace.transformation.passes.analysis.carried_state import AffineRefusal, Gf2Evaluator, gf2_state

pytestmark = pytest.mark.skipif(not smt_body.has_z3(), reason="needs z3")

WIDTH = 3
MASK = (1 << WIDTH) - 1
#: One operation as its z3 term and as Python on ``WIDTH``-bit values.
Pair = tuple[Any, Callable[[dict[str, int]], int]]


def signed(value: int) -> int:
    return value - (1 << WIDTH) if value >> (WIDTH - 1) else value


def random_step(rng: random.Random, depth: int) -> Pair:
    """A random term over the state ``s``, a datum ``d`` and a parameter ``p``."""
    z3 = smt_body.z3
    if depth == 0:
        name = rng.choice(["s", "s", "d", "p", "literal"])
        if name == "literal":
            value = rng.randrange(MASK + 1)
            return z3.BitVecVal(value, WIDTH), lambda env: value
        return z3.BitVec(name, WIDTH), lambda env: env[name]
    a, run_a = random_step(rng, depth - 1)
    b, run_b = random_step(rng, depth - 1)
    count = rng.randrange(WIDTH + 1)
    compare = rng.choice(["==", "<", "u<="])
    condition = {"==": a == b, "<": a < b, "u<=": z3.ULE(a, b)}[compare]

    def holds(env: dict[str, int]) -> bool:
        x, y = run_a(env), run_b(env)
        return {"==": x == y, "<": signed(x) < signed(y), "u<=": x <= y}[compare]

    c, run_c = random_step(rng, depth - 1)
    choices: list[Pair] = [
        (op(a, b), lambda env, op=op: op(run_a(env), run_b(env)) & MASK)
        for op in (operator.xor, operator.xor, operator.and_, operator.or_, operator.add, operator.sub, operator.mul)
    ]
    choices += [
        (~a, lambda env: ~run_a(env) & MASK),
        (-a, lambda env: -run_a(env) & MASK),
        (a << count, lambda env: run_a(env) << count & MASK),
        (a >> count, lambda env: signed(run_a(env)) >> count & MASK),
        (z3.LShR(a, count), lambda env: run_a(env) >> count),
        (z3.If(condition, a, c), lambda env: run_a(env) if holds(env) else run_c(env)),
        (z3.If(z3.Not(condition), c, b), lambda env: run_b(env) if holds(env) else run_c(env)),
    ]
    return rng.choice(choices)


def test_every_accepted_step_is_affine_with_a_linear_part_free_of_the_data():
    rng = random.Random(7)
    values = range(MASK + 1)
    accepted = 0
    for _ in range(1000):
        term, run = random_step(rng, rng.choice([1, 2, 3]))
        evaluator = Gf2Evaluator(smt_body.z3.BitVec("s", WIDTH), [smt_body.z3.BitVec("d", WIDTH)])
        try:
            form = evaluator.evaluate(term)
        except AffineRefusal:
            continue
        if evaluator.has_data(*(coefficient for _, linear in form for coefficient in linear)):
            continue
        accepted += 1
        for p in values:
            linear = [run({"s": s, "d": 0, "p": p}) ^ run({"s": 0, "d": 0, "p": p}) for s in values]
            for s, d in itertools.product(values, values):
                assert run({"s": s, "d": d, "p": p}) == run({"s": 0, "d": d, "p": p}) ^ linear[s], term
            assert all(linear[s ^ t] == linear[s] ^ linear[t] for s, t in itertools.product(values, values)), term
    assert accepted > 200


def test_a_step_of_many_rounds_is_proven_without_python_recursion():
    z3 = smt_body.z3
    state = term = z3.BitVec("s", 32)
    for _ in range(2000):
        term = z3.If(z3.Extract(0, 0, term) == 1, z3.LShR(term, 1) ^ 0xEDB88320, z3.LShR(term, 1))

    form = Gf2Evaluator(state, []).evaluate(term)

    assert len(form) == 32


def test_normal_forms_that_outgrow_the_work_cap_are_refused():
    z3 = smt_body.z3
    state = term = z3.BitVec("s", 64)
    for _ in range(64):
        term = z3.If(z3.Extract(0, 0, term) == 1, z3.LShR(term, 1) ^ z3.BitVec("p", 64), z3.LShR(term, 1))
    evaluator = Gf2Evaluator(state, [])

    with pytest.raises(AffineRefusal):
        evaluator.evaluate(term)

    # the last operation may pass the cap by its own size only
    assert evaluator.work < 2 * carried_state.MAX_WORK


def one_tasklet_step(dtype: dace.typeclass, code: str, parameter: str = "poly") -> LoopRegion:
    """``for i in range(N): c = code(c, data[i], parameter)`` on a scalar ``c`` of ``dtype``."""
    sdfg = dace.SDFG("one_tasklet_step")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("data", ["N"], dtype)
    sdfg.add_scalar(parameter, dtype)
    sdfg.add_scalar("c", dtype, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    step = body.add_tasklet("step", {"x": None, "d": None, "p": None}, {"o": None}, code)
    body.add_edge(body.add_read("c"), None, step, "x", dace.Memlet("c[0]"))
    body.add_edge(body.add_read("data"), None, step, "d", dace.Memlet("data[i]"))
    body.add_edge(body.add_read(parameter), None, step, "p", dace.Memlet(f"{parameter}[0]"))
    body.add_edge(step, "o", body.add_write("c"), None, dace.Memlet("c[0]"))
    sdfg.validate()
    return loop


AFFINE_STEPS = [
    (dace.int64, "o = (x >> 1) ^ (d > 3)"),
    (dace.int64, "o = (x >> 1) ^ (p if x & 1 else 0) ^ d"),
    (dace.int32, "o = (x >> 3) ^ (x << 5) ^ d"),
    (dace.uint8, "o = ~x ^ (d & p)"),
    (dace.uint32, "o = ((x << 8) >> 8) ^ d"),
    (dace.uint64, "o = (x >> 63) ^ (x << 1) ^ d"),
]


@pytest.mark.parametrize("dtype, code", AFFINE_STEPS)
def test_an_affine_step_is_proven_at_the_width_of_its_type(dtype, code):
    sut = gf2_state(one_tasklet_step(dtype, code))

    assert sut is not None and sut.bits == dtype.bytes * 8


OTHER_STEPS = [
    # products and comparisons of state bits
    (dace.int64, "o = (x & (x >> 1)) ^ d"),
    (dace.int64, "o = (x | (x >> 1)) ^ d"),
    (dace.int64, "o = x * x"),
    (dace.int64, "o = x + d"),
    (dace.int64, "o = (x ^ p) if x > 5 else x"),
    (dace.int64, "o = (x ^ p) if x == p else x"),
    # a linear part that reads the datum
    (dace.int64, "o = (x & d) ^ p"),
    (dace.int64, "o = (x >> 1) if d > 0 else x"),
    # an unknown shift
    (dace.int64, "o = (x << p) ^ d"),
    # the top bits these terms look for exist only at the type C++ computes them in
    (dace.uint32, "o = x ^ ((((x << 8) >> 8) ^ x) & (x << 24))"),
    (dace.uint64, "o = x ^ ((((x >> 1) ^ ((x >> 63) << 63)) >> 63) & x)"),
    (dace.int64, "o = x ^ (((x >> 1) >> 63) & x)"),
    (dace.int64, "o = x ^ ((dace.uint8(x) ^ (x & 0xFFFF)) & (x << 8))"),
]


@pytest.mark.parametrize("dtype, code", OTHER_STEPS)
def test_a_step_that_is_not_affine_at_its_type_is_refused(dtype, code):
    assert gf2_state(one_tasklet_step(dtype, code)) is None


@pytest.mark.parametrize("name", ["carried_state", "iterate", "parameter"])
def test_a_parameter_named_like_a_variable_of_the_proof_is_still_a_parameter(name):
    """``(x >> 1) & (x ^ p)`` multiplies state bits, whatever ``p`` is called: read as the state it is zero."""
    assert gf2_state(one_tasklet_step(dace.int64, "o = ((x >> 1) & (x ^ p)) ^ d", name)) is None


@pytest.mark.parametrize("code, affine", [("o = (c >> 1) ^ d", True), ("o = (c & (c >> 1)) ^ d", False)])
def test_a_tasklet_that_reads_the_state_symbol_in_its_code_reads_the_state(code, affine):
    sdfg = dace.SDFG("symbol_state")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_array("data", ["N"], dace.int64)
    sdfg.add_scalar("t", dace.int64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    step = body.add_tasklet("step", {"d": None}, {"o": None}, code)
    body.add_edge(body.add_read("data"), None, step, "d", dace.Memlet("data[i]"))
    body.add_edge(step, "o", body.add_write("t"), None, dace.Memlet("t[0]"))
    loop.add_edge(body, loop.add_state("tail"), dace.InterstateEdge(assignments={"c": "t"}))

    assert (gf2_state(loop) is not None) == affine


if __name__ == "__main__":
    test_every_accepted_step_is_affine_with_a_linear_part_free_of_the_data()
    test_a_step_of_many_rounds_is_proven_without_python_recursion()
    test_normal_forms_that_outgrow_the_work_cap_are_refused()
    for step_dtype, step_code in AFFINE_STEPS:
        test_an_affine_step_is_proven_at_the_width_of_its_type(step_dtype, step_code)
    for step_dtype, step_code in OTHER_STEPS:
        test_a_step_that_is_not_affine_at_its_type_is_refused(step_dtype, step_code)
    for parameter_name in ("carried_state", "iterate", "parameter"):
        test_a_parameter_named_like_a_variable_of_the_proof_is_still_a_parameter(parameter_name)
    test_a_tasklet_that_reads_the_state_symbol_in_its_code_reads_the_state("o = (c >> 1) ^ d", True)
    test_a_tasklet_that_reads_the_state_symbol_in_its_code_reads_the_state("o = (c & (c >> 1)) ^ d", False)
