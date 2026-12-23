# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A WCR accumulator under a SEQUENTIAL map lives in a register, not in memory.

A sequential map has no concurrency, so its conflict resolution needs no atomic -- but the plain
``wcr_fixed`` form still reads and writes the destination every iteration for a location that never
moves. The CPU backend hoists such a target into a local scalar, accumulates there, and stores once
at the map exit: identical arithmetic in identical order, one load and one store instead of one
pair per iteration.

The emitted text IS the product here, so the structural assertions read the generated C++ -- a
numeric check alone passes just as well on the un-hoisted form it is meant to replace.
"""

import re

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.codegen.codegen import generate_code

N = dace.symbol("N")
M = dace.symbol("M")
K = dace.symbol("K")


def generated_cpu_code(sdfg: dace.SDFG) -> str:
    return "\n".join(c.clean_code for c in generate_code(sdfg))


def sequential_sum_sdfg(name: str = "seq_wcr_sum") -> dace.SDFG:
    """``out[0] += x[i]`` over a sequential map -- one accumulator, invariant target."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "acc",
        {"i": "0:N"},
        {"__x": dace.Memlet("x[i]")},
        "__o = __x",
        {"__o": dace.Memlet("out[0]", wcr="lambda a, b: a + b")},
        external_edges=True,
        schedule=dtypes.ScheduleType.Sequential,
    )
    return sdfg


def test_sequential_wcr_accumulates_in_a_register():
    """One load before the loop, one store after, and the body touching only the scalar."""
    code = generated_cpu_code(sequential_sum_sdfg())
    acc = [ln.strip() for ln in code.splitlines() if "__acc_" in ln]
    assert len(acc) == 4, f"expected declare / reduction clause / accumulate / store-back, got {acc}"
    declare, clause, accumulate, store = acc
    assert clause.startswith("#pragma omp simd reduction(+:__acc_"), clause
    assert declare.startswith("double __acc_") and declare.endswith("= *(out);"), declare
    # The accumulator VARIABLE is named after its target, so test for the dereference, not the
    # name: what must not appear in the body is a read or write of the location itself.
    assert "=" in accumulate and "+" in accumulate and "*(out)" not in accumulate, (
        f"the body must accumulate into the scalar, not into memory: {accumulate}"
    )
    assert store.startswith("*(out) = __acc_"), store
    assert "reduce_atomic" not in code, "a sequential map needs no atomic"


def test_sequential_wcr_matches_the_sequential_oracle():
    """The register is the loop's simd reduction: the lanes reassociate the sum, nothing else."""
    sdfg = sequential_sum_sdfg("seq_wcr_sum_numeric")
    n = 4096
    x = np.random.default_rng(0).random(n)
    out = np.zeros(1)
    sdfg(x=x, out=out, N=n)

    expected = 0.0
    for value in x:
        expected += value
    assert np.isclose(out[0], expected, rtol=1e-13, atol=0), f"{out[0]!r} != {expected!r}"


def test_a_shared_target_under_a_parallel_map_keeps_its_atomic():
    """THIS map being sequential is not enough. Under a parallel outer map the target is shared,
    and a per-thread register accumulator would drop every other thread's contribution."""
    sdfg = dace.SDFG("par_outer_seq_inner")
    sdfg.add_array("x", [M, N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"j": "0:M"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    inner_entry, inner_exit = state.add_map("inner", {"i": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("t", {"__x"}, {"__o"}, "__o = __x")
    state.add_memlet_path(
        state.add_read("x"), outer_entry, inner_entry, tasklet, dst_conn="__x", memlet=dace.Memlet("x[j, i]")
    )
    state.add_memlet_path(
        tasklet,
        inner_exit,
        outer_exit,
        state.add_write("out"),
        src_conn="__o",
        memlet=dace.Memlet("out[0]", wcr="lambda a, b: a + b"),
    )
    sdfg.validate()

    code = generated_cpu_code(sdfg)
    assert "__acc_" not in code, "a target shared across threads must not be hoisted"

    m, n = 64, 200
    x = np.random.default_rng(1).random((m, n))
    out = np.zeros(1)
    sdfg(x=x, out=out, M=m, N=n)
    assert np.isclose(out[0], x.sum())


def test_a_target_the_body_also_reads_is_not_hoisted():
    """The register holds the running value until the exit, so a read of the same array inside the
    map would see the stale memory copy. Refusing keeps that read correct."""
    sdfg = dace.SDFG("seq_wcr_readback")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "acc",
        {"i": "0:N"},
        {"__x": dace.Memlet("x[i]"), "__prev": dace.Memlet("out[0]")},
        "__o = __x * __prev",
        {"__o": dace.Memlet("out[0]", wcr="lambda a, b: a + b")},
        external_edges=True,
        schedule=dtypes.ScheduleType.Sequential,
    )
    sdfg.validate()
    assert "__acc_" not in generated_cpu_code(sdfg), "an array the body also reads must not be hoisted"


def test_a_scattered_target_is_not_hoisted():
    """A destination that moves with the map parameter is a scatter, not one accumulator."""
    sdfg = dace.SDFG("seq_wcr_scatter")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "acc",
        {"i": "0:N"},
        {"__x": dace.Memlet("x[i]")},
        "__o = __x",
        {"__o": dace.Memlet("out[i]", wcr="lambda a, b: a + b")},
        external_edges=True,
        schedule=dtypes.ScheduleType.Sequential,
    )
    sdfg.validate()
    assert "__acc_" not in generated_cpu_code(sdfg), "a param-dependent destination must not be hoisted"


def test_a_single_element_wcr_copy_is_lifted_and_then_hoisted():
    """A single-element WCR stage-out reaches the exit as an AccessNode memlet -- a COPY, which
    :meth:`write_and_resolve_expr` cannot see and which used to be emitted as a
    ``CopyND::Accumulate`` straight to memory. ``InsertExplicitCopies`` now lifts exactly this
    shape into a Tasklet (no memcpy variant can be selected for one element), which puts a Tasklet
    at the head of the memlet path and so makes it eligible for the register accumulator.

    The hazard that kept it un-hoisted was a register that is declared but never added into,
    storing the pre-loop value back over the real result. So assert the whole accumulator, not
    merely that one appeared: seeded FROM the target, accumulated into, stored back once."""
    sdfg = dace.SDFG("seq_wcr_copy_source")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("acc", {"i": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("t", {"__x"}, {"__o"}, "__o = __x")
    tmp = state.add_access("tmp")
    state.add_memlet_path(state.add_read("x"), entry, tasklet, dst_conn="__x", memlet=dace.Memlet("x[i]"))
    state.add_edge(tasklet, "__o", tmp, None, dace.Memlet("tmp[0]"))
    state.add_memlet_path(
        tmp, exit_node, state.add_write("out"), memlet=dace.Memlet("out[0]", wcr="lambda a, b: a + b")
    )
    sdfg.validate()

    code = generated_cpu_code(sdfg)
    acc = re.search(r"\b(__acc_\d+_\d+_out)\b", code)
    assert acc, f"the lifted single-element WCR copy should hoist into a register:\n{code}"
    var = acc.group(1)
    assert re.search(rf"{var}\s*=\s*\*\(\s*out\s*\)", code), f"{var} must be SEEDED from the target"
    assert re.search(rf"{var}\s*=\s*{var}\s*\+", code), f"{var} must be ACCUMULATED into, not merely declared"
    assert re.search(rf"\*\(\s*out\s*\)\s*=\s*{var}", code), f"{var} must be STORED BACK at the map exit"
    assert "Accumulate" not in code, "the lifted copy replaces the CopyND::Accumulate, it does not join it"

    n = 512
    x = np.random.default_rng(2).random(n)
    out = np.zeros(1)
    sdfg(x=x, out=out, N=n)
    assert np.isclose(out[0], x.sum()), f"{out[0]!r} != {x.sum()!r}"


def test_a_wcr_a_nested_sdfg_resolves_is_not_hoisted():
    """A NestedSDFG resolves the write conflict INSIDE its own body: codegen outlines that body
    into its own function, which calls ``wcr_fixed::reduce`` through the connector pointer it was
    handed. The caller's register is never added to, so hoisting stores the pre-loop value back
    over the real result -- silently, with a valid SDFG and C++ that compiles.

    The body has two states, so codegen preprocessing does not inline it (a single-state body
    becomes a Tasklet source, which makes hoisting correct again).
    """
    body = dace.SDFG("wcr_body")
    body.add_symbol("i", dace.int64)
    body.add_array("inp", [N], dace.float64)
    body.add_array("o", [1], dace.float64)
    first = body.add_state("first")
    second = body.add_state_after(first, "second")
    t = second.add_tasklet("t", {"__i"}, {"__o"}, "__o = __i")
    second.add_edge(second.add_read("inp"), None, t, "__i", dace.Memlet("inp[i]"))
    second.add_edge(t, "__o", second.add_write("o"), None, dace.Memlet("o[0]", wcr="lambda a, b: a + b"))

    sdfg = dace.SDFG("seq_nested_wcr")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("seq", {"i": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    nested = state.add_nested_sdfg(body, {"inp"}, {"o"}, symbol_mapping={"i": "i", "N": "N"})
    state.add_memlet_path(state.add_read("x"), entry, nested, dst_conn="inp", memlet=dace.Memlet("x[0:N]"))
    state.add_memlet_path(
        nested, exit_, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[0]", wcr="lambda a, b: a + b")
    )
    sdfg.validate()
    assert "__acc_" not in generated_cpu_code(sdfg), "a WCR a nested SDFG resolves must not be hoisted"

    x = np.random.default_rng(4).random(32)
    out = np.zeros(1)
    sdfg(x=x, out=out, N=32)
    assert np.isclose(out[0], x.sum())


def test_a_row_target_under_a_parallel_map_is_hoisted():
    """``out[j] += x[j, i]``: the parallel map owns row ``j``, so the inner sequential map's WCR edge, which leads to
    the outer map's exit rather than to an access node, still accumulates in a register."""
    sdfg = dace.SDFG("par_outer_row_sum")
    sdfg.add_array("x", [M, N], dace.float64)
    sdfg.add_array("out", [M], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"j": "0:M"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    inner_entry, inner_exit = state.add_map("inner", {"i": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("t", {"__x"}, {"__o"}, "__o = __x")
    state.add_memlet_path(
        state.add_read("x"), outer_entry, inner_entry, tasklet, dst_conn="__x", memlet=dace.Memlet("x[j, i]")
    )
    state.add_memlet_path(
        tasklet,
        inner_exit,
        outer_exit,
        state.add_write("out"),
        src_conn="__o",
        memlet=dace.Memlet("out[j]", wcr="lambda a, b: a + b"),
    )
    sdfg.validate()

    code = generated_cpu_code(sdfg)
    acc = [ln.strip() for ln in code.splitlines() if "__acc_" in ln]
    assert len(acc) == 4, f"expected declare / reduction clause / accumulate / store-back, got {acc}"
    assert "reduce_atomic" not in code

    m, n = 64, 200
    x = np.random.default_rng(2).random((m, n))
    out = np.zeros(m)
    sdfg(x=x, out=out, M=m, N=n)
    assert np.allclose(out, x.sum(axis=1))


# Reproducer: Fix the canon-perf regressions extended CI caught (06303cc353)
def test_nested_sequential_maps_accumulate_into_one_register():
    """``out[0] += x[i, j]`` over a sequential map in a sequential map: one register, held by the outer map; a second
    one in the inner map would be stored over by the outer's untouched copy (np.tensordot's pure expansion)."""
    sdfg = dace.SDFG("seq_wcr_nested")
    sdfg.add_array("x", [M, N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    oe, ox = state.add_map("outer", {"i": "0:M"}, schedule=dtypes.ScheduleType.Sequential)
    ie, ix = state.add_map("inner", {"j": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    t = state.add_tasklet("acc", {"a"}, {"b"}, "b = a")
    state.add_memlet_path(state.add_read("x"), oe, ie, t, dst_conn="a", memlet=dace.Memlet("x[i, j]"))
    state.add_memlet_path(
        t, ix, ox, state.add_write("out"), src_conn="b", memlet=dace.Memlet("out[0]", wcr="lambda a, b: a + b")
    )

    code = generated_cpu_code(sdfg)
    assert len(set(re.findall(r"__acc_\d+_\d+_out", code))) == 1, code

    x = np.random.default_rng(3).random((5, 7))
    out = np.zeros(1)
    sdfg(x=x, out=out, M=5, N=7)
    assert np.allclose(out[0], x.sum())


def two_writes_of_one_array(name: str, first: str, second: str) -> dace.SDFG:
    """A sequential loop over ``j`` adding ``p[j]`` into ``out[first]`` and ``q[j]`` into ``out[second]``: two writes
    of one array through the loop's exit, each into its own write node, as two loops fused into one leave them."""
    sdfg = dace.SDFG(name)
    for array in ("p", "q", "out"):
        sdfg.add_array(array, [N], dace.float64)
    for symbol in dict.fromkeys((first, second)):
        if symbol != "j":
            sdfg.add_symbol(symbol, dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("columns", {"j": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    for source, index in (("p", first), ("q", second)):
        tasklet = state.add_tasklet(f"add_{source}", {"v"}, {"o"}, "o = v")
        state.add_memlet_path(state.add_read(source), entry, tasklet, dst_conn="v", memlet=dace.Memlet(f"{source}[j]"))
        sum_into = dace.Memlet(f"out[{index}]", wcr="lambda a, b: a + b")
        state.add_memlet_path(tasklet, exit_, state.add_write("out"), src_conn="o", memlet=sum_into)
    return sdfg


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_held_element_keeps_a_moving_write_of_the_same_array():
    """``out[K] += p[j]; out[j] += q[j]``: a register for ``out[K]`` stored at the loop's exit would overwrite what
    ``out[j]`` added to it at ``j == K``."""
    sdfg = two_writes_of_one_array("seq_wcr_fixed_and_moving", "K", "j")
    assert "__acc_" not in generated_cpu_code(sdfg)
    rng = np.random.default_rng(4)
    n, k = 12, 5
    p, q, out = rng.random(n), rng.random(n), rng.random(n)
    want = out + q
    want[k] += p.sum()
    sdfg(p=p, q=q, out=out, N=n, K=k)
    np.testing.assert_allclose(out, want)


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_two_held_elements_that_meet_at_run_time_keep_both_sums():
    """``out[A] += p[j]; out[B] += q[j]`` with ``A == B``: two registers would each start from the old value, and the
    later store would drop the other one's sum."""
    sdfg = two_writes_of_one_array("seq_wcr_two_fixed", "A", "B")
    assert "__acc_" not in generated_cpu_code(sdfg)
    rng = np.random.default_rng(5)
    n = 12
    p, q, out = rng.random(n), rng.random(n), rng.random(n)
    want = out.copy()
    want[3] += p.sum() + q.sum()
    sdfg(p=p, q=q, out=out, N=n, A=3, B=3)
    np.testing.assert_allclose(out, want)


# Reproducer: a batched product with a one-column operand (lulesh), its column loop a map of its own
def test_a_one_iteration_map_inside_the_sum_does_not_lose_it():
    sdfg = dace.SDFG("seq_wcr_unit_inner")
    sdfg.add_array("x", [M], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("terms", {"i": "0:M"}, schedule=dtypes.ScheduleType.Sequential)
    inner_entry, inner_exit = state.add_map("column", {"k": "0:1"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("t", {"__x"}, {"__o"}, "__o = __x")
    state.add_memlet_path(
        state.add_read("x"), outer_entry, inner_entry, tasklet, dst_conn="__x", memlet=dace.Memlet("x[i]")
    )
    state.add_memlet_path(
        tasklet,
        inner_exit,
        outer_exit,
        state.add_write("out"),
        src_conn="__o",
        memlet=dace.Memlet("out[k]", wcr="lambda a, b: a + b"),
    )
    x, out = np.arange(1.0, 6.0), np.zeros(4)
    sdfg(x=x, out=out, M=5)
    assert out.tolist() == [15.0, 0.0, 0.0, 0.0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
