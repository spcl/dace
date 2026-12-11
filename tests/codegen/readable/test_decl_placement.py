# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the readable generator's late scalar declaration.

A mutable scope-lifetime value scalar is declared at its first use: folded into that write
(``T x = expr;``, ``const T x = expr;`` when it is the only one -- see ``test_scalar_decl_fused.py``)
or, when the first-use tasklet needs its own brace, as a plain ``T x;`` on the line immediately
before it. The legacy generator hoists every declaration to the scope top.
"""

import re

import numpy as np

import dace
from dace import dtypes
from tests.codegen.readable.conftest import (
    EXPERIMENTAL,
    LEGACY,
    assert_outputs_equivalent,
    generated_code,
    run_isolated,
    use_implementation,
)

# A[0] + 1 + 2 + 3 = A[0] + 6; pre = A[0] * 10.
EXPECTED_S = 6.0
EXPECTED_PRE_FACTOR = 10.0


def reassign_scalar_sdfg(name):
    """State-scope value scalar ``s`` reassigned three times (a genuinely MUTABLE scalar, not the
    write-once ``const`` form), plus a single-write ``pre`` whose only read is the very last statement.
    Both are plain register scalars whose every access is a direct-child tasklet of the state."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True, storage=dtypes.StorageType.Register)
    sdfg.add_scalar("pre", dace.float64, transient=True, storage=dtypes.StorageType.Register)
    state = sdfg.add_state("main")

    # pre = A[0] * 10 (read only at the end, so its declaration sits far from its use under eager).
    a_pre = state.add_read("A")
    pre = state.add_access("pre")
    t_pre = state.add_tasklet("tp", {"inp"}, {"o"}, "o = inp * 10.0")
    state.add_edge(a_pre, None, t_pre, "inp", dace.Memlet("A[0]"))
    state.add_edge(t_pre, "o", pre, None, dace.Memlet("pre[0]"))

    # s = A[0] + 1; s = s + 2; s = s + 3  (three reassignments -> one mutable variable).
    a = state.add_read("A")
    prev = state.add_access("s")
    t1 = state.add_tasklet("t1", {"inp"}, {"o"}, "o = inp + 1.0")
    state.add_edge(a, None, t1, "inp", dace.Memlet("A[0]"))
    state.add_edge(t1, "o", prev, None, dace.Memlet("s[0]"))
    for k in (2, 3):
        nxt = state.add_access("s")
        t = state.add_tasklet(f"t{k}", {"inp"}, {"o"}, f"o = inp + {float(k)}")
        state.add_edge(prev, None, t, "inp", dace.Memlet("s[0]"))
        state.add_edge(t, "o", nxt, None, dace.Memlet("s[0]"))
        prev = nxt

    w = state.add_write("out")
    t_out = state.add_tasklet("t4", {"inp"}, {"o"}, "o = inp")
    state.add_edge(prev, None, t_out, "inp", dace.Memlet("s[0]"))
    state.add_edge(t_out, "o", w, None, dace.Memlet("out[0]"))
    t_pre_out = state.add_tasklet("t5", {"inp"}, {"o"}, "o = inp")
    state.add_edge(pre, None, t_pre_out, "inp", dace.Memlet("pre[0]"))
    state.add_edge(t_pre_out, "o", w, None, dace.Memlet("out[1]"))
    sdfg.validate()
    return sdfg


def parallel_map_sdfg(name):
    """A CPU_Multicore (OpenMP parallel) elementwise map -- no state-scope scalar to defer, so the
    declaration logic leaves every byte of its output alone."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [16], dace.float64)
    sdfg.add_array("b", [16], dace.float64)
    state = sdfg.add_state("main")
    read, write = state.add_read("a"), state.add_write("b")
    entry, exit_node = state.add_map("m", {"i": "0:16"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    tasklet = state.add_tasklet("t", {"inp"}, {"o"}, "o = inp + 1.0")
    state.add_memlet_path(read, entry, tasklet, dst_conn="inp", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(tasklet, exit_node, write, src_conn="o", memlet=dace.Memlet("b[i]"))
    sdfg.validate()
    return sdfg


def readable_code(sdfg):
    with use_implementation(EXPERIMENTAL):
        return generated_code(sdfg)


def test_first_write_carries_the_declaration(require_experimental):
    """The first write to ``s`` carries its declaration (``double s = ...``) -- nothing is hoisted
    above the unrelated `pre` chain at the scope top (see ``test_scalar_decl_fused.py`` for the
    fused spelling itself)."""
    code = readable_code(reassign_scalar_sdfg("a_late"))
    lines = [l.split("////")[0].rstrip() for l in code.splitlines()]

    assert "double s;" not in lines, lines
    first = next(i for i, l in enumerate(lines) if l.strip().startswith("double s = ("))
    assert first > next(i for i, l in enumerate(lines) if "const double pre" in l), lines


def test_parallel_map_unaffected(require_experimental):
    """A parallel (CPU_Multicore) map has no deferrable state scalar, so its loop carries the
    thread pragma and no scalar declaration -- the deferral logic never touches anything inside a
    map scope."""
    code = readable_code(parallel_map_sdfg("a_par"))
    assert "#pragma omp parallel for" in code
    assert "double s" not in code


def test_compiles_and_runs_bit_identical(require_experimental):
    """The late default compiles and reproduces the legacy result bit-for-bit."""
    A = np.array([2.0], dtype=np.float64)

    def run(impl):

        def build_and_run():
            with use_implementation(impl):
                csdfg = reassign_scalar_sdfg("a_run").compile()
                out = np.zeros(2, dtype=np.float64)
                csdfg(A=A.copy(), out=out)
                return {"out": out}

        return run_isolated(build_and_run)

    legacy = run(LEGACY)
    experimental = run(EXPERIMENTAL)
    assert np.allclose(legacy["out"], [A[0] + EXPECTED_S, A[0] * EXPECTED_PRE_FACTOR])
    assert_outputs_equivalent(legacy, experimental, "cpu", label="scalar_decl=fused")


N = dace.symbol("N")

#: The counter ``k`` declared on its own line, hoisted ahead of its loop, and declared in the for-init clause.
HOISTED_COUNTER = re.compile(r"\b(int|int64_t|long long) k;")
IN_FOR_INIT = re.compile(r"for \((int|int64_t|long long) k = 0;")


@dace.program
def accumulate(A: dace.float64[N, 8], B: dace.float64[N]):
    """A carried-dependency accumulator: the shape every hand-built fixture in this file misses. ``s``
    is live across THREE states (init / loop body / write-out) and ``k`` is a LoopRegion counter."""
    for i in dace.map[0:N]:
        s = 0.0
        for k in range(8):
            s = s + A[i, k]
        B[i] = s


def test_multistate_scalar_stays_eager(require_experimental):
    """REGRESSION: a scalar live across states must keep its eager declaration.

    The allocator hands ``allocate_array`` the FIRST state a scalar appears in even when it allocates
    the scalar at SDFG scope, so ``dfg`` being an ``SDFGState`` proves nothing about where the
    declaration lands. Deferring on that signal put ``double s;`` inside the init state's brace while
    the loop body and the write-out state still read it -- ``error: 's' was not declared in this scope``.
    """
    code = readable_code(accumulate.to_sdfg(simplify=True))
    # The declaration must precede the brace of the state that initializes it, not sit inside it.
    decl = code.index("double s;")
    init = code.index("s = 0.0")
    assert decl < code.index("{", decl) < init, code[decl - 200 : init + 40]


def test_loop_counter_declared_in_for_init(require_experimental):
    """A loop-local LoopRegion counter is declared in its own for-init clause by the readable
    generator."""
    code = readable_code(accumulate.to_sdfg(simplify=True))

    # The counter's integer width is its dtype's (``int`` or ``int64_t``); the placement is what is tested
    assert not HOISTED_COUNTER.search(code), code
    assert IN_FOR_INIT.search(code), code


def test_counter_used_after_loop_stays_hoisted(require_experimental):
    """A counter read AFTER its loop cannot move into the for-init clause: that scoping would put the
    read out of scope. DaCe permits such a read, so the gate must check it rather than assume."""
    sdfg = dace.SDFG("after_loop")
    sdfg.add_array("out", [1], dace.float64)
    loop = dace.sdfg.state.LoopRegion("lp", "j < 5", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    # A state AFTER the loop that reads the counter's final value.
    after = sdfg.add_state_after(loop, "after")
    t = after.add_tasklet("use", {}, {"o"}, "o = j")
    after.add_edge(t, "o", after.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()

    code = readable_code(sdfg)
    assert "j;" in code, code
    assert "for (int64_t j = 0;" not in code and "for (long long j = 0;" not in code, code


def test_accumulator_compiles_and_runs(require_experimental):
    """The default compiles and matches legacy on the accumulator -- the shape that caught the bug."""
    rng = np.random.default_rng(0)
    A = rng.random((4, 8))

    def run(impl):

        def build_and_run():
            with use_implementation(impl):
                csdfg = accumulate.to_sdfg(simplify=True).compile()
                B = np.zeros(4)
                csdfg(A=A.copy(), B=B, N=4)
                return {"B": B}

        return run_isolated(build_and_run)

    legacy = run(LEGACY)
    experimental = run(EXPERIMENTAL)
    assert np.allclose(legacy["B"], A.sum(axis=1))
    assert_outputs_equivalent(legacy, experimental, "cpu", label="scalar_decl=fused")


def test_legacy_keeps_the_hoisted_loop_counter():
    """Legacy hoists a LoopRegion counter's declaration."""
    with use_implementation(LEGACY):
        code = generated_code(accumulate.to_sdfg(simplify=True))
    assert HOISTED_COUNTER.search(code) and not IN_FOR_INIT.search(code), code


if __name__ == "__main__":
    test_first_write_carries_the_declaration(None)
    test_parallel_map_unaffected(None)
    test_compiles_and_runs_bit_identical(None)
    test_multistate_scalar_stays_eager(None)
    test_loop_counter_declared_in_for_init(None)
    test_counter_used_after_loop_stays_hoisted(None)
    test_accumulator_compiles_and_runs(None)
    test_legacy_keeps_the_hoisted_loop_counter()
    print("OK")
