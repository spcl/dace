# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the scatter-conflict guard utility / pass.

Covers the three TSVC scatter patterns (``s4113``, ``s491``, ``vas``), plus an
abort-detection test that runs the SDFG with a duplicate index and verifies the
program traps. Permutation-index runs are expected to terminate cleanly with the
correct numerical result (the scatter Map executes after the guard).
"""

import copy
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap

import numpy as np
import pytest

import dace
from dace.config import set_temporary
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.sdfg.tasklet_utils import is_abort_guard
from dace.transformation.passes.scatter_conflict_guard import (
    GuardScatterConflicts,
    insert_scatter_guard,
    names_are_free_symbols,
    scatter_index_domain,
    scatter_index_is_provably_injective,
)
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


N = dace.symbol("N")
M = dace.symbol("M")

# TSVC scatter kernels (1-D, integer index ``ip``)


@dace.program
def tsvc_s4113(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], ip: dace.int32[N]):
    """``a[ip[i]] = b[ip[i]] + c[i]`` -- the TSVC s4113 scatter shape."""
    for i in range(N):
        a[ip[i]] = b[ip[i]] + c[i]


@dace.program
def tsvc_s491(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], ip: dace.int32[N]):
    """``a[ip[i]] = b[i] + c[i] * d[i]`` -- the TSVC s491 scatter shape."""
    for i in range(N):
        a[ip[i]] = b[i] + c[i] * d[i]


@dace.program
def tsvc_vas(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N]):
    """``a[ip[i]] = b[i]`` -- the simplest 1-D scatter (TSVC vas)."""
    for i in range(N):
        a[ip[i]] = b[i]


# Helpers


def _has_conflict_check(sdfg: dace.SDFG) -> bool:
    return any(isinstance(n, ScatterConflictCheck) for n, _ in sdfg.all_nodes_recursive())


def _make_permutation(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n).astype(np.int32)


def _function_body(code: str, header: str) -> str:
    """The brace-matched body of the first function in ``code`` whose text starts with ``header``."""
    start = code.index(header)
    open_brace = code.index("{", start)
    depth = 0
    for i in range(open_brace, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return code[open_brace : i + 1]
    raise AssertionError(f"Unbalanced braces after {header!r}")


def _lines_inside_a_function(code: str, needle: str) -> list:
    """Lines containing ``needle`` that sit at nonzero brace depth (i.e. inside some function)."""
    depth = 0
    found = []
    for line in code.splitlines():
        if depth > 0 and needle in line:
            found.append(line.strip())
        depth += line.count("{") - line.count("}")
    return found


# Per-TSVC tests


def test_s4113_permutation_runs_cleanly():
    """s4113 with a permutation idx: guard runs (conflict check), no abort, correct result."""
    sdfg = tsvc_s4113.to_sdfg(simplify=True)
    insert_scatter_guard(sdfg, "ip")
    sdfg.validate()
    assert _has_conflict_check(sdfg)
    assert_cfg_list_matches_reset(sdfg)

    n = 64
    ip = _make_permutation(n, seed=0)
    rng = np.random.default_rng(1)
    b = rng.random(n)
    c = rng.random(n)
    a = np.zeros(n)
    a_ref = np.zeros(n)
    for i in range(n):
        a_ref[ip[i]] = b[ip[i]] + c[i]
    sdfg(a=a, b=b, c=c, ip=ip, N=n)
    assert np.allclose(a, a_ref)


def test_s491_permutation_runs_cleanly():
    """s491 with a permutation idx: guard runs, no abort, correct result."""
    sdfg = tsvc_s491.to_sdfg(simplify=True)
    insert_scatter_guard(sdfg, "ip")
    sdfg.validate()
    assert _has_conflict_check(sdfg)

    n = 48
    ip = _make_permutation(n, seed=2)
    rng = np.random.default_rng(3)
    b = rng.random(n)
    c = rng.random(n)
    d = rng.random(n)
    a = np.zeros(n)
    a_ref = np.zeros(n)
    for i in range(n):
        a_ref[ip[i]] = b[i] + c[i] * d[i]
    sdfg(a=a, b=b, c=c, d=d, ip=ip, N=n)
    assert np.allclose(a, a_ref)


def test_vas_permutation_runs_cleanly():
    """vas (simplest 1-D scatter) with permutation idx: guard runs, no abort."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    insert_scatter_guard(sdfg, "ip")
    sdfg.validate()
    assert _has_conflict_check(sdfg)

    n = 32
    ip = _make_permutation(n, seed=4)
    b = np.random.default_rng(5).random(n)
    a = np.zeros(n)
    a_ref = np.zeros(n)
    for i in range(n):
        a_ref[ip[i]] = b[i]
    sdfg(a=a, b=b, ip=ip, N=n)
    assert np.allclose(a, a_ref)


# Structural checks


def test_guard_states_inserted_before_scatter():
    """The guard's two states (conflict check, trap) are reachable from the SDFG
    start and precede every state that reads ``ip``."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    states_before = set(sdfg.states())
    insert_scatter_guard(sdfg, "ip")
    new_states = set(sdfg.states()) - states_before

    assert len(new_states) == 2, f"Expected exactly 2 new states (check+trap); got {len(new_states)}."
    # Each new state's label carries the guard tag.
    new_labels = sorted(s.label for s in new_states)
    assert any("_scatter_guard_check_" in l for l in new_labels), new_labels
    assert any("_scatter_guard_trap_" in l for l in new_labels), new_labels

    # Both guard states sit at the head of the CFG.
    reachable_before_original = set()
    cur = sdfg.start_block
    while cur in new_states:
        reachable_before_original.add(cur)
        out = list(sdfg.out_edges(cur))
        if not out:
            break
        cur = out[0].dst
    assert reachable_before_original == new_states, (
        f"Both guard states should sit at the head of the CFG; reached {reachable_before_original}"
    )


@dace.program
def scatter_through_loop_written_index(a: dace.float64[N], b: dace.float64[N], ip: dace.int64[N]):
    for t in range(2):
        for i in range(N):
            ip[i] = (i * 3 + t) % N
    for i in range(N):
        a[ip[i]] = b[i]


def test_guard_follows_the_loop_that_writes_the_index():
    """nfa_frontier writes its index array inside a loop: the definer is a state of the loop's body, so
    the guard goes after the loop holding it rather than failing to order a nested state."""
    sdfg = scatter_through_loop_written_index.to_sdfg(simplify=True)
    insert_scatter_guard(sdfg, "ip")
    sdfg.validate()
    check = next(s for s in sdfg.states() if "_scatter_guard_check_" in s.label)
    assert check.parent_graph is sdfg
    assert any(isinstance(e.src, LoopRegion) for e in sdfg.in_edges(check)), [e.src for e in sdfg.in_edges(check)]


@dace.program
def scatter_in_the_index_state(a: dace.float64[N], b: dace.float64[N], ip: dace.int64[N]):
    for i in dace.map[0:N]:
        ip[i] = (i * 3) % N
    for i in dace.map[0:N]:
        a[ip[i]] = b[i]


def test_guard_splits_a_state_that_scatters_through_the_index_it_computes():
    """qe_vexx_k, once LoopToMap maps the loop around its scatter: the map computing the index array and the map
    scattering through it share a state. The guard goes between them, so its flag is assigned before the scatter
    reads it (a guard after the whole state left the flag a free symbol of the program)."""
    sdfg = scatter_in_the_index_state.to_sdfg(simplify=True)
    (state,) = sdfg.states()
    assert sum(isinstance(n, dace.nodes.MapEntry) for n in state.nodes()) == 2, "both maps share one state"

    trap = insert_scatter_guard(sdfg, "ip", emit_trap=False)

    sdfg.validate()
    check = next(s for s in sdfg.states() if "_scatter_guard_check_" in s.label)
    (into_check,) = sdfg.in_edges(check)
    (out_of_check,) = sdfg.out_edges(check)
    writes = [n for n in into_check.src.data_nodes() if n.data == "ip" and into_check.src.in_degree(n) > 0]
    reads = [n for n in out_of_check.dst.data_nodes() if n.data == "ip" and out_of_check.dst.out_degree(n) > 0]
    assert writes and reads, "the index is written before the check and read after it"
    assert trap in out_of_check.data.assignments and trap not in sdfg.free_symbols


def test_guard_pass_emits_for_each_named_idx():
    """``GuardScatterConflicts(['ip'])`` emits one guard per named array."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    res = GuardScatterConflicts(["ip"]).apply_pass(sdfg, {})
    assert res == 1
    assert _has_conflict_check(sdfg)


def test_guard_refuses_non_integer_idx():
    """Refuse a float ``idx`` (the libnode would refuse downstream too, but we want
    a clean error from the pass itself)."""
    sdfg = dace.SDFG("refuses_float_idx")
    sdfg.add_array("ip", [8], dace.float64)
    sdfg.add_state("s0")
    with pytest.raises(ValueError, match="integer dtype"):
        insert_scatter_guard(sdfg, "ip")


def test_guard_refuses_unknown_idx_name():
    sdfg = dace.SDFG("refuses_unknown")
    sdfg.add_state("s0")
    with pytest.raises(ValueError, match="not a data descriptor"):
        insert_scatter_guard(sdfg, "nonexistent")


def test_a_second_guard_of_one_index_array_reads_the_count_of_the_first():
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    count = insert_scatter_guard(sdfg, "ip", emit_trap=False)
    assert count is not None and insert_scatter_guard(sdfg, "ip", emit_trap=False) == count
    checks = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck)]
    assert len(checks) == 1
    # A guard that only counts does not answer for one that must abort
    assert insert_scatter_guard(sdfg, "ip") is None
    insert_scatter_guard(sdfg, "ip")
    assert sum(is_abort_guard(n) for n, _ in sdfg.all_nodes_recursive()) == 1


# Tag array: DaCe-owned transient, allocated outside the program body


def test_tag_array_is_a_persistent_transient_sized_by_the_scatter_domain():
    """The conflict check's tag array is a real descriptor sized by ``a``'s domain, not a
    runtime-sized buffer the libnode ``new``s behind DaCe's back."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    assert str(scatter_index_domain(sdfg, "ip")) == "N"
    insert_scatter_guard(sdfg, "ip")
    sdfg.validate()

    owner = sdfg.arrays["_scatter_guard_owner_ip"]
    assert owner.transient
    assert owner.dtype == dace.int64
    assert str(owner.shape[0]) == "N"  # the scattered array's domain, no runtime max(ip)
    assert owner.lifetime == dace.dtypes.AllocationLifetime.Persistent
    assert owner.storage == dace.dtypes.StorageType.CPU_Heap  # the check is host code everywhere


def every_way_a_symbol_is_defined() -> dace.SDFG:
    """``N`` a plain parameter; ``K`` assigned on an edge, ``M`` inside an if branch, ``i`` a loop variable."""
    sdfg = dace.SDFG("symbol_definitions")
    for name in ("N", "K", "M", "i"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"K": "N"}))
    pick = ConditionalBlock("pick")
    sdfg.add_node(pick)
    sdfg.add_edge(second, pick, dace.InterstateEdge())
    branch = ControlFlowRegion("then", sdfg=sdfg)
    head = branch.add_state("head", is_start_block=True)
    branch.add_edge(head, branch.add_state("tail"), dace.InterstateEdge(assignments={"M": "K + 1"}))
    pick.add_branch(CodeBlock("N > 0"), branch)
    loop = LoopRegion("sweep", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pick, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("w", {}, {"o"}, "o = K + M")
    body.add_edge(tasklet, "o", body.add_write("a"), None, dace.Memlet("a[i]"))
    return sdfg


@pytest.mark.parametrize("names", [{"N"}, {"K"}, {"M"}, {"i"}, {"a"}, {"undeclared"}, {"N", "K"}, set()])
def test_free_symbol_shortcut_agrees_with_the_walk(names):
    """The tag lifetime hangs on this answer, so it must equal ``names <= sdfg.free_symbols`` for every
    way a name can be defined -- including an assignment hidden inside a conditional branch."""
    sdfg = every_way_a_symbol_is_defined()
    assert names_are_free_symbols(sdfg, names) == (names <= set(sdfg.free_symbols))


def count_sdfg_walks(monkeypatch) -> dict:
    """Count every ``SDFG.free_symbols`` evaluation from here on."""
    calls = {"walks": 0}
    inherited = dace.SDFG.free_symbols

    def counted(self):
        calls["walks"] += 1
        return inherited.fget(self)

    monkeypatch.setattr(dace.SDFG, "free_symbols", property(counted))
    return calls


def test_free_symbol_shortcut_answers_a_plain_parameter_without_walking(monkeypatch):
    sdfg = every_way_a_symbol_is_defined()
    calls = count_sdfg_walks(monkeypatch)
    assert names_are_free_symbols(sdfg, {"N"})
    assert calls["walks"] == 0, "a declared parameter nothing defines must not cost a whole-SDFG walk"


def test_guard_insertion_decides_the_tag_lifetime_without_walking_the_sdfg(monkeypatch):
    """One walk per guard was 23.7 s of ls3df_scf's scatter stage: 45 guards, each walking the whole SDFG
    only to learn that the domain ``Lb`` is a parameter."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    calls = count_sdfg_walks(monkeypatch)
    insert_scatter_guard(sdfg, "ip")
    assert calls["walks"] == 0
    assert sdfg.arrays["_scatter_guard_owner_ip"].lifetime == dace.dtypes.AllocationLifetime.Persistent


def test_generated_guard_has_no_raw_new_and_no_include_in_the_program_body():
    """The timed program body holds no allocation, no preprocessor include and no sweep of its own:
    the tag array is allocated once in ``__dace_init``, and the two passes over ``ip`` live in
    :cpp:func:`dace::detect_collision`, which the body only CALLS -- one implementation to tune,
    and the caller-sized tag array means no ``max(ip)`` sizing sweep either."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    insert_scatter_guard(sdfg, "ip")
    # Every assertion below reads the emitted body, and the two CPU generators spell a native
    # tasklet's operands differently: ``legacy`` keeps them in connector locals, so the tag array
    # would appear as ``_owner_out`` and the name checks would pass without testing anything.
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        code = sdfg.generate_code()[0].clean_code

    body = _function_body(code, f"void __program_{sdfg.name}_internal")
    assert "new " not in body, body
    assert "#include" not in body, body
    calls = [ln for ln in body.splitlines() if "dace::detect_collision(" in ln]
    assert len(calls) == 1, body
    # A caller-sized tag array: the 5-argument form, so the runtime skips its own max(ip) sweep.
    assert "__0__scatter_guard_owner_ip" in calls[0], calls[0]
    # Neither pass is emitted as text any more: no tag write and no OR-reduce pragma in the body.
    # (A blanket ``for (`` check would trip on the scatter loop the guard exists to protect.)
    assert "__0__scatter_guard_owner_ip[" not in body, f"the tag write must live in the runtime, not here: {body}"
    assert "reduction(|" not in body, f"the verify pass must live in the runtime, not here: {body}"

    assert not _lines_inside_a_function(code, "#include"), _lines_inside_a_function(code, "#include")
    init = _function_body(code, f"__dace_init_{sdfg.name}(")
    assert re.search(r"__0__scatter_guard_owner_ip = (?:new\b|dace::aligned_new_array<)", init), init


def test_runtime_or_reduce_pass_carries_simd():
    """The OR-reduce verify pass is bitwise-or, which is simd-safe (see
    dace/runtime/include/dace/reduction.h); its pragma must carry simd, and any ``if`` clause must
    NAME the directive it belongs to -- a bare ``if()`` on a combined construct binds to simd in
    GCC and silently devectorizes the loop.

    Asserted against the runtime header, because that is where the pass lives now: the expansions
    call :cpp:func:`dace::detect_collision` instead of each emitting a copy of the loop."""
    header = (pathlib.Path(dace.__file__).parent / "runtime" / "include" / "dace" / "detect.h").read_text()
    reduce_lines = [ln.strip() for ln in header.splitlines() if "reduction(| : c)" in ln]
    assert reduce_lines, header
    for line in reduce_lines:
        # The per-row check reduces over a parallel REGION whose rows stamp a marker: no loop to vectorize.
        assert line.startswith("#pragma omp parallel for simd") or " for" not in line, line
        assert "if (parallel : parallel" in line, f"an unqualified if() would bind to simd: {line}"


def test_tag_array_omitted_when_no_scatter_target_is_visible():
    """No derivable domain (no scatter loop to read a target extent from) -> no tag descriptor;
    the libnode keeps its runtime-sized buffer rather than guessing a bound."""
    sdfg = dace.SDFG("no_scatter_target")
    sdfg.add_array("ip", [8], dace.int32)
    sdfg.add_state("s0")
    assert scatter_index_domain(sdfg, "ip") is None
    insert_scatter_guard(sdfg, "ip")
    sdfg.validate()
    assert _has_conflict_check(sdfg)
    assert "_scatter_guard_owner_ip" not in sdfg.arrays


# Lever 1: static-injective elision


@dace.program
def scatter_affine_identity(a: dace.float64[N], b: dace.float64[N]):
    """``ip[i] = i`` produced in-SDFG (identity permutation), then ``a[ip[i]] = b[i]``."""
    ip = np.empty(N, np.int64)
    for i in range(N):
        ip[i] = i
    for i in range(N):
        a[ip[i]] = b[i]


@dace.program
def scatter_affine_strided(a: dace.float64[2 * N], b: dace.float64[N]):
    """``ip[i] = 2*i + 1`` (injective affine over ``[0, N)``), then ``a[ip[i]] = b[i]``."""
    ip = np.empty(N, np.int64)
    for i in range(N):
        ip[i] = 2 * i + 1
    for i in range(N):
        a[ip[i]] = b[i]


@dace.program
def scatter_mod_producer(a: dace.float64[N], b: dace.float64[N]):
    """``ip[i] = i % 3`` (non-injective) -- genuinely conflicts; the guard must be kept."""
    ip = np.empty(N, np.int64)
    for i in range(N):
        ip[i] = i % 3
    for i in range(N):
        a[ip[i]] = b[i]


def build_constant_idx_scatter_sdfg(values) -> dace.SDFG:
    """Build a minimal SDFG whose ``ip`` array is also a compile-time constant.

    Used to exercise the constant-array branch of
    :func:`scatter_index_is_provably_injective` without a producer loop.

    :param values: The integer values baked into the ``ip`` constant.
    :returns: An SDFG with an ``ip`` :class:`~dace.data.Array` descriptor whose contents
              are registered as a compile-time constant.
    """
    sdfg = dace.SDFG("const_idx_scatter")
    sdfg.add_array("ip", [len(values)], dace.int64)
    sdfg.add_constant("ip", np.asarray(values, dtype=np.int64))
    sdfg.add_state("s0")
    return sdfg


def test_affine_identity_producer_elides_guard():
    """An in-SDFG identity producer ``ip[i] = i`` is provably injective: the guard is elided
    (no ``ScatterConflictCheck`` node) and the plain scatter is value-correct vs numpy."""
    sdfg = scatter_affine_identity.to_sdfg(simplify=True)
    assert scatter_index_is_provably_injective(sdfg, "ip")
    assert insert_scatter_guard(sdfg, "ip") is None  # elided -> no guard symbol
    assert not _has_conflict_check(sdfg)
    sdfg.validate()

    n = 40
    b = np.random.default_rng(11).random(n)
    a = np.zeros(n)
    a_ref = np.zeros(n)
    for i in range(n):
        a_ref[i] = b[i]
    sdfg(a=a, b=b, N=n)
    assert np.allclose(a, a_ref)


def test_strided_affine_producer_elides_guard():
    """A strided injective producer ``ip[i] = 2*i + 1`` is provably injective: guard elided,
    value-correct vs numpy."""
    sdfg = scatter_affine_strided.to_sdfg(simplify=True)
    assert scatter_index_is_provably_injective(sdfg, "ip")
    assert insert_scatter_guard(sdfg, "ip") is None
    assert not _has_conflict_check(sdfg)
    sdfg.validate()

    n = 16
    b = np.random.default_rng(12).random(n)
    a = np.zeros(2 * n)
    a_ref = np.zeros(2 * n)
    for i in range(n):
        a_ref[2 * i + 1] = b[i]
    sdfg(a=a, b=b, N=n)
    assert np.allclose(a, a_ref)


# Reproducer (never remove): idx[j] = t + j with a data value t counted as distinct, so the scatter ran as a map with
# no check at all (review versioning-scatter-2)
def test_a_data_offset_plus_the_iterator_is_not_provably_injective():
    @dace.program
    def data_offset(out: dace.float64[M], off: dace.int64[N], x: dace.float64[N]):
        idx = np.ndarray([N], dtype=np.int64)
        t = 0
        for j in range(N):
            t = (t * 3 + off[j]) % 7
            idx[j] = t + j
        for i in range(N):
            k = idx[i]
            out[k] = x[i]

    sdfg = data_offset.to_sdfg(simplify=True)
    [name] = [n for n, desc in sdfg.arrays.items() if n.startswith("idx")]
    assert not scatter_index_is_provably_injective(sdfg, name)


def test_conflicting_param_idx_keeps_guard():
    """A parameter ``ip`` (unknown runtime contents) is NOT provably injective: the guard is
    kept, and with a permutation the guarded scatter is value-correct vs numpy."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    assert not scatter_index_is_provably_injective(sdfg, "ip")
    insert_scatter_guard(sdfg, "ip")
    assert _has_conflict_check(sdfg)
    sdfg.validate()

    n = 32
    ip = _make_permutation(n, seed=13)
    b = np.random.default_rng(14).random(n)
    a = np.zeros(n)
    a_ref = np.zeros(n)
    for i in range(n):
        a_ref[ip[i]] = b[i]
    sdfg(a=a, b=b, ip=ip, N=n)
    assert np.allclose(a, a_ref)


def test_non_injective_producer_not_provably_injective():
    """A non-affine producer ``ip[i] = i % 3`` can collide: the analysis refuses to prove
    injectivity (soundness first), so the guard would be kept rather than elided."""
    sdfg = scatter_mod_producer.to_sdfg(simplify=True)
    assert not scatter_index_is_provably_injective(sdfg, "ip")


def test_constant_permutation_idx_is_injective():
    """A compile-time constant ``ip`` holding a permutation is provably injective."""
    sdfg = build_constant_idx_scatter_sdfg([3, 0, 2, 1])
    assert scatter_index_is_provably_injective(sdfg, "ip")


def test_constant_duplicate_idx_not_injective():
    """A compile-time constant ``ip`` with a repeated value is NOT injective."""
    sdfg = build_constant_idx_scatter_sdfg([0, 1, 1, 2])
    assert not scatter_index_is_provably_injective(sdfg, "ip")


# Abort-on-duplicate (subprocess; SIGABRT/SIGILL is expected)

_DUPLICATE_ABORT_SCRIPT = textwrap.dedent(f"""
    import sys
    sys.path.insert(0, {str(pathlib.Path(__file__).resolve().parents[2])!r})

    import numpy as np
    import dace
    from dace.transformation.passes.scatter_conflict_guard import insert_scatter_guard

    N = dace.symbol('N')

    @dace.program
    def vas(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N]):
        for i in range(N):
            a[ip[i]] = b[i]

    sdfg = vas.to_sdfg(simplify=True)
    insert_scatter_guard(sdfg, 'ip')

    n = 8
    ip = np.array([0, 1, 2, 3, 3, 5, 6, 7], dtype=np.int32)  # duplicate at index 3
    b = np.arange(n, dtype=np.float64)
    a = np.zeros(n)
    sdfg(a=a, b=b, ip=ip, N=n)

    print('UNEXPECTEDLY_SURVIVED', flush=True)
    sys.exit(0)
""")


def run_script(script: str, **env: str) -> subprocess.CompletedProcess:
    """Run ``script`` in its own process, from a file: the frontend reads the source of a program back, which Python
    before 3.13 cannot do for ``-c``."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "guarded.py"
        path.write_text(script)
        return subprocess.run(
            [sys.executable, str(path)], capture_output=True, text=True, timeout=120, env={**os.environ, **env}
        )


def test_a_guard_that_aborts_accepts_a_permutation_on_one_thread():
    """A one-thread run may report a duplicate unchecked only to a guard that keeps a sequential branch. An aborting
    guard has none, and ended a correct program."""
    script = _DUPLICATE_ABORT_SCRIPT.replace("[0, 1, 2, 3, 3, 5, 6, 7]", "[0, 1, 2, 4, 3, 5, 6, 7]")
    assert script != _DUPLICATE_ABORT_SCRIPT
    proc = run_script(script, OMP_NUM_THREADS="1")
    assert "SURVIVED" in proc.stdout and proc.returncode == 0, proc.stderr[-400:]


def test_duplicate_idx_aborts_the_process():
    """Running the guarded SDFG with a duplicate ``ip`` traps before returning.

    Spawns a fresh Python subprocess so the SIGABRT/SIGILL/SIGTRAP from
    ``std::abort()`` doesn't kill the test runner. The subprocess prints
    a marker only if the abort *didn't* fire; we check the marker is absent
    AND the subprocess exited abnormally (non-zero return / signal).
    """
    proc = run_script(_DUPLICATE_ABORT_SCRIPT)
    assert "UNEXPECTEDLY_SURVIVED" not in proc.stdout, (
        f"Guard failed to abort on duplicate idx. stdout={proc.stdout!r} stderr={proc.stderr[-400:]!r}"
    )
    assert proc.returncode < 0, (
        f"Expected the abort's signal on trap; got returncode={proc.returncode}. "
        f"stdout={proc.stdout!r} stderr={proc.stderr[-400:]!r}"
    )


def test_build_guard_states_preserves_start_block_during_domain_derivation():
    """``build_guard_states`` must not make the enclosing region's ``start_block`` ambiguous while
    deriving the scatter domain (reproduces ``top_k_top_p_sampling``'s loop-scoped indirect scatter
    with a guarded transient scalar in the same outer loop)."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    batch_size = dace.symbol("batch_size", dtype=dace.int64, positive=True)
    vocab_size = dace.symbol("vocab_size", dtype=dace.int64, positive=True)

    @dace.program
    def outer_loop_guarded_scatter(
        logits: dace.float64[batch_size, vocab_size],
        perm: dace.int64[batch_size, vocab_size],
        out: dace.float64[batch_size, vocab_size],
    ):
        keys = np.empty((vocab_size,), dtype=np.float64)
        order = np.empty((vocab_size,), dtype=np.int64)
        filtered = np.empty((vocab_size,), dtype=np.float64)
        for b in range(batch_size):
            for v in range(vocab_size):
                keys[v] = logits[b, v]
                order[v] = perm[b, v]
            # Swap two entries so ``order`` is rebuilt in-loop rather than a verbatim row copy of ``perm``.
            tmp = order[0]
            order[0] = order[1]
            order[1] = tmp
            threshold = keys[0]
            for v in range(vocab_size):
                if keys[v] < threshold:
                    keys[v] = -1.0
            for v in range(vocab_size):
                filtered[order[v]] = keys[v]
            for v in range(vocab_size):
                out[b, v] = filtered[v]

    sdfg = outer_loop_guarded_scatter.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)

    rng = np.random.default_rng(0)
    b_n, v_n = 3, 16
    logits = rng.standard_normal((b_n, v_n))
    perm = np.stack([rng.permutation(v_n).astype(np.int64) for _ in range(b_n)])
    out = np.zeros_like(logits)
    sdfg(logits=logits, perm=perm, out=out, batch_size=b_n, vocab_size=v_n)

    ref = np.zeros_like(logits)
    for b in range(b_n):
        row = logits[b].copy()
        row[row < row[0]] = -1.0
        idx = perm[b].copy()
        idx[0], idx[1] = idx[1], idx[0]
        for v in range(v_n):
            ref[b, idx[v]] = row[v]
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_build_guard_states_keeps_region_start_block_valid_before_splice():
    """``build_guard_states`` keeps ``region.start_block`` valid before splicing, and
    ``splice_guard_before`` updates it even when ``anchor`` has a back-edge."""
    from dace.transformation.passes.parallelization.contracts.guarded_scatter import splice_guard_before
    from dace.transformation.passes.scatter_conflict_guard import build_guard_states

    # Acyclic CFG with implicit start_block: adding detached check_state must not make start_block ambiguous.
    acyclic = dace.SDFG("guard_start_block_acyclic")
    acyclic.add_array("idx", [8], dace.int64)
    a_start = acyclic.add_state("entry")
    acyclic.add_state_after(a_start, "body")
    a_check, a_trap, a_count, a_sym = build_guard_states(acyclic, "idx", emit_trap=False, derive_domain=False)
    assert acyclic.start_block is a_start
    splice_guard_before(acyclic, a_start, a_check, a_trap, a_count, a_sym)
    assert acyclic.start_block is a_check

    # Cyclic CFG with pinned start_block (in_degree > 0): splice_guard_before must still move start_block to check.
    cyclic = dace.SDFG("guard_start_block_cyclic")
    cyclic.add_array("idx", [8], dace.int64)
    c_start = cyclic.add_state("entry", is_start_block=True)
    c_body = cyclic.add_state("body")
    cyclic.add_edge(c_start, c_body, dace.InterstateEdge())
    cyclic.add_edge(c_body, c_start, dace.InterstateEdge("0"))
    c_check, c_trap, c_count, c_sym = build_guard_states(cyclic, "idx", emit_trap=False, derive_domain=False)
    splice_guard_before(cyclic, c_start, c_check, c_trap, c_count, c_sym)
    assert cyclic.start_block is c_check


def test_add_state_before_transfers_pinned_start_block():
    """``add_state_before`` moves a pinned ``_start_block`` from ``state`` to the prepended state."""
    # Case 1: cyclic CFG where ``start`` has a back-edge and is pinned.
    sdfg = dace.SDFG("pinned_cycle_start")
    start = sdfg.add_state("start", is_start_block=True)
    body = sdfg.add_state("body")
    sdfg.add_edge(start, body, dace.InterstateEdge())
    sdfg.add_edge(body, start, dace.InterstateEdge("0"))
    pre = sdfg.add_state_before(start, "pre")
    assert sdfg.start_block is pre

    # Case 2: linear CFG with pinned start followed by a detached state (no stale pin left on ``start``).
    sdfg2 = dace.SDFG("pinned_linear_start")
    s0 = sdfg2.add_state("s0", is_start_block=True)
    s1 = sdfg2.add_state_after(s0, "s1")
    del s1
    pre2 = sdfg2.add_state_before(s0, "pre")
    sdfg2.add_state("detached")
    assert sdfg2.start_block is pre2


def test_insert_row_injective_guard_derives_domain_before_mutating_cfg(monkeypatch):
    """``insert_row_injective_guard`` derives the scatter domain while ``sdfg``'s original CFG is still intact."""
    from dace.transformation.passes import scatter_conflict_guard as scg

    sdfg = dace.SDFG("row_guard_intact_cfg")
    sdfg.add_array("rows", [4, 8], dace.int64)
    entry = sdfg.add_state("entry", is_start_block=True)
    seen: list[object] = []

    def spy_domain(graph, idx_name):
        seen.append((graph.start_block, idx_name, graph.number_of_nodes()))
        return None

    monkeypatch.setattr(scg, "scatter_index_domain", spy_domain)
    sym = scg.insert_row_injective_guard(sdfg, "rows")
    assert sym.startswith("__row_guard_dups_")
    assert seen == [(entry, "rows", 1)]
    assert sdfg.start_block.label == "_row_guard_init_rows"


if __name__ == "__main__":
    test_s4113_permutation_runs_cleanly()
    test_s491_permutation_runs_cleanly()
    test_vas_permutation_runs_cleanly()
    test_guard_states_inserted_before_scatter()
    test_guard_follows_the_loop_that_writes_the_index()
    test_guard_pass_emits_for_each_named_idx()
    test_guard_refuses_non_integer_idx()
    test_guard_refuses_unknown_idx_name()
    test_a_second_guard_of_one_index_array_reads_the_count_of_the_first()
    test_tag_array_is_a_persistent_transient_sized_by_the_scatter_domain()
    test_generated_guard_has_no_raw_new_and_no_include_in_the_program_body()
    test_runtime_or_reduce_pass_carries_simd()
    test_tag_array_omitted_when_no_scatter_target_is_visible()
    test_affine_identity_producer_elides_guard()
    test_strided_affine_producer_elides_guard()
    test_a_data_offset_plus_the_iterator_is_not_provably_injective()
    test_conflicting_param_idx_keeps_guard()
    test_non_injective_producer_not_provably_injective()
    test_constant_permutation_idx_is_injective()
    test_constant_duplicate_idx_not_injective()
    test_a_guard_that_aborts_accepts_a_permutation_on_one_thread()
    test_duplicate_idx_aborts_the_process()
    test_guard_splits_a_state_that_scatters_through_the_index_it_computes()
    for names in ({"N"}, {"K"}, {"M"}, {"i"}, {"a"}, {"undeclared"}, {"N", "K"}, set()):
        test_free_symbol_shortcut_agrees_with_the_walk(names)
    with pytest.MonkeyPatch.context() as monkeypatch:
        test_free_symbol_shortcut_answers_a_plain_parameter_without_walking(monkeypatch)
    with pytest.MonkeyPatch.context() as monkeypatch:
        test_guard_insertion_decides_the_tag_lifetime_without_walking_the_sdfg(monkeypatch)
