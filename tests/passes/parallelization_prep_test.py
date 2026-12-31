# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :mod:`~dace.transformation.passes.parallelization_prep` range recovery."""

import hashlib
import json

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops, loop_parallelizes
from dace.transformation.passes.parallelization_prep import LoopPeelingPass, ModuloBandSplit
from tests.sdfg.cfg_list_checks import assert_cfg_list_as_after_a_reset, loop_over_nested_sdfg, record_tree_resets


@pytest.mark.parametrize("multi_state", [False, True])
@pytest.mark.parametrize("reuse_loop", [False, True])
def test_a_split_keeps_the_cfg_list_in_place(monkeypatch, multi_state, reuse_loop):
    """Every split rebuilt the CFG list of the whole tree after wiring its segments; the graph operations keep it."""
    sdfg = loop_over_nested_sdfg(multi_state)
    loop = next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))
    resets = record_tree_resets(monkeypatch, lambda root: root is sdfg)
    assert LoopPeelingPass()._split_loop_at(sdfg, loop, symbolic.pystr_to_symbolic("2"), reuse_loop=reuse_loop)
    assert resets == []
    assert [r.label for r in sdfg.nodes() if isinstance(r, LoopRegion)] == ["outer_p0", "outer_p1", "outer_p2"]
    assert_cfg_list_as_after_a_reset(sdfg)
    sdfg.validate()


@pytest.mark.parametrize("multi_state", [False, True])
def test_a_specialized_loop_keeps_the_cfg_list_in_place(monkeypatch, multi_state):
    """Swapping a loop for ``if cond: split else: loop`` needs no reset, before or after the callback splits."""
    sdfg = loop_over_nested_sdfg(multi_state)
    loop = next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))
    peeling = LoopPeelingPass()
    seen = []

    def parallelize(par_loop, par_region, owner):
        assert_cfg_list_as_after_a_reset(owner)
        seen.append(peeling._split_loop_at(owner, par_loop, symbolic.pystr_to_symbolic("2")))

    resets = record_tree_resets(monkeypatch, lambda root: root is sdfg)
    conditional = specialize_loop_under_condition(loop, "N > 4", parallelize, sdfg)
    assert resets == [] and [len(segments) for segments in seen] == [3]
    assert isinstance(conditional, ConditionalBlock) and conditional.parent_graph is sdfg
    loops = [r.label for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert loops == ["outer_p0", "outer_p1", "outer_p2", "outer"], loops
    assert_cfg_list_as_after_a_reset(sdfg)
    sdfg.validate()


def loop_in_a_map(parameter: str) -> tuple[dace.SDFG, LoopRegion]:
    """``A[parameter, column] = 1``, the loop over ``column`` in a nested SDFG inside the map over ``parameter``."""
    body = dace.SDFG("body")
    body.add_symbol(parameter, dace.int64)
    body.add_array("a", [10, 10], dace.float64)
    loop = LoopRegion("columns", "_loop_it_0 < 10", "_loop_it_0", "_loop_it_0 = 0", "_loop_it_0 = _loop_it_0 + 1")
    body.add_node(loop, is_start_block=True)
    write = loop.add_state("write", is_start_block=True)
    one = write.add_tasklet("one", {}, {"o"}, "o = 1.0")
    write.add_edge(one, "o", write.add_access("a"), None, dace.Memlet(f"a[{parameter}, _loop_it_0]"))
    sdfg = dace.SDFG(f"loop_in_a_map_over_{parameter}")
    sdfg.add_array("A", [10, 10], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("rows", {parameter: "0:10"})
    nest = state.add_nested_sdfg(body, {}, {"a"}, symbol_mapping={parameter: parameter})
    state.add_nedge(entry, nest, dace.Memlet())
    memlet = dace.Memlet("A[0:10, 0:10]", dynamic=True)
    state.add_memlet_path(nest, exit_node, state.add_access("A"), src_conn="a", memlet=memlet)
    sdfg.validate()
    return sdfg, loop


def specialized_iterators(loop: LoopRegion, condition: str) -> list[str]:
    """The iterators of the two arms ``loop`` is versioned into, the fallback's last."""
    conditional = specialize_loop_under_condition(loop, condition, lambda *unused: None, loop.sdfg)
    return [r.loop_variable for r in conditional.all_control_flow_regions() if isinstance(r, LoopRegion)]


def test_a_fallback_loop_in_a_nested_sdfg_does_not_take_the_name_of_the_map_around_it():
    """cp2k_grid_integrate: the fallback of a versioned loop got a name free in its own SDFG, that of the map around the
    SDFG, which the body reads as a symbol."""
    unused_sdfg, loop = loop_in_a_map("row")
    fallback = specialized_iterators(loop, "row > 4")[-1]
    sdfg, loop = loop_in_a_map(fallback)
    assert fallback not in specialized_iterators(loop, f"{fallback} > 4")
    sdfg.validate()
    A = np.zeros((10, 10))
    sdfg(A=A)
    assert np.all(A == 1.0)


N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def guarded_recurrence(a: dace.float64[N, M], b: dace.float64[N, M]):
    for i in range(1, N):
        if i == 1:
            b[i, 0] = 0.0
        for j in range(M):
            a[i, j] = a[i - 1, j] + b[i, j]


def loop_labels(sdfg: dace.SDFG) -> list[str]:
    return sorted(r.label for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))


def test_a_split_that_only_copies_mappable_loops_is_not_taken():
    """Splitting the carried ``i`` loop at its guard ``i == 1`` copies the mappable ``j`` loop into each segment
    and maps nothing new: the copies are one loop, so the count does not rise and the nest is not duplicated."""
    sdfg = guarded_recurrence.to_sdfg(simplify=True)
    before = loop_labels(sdfg)
    assert LoopPeelingPass().apply_pass(sdfg, {}) is None
    assert loop_labels(sdfg) == before


N = dace.symbol("N", nonnegative=True)
M = dace.symbol("M", nonnegative=True)
K = dace.symbol("K", nonnegative=True)


@dace.program
def wrap_at_the_end(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[(i + 1) % N] = b[i]


@dace.program
def wrap_at_the_end_nested(a: dace.float64[N, M], b: dace.float64[N, M]):
    for i in range(N):
        for j in range(M):
            a[(i + 1) % N, j] = b[i, j]


@dace.program
def wrap_at_a_symbolic_point(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[(i + K) % N] = b[i]


def _outer_loop(sdfg: dace.SDFG) -> LoopRegion:
    return next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))


def _json_digest(sdfg: dace.SDFG) -> str:
    return hashlib.sha256(json.dumps(sdfg.to_json(), sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("program", [wrap_at_the_end, wrap_at_the_end_nested])
def test_a_floored_modulo_on_a_mapped_loop_is_left_to_py_mod(program):
    """``(i + 1) % N`` is floored and emits ``py_mod``, correct at the wrap; a loop ``LoopToMap`` already accepts is
    left alone, while the peel search still reads the loop's own remaining and peeled segments without changing it."""
    sdfg = program.to_sdfg(simplify=True)
    loop = _outer_loop(sdfg)
    peel = ModuloBandSplit(peel_limit=4)
    nested = program is wrap_at_the_end_nested
    assert loop_parallelizes(loop)
    # The remaining loop, and the peeled iteration only when its body holds a loop that could keep a wrap.
    assert len(peel._peel_segments(loop, 1, "back")) == (2 if nested else 1)
    before = _json_digest(sdfg)
    assert peel._best_modulo_peel_for(loop) is None
    assert peel.apply_pass(sdfg, {}) is None
    assert _json_digest(sdfg) == before


def cmod_loop_sdfg(name: str, expr: str) -> tuple[dace.SDFG, LoopRegion]:
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    loop = LoopRegion("for", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    state.add_edge(state.add_access("B"), None, tasklet, "inp", dace.Memlet("B[i]"))
    state.add_edge(tasklet, "out", state.add_access("A"), None, dace.Memlet(f"A[{expr}]"))
    sdfg.validate()
    return sdfg, loop


def test_a_negative_truncating_modulo_is_peeled_even_when_the_loop_maps():
    """``CMod`` truncates, so a wrap whose argument may be negative runs the correctness peel on an already mapped loop
    and keeps every short ``N`` exact."""
    sdfg, loop = cmod_loop_sdfg("cmod_peel", "CMod(i + N - 1, N)")
    assert loop_parallelizes(loop)
    peel = ModuloBandSplit(peel_limit=4)
    assert peel.has_negative_truncating_wrap(loop)
    assert peel._best_modulo_peel_for(loop)[:2] == (1, "front")
    assert peel.apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert not any(
        peel._has_wrapping_modulo(l)
        for l in sdfg.all_control_flow_regions()
        if isinstance(l, LoopRegion) and not l.pinned_by
    )
    for n in (1, 2, 3, 12):
        source = np.arange(n) * 10.0
        expected = np.zeros(n)
        for i in range(n):
            expected[(i + n - 1) % n] = source[i]
        got = np.zeros(n)
        sdfg(A=got, B=source.copy(), N=n)
        assert np.array_equal(got, expected), n


def test_a_floored_symbolic_wrap_on_a_mapped_loop_is_left_alone():
    """``(i + K) % N`` maps as a scatter through ``py_mod``; the band-split search does not fire on it."""
    sdfg = wrap_at_a_symbolic_point.to_sdfg(simplify=True)
    loop = _outer_loop(sdfg)
    peel = ModuloBandSplit(peel_limit=4)
    before = _json_digest(sdfg)
    assert loop_parallelizes(loop)
    assert peel._best_modulo_peel_for(loop) is None
    assert peel._best_modulo_split_for(loop) is None
    assert peel.apply_pass(sdfg, {}) is None
    assert _json_digest(sdfg) == before


def descending_wrap_loop(sdfg: dace.SDFG, label: str, start: str, target: str, modulus: str) -> LoopRegion:
    """``for i in range(start, -1, -1): target[i % modulus] = B[i]``."""
    loop = LoopRegion(label, "i >= 0", "i", f"i = {start}", "i = i - 1")
    sdfg.add_node(loop, is_start_block=not sdfg.nodes())
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    state.add_edge(state.add_access("B"), None, tasklet, "inp", dace.Memlet("B[i]"))
    state.add_edge(tasklet, "out", state.add_access(target), None, dace.Memlet(f"{target}[i % {modulus}]"))
    return loop


def test_a_wrap_a_descending_loop_enters_first_is_peeled():
    """``i`` runs from 12 to 0, so ``i % 12`` wraps in the first iteration: with the bounds taken as start and end
    the wrap went unseen and the loop, which stores ``A[0]`` twice, stayed whole."""
    sdfg = dace.SDFG("descending_wrap_peel")
    sdfg.add_array("A", [12], dace.float64)
    sdfg.add_array("B", [13], dace.float64)
    loop = descending_wrap_loop(sdfg, "down", "12", "A", "12")
    peel = ModuloBandSplit(peel_limit=4)
    assert not loop_parallelizes(loop)
    assert peel._has_wrapping_modulo(loop)
    assert peel.apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert any(loop_parallelizes(l) for l in sdfg.all_control_flow_regions() if isinstance(l, LoopRegion))
    b, got = np.arange(13.0) + 0.5, np.zeros(12)
    sdfg(A=got, B=b)
    assert np.array_equal(got, b[:12])


def test_a_wrap_over_two_bands_does_not_map_in_either_direction():
    """``i % N`` over ``2 * N`` iterations stores every element twice, whichever end the loop starts from."""
    sdfg = dace.SDFG("wrap_two_bands")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [2 * N], dace.float64)
    down = descending_wrap_loop(sdfg, "down", "2 * N - 1", "A", "N")
    assert not loop_parallelizes(down)
    down.init_statement, down.loop_condition, down.update_statement = map(
        CodeBlock, ("i = 0", "i < 2 * N", "i = i + 1")
    )
    assert not loop_parallelizes(down)


def test_a_wrap_shifted_by_an_inner_counter_does_not_map():
    """``A[(i + j) % N]`` under an inner ``j`` loop: the shift differs between iterations, so ``i = 0, j = 1`` and
    ``i = 1, j = 0`` store one element."""
    sdfg = dace.SDFG("wrap_inner_shift")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    outer = LoopRegion("outer", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "j < 2", "j", "j = 0", "j = j + 1")
    outer.add_node(inner, is_start_block=True)
    state = inner.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    state.add_edge(state.add_access("B"), None, tasklet, "inp", dace.Memlet("B[i]"))
    state.add_edge(tasklet, "out", state.add_access("A"), None, dace.Memlet("A[(i + j) % N]"))
    assert not loop_parallelizes(outer)


def test_a_split_keeps_the_wrap_of_a_descending_loop_beside_it():
    """The cleanup after one loop's peel folds in-band modulos of the whole SDFG. It turned the two-band ``i % 12`` of
    a loop running from ``23`` to 0 into ``i``, a store past the end of ``A``."""
    sdfg = dace.SDFG("descending_wrap_beside")
    sdfg.add_array("A", [12], dace.float64)
    sdfg.add_array("B", [24], dace.float64)
    sdfg.add_array("C", [12], dace.float64)
    down = descending_wrap_loop(sdfg, "down", "23", "A", "12")
    up = LoopRegion("up", "j < 13", "j", "j = 0", "j = j + 1")
    sdfg.add_node(up)
    sdfg.add_edge(down, up, dace.InterstateEdge())
    state = up.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    state.add_edge(state.add_access("B"), None, tasklet, "inp", dace.Memlet("B[j]"))
    state.add_edge(tasklet, "out", state.add_access("C"), None, dace.Memlet("C[j % 12]"))
    sdfg.validate()
    assert ModuloBandSplit(peel_limit=4).apply_pass(sdfg, {})
    stores = [str(e.data.subset) for s in down.states() for e in s.edges() if e.data.data == "A"]
    assert stores and all("%" in text or "Mod" in text for text in stores), stores
    b, a, c = np.arange(24.0) + 0.5, np.zeros(12), np.zeros(12)
    sdfg(A=a, B=b, C=c)
    assert np.array_equal(a, b[:12])
    assert np.array_equal(c, np.append(b[12], b[1:12]))


def test_a_truncating_symbolic_wrap_splits_at_its_band_crossing_and_keeps_the_values():
    """``CMod(i + K, N)`` maps: two of the ``N`` iterations differ by less than ``N``, so their remainders differ. The
    split at ``N - K`` still runs before the lift, as ``i + K`` may be negative, and keeps every ``K``."""
    sdfg, loop = cmod_loop_sdfg("cmod_split", "CMod(i + K, N)")
    peel = ModuloBandSplit(peel_limit=4)
    before = _json_digest(sdfg)
    assert loop_parallelizes(loop)
    assert peel._best_modulo_peel_for(loop) is None
    found = peel._best_modulo_split_for(loop)
    assert _json_digest(sdfg) == before
    assert found is not None
    x, relations = found
    assert symbolic.simplify(x - symbolic.pystr_to_symbolic("N - K")) == 0, x
    assert [str(r) for r in relations] == ["K < N"], relations
    canonicalize(sdfg, validate=True)
    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert all(l.pinned_by for l in loops), [l.label for l in loops]
    for n, k in ((8, 0), (8, 3), (8, 7), (8, 11)):
        b = np.arange(n, dtype=np.float64) + 0.5
        expected = np.zeros(n)
        for i in range(n):
            expected[(i + k) % n] = b[i]
        got = np.zeros(n)
        sdfg(A=got, B=b.copy(), N=n, K=k)
        assert np.array_equal(got, expected), (n, k)


# Reproducer: the band loop of QE vexx (``wegrp = MOD(iegrp + my_egrp_id - 1, negrp) + 1``), sequential in every band
def test_a_truncating_wrap_in_a_loop_that_stays_sequential_is_not_split():
    """Every iteration reads the ``C`` the one before it wrote, so neither band maps: a split only copies the body."""
    sdfg, loop = cmod_loop_sdfg("cmod_sequential", "CMod(i + K, N)")
    sdfg.add_array("C", [N + 1], dace.float64)
    state = loop.add_state_after(loop.start_block, "carry")
    add = state.add_tasklet("add", {"before"}, {"out"}, "out = before * 0.5 + 1.0")
    state.add_edge(state.add_access("C"), None, add, "before", dace.Memlet("C[i]"))
    state.add_edge(add, "out", state.add_access("C"), None, dace.Memlet("C[i + 1]"))
    peel = ModuloBandSplit(peel_limit=4)
    assert peel.has_negative_truncating_wrap(loop) and not loop_parallelizes(loop)
    before = _json_digest(sdfg)
    assert peel.apply_pass(sdfg, {}) is None
    assert _json_digest(sdfg) == before
    n, k = 8, 3
    b, a, c = np.arange(n) + 0.5, np.zeros(n), np.zeros(n + 1)
    sdfg(A=a, B=b.copy(), C=c, N=n, K=k)
    assert np.array_equal(a, np.roll(b, k)) and c[n] == 2.0 - 0.5 ** (n - 1)


@dace.program
def store_near_the_end(a: dace.float64[N + 8], b: dace.float64[N + 8]):
    for i in range(N):
        a[i + 4] = b[i + 4] + 1.0
        if i == N - 3:
            b[0] = a[i + 4]


def reference_store_near_the_end(n: int) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.zeros(n + 8), np.arange(n + 8.0) + 1.0
    for i in range(n):
        a[i + 4] = b[i + 4] + 1.0
        if i == n - 3:
            b[0] = a[i + 4]
    return a, b


def test_a_loop_whose_guarded_store_no_iteration_reads_maps_without_a_split():
    """``b[0]`` is stored by the one iteration ``N - 3`` and no iteration reads it: nothing for a split to unblock."""
    sdfg = store_near_the_end.to_sdfg(simplify=True)
    assert not LoopPeelingPass().apply_pass(sdfg, {})
    ParallelizeLoops().apply_pass(sdfg, {})
    assert not [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    for n in (1, 2, 3, 5, 10):
        a, b = np.zeros(n + 8), np.arange(n + 8.0) + 1.0
        sdfg(a=a, b=b, N=n)
        expected_a, expected_b = reference_store_near_the_end(n)
        assert np.array_equal(a, expected_a) and np.array_equal(b, expected_b), n


@dace.program
def store_read_by_an_earlier_iteration(a: dace.float64[N + 8], b: dace.float64[N + 8]):
    for i in range(N):
        a[i + 4] = b[i + 4] + 1.0
        if i == N - 3:
            b[5] = a[i + 4]


def test_a_split_point_near_the_end_adds_no_iteration_to_a_short_loop():
    """``N = 1`` puts the point ``N - 3`` below the start: the tail must not begin at ``i = -1``.

    ``b[5]`` is stored by iteration ``N - 3`` and read by iteration 1, so the loop needs the split to map.
    """
    sdfg = store_read_by_an_earlier_iteration.to_sdfg(simplify=True)
    assert LoopPeelingPass().apply_pass(sdfg, {})
    for n in (1, 2, 3, 5, 10):
        a, b = np.zeros(n + 8), np.arange(n + 8.0) + 1.0
        expected_a, expected_b = a.copy(), b.copy()
        for i in range(n):
            expected_a[i + 4] = expected_b[i + 4] + 1.0
            if i == n - 3:
                expected_b[5] = expected_a[i + 4]
        sdfg(a=a, b=b, N=n)
        assert np.array_equal(a, expected_a) and np.array_equal(b, expected_b), n


@pytest.mark.parametrize("offset", [2, -2])
def test_a_short_floored_wrap_loop_stays_correct_without_a_peel(offset):
    """A floored ``(i + offset) % N`` on a loop that already maps needs no peel; ``py_mod`` keeps every short ``N``."""

    N = dace.symbol("N")

    @dace.program
    def wrap(A: dace.float64[N + 4], B: dace.float64[N + 4]):
        for i in range(N):
            A[i] = B[(i + offset) % N]

    sdfg = wrap.to_sdfg(simplify=True)
    sdfg.name = f"wrap_short_{'p' if offset > 0 else 'm'}{abs(offset)}"
    assert ModuloBandSplit().apply_pass(sdfg, {}) is None
    for n in (1, 2, 3, 12):
        source = np.arange(n + 4) * 10.0
        expected = np.arange(n + 4, dtype=float)
        for i in range(n):
            expected[i] = source[(i + offset) % n]
        got = np.arange(n + 4, dtype=float)
        sdfg(A=got, B=source.copy(), N=n)
        assert np.array_equal(got, expected), n


# Reproducer (never remove): two split relations were joined with C's ``&&`` into a Python condition
def test_a_modulo_split_under_two_relations_has_a_python_condition():
    sdfg, loop = cmod_loop_sdfg("two_relations", "i % 4")
    n, m = symbolic.symbol("N"), symbolic.symbol("M")
    relations = [sympy.StrictLessThan(1, n), sympy.StrictLessThan(2, m)]
    conditional = ModuloBandSplit()._specialize_modulo_rewrite(sdfg, loop, lambda target: False, relations)
    condition = conditional.branches[0][0].as_string
    assert condition.count(" and ") == 1 and "&&" not in condition


if __name__ == "__main__":
    import _pytest.monkeypatch

    for multi_state in (False, True):
        for reuse_loop in (False, True):
            with _pytest.monkeypatch.MonkeyPatch.context() as mp:
                test_a_split_keeps_the_cfg_list_in_place(mp, multi_state, reuse_loop)
        with _pytest.monkeypatch.MonkeyPatch.context() as mp:
            test_a_specialized_loop_keeps_the_cfg_list_in_place(mp, multi_state)
    test_a_fallback_loop_in_a_nested_sdfg_does_not_take_the_name_of_the_map_around_it()
    test_a_split_that_only_copies_mappable_loops_is_not_taken()
    for program in (wrap_at_the_end, wrap_at_the_end_nested):
        test_a_floored_modulo_on_a_mapped_loop_is_left_to_py_mod(program)
    test_a_negative_truncating_modulo_is_peeled_even_when_the_loop_maps()
    test_a_floored_symbolic_wrap_on_a_mapped_loop_is_left_alone()
    test_a_wrap_a_descending_loop_enters_first_is_peeled()
    test_a_wrap_over_two_bands_does_not_map_in_either_direction()
    test_a_wrap_shifted_by_an_inner_counter_does_not_map()
    test_a_split_keeps_the_wrap_of_a_descending_loop_beside_it()
    test_a_truncating_symbolic_wrap_splits_at_its_band_crossing_and_keeps_the_values()
    test_a_truncating_wrap_in_a_loop_that_stays_sequential_is_not_split()
    test_a_loop_whose_guarded_store_no_iteration_reads_maps_without_a_split()
    test_a_split_point_near_the_end_adds_no_iteration_to_a_short_loop()
    for offset in (2, -2):
        test_a_short_floored_wrap_loop_stays_correct_without_a_peel(offset)
    test_a_modulo_split_under_two_relations_has_a_python_condition()
