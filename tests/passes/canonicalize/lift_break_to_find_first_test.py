# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The find-first row: an early-exit loop becomes FindFirst, a loop below the hit and the effect once."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.find_first import FindFirst
from dace.sdfg.state import BreakBlock, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.find_first import LiftFindFirst
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dace.int64)


@dace.program
def capture(a: dace.float64[N], out_index: dace.int64[1], out_value: dace.float64[1]):
    out_index[0] = -1
    out_value[0] = -1.0
    for i in range(N):
        if a[i] > 0.9:
            out_index[0] = i
            out_value[0] = a[i]
            break


M = dace.symbol("M", dace.int64)


@dace.program
def capture_column(a: dace.float64[N, M], out_index: dace.int64[1]):
    out_index[0] = -1
    for i in range(N):
        if a[i, 2] > 0.9:
            out_index[0] = i
            break


@dace.program
def capture_into_symbols(a: dace.float64[N], result: dace.float64[1]):
    index = -2
    value = -1.0
    for i in range(N):
        if a[i] > 0.9:
            index = i
            value = a[i]
            break
    result[0] = value + index


@dace.program
def break_then_body(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in range(N):
        if d[i] < 0.0:
            break
        a[i] = a[i] + b[i] * c[i]


@dace.program
def body_then_break(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        a[i] = a[i] + b[i] * c[i]
        if c[i] > b[i]:
            break


@dace.program
def reads_what_the_body_writes(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N - 1):
        a[i + 1] = a[i] + b[i]
        if a[i] > 2.0:
            break


@dace.program
def divides_by_data(a: dace.int64[N], out_index: dace.int64[1]):
    out_index[0] = -1
    for i in range(N):
        if 12 // a[i] > 3:
            out_index[0] = i
            break


def lifted(program, name: str, chunk: int = 64) -> tuple[dace.SDFG, int | None]:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    result = LiftFindFirst(chunk).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg, result


def has_break(sdfg: dace.SDFG) -> bool:
    return any(isinstance(b, BreakBlock) for b in sdfg.all_control_flow_blocks())


def find_firsts(sdfg: dace.SDFG) -> list[FindFirst]:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, FindFirst)]


@pytest.mark.parametrize("hit", [17, 0, None])
def test_capture_finds_the_first_hit_and_runs_the_effect_once(hit):
    sdfg, result = lifted(capture, f"lift_ff_capture_{hit}")
    assert result == 1 and not has_break(sdfg) and len(find_firsts(sdfg)) == 1
    a = np.random.default_rng(0).uniform(0.0, 0.5, 1000)
    if hit is not None:
        a[hit] = 0.95
        a[hit + 300] = 0.99
    out_index, out_value = np.zeros(1, np.int64), np.zeros(1)
    sdfg(a=a, out_index=out_index, out_value=out_value, N=a.size)
    assert out_index[0] == (-1 if hit is None else hit)
    assert out_value[0] == (-1.0 if hit is None else 0.95)


@pytest.mark.parametrize("chunk", [64, 0])
@pytest.mark.parametrize("program, hit", [(break_then_body, 211), (break_then_body, None), (body_then_break, 211)])
def test_the_body_runs_exactly_below_the_hit(program, hit, chunk):
    """Chunked, the break survives on the chunk loop only; unchunked, no break is left."""
    sdfg, result = lifted(program, f"lift_ff_{program.name}_{hit}_{chunk}", chunk)
    assert result == 1 and has_break(sdfg) == (chunk > 0) and len(find_firsts(sdfg)) == 1
    rng = np.random.default_rng(1)
    a, b, c = rng.random(500), rng.random(500) + 2.0, rng.random(500)
    d = rng.random(500)
    if hit is not None:
        d[hit] = -1.0
        c[hit] = 5.0
    expected = a.copy()
    args = {"a": a, "b": b, "c": c, "N": a.size}
    if program is break_then_body:
        args["d"] = d
        stop = a.size if hit is None else hit
        expected[:stop] += b[:stop] * c[:stop]
    else:
        stop = a.size if hit is None else hit + 1
        expected[:stop] += b[:stop] * c[:stop]
    sdfg(**args)
    np.testing.assert_allclose(a, expected, rtol=1e-14, atol=0.0)


def test_a_test_that_reads_what_the_body_writes_is_refused():
    sdfg, result = lifted(reads_what_the_body_writes, "lift_ff_refused")
    assert result is None and has_break(sdfg) and not find_firsts(sdfg)


def test_a_test_dividing_by_data_is_refused():
    """``12 // a[i]`` past the hit may divide by zero where the sequential loop never tested."""
    sdfg, result = lifted(divides_by_data, "lift_ff_divides")
    assert result is None and has_break(sdfg) and not find_firsts(sdfg)


@dace.program
def scalar_written_twice(a: dace.float64[N], b: dace.float64[N], idx: dace.int64[1]):
    idx[0] = -1
    for i in range(N):
        t = a[i]
        t = b[i]
        if t > 3.0:
            idx[0] = i
            break


def test_a_guard_scalar_written_twice_is_not_resolved_to_its_first_source():
    """The test reads ``b[i]``, the second write of ``t``: reading the first (``a[i]``) finds index 0."""
    sdfg = scalar_written_twice.to_sdfg(simplify=False)
    sdfg.name = "lift_ff_scalar_written_twice"
    canonicalize(sdfg)
    a, b, idx = np.arange(16) + 8.0, np.arange(16) * 1.0, np.zeros(1, np.int64)
    sdfg(a=a, b=b, idx=idx, N=16)
    assert idx[0] == 4


@pytest.mark.parametrize("program", [body_then_break, break_then_body])
def test_the_chunked_search_stays_parallel_inside_its_chunk_loop(program):
    """Canonicalize lifts the break from the unsimplified frontend graph, whose guard reads its condition through
    a preparation region (TSVC ``s481``), and the chunk loop hands the search a chunk of work per entry: the CPU
    tail must not serialize it."""
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = program.to_sdfg(simplify=False)
    sdfg.name = f"lift_ff_parallel_chunk_{program.name}"
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    (node,) = find_firsts(sdfg)
    assert node.schedule != dace.ScheduleType.Sequential


@pytest.mark.parametrize("hit", [33, None])
def test_symbols_only_the_effect_assigns_may_be_read_after_the_loop(hit):
    """TSVC ``s332``: the effect binds ``index`` / ``value``; with no hit they keep their pre-loop values."""
    sdfg, result = lifted(capture_into_symbols, f"lift_ff_symbols_{hit}")
    assert result == 1 and not has_break(sdfg)
    a = np.random.default_rng(2).uniform(0.0, 0.5, 300)
    if hit is not None:
        a[hit] = 0.95
    out = np.zeros(1)
    sdfg(a=a, result=out, N=a.size)
    assert out[0] == (-3.0 if hit is None else 0.95 + hit)


@pytest.mark.parametrize("implementation", ["CPU", "pure"])
@pytest.mark.parametrize("hit", [5, 0, None])
def test_a_two_dimensional_test_reads_the_element_it_names(implementation, hit):
    """The predicate keeps ``a[i, 2]`` per dimension; each lowering reads that element, never a flat neighbor."""
    sdfg, result = lifted(capture_column, f"lift_ff_column_{implementation}_{hit}")
    (node,) = find_firsts(sdfg)
    node.implementation = implementation
    a = np.random.default_rng(3).uniform(0.0, 0.5, (40, 7))
    a[:, 3] = 0.95  # the flat neighbor of column 2 fires everywhere
    if hit is not None:
        a[hit, 2] = 0.95
    out_index = np.zeros(1, np.int64)

    sdfg(a=a, out_index=out_index, N=40, M=7)

    assert result == 1
    assert "[__i, 2]" in node.predicate, node.predicate
    assert out_index[0] == (-1 if hit is None else hit)


@pytest.mark.parametrize("hit", [17, 0, None])
def test_the_pure_search_is_python_sdfg_components_and_finds_the_first_hit(hit):
    sdfg, result = lifted(capture, f"lift_ff_pure_{hit}")
    (node,) = find_firsts(sdfg)
    node.implementation = "pure"
    sdfg.expand_library_nodes()
    a = np.random.default_rng(0).uniform(0.0, 0.5, 1000)
    if hit is not None:
        a[hit] = 0.95
        a[hit + 300] = 0.99
    out_index, out_value = np.zeros(1, np.int64), np.zeros(1)

    sdfg(a=a, out_index=out_index, out_value=out_value, N=a.size)

    assert result == 1 and not find_firsts(sdfg)
    tasklets = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert all(t.language == dace.Language.Python for t in tasklets), [t.label for t in tasklets]
    assert out_index[0] == (-1 if hit is None else hit)
    assert out_value[0] == (-1.0 if hit is None else 0.95)


@dace.program
def capture_behind_a_sentinel(a: dace.float64[M], idx: dace.int64[N], out_index: dace.int64[1]):
    out_index[0] = -1
    for i in range(N):
        if a[idx[i]] > 0.5:
            out_index[0] = i
            break


def test_a_test_that_gathers_through_the_counter_keeps_the_loop():
    """``a[idx[i]]``: past the hit ``idx`` holds no valid index, and the search would read there."""
    sdfg, result = lifted(capture_behind_a_sentinel, "lift_ff_sentinel")
    a = np.zeros(16)
    a[7] = 1.0
    idx = np.full(4096, 2**40, np.int64)
    idx[:10], idx[10] = 3, 7
    out_index = np.zeros(1, np.int64)

    sdfg(a=a, idx=idx, out_index=out_index, N=idx.size, M=a.size)

    assert result is None and not find_firsts(sdfg)
    assert out_index[0] == 10


@dace.program
def last_match(a: dace.float64[N], out_index: dace.int64[1], out_value: dace.float64[1]):
    index = -1
    value = 0.0
    for i in range(N):
        if a[i] > 0.9:
            index = i
            value = a[i]
    out_index[0] = index
    out_value[0] = value


@dace.program
def last_match_into_memory(a: dace.float64[N], out_index: dace.int64[1]):
    out_index[0] = -1
    for i in range(N):
        if a[i] > 0.9:
            out_index[0] = i


@dace.program
def first_match_without_break(a: dace.float64[N], out_index: dace.int64[1]):
    index = -1
    for i in range(N):
        if a[i] > 0.9 and index < 0:
            index = i
    out_index[0] = index


@dace.program
def first_match_by_flag(a: dace.float64[N], out_index: dace.int64[1]):
    found = 0
    index = -1
    for i in range(N):
        if found == 0 and a[i] > 0.9:
            found = 1
            index = i
    out_index[0] = index


@dace.program
def counts_matches(a: dace.float64[N], out: dace.int64[1]):
    count = 0
    for i in range(N):
        if a[i] > 0.9:
            count = count + 1
    out[0] = count


@dace.program
def marks_every_match(a: dace.float64[N], marks: dace.int64[N]):
    for i in range(N):
        if a[i] > 0.9:
            marks[i] = 1


@dace.program
def sentinel_reopens(a: dace.float64[N], out_index: dace.int64[1]):
    index = -1
    for i in range(N):
        if a[i] > 0.9 and index < 0:
            index = i - 5
    out_index[0] = index


@dace.program
def record_feeds_the_test(a: dace.float64[N], out: dace.float64[1]):
    best = 0.5
    for i in range(N):
        if a[i] > best:
            best = a[i]
    out[0] = best


def hits_at(positions: list[int], size: int = 1000) -> np.ndarray:
    a = np.random.default_rng(2).uniform(0.0, 0.5, size)
    for position in positions:
        a[position] = 0.95 + position / (10 * size)
    return a


@pytest.mark.parametrize("positions", [[17, 400, 999], [0], []])
def test_a_last_match_is_a_search_from_the_end_and_records_once(positions):
    sdfg, result = lifted(last_match, f"lift_ff_last_{len(positions)}")
    assert result == 1 and len(find_firsts(sdfg)) == 1
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions())
    a = hits_at(positions)
    out_index, out_value = np.zeros(1, np.int64), np.zeros(1)
    sdfg(a=a, out_index=out_index, out_value=out_value, N=a.size)
    assert out_index[0] == (positions[-1] if positions else -1)
    assert out_value[0] == (a[positions[-1]] if positions else 0.0)


@pytest.mark.parametrize("positions", [[17, 400], []])
def test_a_last_match_into_memory_keeps_the_value_from_before_the_loop_on_no_hit(positions):
    sdfg, result = lifted(last_match_into_memory, f"lift_ff_last_memory_{len(positions)}")
    assert result == 1
    a = hits_at(positions)
    out_index = np.zeros(1, np.int64)
    sdfg(a=a, out_index=out_index, N=a.size)
    assert out_index[0] == (positions[-1] if positions else -1)


@pytest.mark.parametrize("program", [first_match_without_break, first_match_by_flag])
@pytest.mark.parametrize("positions", [[17, 400], [999], []])
def test_a_first_match_without_break_is_a_find_first_guarded_by_its_sentinel(program, positions):
    sdfg, result = lifted(program, f"lift_ff_{program.name}_{len(positions)}")
    assert result == 1 and len(find_firsts(sdfg)) == 1
    a = hits_at(positions)
    out_index = np.zeros(1, np.int64)
    sdfg(a=a, out_index=out_index, N=a.size)
    assert out_index[0] == (positions[0] if positions else -1)


@pytest.mark.parametrize(
    "program", [counts_matches, marks_every_match, sentinel_reopens, record_feeds_the_test], ids=lambda p: p.name
)
def test_a_record_that_is_not_last_wins_is_refused(program):
    """Each record builds on the last, writes where the index says, reopens its sentinel, or feeds the test."""
    sdfg, result = lifted(program, f"lift_ff_refused_{program.name}")
    assert result is None and not find_firsts(sdfg)


def test_predicate_builder_rejects_zero_divisors_and_unsafe_calls():
    """Zero constant divisors and unverified/trapping calls inside the exit predicate are rejected."""
    import ast
    from types import SimpleNamespace

    from dace.transformation.passes.canonicalize.idiom_recognition.find_first import PredicateBuilder

    sdfg = dace.SDFG("pred_safety")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.int64)
    sdfg.add_array("b", [N], dace.int64)
    for bad_expr in (
        "a[i] // 0 > 1",
        "a[i] % 0 == 0",
        "CMod(a[i], b[i]) == 0",
        "py_floor(a[i], 0) > 0",
        "ext_fn(a[i]) > 0",
    ):
        stub = SimpleNamespace(inputs={}, reads={}, symbols=set())
        builder = PredicateBuilder(sdfg, "i", {}, stub)
        with pytest.raises(ValueError):
            builder.visit(ast.parse(bad_expr, mode="eval").body)
    ok_stub = SimpleNamespace(inputs={}, reads={}, symbols=set())
    ok_builder = PredicateBuilder(sdfg, "i", {}, ok_stub)
    ok_builder.visit(ast.parse("CMod(a[i], 4) == 0 and abs(a[i]) > 1", mode="eval").body)


def pure_provenance_sdfg() -> tuple[dace.SDFG, dace.SDFGState, FindFirst]:
    sdfg = dace.SDFG("ff_provenance_parent_first")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_array("a", ["N"], dace.float64)
    sdfg.add_scalar("o", dace.int64)
    state = sdfg.add_state("s", is_start_block=True)
    node = FindFirst("ff", predicate="a[__i] > 0", begin=0, end="N")
    node.add_in_connector("a")
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "a", dace.Memlet("a[0:N]"))
    state.add_edge(node, "_out_idx", state.add_write("o"), None, dace.Memlet("o[0]"))
    return sdfg, state, node


def test_pure_expansion_takes_the_parent_dtype_not_the_descriptor_default():
    """The nested symbol takes the parent repository dtype+predicates, not the descriptor default."""
    from dace.libraries.standard.nodes.find_first import INDEX_NAME, ExpandFindFirstPure

    sdfg, state, node = pure_provenance_sdfg()
    (instance,) = sdfg.arrays["a"].free_symbols
    assert instance.declaration.dtype != sdfg.symbols["N"]
    nsdfg = ExpandFindFirstPure.expansion(node, state, sdfg)
    assert nsdfg.symbols["N"] == dace.int64
    assert dace.symbolic.Predicate.POSITIVE in nsdfg.symbol_repo.params.predicates.get("N", frozenset())
    assert INDEX_NAME not in nsdfg.symbols
    nsdfg.validate()
    a = np.zeros(3)
    a[1] = 0.95
    out = np.zeros(1, np.int64)
    nsdfg(a=a, _out_idx=out, N=3)
    assert out[0] == 1


def test_pure_expansion_still_declares_a_symbol_only_the_descriptor_names():
    """A symbol the repository lacks (interstate-defined) still reaches the nest via the descriptor."""
    from dace.libraries.standard.nodes.find_first import ExpandFindFirstPure

    sdfg = dace.SDFG("ff_provenance_descriptor_fallback")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", ["N"], dace.float64)
    sdfg.add_scalar("o", dace.int64)
    head = sdfg.add_state("head", is_start_block=True)
    state = sdfg.add_state("search")
    sdfg.add_edge(head, state, dace.InterstateEdge(assignments={"K": "N"}))
    sdfg.add_array("b", ["K"], dace.float64)
    node = FindFirst("ff", predicate="a[__i] + b[__i] > 0", begin=0, end="K")
    node.add_in_connector("a")
    node.add_in_connector("b")
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "a", dace.Memlet("a[0:N]"))
    state.add_edge(state.add_read("b"), None, node, "b", dace.Memlet("b[0:K]"))
    state.add_edge(node, "_out_idx", state.add_write("o"), None, dace.Memlet("o[0]"))
    sdfg.validate()
    assert "K" not in sdfg.symbols
    nsdfg = ExpandFindFirstPure.expansion(node, state, sdfg)
    assert "K" in nsdfg.symbols
    nsdfg.validate()


@dace.program
def threshold_picked_under_a_guard(a: dace.int64[N], b: dace.int64[N], idx: dace.int64[N], out: dace.int64[1]):
    for i in range(N):
        k = idx[i]
        if b[i] > 0:
            k = idx[k]
        if a[i] > k:
            out[0] = i
            break


# Reproducer (never remove): the search used the value ``k`` had before the guard reassigned it
# (canonicalize review carried-masked-1)
def test_a_symbol_a_block_of_the_body_reassigns_keeps_the_loop():
    a, b, idx = np.zeros(16, np.int64), np.ones(16, np.int64), np.zeros(16, np.int64)
    a[5], a[9], idx[0] = 3, 2000, 10
    sdfg = threshold_picked_under_a_guard.to_sdfg(simplify=False)
    canonicalize(sdfg)
    out = np.full(1, -1)
    sdfg(a=a, b=b, idx=idx, out=out, N=16)
    assert out[0] == 9


if __name__ == "__main__":
    test_a_guard_scalar_written_twice_is_not_resolved_to_its_first_source()
    test_capture_finds_the_first_hit_and_runs_the_effect_once(17)
    test_capture_finds_the_first_hit_and_runs_the_effect_once(0)
    test_capture_finds_the_first_hit_and_runs_the_effect_once(None)
    for size in (64, 0):
        test_the_body_runs_exactly_below_the_hit(break_then_body, 211, size)
        test_the_body_runs_exactly_below_the_hit(break_then_body, None, size)
        test_the_body_runs_exactly_below_the_hit(body_then_break, 211, size)
    test_a_test_that_reads_what_the_body_writes_is_refused()
    test_the_chunked_search_stays_parallel_inside_its_chunk_loop(body_then_break)
    test_the_chunked_search_stays_parallel_inside_its_chunk_loop(break_then_body)
    test_symbols_only_the_effect_assigns_may_be_read_after_the_loop(33)
    test_symbols_only_the_effect_assigns_may_be_read_after_the_loop(None)
    for hit in (5, 0, None):
        test_a_two_dimensional_test_reads_the_element_it_names("CPU", hit)
        test_a_two_dimensional_test_reads_the_element_it_names("pure", hit)
    for hit in (17, 0, None):
        test_the_pure_search_is_python_sdfg_components_and_finds_the_first_hit(hit)
    test_a_test_that_gathers_through_the_counter_keeps_the_loop()
    test_a_test_dividing_by_data_is_refused()
    for positions in ([17, 400, 999], [0], []):
        test_a_last_match_is_a_search_from_the_end_and_records_once(positions)
    for positions in ([17, 400], []):
        test_a_last_match_into_memory_keeps_the_value_from_before_the_loop_on_no_hit(positions)
    for program in (first_match_without_break, first_match_by_flag):
        for positions in ([17, 400], [999], []):
            test_a_first_match_without_break_is_a_find_first_guarded_by_its_sentinel(program, positions)
    for program in (counts_matches, marks_every_match, sentinel_reopens, record_feeds_the_test):
        test_a_record_that_is_not_last_wins_is_refused(program)
    test_predicate_builder_rejects_zero_divisors_and_unsafe_calls()
    test_pure_expansion_takes_the_parent_dtype_not_the_descriptor_default()
    test_pure_expansion_still_declares_a_symbol_only_the_descriptor_names()
    test_a_symbol_a_block_of_the_body_reassigns_keeps_the_loop()
