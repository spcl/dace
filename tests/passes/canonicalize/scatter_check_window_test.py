# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The answer of the scatter guard's conflict check for slots that are not the bare index value."""

import numpy as np

import dace
from dace.codegen.cpf import render
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.parallelization.contracts.guarded_scatter import ScatterToGuardedMaps
from tests.codegen.cpf.conftest import assert_standalone, build_standalone, call_standalone

N = dace.symbol("N")
M = dace.symbol("M")
R = dace.symbol("R")


@dace.program
def one_based(out: dace.float64[N], idx: dace.int64[N], x: dace.float64[N]):
    for i in range(N):
        k = idx[i]
        out[k - 1] = x[i]


@dace.program
def shifted(out: dace.float64[M], idx: dace.int64[N], x: dace.float64[N]):
    for i in range(N):
        k = idx[i]
        out[k + N] = x[i]


@dace.program
def masked_one_based(out: dace.float64[N], idx: dace.int64[N], x: dace.float64[N]):
    for i in range(N):
        k = idx[i]
        if k > 0:
            out[k - 1] = x[i]


@dace.program
def sum_of_indices(out: dace.float64[M], a: dace.int64[N], b: dace.int64[N], x: dace.float64[N]):
    for i in range(N):
        p = a[i]
        q = b[i]
        out[p + q] = x[i]


@dace.program
def index_plus_inner(out: dace.float64[M], idx: dace.int64[N], x: dace.float64[N]):
    for i in range(N):
        k = idx[i]
        acc = x[i]
        for d in range(3):
            acc = 0.5 * acc + d
            out[k + d] = acc


@dace.program
def blocks_of_index(out: dace.float64[M], idx: dace.int64[N], x: dace.float64[N]):
    for i in range(N):
        k = idx[i]
        acc = x[i]
        for d in range(3):
            acc = 0.5 * acc + d
            out[3 * k + d] = acc


@dace.program
def shifted_row(idx: dace.int64[R, N], k: dace.int64, x: dace.float64[N], out: dace.float64[M]):
    g = idx[k, :].copy()
    for i in range(N):
        out[g[i] + N] = x[i]


def check_sdfg(implementation: str, lowest: int, tags: int | None, reach: int = 0) -> dace.SDFG:
    """One conflict check of ``ip`` into ``count``, with a tag array of ``tags`` elements if given."""
    sdfg = dace.SDFG(f"check_{implementation}_{tags}_{reach}".lower())
    sdfg.add_array("ip", [N], dace.int64)
    sdfg.add_array("count", [1], dace.int64)
    state = sdfg.add_state()
    node = ScatterConflictCheck("check", lowest=lowest, reach=reach)
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("ip"), None, node, node.INPUT_CONNECTOR_NAME, dace.Memlet("ip[0:N]"))
    state.add_edge(node, node.OUTPUT_CONNECTOR_NAME, state.add_write("count"), None, dace.Memlet("count[0]"))
    if tags is not None:
        sdfg.add_array("owner", [tags], dace.int64, transient=True)
        node.add_out_connector(node.SCRATCH_CONNECTOR_NAME)
        owner = dace.Memlet(f"owner[0:{tags}]")
        state.add_edge(node, node.SCRATCH_CONNECTOR_NAME, state.add_write("owner"), None, owner)
    return sdfg


def test_every_expansion_counts_from_the_lowest_slot_value():
    n = 4096
    distinct = np.random.default_rng(0).permutation(n) - n // 2
    repeated = distinct.copy()
    repeated[distinct == -5] = -6
    for implementation in ("CPU", "pure"):
        for tags in (None, n):
            compiled = check_sdfg(implementation, -n // 2, tags).compile()
            for ip, expected in ((distinct, 0), (repeated, 1)):
                count = np.zeros(1, np.int64)
                compiled(ip=ip, count=count, N=n)
                assert count[0] == expected, (implementation, tags, expected)


def test_readable_code_counts_from_the_lowest_slot_value():
    n = 4096
    distinct = np.random.default_rng(0).permutation(n) - n // 2
    repeated = distinct.copy()
    repeated[distinct == -5] = -6
    for language in ("c", "c++"):
        for tags in (None, n):
            sdfg = check_sdfg("CPU", -n // 2, tags)
            sdfg.name = f"cpf_lowest_{language.replace('+', 'p')}_{tags}".lower()
            rendering = render(sdfg, language=language)
            assert_standalone(rendering.code, sdfg.name, language=language)
            function = build_standalone(rendering.code, sdfg.name, language=language)
            for ip, expected in ((distinct, 0), (repeated, 1)):
                arguments = {"ip": ip, "count": np.zeros(1, np.int64), "N": n}
                call_standalone(function, rendering.sdfg, arguments)
                assert arguments["count"][0] == expected, (language, tags, expected)


def nested_scatter(write: str, read: str = "idx[i]") -> dace.SDFG:
    """``for i: k = read; dst[write] = src[i]`` with the body in a nested SDFG, as no frontend program keeps it."""
    sdfg = dace.SDFG("nested_scatter")
    body = dace.SDFG("nested_scatter_body")
    for owner in (sdfg, body):
        owner.add_array("src", [N], dace.float64)
        owner.add_array("idx", [N], dace.int64)
        owner.add_array("dst", [N], dace.float64)
    body.add_symbol("i", dace.int64)
    body.add_symbol("k", dace.int64)
    bind = body.add_state("bind", is_start_block=True)
    store = body.add_state_after(bind, "store", assignments={"k": read})
    copy = store.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    store.add_edge(store.add_read("src"), None, copy, "inp", dace.Memlet("src[i]"))
    store.add_edge(copy, "out", store.add_write("dst"), None, dace.Memlet(f"dst[{write}]"))
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    node = state.add_nested_sdfg(body, {"src", "idx"}, {"dst"}, symbol_mapping={"N": N, "i": "i"})
    state.add_edge(state.add_read("src"), None, node, "src", dace.Memlet("src[i]"))
    state.add_edge(state.add_read("idx"), None, node, "idx", dace.Memlet("idx[i]"))
    state.add_edge(node, "dst", state.add_write("dst"), None, dace.Memlet("dst[0:N]", volume=1))
    sdfg.validate()
    return sdfg


def span_cases(n: int) -> list[tuple[np.ndarray, int]]:
    """``(index values, flag)`` of a check with ``reach = n`` and ``lowest = -10 * n``."""
    distinct = np.random.default_rng(0).permutation(n).astype(np.int64)
    sentinel = distinct.copy()
    sentinel[0] = 1000 * n
    repeated = distinct - 10 * n
    repeated[1] = repeated[0]
    # far from 0 but close together, as under a large slot offset; then one value no slot is that far from the rest
    return [(distinct, 0), (distinct + 1000 * n, 0), (distinct - 10 * n, 0), (repeated, 1), (sentinel, 1)]


def test_a_span_no_slots_can_have_takes_the_in_order_arm():
    n = 4096
    for implementation in ("CPU", "pure"):
        compiled = check_sdfg(implementation, -10 * n, None, n).compile()
        for ip, expected in span_cases(n):
            count = np.zeros(1, np.int64)
            compiled(ip=ip, count=count, N=n)
            assert count[0] == expected, (implementation, ip.min(), ip.max())


def test_readable_code_bounds_the_span():
    n = 4096
    for language in ("c", "c++"):
        sdfg = check_sdfg("CPU", -10 * n, None, n)
        sdfg.name = f"cpf_reach_{language.replace('+', 'p')}"
        rendering = render(sdfg, language=language)
        function = build_standalone(rendering.code, sdfg.name, language=language)
        for ip, expected in span_cases(n):
            arguments = {"ip": ip, "count": np.zeros(1, np.int64), "N": n}
            call_standalone(function, rendering.sdfg, arguments)
            assert arguments["count"][0] == expected, (language, ip.min(), ip.max())


def test_a_check_without_a_tag_array_knows_the_extent_of_the_scatter():
    sdfg = shifted_row.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    (check,) = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, ScatterConflictCheck)]
    assert check.reach == M


def guarded(program):
    """``program`` canonicalized, with the count of each conflict check returned to the caller."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    return compiled_with_answers(sdfg)


def compiled_with_answers(sdfg: dace.SDFG):
    counts = {}
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, ScatterConflictCheck):
            (edge,) = state.out_edges_by_connector(node, ScatterConflictCheck.OUTPUT_CONNECTOR_NAME)
            flag, _ = state.sdfg.add_array(f"{node.label}_answer", [1], dace.int64, find_new_name=True)
            state.add_nedge(edge.dst, state.add_write(flag), dace.Memlet(f"{edge.data.data}[0] -> [0]"))
            counts[flag] = node.label
    assert counts, "the loop is not guarded"
    return sdfg.compile(), counts


def run(compiled, counts, **arguments) -> int:
    """The number of checks that found a conflict."""
    flags = {name: np.zeros(1, np.int64) for name in counts}
    compiled(**arguments, **flags)
    return sum(int(flag[0]) for flag in flags.values())


# Reproducer (never remove): the check skipped index values past the target's extent, so out[idx - 1] with a duplicated
# index N passed and the map raced (review versioning-scatter-0).
def test_offset_slot_checks_every_slot_index():
    compiled, counts = guarded(one_based)
    n = 40000
    x = np.arange(n, dtype=float)
    distinct = np.random.default_rng(0).permutation(n) + 1
    out = np.zeros(n)
    assert run(compiled, counts, out=out, idx=distinct, x=x, N=n) == 0
    expected = np.zeros(n)
    expected[distinct - 1] = x
    np.testing.assert_array_equal(out, expected)
    out = np.zeros(n)
    assert run(compiled, counts, out=out, idx=np.full(n, n), x=x, N=n) == 1
    assert out[n - 1] == n - 1


def test_negative_index_values_are_checked_under_a_positive_offset():
    compiled, counts = guarded(shifted)
    n = 40000
    x = np.arange(n, dtype=float)
    distinct = np.random.default_rng(0).permutation(n) - n
    out = np.zeros(n)
    assert run(compiled, counts, out=out, idx=distinct, x=x, N=n, M=n) == 0
    expected = np.zeros(n)
    expected[distinct + n] = x
    np.testing.assert_array_equal(out, expected)
    out = np.zeros(n)
    assert run(compiled, counts, out=out, idx=np.full(n, -1), x=x, N=n, M=n) == 1
    assert out[n - 1] == n - 1


def test_repeated_sentinel_of_a_masked_scatter_passes():
    compiled, counts = guarded(masked_one_based)
    n = 40000
    x = np.arange(n, dtype=float)
    idx = np.random.default_rng(0).permutation(n) + 1
    idx[::3] = -7
    out = np.zeros(n)
    assert run(compiled, counts, out=out, idx=idx, x=x, N=n) == 0
    expected = np.zeros(n)
    expected[idx[idx > 0] - 1] = x[idx > 0]
    np.testing.assert_array_equal(out, expected)


# Reproducer (never remove): the once-per-row check skipped negative entries, so out[g + N] with a row holding -1 twice
# passed it.
def test_the_row_check_counts_every_slot_index_under_a_positive_offset():
    sdfg = shifted_row.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    assert any(region.label == "_row_guard_idx" for region in sdfg.all_control_flow_regions())
    compiled, counts = compiled_with_answers(sdfg)
    n = 4000
    x = np.arange(n, dtype=float)
    rows = np.stack([np.random.default_rng(seed).permutation(n) - n for seed in (0, 1)]).astype(np.int64)
    out = np.zeros(n)
    assert run(compiled, counts, idx=rows, k=1, x=x, out=out, R=2, N=n, M=n) == 0
    np.testing.assert_array_equal(out[rows[1] + n], x)
    # the answer is the last row's
    rows[1] = -1
    assert run(compiled, counts, idx=rows, k=1, x=x, out=out, R=2, N=n, M=n) == 1
    assert out[n - 1] == n - 1


def checks_of(program) -> int:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    return sum(isinstance(node, ScatterConflictCheck) for node, _ in sdfg.all_nodes_recursive())


# Reproducer (never remove): out[a[i] + b[i]] was guarded by checking a and b each alone, so two permutations with a
# constant sum passed and the map raced (review versioning-scatter-1). The same for an inner iterator: out[idx[i] + d].
def test_a_slot_of_two_varying_values_is_not_guarded_by_each_alone():
    assert checks_of(sum_of_indices) == 0
    assert checks_of(index_plus_inner) == 0


def test_blocks_apart_by_the_scale_of_the_index_stay_guarded():
    compiled, counts = guarded(blocks_of_index)
    n = 4000
    x = np.arange(n, dtype=float)
    idx = np.random.default_rng(0).permutation(n)
    out = np.zeros(3 * n)
    assert run(compiled, counts, out=out, idx=idx, x=x, N=n, M=3 * n) == 0
    expected = np.zeros(3 * n)
    acc = x.copy()
    for d in range(3):
        acc = 0.5 * acc + d
        expected[3 * idx + d] = acc
    np.testing.assert_array_equal(out, expected)


# Reproducer (never remove): a scatter whose store is in a nested SDFG was checked as if the loaded value were the slot,
# so dst[k + 3] skipped the negative values of idx and the map raced.
def test_offset_slot_inside_a_nest_checks_every_slot_index():
    sdfg = nested_scatter("k + 3")
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    compiled, counts = compiled_with_answers(sdfg)
    n = 40000
    src = np.arange(n, dtype=float)
    dst = np.zeros(n)
    distinct = np.random.default_rng(0).permutation(n) - 3
    assert run(compiled, counts, src=src, idx=distinct, dst=dst, N=n) == 0
    np.testing.assert_array_equal(dst[distinct + 3], src)
    assert run(compiled, counts, src=src, idx=np.full(n, -1), dst=dst, N=n) == 1
    assert dst[2] == n - 1


# Reproducer (never remove): the same check answered for dst[k // 2], dst[k + i] and a value read once for all
# iterations, none of which distinct values of idx make distinct.
def test_a_slot_inside_a_nest_that_distinct_values_do_not_separate_is_not_guarded():
    for write, read in (("k // 2", "idx[i]"), ("(k + i) % N", "idx[i]"), ("k + i", "idx[i]"), ("k", "idx[0]")):
        sdfg = nested_scatter(write, read)
        ScatterToGuardedMaps().apply_pass(sdfg, {})
        assert not any(isinstance(node, ScatterConflictCheck) for node, _ in sdfg.all_nodes_recursive()), write


if __name__ == "__main__":
    test_a_span_no_slots_can_have_takes_the_in_order_arm()
    test_readable_code_bounds_the_span()
    test_a_check_without_a_tag_array_knows_the_extent_of_the_scatter()
    test_the_row_check_counts_every_slot_index_under_a_positive_offset()
    test_offset_slot_inside_a_nest_checks_every_slot_index()
    test_a_slot_inside_a_nest_that_distinct_values_do_not_separate_is_not_guarded()
    test_a_slot_of_two_varying_values_is_not_guarded_by_each_alone()
    test_blocks_apart_by_the_scale_of_the_index_stay_guarded()
    test_every_expansion_counts_from_the_lowest_slot_value()
    test_readable_code_counts_from_the_lowest_slot_value()
    test_offset_slot_checks_every_slot_index()
    test_negative_index_values_are_checked_under_a_positive_offset()
    test_repeated_sentinel_of_a_masked_scatter_passes()
