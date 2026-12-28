# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The answer of the scatter guard's conflict check for slots that are not the bare index value."""

import numpy as np

import dace
from dace.codegen.cpf import render
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.codegen.cpf.conftest import assert_standalone, build_standalone, call_standalone

N = dace.symbol("N")
M = dace.symbol("M")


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


def check_sdfg(implementation: str, lowest: int, tags: int | None) -> dace.SDFG:
    """One conflict check of ``ip`` into ``count``, with a tag array of ``tags`` elements if given."""
    sdfg = dace.SDFG(f"check_{implementation}_{tags}".lower())
    sdfg.add_array("ip", [N], dace.int64)
    sdfg.add_array("count", [1], dace.int64)
    state = sdfg.add_state()
    node = ScatterConflictCheck("check", lowest=lowest)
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


def guarded(program):
    """``program`` canonicalized, with the count of each conflict check returned to the caller."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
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


if __name__ == "__main__":
    test_a_slot_of_two_varying_values_is_not_guarded_by_each_alone()
    test_blocks_apart_by_the_scale_of_the_index_stay_guarded()
    test_every_expansion_counts_from_the_lowest_slot_value()
    test_readable_code_counts_from_the_lowest_slot_value()
    test_offset_slot_checks_every_slot_index()
    test_negative_index_values_are_checked_under_a_positive_offset()
    test_repeated_sentinel_of_a_masked_scatter_passes()
