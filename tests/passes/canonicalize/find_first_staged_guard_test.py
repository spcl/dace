# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An early exit whose guard reads a scalar staged from ``d[i]`` lifts to a parallel search, as the symbol guard did."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.find_first import FindFirst
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.helpers.premises import nonnegative

N = dace.symbol("N")


@dace.program
def exit_on_negative(a: dace.float64[N], b: dace.float64[N], d: dace.float64[N]):
    for i in range(N):
        if d[i] < 0.0:
            break
        a[i] = a[i] * b[i]


# Reproducer: canonicalize: data guards are scalars (bc41ae53ed); find-first read only symbol guards
@pytest.mark.parametrize("hit", [None, 0, 17, 63])
def test_a_break_on_a_staged_guard_lifts_to_find_first_and_keeps_the_values(hit):
    sdfg = exit_on_negative.to_sdfg(simplify=True)
    sdfg.name = f"exit_on_negative_staged_{hit}"
    canonicalize(nonnegative(sdfg, ["N"]), validate=True)
    assert any(isinstance(node, FindFirst) for node, _ in sdfg.all_nodes_recursive())

    rng = np.random.default_rng(7)
    a, b = rng.random(64), rng.random(64)
    d = rng.random(64) + 0.5
    if hit is not None:
        d[hit] = -1.0
    expected = a.copy()
    stop = 64 if hit is None else hit
    expected[:stop] = a[:stop] * b[:stop]
    got = a.copy()
    sdfg(a=got, b=b, d=d, N=64)
    assert np.allclose(got, expected)


@dace.program
def exit_on_restaged_guard(a: dace.float64[N], b: dace.float64[N], idx: dace.int64[1]):
    idx[0] = -1
    for i in range(N):
        t = a[i]
        t = b[i]
        if t > 3.0:
            idx[0] = i
            break


def first_above_three(values: np.ndarray) -> int:
    hits = np.flatnonzero(values > 3.0)
    return int(hits[0]) if hits.size else -1


# Reproducer: FindFirstLift bound a guard scalar written twice to its first source (855610b1ed)
def test_a_guard_scalar_written_twice_binds_its_last_write():
    sdfg = exit_on_restaged_guard.to_sdfg(simplify=False)
    canonicalize(sdfg, target="cpu", validate=True)
    a, b = np.arange(16) + 8.0, np.arange(16) * 1.0
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a, b=b, idx=idx, N=16)
    assert idx[0] == first_above_three(b)


@dace.program
def overwritten_guard(a: dace.float64[N], c: dace.int64[N], d: dace.float64[N], e: dace.float64[N]):
    for i in range(N):
        v = d[i]
        if c[i] > 0:
            v = e[i]
        if v < 0.0:
            break
        a[i] = a[i] + 1.0


# Reproducer: a guard scalar staged from d[i] and then overwritten in a branch before the test: the search must not
# bind the test to the first write's element.
def test_a_conditional_guard_overwrite_is_not_bound_to_the_first_stage():
    sdfg = overwritten_guard.to_sdfg(simplify=False)
    sdfg.name = "overwritten_guard"
    canonicalize(nonnegative(sdfg, ["N"]), validate=True)
    n = 10
    rng = np.random.default_rng(3)
    c, d, e = np.ones(n, dtype=np.int64), rng.random(n) + 0.2, rng.random(n) + 0.2
    c[3], d[2], e[5] = 0, -1.0, -1.0
    a = np.zeros(n)
    sdfg(a=a, c=c.copy(), d=d.copy(), e=e.copy(), N=n)
    assert np.allclose(a, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])


@dace.program
def exit_on_a_flag_set_in_a_branch(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], out: dace.float64[N]):
    flag = False
    for i in range(N):
        if c[i] > 0.3:
            flag = a[i] > b[i]
        if flag:
            break
        out[i] = 1.0


# Reproducer: the predicate took the value one tasklet computes for a flag only some iterations set
def test_a_flag_set_in_a_branch_keeps_its_last_value():
    sdfg = exit_on_a_flag_set_in_a_branch.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    a, b, c = np.array([2.0, 0.0, 2.0, 0.0]), np.ones(4), np.array([0.0, 1.0, 1.0, 1.0])
    out = np.zeros(4)
    sdfg(a=a, b=b, c=c, out=out, N=4)
    assert out.tolist() == [1.0, 1.0, 0.0, 0.0]


@dace.program
def first_negative(d: dace.float64[N], pos: dace.int64[1]):
    p = -1
    for i in range(N):
        if d[i] < 0.0 and p < 0:
            p = i
    pos[0] = p


@dace.program
def last_negative_value(d: dace.float64[N], val: dace.float64[1]):
    v = 0.0
    for i in range(N):
        if d[i] < 0.0:
            v = d[i]
    val[0] = v


# Reproducer: the record of a match lives in a scalar container since data symbols are demoted, not on an edge
@pytest.mark.parametrize("program", [first_negative, last_negative_value], ids=["first", "last"])
def test_a_match_recorded_in_a_scalar_container_lifts_to_find_first(program):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert any(isinstance(node, FindFirst) for node, _ in sdfg.all_nodes_recursive())
    assert not [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, dace.sdfg.state.LoopRegion)]
    for hits in ([2, 5], [], [0], [7]):
        d = np.ones(8)
        d[hits] = -1.0 - np.array(hits, dtype=np.float64)
        first = program is first_negative
        out = np.zeros(1, np.int64 if first else np.float64)
        sdfg(d=d, N=d.size, **{"pos" if first else "val": out})
        assert out[0] == ((hits[0] if hits else -1) if first else (d[hits[-1]] if hits else 0.0)), (hits, out)


@dace.program
def first_negative_from_a_nonnegative_seed(d: dace.float64[N], pos: dace.int64[1], seed: dace.int64[1]):
    p = seed[0]
    for i in range(N):
        if d[i] < 0.0 and p < 3:
            p = i
    pos[0] = p


def test_a_sentinel_that_a_recorded_index_leaves_open_keeps_the_loop():
    """``p < 3`` still holds after recording index 1, so a later index records too."""
    sdfg = first_negative_from_a_nonnegative_seed.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert not any(isinstance(node, FindFirst) for node, _ in sdfg.all_nodes_recursive())
    d, pos = np.ones(8), np.zeros(1, np.int64)
    d[[1, 2, 5, 6]] = -1.0
    sdfg(d=d, pos=pos, seed=np.zeros(1, np.int64), N=d.size)
    assert pos[0] == 5


if __name__ == "__main__":
    for hit in (None, 0, 17, 63):
        test_a_break_on_a_staged_guard_lifts_to_find_first_and_keeps_the_values(hit)
    test_a_guard_scalar_written_twice_binds_its_last_write()
    test_a_conditional_guard_overwrite_is_not_bound_to_the_first_stage()
    test_a_flag_set_in_a_branch_keeps_its_last_value()
    for program in (first_negative, last_negative_value):
        test_a_match_recorded_in_a_scalar_container_lifts_to_find_first(program)
    test_a_sentinel_that_a_recorded_index_leaves_open_keeps_the_loop()
