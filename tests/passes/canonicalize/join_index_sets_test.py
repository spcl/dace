# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for :class:`JoinIndexSets`, the scaled-tile case of :class:`UntileMaps`, and
:class:`MergeDuplicateScalars`: a loop blocked by hand into whole blocks plus a remainder canonicalizes to one Map
over every point."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.join_index_sets import JoinIndexSets
from dace.transformation.passes.canonicalize.merge_duplicate_scalars import MergeDuplicateScalars
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.untile_loops import UntileMaps

N = dace.symbol("N")
M = dace.symbol("M")
BLOCK = 4


def map_entries(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]


def block_and_remainder(tail_offset: str, tail_factor: int) -> dace.SDFG:
    """``b[i] = 2 * a[i]`` over the whole blocks ``[0, 4 * (N // 4))``, then over the remainder, written at
    ``i + tail_offset`` with ``tail_factor``."""
    sdfg = dace.SDFG("block_and_remainder")
    sdfg.add_array("a", [N + 1], dace.float64)
    sdfg.add_array("b", [N + 1], dace.float64)
    state = sdfg.add_state()
    a, b = state.add_read("a"), state.add_write("b")
    whole = f"{BLOCK} * int_floor(N, {BLOCK})"
    state.add_mapped_tasklet(
        "blocks",
        {"i": f"0:{whole}"},
        {"x": dace.Memlet("a[i]")},
        "y = 2 * x",
        {"y": dace.Memlet("b[i]")},
        input_nodes={"a": a},
        output_nodes={"b": b},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "remainder",
        {"i": f"0:N - {whole}"},
        {"x": dace.Memlet(f"a[i + {tail_offset}]")},
        f"y = {tail_factor} * x",
        {"y": dace.Memlet(f"b[i + {tail_offset}]")},
        input_nodes={"a": a},
        output_nodes={"b": b},
        external_edges=True,
    )
    sdfg.set_symbol_assumptions("N", frozenset({symbolic.Predicate.NONNEGATIVE}))
    return sdfg


@pytest.mark.parametrize("n", [3, 8, 9])
def test_adjacent_block_and_remainder_join(n: int) -> None:
    """The remainder starts where the blocks end and repeats their body: one Map over ``[0, N)``, same result."""
    sdfg = block_and_remainder(f"{BLOCK} * int_floor(N, {BLOCK})", 2)
    assert JoinIndexSets().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (entry,) = map_entries(sdfg)
    assert entry.map.range.ranges[0][0] == 0 and str(entry.map.range.ranges[0][1]) == "N - 1"
    a = np.random.default_rng(0).random(n + 1)
    b = np.zeros(n + 1)
    sdfg(a=a, b=b, N=n)
    np.testing.assert_allclose(b[:n], 2 * a[:n])


@pytest.mark.parametrize(
    "tail_offset, tail_factor",
    [(f"{BLOCK} * int_floor(N, {BLOCK}) + 1", 2), (f"{BLOCK} * int_floor(N, {BLOCK})", 3)],
    ids=["gap", "other_body"],
)
def test_gap_or_other_body_stays_split(tail_offset: str, tail_factor: int) -> None:
    """A remainder one past the blocks' end, or one with another body, is no piece of the blocks' Map."""
    sdfg = block_and_remainder(tail_offset, tail_factor)
    assert JoinIndexSets().apply_pass(sdfg, {}) is None
    assert len(map_entries(sdfg)) == 2


@dace.program
def tiled_by_counter(a: dace.float64[N], b: dace.float64[N]):
    for t in dace.map[0 : N // 4]:
        for p in dace.map[0:4]:
            b[4 * t + p] = 2 * a[4 * t + p]


@pytest.mark.parametrize("collapse", [False, True], ids=["nested", "collapsed"])
def test_untile_scaled_tile_counter(collapse: bool) -> None:
    """A tile counter ``t`` with unit step over ``[0, N // 4)`` and a point ``p`` in ``[0, 4)`` read as ``4 * t + p``,
    in two nested Maps or collapsed into one: one Map over the points of the whole tiles."""
    sdfg = tiled_by_counter.to_sdfg(simplify=True)
    if collapse:
        from dace.transformation.dataflow import MapCollapse

        assert sdfg.apply_transformations(MapCollapse) == 1
    assert UntileMaps().apply_pass(sdfg, {}) == 1
    (entry,) = map_entries(sdfg)
    assert str(entry.map.range.ranges[0][1]) == "4*int_floor(N, 4) - 1"
    a = np.random.default_rng(1).random(11)
    b = np.zeros(11)
    sdfg(a=a, b=b, N=11)
    np.testing.assert_allclose(b[:8], 2 * a[:8])
    assert not b[8:].any()


def test_duplicate_invariant_scalars_merge() -> None:
    """Two transient scalars computed alike from one unwritten input are one; their readers read the first."""
    sdfg = dace.SDFG("duplicate_scalars")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_scalar("k", dace.float64)
    state = sdfg.add_state()
    b = state.add_write("b")
    for name, rng in (("s0", "0:M"), ("s1", "M:N")):
        sdfg.add_scalar(name, dace.float64, transient=True)
        negate = state.add_tasklet(f"neg_{name}", {"inp"}, {"out"}, "out = -inp")
        state.add_edge(state.add_read("k"), None, negate, "inp", dace.Memlet("k[0]"))
        value = state.add_access(name)
        state.add_edge(negate, "out", value, None, dace.Memlet(f"{name}[0]"))
        state.add_mapped_tasklet(
            f"scale_{name}",
            {"i": rng},
            {"x": dace.Memlet("a[i]"), "s": dace.Memlet(f"{name}[0]")},
            "y = s * x",
            {"y": dace.Memlet("b[i]")},
            input_nodes={name: value},
            output_nodes={"b": b},
            external_edges=True,
        )
    assert MergeDuplicateScalars().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "s1" not in sdfg.arrays
    assert sum(isinstance(n, nodes.Tasklet) and n.label.startswith("neg_") for n in state.nodes()) == 1
    a = np.random.default_rng(2).random(9)
    b_out = np.zeros(9)
    sdfg(a=a, b=b_out, k=np.float64(1.5), N=9, M=4)
    np.testing.assert_allclose(b_out, -1.5 * a)


@dace.program
def blocked_screened_sum(
    x: dace.float64[N], y: dace.float64[M], w: dace.float64[M], s: dace.float64, out: dace.float64[N]
):
    nblocks = N // 4
    for blk in range(nblocks):
        start = blk * 4
        d = x[start : start + 4, np.newaxis] - y[np.newaxis, :]
        out[start : start + 4] = np.sum(w[np.newaxis, :] * np.exp(-s * np.abs(d)), axis=1)
    tail = nblocks * 4
    dt = x[tail:N, np.newaxis] - y[np.newaxis, :]
    out[tail:N] = np.sum(w[np.newaxis, :] * np.exp(-s * np.abs(dt)), axis=1)


def test_blocked_kernel_canonicalizes_to_one_point_map() -> None:
    """Whole blocks plus a remainder, each with its own ``-s``: canonical, one Map over every point and no block
    split left, numerically equal."""
    sdfg = blocked_screened_sum.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True, target="cpu", nonnegative_symbols=["N", "M"])
    assert not any("int_floor" in str(entry.map.range) for entry in map_entries(sdfg))
    rng = np.random.default_rng(3)
    n, m = 11, 5
    x, y, w = rng.random(n), rng.random(m), rng.random(m)
    out = np.zeros(n)
    sdfg(x=x, y=y, w=w, s=np.float64(0.7), out=out, N=n, M=m)
    expected = (w[None, :] * np.exp(-0.7 * np.abs(x[:, None] - y[None, :]))).sum(axis=1)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


@dace.program
def records_of_three(a: dace.float64[3 * N], b: dace.float64[3 * N]):
    for atom in dace.map[0:N]:
        for c in dace.map[0:3]:
            b[3 * atom + c] = 2 * a[3 * atom + c]


@pytest.mark.parametrize("collapse", [False, True], ids=["nested", "collapsed"])
def test_records_are_no_tiles(collapse: bool) -> None:
    """A Map over records of three fields read as ``3 * atom + c`` counts no whole tiles (``N``, not ``M // 3``),
    so it keeps both dimensions, nested or collapsed into one Map."""
    sdfg = records_of_three.to_sdfg(simplify=True)
    if collapse:
        from dace.transformation.dataflow import MapCollapse

        assert sdfg.apply_transformations(MapCollapse) == 1
    assert UntileMaps().apply_pass(sdfg, {}) is None
