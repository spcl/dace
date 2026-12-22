# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A conflict-free update of an array stays a WCR while another iteration may write the same element through another
index: ``bins[i] += a`` beside ``bins[ip[i]] += a``."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.normalization.revert_nonreduction_wcr import RevertNonReductionWCR
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target

N = dace.symbol("N")
LENGTH = 1 << 16


@dace.program
def scatter_then_owned(bins: dace.float64[N], src: dace.float64[N], ip: dace.int64[N]):
    for i in dace.map[0:N]:
        bins[ip[i]] += src[i]
        bins[i] += src[i]


@dace.program
def owned_then_scatter(bins: dace.float64[N], src: dace.float64[N], ip: dace.int64[N]):
    for i in dace.map[0:N]:
        bins[i] += src[i]
        bins[ip[i]] += src[i]


@dace.program
def scatter_then_owned_loop(bins: dace.float64[N], src: dace.float64[N], ip: dace.int64[N]):
    for i in range(N):
        bins[ip[i]] += src[i]
        bins[i] += src[i]


@dace.program
def owned_then_scatter_loop(bins: dace.float64[N], src: dace.float64[N], ip: dace.int64[N]):
    for i in range(N):
        bins[i] += src[i]
        bins[ip[i]] += src[i]


@dace.program
def scatter_then_owned_max(bins: dace.float64[N], src: dace.float64[N], ip: dace.int64[N]):
    for i in dace.map[0:N]:
        bins[ip[i]] = max(bins[ip[i]], src[i])
        bins[i] = max(bins[i], src[i] + 1)


def canonical(program, name: str):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, validate=True, target="cpu")
    finalize_for_target(sdfg, "cpu")
    return sdfg.compile()


@pytest.mark.parametrize(
    "program", [scatter_then_owned, owned_then_scatter, scatter_then_owned_loop, owned_then_scatter_loop]
)
def test_a_sum_beside_a_scatter_loses_no_update(program):
    compiled = canonical(program, f"mixed_{program.f.__name__}")
    rng = np.random.default_rng(0)
    for unused_run in range(10):
        ip = rng.integers(0, LENGTH, LENGTH)
        src = rng.integers(0, 9, LENGTH).astype(np.float64)
        bins = np.zeros(LENGTH)
        compiled(bins=bins, src=src, ip=ip, N=LENGTH)
        expected = src.copy()
        np.add.at(expected, ip, src)
        np.testing.assert_array_equal(bins, expected)


def test_a_max_beside_a_scattered_max_loses_no_update():
    compiled = canonical(scatter_then_owned_max, "mixed_max")
    rng = np.random.default_rng(1)
    for unused_run in range(10):
        ip = rng.integers(0, 64, LENGTH)
        src = rng.permutation(LENGTH).astype(np.float64)
        bins = np.zeros(LENGTH)
        compiled(bins=bins, src=src, ip=ip, N=LENGTH)
        expected = src + 1
        np.maximum.at(expected, ip, src)
        np.testing.assert_array_equal(bins, expected)


def two_updates(first: str, second: str, size: str = "2 * N") -> dace.SDFG:
    """A flat map over ``0:N`` adding ``src[i]`` into ``bins[first]`` and into ``bins[second]``."""
    sdfg = dace.SDFG("two_updates")
    sdfg.add_array("bins", [dace.symbolic.pystr_to_symbolic(size)], dace.float64)
    sdfg.add_array("src", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:N"})
    read, written = state.add_read("src"), state.add_write("bins")
    for label, index in (("first", first), ("second", second)):
        tasklet = state.add_tasklet(label, {"x"}, {"y"}, "y = x")
        state.add_memlet_path(read, entry, tasklet, dst_conn="x", memlet=dace.Memlet("src[i]"))
        memlet = dace.Memlet(data="bins", subset=index, wcr="lambda a, b: a + b")
        state.add_memlet_path(tasklet, exit_node, written, src_conn="y", memlet=memlet)
    sdfg.validate()
    return sdfg


def updates_left(sdfg: dace.SDFG) -> set[str]:
    """The indices of ``bins`` written through a WCR."""
    return {
        str(edge.data.subset)
        for state in sdfg.states()
        for edge in state.edges()
        if edge.data.wcr is not None and isinstance(edge.src, dace.nodes.Tasklet)
    }


@pytest.mark.parametrize(
    "first, second, size", [("i", "i", "N"), ("2 * i", "2 * i + 1", "2 * N")], ids=["same_element", "even_and_odd"]
)
def test_updates_no_two_iterations_share_turn_plain(first: str, second: str, size: str):
    sdfg = two_updates(first, second, size)
    RevertNonReductionWCR().apply_pass(sdfg, {})
    sdfg.validate()
    assert updates_left(sdfg) == set()


@pytest.mark.parametrize("first, second", [("i", "i + 1"), ("i", "N - 1 - i"), ("2 * i", "i")])
def test_updates_two_iterations_share_stay_reductions(first: str, second: str):
    sdfg = two_updates(first, second)
    RevertNonReductionWCR().apply_pass(sdfg, {})
    assert len(updates_left(sdfg)) == 2
    length = 4096
    src = np.random.default_rng(2).integers(0, 9, length).astype(np.float64)
    bins = np.zeros(2 * length)
    sdfg(bins=bins, src=src, N=length)
    index = np.arange(length)
    expected = np.zeros(2 * length)
    for subset in (first, second):
        np.add.at(expected, eval(subset, {"i": index, "N": length}), src)
    np.testing.assert_array_equal(bins, expected)
