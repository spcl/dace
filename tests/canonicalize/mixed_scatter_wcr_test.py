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


ADD = "lambda a, b: a + b"


def updates_through_a_view(matched_through_view: bool) -> dace.SDFG:
    """A flat map over ``0:N`` adding ``src[i]`` into ``bins[i]`` and into ``bins[N - 1 - i]``, one of the two through a
    View of all of ``bins``."""
    sdfg = dace.SDFG("updates_through_a_view")
    sdfg.add_array("bins", [N], dace.float64)
    sdfg.add_array("src", [N], dace.float64)
    sdfg.add_view("window", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:N"})
    read, written, view = state.add_read("src"), state.add_write("bins"), state.add_access("window")
    view.add_out_connector("views", force=True)
    through, direct = ("i", "N - 1 - i") if matched_through_view else ("N - 1 - i", "i")
    for label, index, name in (("through", through, "window"), ("direct", direct, "bins")):
        tasklet = state.add_tasklet(label, {"x"}, {"y"}, "y = x")
        state.add_memlet_path(read, entry, tasklet, dst_conn="x", memlet=dace.Memlet("src[i]"))
        target = view if name == "window" else written
        state.add_memlet_path(tasklet, exit_node, target, src_conn="y", memlet=dace.Memlet(f"{name}[{index}]", wcr=ADD))
    state.add_edge(view, "views", written, None, dace.Memlet("bins[0:N]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("matched_through_view", [False, True], ids=["other_through_view", "matched_through_view"])
def test_a_write_through_a_view_counts(matched_through_view: bool):
    sdfg = updates_through_a_view(matched_through_view)
    RevertNonReductionWCR().apply_pass(sdfg, {})
    assert len(updates_left(sdfg)) == 2


@pytest.mark.parametrize(
    "lifetime, plain",
    [
        (dace.AllocationLifetime.Automatic, True),
        (dace.AllocationLifetime.State, True),
        (dace.AllocationLifetime.SDFG, True),
        (dace.AllocationLifetime.Global, False),
        (dace.AllocationLifetime.Persistent, False),
    ],
    ids=lambda value: getattr(value, "name", ""),
)
def test_only_a_transient_each_run_allocates_is_private(lifetime: dace.AllocationLifetime, plain: bool):
    """``bins[i, r]`` of one run is ``bins[i, r + 1]`` of the run before, as the runs share ``bins``."""
    inner = dace.SDFG("inner")
    inner.add_symbol("r", dace.int64)
    inner.add_array("src", [N], dace.float64)
    inner.add_array("bins", [N, 5], dace.float64, transient=True, lifetime=lifetime)
    state = inner.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:N"})
    read, written = state.add_read("src"), state.add_write("bins")
    for label, index in (("first", "i, r"), ("second", "i, r + 1")):
        tasklet = state.add_tasklet(label, {"x"}, {"y"}, "y = x")
        state.add_memlet_path(read, entry, tasklet, dst_conn="x", memlet=dace.Memlet("src[i]"))
        memlet = dace.Memlet(data="bins", subset=index, wcr=ADD)
        state.add_memlet_path(tasklet, exit_node, written, src_conn="y", memlet=memlet)
    outer = dace.SDFG("outer")
    outer.add_array("src", [N], dace.float64)
    state = outer.add_state()
    entry, exit_node = state.add_map("runs", {"r": "0:4"})
    node = state.add_nested_sdfg(inner, {"src"}, {}, {"N": "N", "r": "r"})
    state.add_memlet_path(state.add_read("src"), entry, node, dst_conn="src", memlet=dace.Memlet("src[0:N]"))
    state.add_nedge(node, exit_node, dace.Memlet())
    outer.validate()
    RevertNonReductionWCR().apply_pass(outer, {})
    assert len(updates_left(inner)) == (0 if plain else 2)


def test_a_buffer_of_state_lifetime_in_a_map_body_is_allocated_inside_the_map():
    inner = dace.SDFG("body")
    inner.add_array("v", [N], dace.float64)
    inner.add_symbol("i", dace.int64)
    inner.add_array("out", [N], dace.float64)
    inner.add_array("buffer", [N], dace.float64, transient=True, lifetime=dace.AllocationLifetime.State)
    state = inner.add_state()
    buffer = state.add_access("buffer")
    state.add_edge(state.add_read("v"), None, buffer, None, dace.Memlet("v[i]", other_subset="0"))
    state.add_edge(buffer, None, state.add_write("out"), None, dace.Memlet("buffer[0]", other_subset="i"))
    outer = dace.SDFG("buffer_in_a_map")
    outer.add_array("src", [N], dace.float64)
    outer.add_array("dst", [N], dace.float64)
    state = outer.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:N"})
    node = state.add_nested_sdfg(inner, {"v"}, {"out"}, {"N": "N", "i": "i"})
    state.add_memlet_path(state.add_read("src"), entry, node, dst_conn="v", memlet=dace.Memlet("src[0:N]"))
    state.add_memlet_path(node, exit_node, state.add_write("dst"), src_conn="out", memlet=dace.Memlet("dst[0:N]"))
    outer.validate()
    code = outer.generate_code()[0].clean_code
    assert code.index("#pragma omp parallel for") < code.index("aligned_new_array<double>")
