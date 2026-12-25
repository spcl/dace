# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``replace_iterator`` and ``replace_subset_expressions``: one iterator substitution shared by the
iteration-domain normalizers."""

import re

import pytest
import sympy

import dace
from dace import subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.normalization.substitute_iterator import (
    replace_iterator,
    replace_subset_expressions,
)

N = dace.symbol("N")


@dace.program
def _memlet_prog(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        B[i] = A[i] + 1.0


@dace.program
def _tasklet_prog(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        B[i] = A[i] * i


@dace.program
def _modulo_prog(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        B[i] = A[(i + 1) % N]


@dace.program
def _loop_prog(A: dace.float64[N]):
    for i in range(N):
        A[i] = A[i] + 1.0


def _map_entry(sdfg: dace.SDFG) -> tuple[dace.SDFGState, nodes.MapEntry]:
    """The single map entry of ``sdfg`` and the state holding it."""
    found = [(parent, node) for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert len(found) == 1
    return found[0][0], found[0][1]


def _loop(sdfg: dace.SDFG) -> LoopRegion:
    """The single ``i`` loop of ``sdfg``."""
    found = [
        region
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion) and region.loop_variable == "i"
    ]
    assert len(found) == 1
    return found[0]


def _subset_names(state: dace.SDFGState) -> set[str]:
    """Every free symbol name read by a memlet subset of ``state``."""
    names: set[str] = set()
    for edge in state.edges():
        for subset in (edge.data.subset, edge.data.other_subset):
            if subset is not None:
                names.update(str(symbol) for symbol in subset.free_symbols)
    return names


def test_replace_iterator_rewrites_memlet_subsets() -> None:
    sdfg = _memlet_prog.to_sdfg()
    sdfg.add_symbol("k", dace.int64)
    state, entry = _map_entry(sdfg)
    replace_iterator(entry, state, "i", symbolic.pystr_to_symbolic("k"))
    assert _subset_names(state) == {"k", "N"}
    assert entry.map.params == ["i"]
    assert str(entry.map.range) == "0:N"
    sdfg.validate()


def test_replace_iterator_rewrites_tasklet_code() -> None:
    sdfg = _tasklet_prog.to_sdfg()
    sdfg.add_symbol("k", dace.int64)
    state, entry = _map_entry(sdfg)
    replace_iterator(entry, state, "i", symbolic.pystr_to_symbolic("k + 1"))
    tasklets = [node for node in state.nodes() if isinstance(node, nodes.Tasklet)]
    assert tasklets
    assert any("k" in tasklet.code.as_string for tasklet in tasklets)
    for tasklet in tasklets:
        assert re.search(r"\bi\b", tasklet.code.as_string) is None
    sdfg.validate()


def test_replace_iterator_rewrites_interstate_edges_and_keeps_header() -> None:
    sdfg = _loop_prog.to_sdfg()
    sdfg.add_symbol("t", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    loop = _loop(sdfg)
    header = (loop.init_statement.as_string, loop.loop_condition.as_string, loop.update_statement.as_string)
    body = loop.start_block
    extra = loop.add_state("extra", is_start_block=False)
    loop.add_edge(body, extra, dace.InterstateEdge(assignments={"t": "i + 1"}))
    replace_iterator(loop, None, "i", symbolic.pystr_to_symbolic("k + 1"))
    assert [dict(edge.data.assignments) for edge in loop.edges()] == [{"t": "((k + 1) + 1)"}]
    assert (loop.init_statement.as_string, loop.loop_condition.as_string, loop.update_statement.as_string) == header
    assert loop.loop_variable == "i"
    sdfg.validate()


def _nested_sdfg() -> tuple[dace.SDFG, dace.SDFGState, nodes.MapEntry]:
    """A map over ``i`` whose body reads through a nested SDFG mapped at ``s: i``."""
    sdfg = dace.SDFG("nested_symmap")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    state = sdfg.add_state("s")
    entry, exit = state.add_map("m", dict(i="0:N"))
    outer_read = state.add_read("A")
    outer_write = state.add_write("B")
    inner_read = state.add_read("A")
    inner_write = state.add_write("B")
    inner = dace.SDFG("inner")
    inner.add_array("x", [N], dace.float64)
    inner.add_array("y", [N], dace.float64)
    inner.add_symbol("s", dace.int64)
    inner_state = inner.add_state("is")
    inner_in = inner_state.add_read("x")
    inner_out = inner_state.add_write("y")
    tasklet = inner_state.add_tasklet("t", {"inp"}, {"out"}, "out = inp + s")
    inner_state.add_edge(inner_in, None, tasklet, "inp", dace.Memlet("x[s]"))
    inner_state.add_edge(tasklet, "out", inner_out, None, dace.Memlet("y[s]"))
    nested = state.add_nested_sdfg(inner, {"x"}, {"y"}, symbol_mapping={"s": "i"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit.add_in_connector("IN_B")
    exit.add_out_connector("OUT_B")
    state.add_edge(outer_read, None, entry, "IN_A", dace.Memlet("A[0:N]"))
    state.add_edge(entry, "OUT_A", inner_read, None, dace.Memlet("A[i]"))
    state.add_edge(inner_read, None, nested, "x", dace.Memlet("A[i]"))
    state.add_edge(nested, "y", inner_write, None, dace.Memlet("B[i]"))
    state.add_edge(inner_write, None, exit, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(exit, "OUT_B", outer_write, None, dace.Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg, state, entry


def test_replace_iterator_rewrites_nested_symbol_mapping() -> None:
    sdfg, state, entry = _nested_sdfg()
    replace_iterator(entry, state, "i", symbolic.pystr_to_symbolic("k"))
    nested = next(node for node in state.nodes() if isinstance(node, nodes.NestedSDFG))
    assert nested.symbol_mapping["s"] == symbolic.pystr_to_symbolic("k")
    inner = nested.sdfg
    inner_tasklet = next(node for node in next(iter(inner.states())).nodes() if isinstance(node, nodes.Tasklet))
    assert re.search(r"\bs\b", inner_tasklet.code.as_string) is not None
    assert re.search(r"\b[ik]\b", inner_tasklet.code.as_string) is None
    assert _subset_names(state) == {"k", "N"}
    sdfg.validate()


def test_replace_iterator_needs_state_for_map() -> None:
    sdfg = _memlet_prog.to_sdfg()
    unused_state, entry = _map_entry(sdfg)
    with pytest.raises(ValueError):
        replace_iterator(entry, None, "i", symbolic.pystr_to_symbolic("k"))


def test_replace_subset_expressions_rewrites_only_range_subsets() -> None:
    """A whole-expression key folds in every ``Range`` memlet subset of the state and nowhere else; the saved
    copies (one per occurrence, in edge order) put the subsets back, and an empty replacement changes nothing."""
    sdfg = _modulo_prog.to_sdfg()
    state, _entry = _map_entry(sdfg)
    mod = None
    for edge in state.edges():
        if isinstance(edge.data.subset, subsets.Range):
            for rng in edge.data.subset.ranges:
                for expr in rng:
                    if isinstance(expr, sympy.Basic) and expr.atoms(sympy.Mod):
                        mod = next(iter(expr.atoms(sympy.Mod)))
    assert mod is not None
    codes_before = [node.code.as_string for node in state.nodes() if isinstance(node, nodes.Tasklet)]
    saved: list[tuple[subsets.Range, list, list]] = []
    replace_subset_expressions(state, {mod: mod.args[0]}, saved)
    assert saved
    for edge in state.edges():
        for subset in (edge.data.subset, edge.data.other_subset):
            if isinstance(subset, subsets.Range):
                for rng in subset.ranges:
                    for expr in rng:
                        if isinstance(expr, sympy.Basic):
                            assert not expr.atoms(sympy.Mod)
    assert [node.code.as_string for node in state.nodes() if isinstance(node, nodes.Tasklet)] == codes_before
    for subset, ranges, tile_sizes in reversed(saved):
        subset.ranges[:] = ranges
        subset.tile_sizes[:] = tile_sizes
    restored = [
        str(rng)
        for edge in state.edges()
        if isinstance(edge.data.subset, subsets.Range)
        for rng in edge.data.subset.ranges
    ]
    assert any("Mod" in text for text in restored)
    saved.clear()
    replace_subset_expressions(state, {}, saved)
    assert saved == []
    sdfg.validate()


def test_replace_iterator_rejects_other_scopes() -> None:
    sdfg = _memlet_prog.to_sdfg()
    state = next(iter(sdfg.states()))
    with pytest.raises(TypeError):
        replace_iterator(state, state, "i", symbolic.pystr_to_symbolic("k"))


if __name__ == "__main__":
    test_replace_iterator_rewrites_memlet_subsets()
    test_replace_iterator_rewrites_tasklet_code()
    test_replace_iterator_rewrites_interstate_edges_and_keeps_header()
    test_replace_iterator_rewrites_nested_symbol_mapping()
    test_replace_iterator_needs_state_for_map()
    test_replace_subset_expressions_rewrites_only_range_subsets()
    test_replace_iterator_rejects_other_scopes()
