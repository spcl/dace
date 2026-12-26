# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A symbol a nested SDFG reads only as data reaches it as a scalar connector, not through the symbol mapping."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import (
    DemoteNonStructuralSymbols,
    structural_symbols,
)


def reader_sdfg(name: str, use: str) -> dace.SDFG:
    """Writes into ``out`` using the free symbol ``m`` as ``use``: data, index, or loop bound."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_symbol("m", dace.int64)
    if use == "loop":
        loop = LoopRegion("loop", "i < m", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop, is_start_block=True)
        state = loop.add_state("body", is_start_block=True)
        subset = "i"
    else:
        state = sdfg.add_state("compute")
        subset = "m" if use == "index" else "0"
    tasklet = state.add_tasklet("t", {}, {"o"}, "o = m" if use == "data" else "o = 1.0")
    state.add_edge(tasklet, "o", state.add_access("out"), None, dace.Memlet(f"out[{subset}]"))
    return sdfg


def branching_sdfg() -> dace.SDFG:
    """Writes 1.0 to ``out[0]`` when the free symbol ``m`` exceeds 2 and 2.0 otherwise: ``m`` is a plain condition value."""
    sdfg = dace.SDFG("branching")
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_symbol("m", dace.int64)
    head = sdfg.add_state("head", is_start_block=True)
    for label, cond, value in (("big", "m > 2", "1.0"), ("small", "not (m > 2)", "2.0")):
        state = sdfg.add_state(label)
        tasklet = state.add_tasklet("t", {}, {"o"}, f"o = {value}")
        state.add_edge(tasklet, "o", state.add_access("out"), None, dace.Memlet("out[0]"))
        sdfg.add_edge(head, state, dace.InterstateEdge(condition=cond))
    return sdfg


def wrap(name: str, inner: dace.SDFG, inner_name: str, value: str) -> dace.SDFG:
    """An SDFG whose single state holds ``inner`` with ``inner_name: value`` mapped in."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_symbol(value.split()[0].strip("()+-*"), dace.int64)
    state = sdfg.add_state("run")
    node = state.add_nested_sdfg(inner, {}, {"out"}, symbol_mapping={inner_name: value})
    state.add_edge(node, "out", state.add_access("out"), None, dace.Memlet("out[0:8]"))
    return sdfg


def program(use: str, value: str, depth: int = 1) -> dace.SDFG:
    """``s = 3`` on an interstate edge, then ``out`` written by ``depth`` nested SDFGs reading it as ``use``."""
    inner = branching_sdfg() if use == "branch" else reader_sdfg("reader", use)
    mapped = "m"
    for level in range(depth - 1):
        inner = wrap(f"middle{level}", inner, "m", "m")
    sdfg = dace.SDFG(f"nsdfg_dataflow_{use}_{depth}")
    sdfg.add_symbol("s", dace.int64)
    sdfg.add_array("out", [8], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    state = sdfg.add_state("run")
    sdfg.add_edge(first, state, dace.InterstateEdge(assignments={"s": "3"}))
    node = state.add_nested_sdfg(inner, {}, {"out"}, symbol_mapping={mapped: value})
    state.add_edge(node, "out", state.add_access("out"), None, dace.Memlet("out[0:8]"))
    return sdfg


def nested_nodes(sdfg: dace.SDFG) -> list[nodes.NestedSDFG]:
    return [
        n
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for n in st.nodes()
        if isinstance(n, nodes.NestedSDFG)
    ]


def run(sdfg: dace.SDFG) -> np.ndarray:
    out = np.zeros(8)
    sdfg(out=out)
    return out


@pytest.mark.parametrize("value, expected", [("s", 3.0), ("s + 1", 4.0)])
def test_data_only_symbol_becomes_scalar_connector(value: str, expected: float):
    sdfg = program("data", value)
    assert run(sdfg)[0] == expected
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (node,) = nested_nodes(sdfg)
    assert "m" in node.in_connectors
    assert "m" not in node.symbol_mapping
    assert "s" not in sdfg.symbols
    assert not node.sdfg.arrays["m"].transient
    assert run(sdfg)[0] == expected


@pytest.mark.parametrize("use, value, expected", [("index", "s", 3), ("loop", "s", 3), ("index", "s + 1", 4)])
def test_structural_use_keeps_mapping(use: str, value: str, expected: int):
    sdfg = program(use, value)
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None
    sdfg.validate()
    (node,) = nested_nodes(sdfg)
    assert {k: str(v) for k, v in node.symbol_mapping.items()} == {"m": value}
    assert not node.in_connectors
    assert "s" in structural_symbols(sdfg)
    out = run(sdfg)
    assert np.count_nonzero(out) == (expected if use == "loop" else 1)


@pytest.mark.parametrize("value, expected", [("s", 3.0), ("s + 1", 4.0)])
def test_nested_depth_two_data_only(value: str, expected: float):
    sdfg = program("data", value, depth=2)
    assert run(sdfg)[0] == expected
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    middle, reader = nested_nodes(sdfg)[0], nested_nodes(sdfg)[1]
    assert "m" in middle.in_connectors and not middle.symbol_mapping
    assert "m" in reader.in_connectors and not reader.symbol_mapping
    assert run(sdfg)[0] == expected


@pytest.mark.parametrize("value, expected", [("s", 1.0), ("s - 2", 2.0)])
def test_symbol_read_by_nested_branch_condition_becomes_scalar_connector(value: str, expected: float):
    sdfg = program("branch", value)
    (node,) = nested_nodes(sdfg)
    assert run(sdfg)[0] == expected
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "m" in node.in_connectors
    assert run(sdfg)[0] == expected


def test_nested_depth_two_structural_inside_keeps_mapping():
    sdfg = program("index", "s", depth=2)
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None
    assert all(not n.in_connectors for n in nested_nodes(sdfg))
    assert run(sdfg)[3] == 1.0


if __name__ == "__main__":
    test_data_only_symbol_becomes_scalar_connector("s", 3.0)
    test_data_only_symbol_becomes_scalar_connector("s + 1", 4.0)
    test_structural_use_keeps_mapping("index", "s", 3)
    test_structural_use_keeps_mapping("loop", "s", 3)
    test_structural_use_keeps_mapping("index", "s + 1", 4)
    test_nested_depth_two_data_only("s", 3.0)
    test_nested_depth_two_data_only("s + 1", 4.0)
    test_symbol_read_by_nested_branch_condition_becomes_scalar_connector("s", 1.0)
    test_symbol_read_by_nested_branch_condition_becomes_scalar_connector("s - 2", 2.0)
    test_nested_depth_two_structural_inside_keeps_mapping()
