# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Nested SDFG symbol mappings: required extents validate, unused names warn."""

import numpy as np
import pytest

import dace
from dace.frontend.common.einsum import create_batch_gemm_sdfg
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.sdfg.utils import prune_stale_symbol_mappings


def _interleaved():
    sdfg = dace.SDFG("accumulating_interleaved_einsum")
    sdfg.add_array("A", (6, 5, 4), dace.float64)
    sdfg.add_array("B", (3, 4, 5), dace.float64)
    sdfg.add_array("C", (6, 3, 5, 5), dace.float64)
    state = sdfg.add_state()
    from dace.libraries.blas.nodes.einsum import Einsum

    enode = Einsum("einsum")
    enode.einsum_str = "ijk,lkm->iljm"
    enode.beta = 1.0
    enode.in_connectors = {"a": None, "b": None}
    enode.out_connectors = {"out": None}
    state.add_node(enode)
    state.add_edge(state.add_read("A"), None, enode, "a", dace.Memlet("A"))
    state.add_edge(state.add_read("B"), None, enode, "b", dace.Memlet("B"))
    state.add_edge(enode, "out", state.add_write("C"), None, dace.Memlet("C"))
    return sdfg, state, enode


def test_accumulating_interleaved_accepts_exact_mapping_and_computes():
    """Exact extents validate warning-free and match NumPy."""
    sdfg, state, enode = _interleaved()
    enode.expand(state)
    from dace.sdfg import nodes as _nodes

    nested = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, _nodes.NestedSDFG) and n.symbol_mapping]
    node = next(n for n in nested if set(n.symbol_mapping) >= {"M", "K", "N"})
    assert "BATCH" not in node.symbol_mapping, sorted(node.symbol_mapping)
    assert {"M", "K", "N"} <= set(node.symbol_mapping), sorted(node.symbol_mapping)
    mapping_before = dict(node.symbol_mapping)
    sdfg.validate()
    sdfg.validate()
    assert dict(node.symbol_mapping) == mapping_before
    rng = np.random.default_rng(11)
    A, B, C = rng.random((6, 5, 4)), rng.random((3, 4, 5)), rng.random((6, 3, 5, 5))
    expected = C + np.einsum("ijk,lkm->iljm", A, B)
    sdfg(A=A, B=B, C=C)
    assert np.allclose(C, expected)


# Reproducer: mixed_precision_ir (RTX): the pivot search in a kernel lost its start value, a garbage row index crashed
@pytest.mark.parametrize("guard", ["a[i] > 0.5", None])
def test_the_start_value_of_a_symbol_a_loop_may_leave_alone_stays_mapped(guard: str | None):
    """The nest returns ``k`` after a loop that assigns it for some elements, or for every element of an empty range."""
    body = dace.SDFG("last_index")
    body.add_array("a", [4], dace.float64)
    body.add_array("found", [1], dace.int64)
    for name in ("n", "k"):
        body.add_symbol(name, dace.int64)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1")
    body.add_node(loop, is_start_block=True)
    region = loop
    if guard is not None:
        block = ConditionalBlock("if_region", sdfg=body)
        region = ControlFlowRegion("then", sdfg=body, parent=block)
        block.add_branch(CodeBlock(guard), region)
        loop.add_node(block, is_start_block=True)
    first = region.add_state("first", is_start_block=True)
    region.add_edge(first, region.add_state("second"), dace.InterstateEdge(assignments={"k": "i"}))
    after = body.add_state_after(loop, "after")
    tasklet = after.add_tasklet("store", {}, {"o"}, "o = k")
    after.add_edge(tasklet, "o", after.add_write("found"), None, dace.Memlet("found[0]"))

    sdfg = dace.SDFG(f"start_value_{guard is None}")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("found", [1], dace.int64)
    for name in ("n", "start"):
        sdfg.add_symbol(name, dace.int64)
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(body, {"a"}, {"found"}, {"n": "n", "k": "start"})
    state.add_edge(state.add_read("a"), None, nest, "a", dace.Memlet("a[0:4]"))
    state.add_edge(nest, "found", state.add_write("found"), None, dace.Memlet("found[0]"))

    assert prune_stale_symbol_mappings(sdfg) == 0
    assert set(nest.symbol_mapping) == {"n", "k"}
    found = np.zeros(1, dtype=np.int64)
    sdfg(a=np.zeros(4), found=found, n=0 if guard is None else 4, start=7)
    assert found[0] == 7


def test_symbolic_extents_and_coefficient_are_mapped():
    """Symbolic dims and alpha stay mapped with correct provenance."""
    M, K, N = (dace.symbol(s) for s in "MKN")
    alpha = dace.symbol("alpha", dace.float64)
    nsdfg = create_batch_gemm_sdfg(
        dace.float64,
        {
            "BATCH": 1,
            "M": M,
            "K": K,
            "N": N,
            "sAM": K,
            "sAK": 1,
            "sAB": 1,
            "sBK": N,
            "sBN": 1,
            "sBB": 1,
            "sCM": N,
            "sCN": 1,
            "sCB": 1,
        },
        alpha,
        0.0,
    )
    assert {"M", "K", "N", "alpha"} <= set(nsdfg.symbols), sorted(nsdfg.symbols)
    assert nsdfg.symbols["M"] == dace.int32
    assert nsdfg.symbols["alpha"] == dace.float64
    assert {"M", "K", "N"} <= {str(s) for s in nsdfg.free_symbols}
    assert "BATCH" not in {str(s) for s in nsdfg.free_symbols}


def test_undeclared_unused_key_is_extra():
    """A never-declared mapping key still warns."""
    sdfg = dace.SDFG("undeclared_extra_outer")
    sdfg.add_array("A", (30, 4), dace.float64)
    sdfg.add_array("B", (4, 15), dace.float64)
    sdfg.add_array("C", (30, 15), dace.float64)
    outer = sdfg.add_state()
    strides = {
        "BATCH": 1,
        "M": 30,
        "K": 4,
        "N": 15,
        "sAM": 4,
        "sAK": 1,
        "sAB": 1,
        "sBK": 15,
        "sBN": 1,
        "sBB": 1,
        "sCM": 15,
        "sCN": 1,
        "sCB": 1,
    }
    nsdfg = create_batch_gemm_sdfg(dace.float64, strides, 1.0, 0.0)
    mapping = {"M": 30, "K": 4, "N": 15, "EXTRA": 1}
    node = outer.add_nested_sdfg(nsdfg, {"X": None, "Y": None}, {"Z": None}, mapping)
    outer.add_edge(outer.add_read("A"), None, node, "X", dace.Memlet("A"))
    outer.add_edge(outer.add_read("B"), None, node, "Y", dace.Memlet("B"))
    outer.add_edge(node, "Z", outer.add_write("C"), None, dace.Memlet("C"))
    with pytest.warns(UserWarning, match="EXTRA"):
        sdfg.validate()
    assert "EXTRA" in node.symbol_mapping


def test_declared_unused_symbol_is_extra():
    """A declared-but-never-referenced symbol still warns."""
    sdfg = dace.SDFG("declared_extra_outer")
    sdfg.add_array("A", (30, 4), dace.float64)
    sdfg.add_array("B", (4, 15), dace.float64)
    sdfg.add_array("C", (30, 15), dace.float64)
    outer = sdfg.add_state()
    strides = {
        "BATCH": 1,
        "M": 30,
        "K": 4,
        "N": 15,
        "sAM": 4,
        "sAK": 1,
        "sAB": 1,
        "sBK": 15,
        "sBN": 1,
        "sBB": 1,
        "sCM": 15,
        "sCN": 1,
        "sCB": 1,
    }
    nsdfg = create_batch_gemm_sdfg(dace.float64, strides, 1.0, 0.0)
    nsdfg.add_symbol("EXTRA", dace.int64)
    mapping = {"M": 30, "K": 4, "N": 15, "EXTRA": 1}
    node = outer.add_nested_sdfg(nsdfg, {"X": None, "Y": None}, {"Z": None}, mapping)
    outer.add_edge(outer.add_read("A"), None, node, "X", dace.Memlet("A"))
    outer.add_edge(outer.add_read("B"), None, node, "Y", dace.Memlet("B"))
    outer.add_edge(node, "Z", outer.add_write("C"), None, dace.Memlet("C"))
    with pytest.warns(UserWarning, match="EXTRA"):
        sdfg.validate()
    assert "EXTRA" in node.symbol_mapping


def test_outer_constants_identity_preserved():
    """Constants and exact mapping survive validation unmutated."""
    sdfg = dace.SDFG("constants_outer")
    sdfg.add_constant("C0", 1.0)
    sdfg.add_array("A", (30, 4), dace.float64)
    sdfg.add_array("B", (4, 15), dace.float64)
    sdfg.add_array("C", (30, 15), dace.float64)
    outer = sdfg.add_state()
    strides = {
        "BATCH": 1,
        "M": 30,
        "K": 4,
        "N": 15,
        "sAM": 4,
        "sAK": 1,
        "sAB": 1,
        "sBK": 15,
        "sBN": 1,
        "sBB": 1,
        "sCM": 15,
        "sCN": 1,
        "sCB": 1,
    }
    nsdfg = create_batch_gemm_sdfg(dace.float64, strides, 1.0, 0.0)
    mapping_before = {"M": 30, "K": 4, "N": 15}
    node = outer.add_nested_sdfg(nsdfg, {"X": None, "Y": None}, {"Z": None}, dict(mapping_before))
    outer.add_edge(outer.add_read("A"), None, node, "X", dace.Memlet("A"))
    outer.add_edge(outer.add_read("B"), None, node, "Y", dace.Memlet("B"))
    outer.add_edge(node, "Z", outer.add_write("C"), None, dace.Memlet("C"))
    constants_before = dict(sdfg.constants_prop)
    sdfg.validate()
    sdfg.validate()
    assert dict(node.symbol_mapping) == mapping_before
    assert dict(sdfg.constants_prop) == constants_before
    assert node.symbol_mapping["M"] == 30 and node.symbol_mapping["K"] == 4 and node.symbol_mapping["N"] == 15


def interstate_defined_nest(mapping):
    """Inner assigns ``Q`` itself; a transient sized ``[Q]`` needs no mapping entry."""
    inner = dace.SDFG("inner_interstate_defined")
    inner.add_symbol("Q", dace.int64)
    inner.add_array("A", [3], dace.float64)
    inner.add_array("R", [3], dace.float64)
    inner.add_transient("T", [dace.symbol("Q", dace.int64)], dace.float64)
    assign = inner.add_state("assign")
    use = inner.add_state("use")
    inner.add_edge(assign, use, dace.InterstateEdge(assignments={"Q": "3"}))
    fill = use.add_tasklet("fill", {"a"}, {"t"}, "t = a")
    use.add_edge(use.add_read("A"), None, fill, "a", dace.Memlet("A[0]"))
    use.add_edge(fill, "t", use.add_write("T"), None, dace.Memlet("T[0]"))
    doubler = use.add_tasklet("double", {"t"}, {"r"}, "r = 2 * t")
    use.add_edge(use.add_read("T"), None, doubler, "t", dace.Memlet("T[0]"))
    use.add_edge(doubler, "r", use.add_write("R"), None, dace.Memlet("R[0]"))

    outer = dace.SDFG("outer_interstate_defined")
    outer.add_array("A", [3], dace.float64)
    outer.add_array("R", [3], dace.float64)
    state = outer.add_state()
    node = state.add_nested_sdfg(inner, {"A": None}, {"R": None}, dict(mapping))
    state.add_edge(state.add_read("A"), None, node, "A", dace.Memlet("A"))
    state.add_edge(node, "R", state.add_write("R"), None, dace.Memlet("R"))
    return outer, node


def scope_bound_nest():
    """Inner map binds ``i``; a transient shaped ``[i + 1]`` needs no mapping entry."""
    inner = dace.SDFG("inner_scope_bound")
    inner.add_array("A", [3], dace.float64)
    inner.add_array("R", [3], dace.float64)
    state = inner.add_state()
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:3"},
        {"a": dace.Memlet("A[i]")},
        "b = a",
        {"b": dace.Memlet("R[i]")},
        external_edges=True,
    )
    inner.add_transient("T", [dace.symbolic.symbol("i") + 1], dace.float64)

    outer = dace.SDFG("outer_scope_bound")
    outer.add_array("A", [3], dace.float64)
    outer.add_array("R", [3], dace.float64)
    state = outer.add_state()
    node = state.add_nested_sdfg(inner, {"A": None}, {"R": None}, {})
    state.add_edge(state.add_read("A"), None, node, "A", dace.Memlet("A"))
    state.add_edge(node, "R", state.add_write("R"), None, dace.Memlet("R"))
    return outer, node


def test_interstate_defined_extent_needs_no_mapping():
    """An internally assigned extent validates with an empty mapping and computes."""
    outer, node = interstate_defined_nest({})
    assert dict(node.symbol_mapping) == {}
    outer.validate()
    outer.validate()
    assert dict(node.symbol_mapping) == {}
    a, r = np.array([21.0, 0.0, 0.0]), np.zeros(3)
    outer(A=a, R=r)
    assert r[0] == 42.0


def test_scope_bound_extent_needs_no_mapping():
    """A map-bound extent validates with an empty mapping (validation contract)."""
    outer, node = scope_bound_nest()
    assert dict(node.symbol_mapping) == {}
    outer.validate()
    outer.validate()
    assert dict(node.symbol_mapping) == {}


def test_internally_defined_symbol_mapped_is_extra():
    """Mapping an internally owned name warns as extra, never silently required."""
    outer, node = interstate_defined_nest({"Q": 3})
    with pytest.warns(UserWarning, match="Q"):
        outer.validate()
    assert dict(node.symbol_mapping) == {"Q": 3}


if __name__ == "__main__":
    test_accumulating_interleaved_accepts_exact_mapping_and_computes()
    test_symbolic_extents_and_coefficient_are_mapped()
    test_undeclared_unused_key_is_extra()
    test_declared_unused_symbol_is_extra()
    test_outer_constants_identity_preserved()
    test_interstate_defined_extent_needs_no_mapping()
    test_scope_bound_extent_needs_no_mapping()
    test_internally_defined_symbol_mapped_is_extra()
