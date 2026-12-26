# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GER must not map the dead ``m``/``n`` dimension properties into its expansion.

``Ger`` reads its sizes from the memlets, never from ``node.m``/``node.n``.
Bare-symbol defaults for those properties used to enter the NestedSDFG
``symbol_mapping`` (via ``node.free_symbols``) while the expansion never used
them, so every block lowering validated with
``ger maps to unused symbol(s): {'m', 'n'}`` (an error under ``-W error``).
"""

import copy
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pytest

import dace
from dace.libraries.blas import Ger
from dace.sdfg import nodes as nd
from tests.library.blas_in_kernel_common import BLOCK, lowered_on_the_block, per_block


def test_ger_defaults_carry_no_dimension_symbols():
    node = Ger("ger", alpha=1.5)
    assert node.m is None
    assert node.n is None
    assert "m" not in node.free_symbols
    assert "n" not in node.free_symbols


def test_ger_explicit_int_sizes_carry_no_symbols():
    node = Ger("ger", m=5, n=4, alpha=1.5)
    assert node.free_symbols == set()


def test_ger_dispatch_and_metadata_preserved():
    assert {"pure", "CUDA (block strided)", "OpenBLAS", "cuBLAS"} <= set(Ger.implementations)
    for kwargs in ({}, {"m": 5, "n": 4}):
        node = Ger("ger", alpha=1.5, **kwargs)
        clone = copy.deepcopy(node)
        assert clone.m == node.m and clone.n == node.n and clone.alpha == node.alpha
        assert clone.free_symbols == node.free_symbols
        assert clone.in_connectors.keys() == {"_x", "_y", "_A"} or set(clone.in_connectors) == {"_x", "_y", "_A"}
        assert set(clone.out_connectors) == {"_res"}


def test_ger_block_lowering_maps_no_dead_symbols():
    node = Ger("ger", alpha=1.5)
    sdfg, state = per_block("ger_no_dead_mapping", node, _ger_operands())
    assert node.implementation is None or node.implementation != BLOCK
    node.implementation = BLOCK
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.expand_library_nodes()
        sdfg.validate()
    nested = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.NestedSDFG)]
    assert nested, "block expansion must produce a nested SDFG"
    for n in nested:
        assert "m" not in n.symbol_mapping
        assert "n" not in n.symbol_mapping
        # Only the enclosing batch iterator ``b`` is mapped; concrete extents
        # and a literal alpha need no dimension symbols (no dummy globals).
        assert {k: str(v) for k, v in n.symbol_mapping.items()} == {"b": "b"}
        assert set(n.sdfg.symbols) == {"b"}
    assert set(sdfg.symbols) == set()


def test_ger_block_lowering_code_is_the_lane_kernel():
    node = Ger("ger", alpha=1.5)
    sdfg, state = per_block("ger_lane_kernel", node, _ger_operands())
    code = lowered_on_the_block(sdfg, state, node)
    assert "__alpha * __x[" in code


def test_ger_pure_matches_numpy_on_the_host():
    rng = np.random.default_rng(7)
    m, n = 5, 4
    a = np.asarray(rng.standard_normal((m, n)), order="C")
    x = rng.standard_normal(m)
    y = rng.standard_normal(n)
    res = np.zeros((m, n), order="C")

    sdfg = dace.SDFG("ger_pure_host_match")
    for name, value in (("A", a), ("x", x), ("y", y), ("res", res)):
        strides = [s // value.itemsize for s in value.strides]
        sdfg.add_array(name, list(value.shape), dace.dtype_to_typeclass(value.dtype.type), strides=strides)
    state = sdfg.add_state()
    node = Ger("ger", alpha=1.5)
    node.implementation = "pure"
    state.add_edge(state.add_read("A"), None, node, "_A", dace.Memlet.from_array("A", sdfg.arrays["A"]))
    state.add_edge(state.add_read("x"), None, node, "_x", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(state.add_read("y"), None, node, "_y", dace.Memlet.from_array("y", sdfg.arrays["y"]))
    state.add_edge(node, "_res", state.add_write("res"), None, dace.Memlet.from_array("res", sdfg.arrays["res"]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.expand_library_nodes()
        sdfg.validate()
    sdfg(A=a.copy(), x=x.copy(), y=y.copy(), res=res)
    np.testing.assert_allclose(res, a + 1.5 * np.outer(x, y))


def test_ger_symbolic_shapes_still_map_the_shape_symbols():
    sdfg = dace.SDFG("ger_symbolic_shapes")
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["M", "N"], dace.float64)
    sdfg.add_array("x", ["M"], dace.float64)
    sdfg.add_array("y", ["N"], dace.float64)
    sdfg.add_array("res", ["M", "N"], dace.float64)
    state = sdfg.add_state()
    node = Ger("ger", alpha=1.5)
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_A", dace.Memlet.from_array("A", sdfg.arrays["A"]))
    state.add_edge(state.add_read("x"), None, node, "_x", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(state.add_read("y"), None, node, "_y", dace.Memlet.from_array("y", sdfg.arrays["y"]))
    state.add_edge(node, "_res", state.add_write("res"), None, dace.Memlet.from_array("res", sdfg.arrays["res"]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.expand_library_nodes()
        sdfg.validate()
    nested = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.NestedSDFG)]
    assert nested
    for n in nested:
        assert "m" not in n.symbol_mapping
        assert "n" not in n.symbol_mapping
        assert {k: str(v) for k, v in n.symbol_mapping.items()} == {"M": "M", "N": "N"}
        assert set(n.sdfg.symbols) == {"M", "N"}
    assert set(sdfg.symbols) == {"M", "N"}


def _symbolic_pure_sdfg(name: str):
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["M", "N"], dace.float64)
    sdfg.add_array("x", ["M"], dace.float64)
    sdfg.add_array("y", ["N"], dace.float64)
    sdfg.add_array("res", ["M", "N"], dace.float64)
    state = sdfg.add_state()
    node = Ger("ger", alpha=1.5)
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_A", dace.Memlet.from_array("A", sdfg.arrays["A"]))
    state.add_edge(state.add_read("x"), None, node, "_x", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(state.add_read("y"), None, node, "_y", dace.Memlet.from_array("y", sdfg.arrays["y"]))
    state.add_edge(node, "_res", state.add_write("res"), None, dace.Memlet.from_array("res", sdfg.arrays["res"]))
    return sdfg


def test_missing_mapping_is_rejected():
    sdfg = _symbolic_pure_sdfg("ger_missing_mapping")
    sdfg.expand_library_nodes()
    (nested,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.NestedSDFG)]
    del nested.symbol_mapping["M"]
    with pytest.raises(Exception, match="symbol mapping|Missing symbols"):
        sdfg.validate()


def test_extra_mapping_is_rejected():
    sdfg = _symbolic_pure_sdfg("ger_extra_mapping")
    sdfg.expand_library_nodes()
    (nested,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.NestedSDFG)]
    nested.symbol_mapping["ZZZ_UNUSED"] = "ZZZ_UNUSED"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg.validate()
    assert any("unused symbol" in str(w.message) and "ZZZ_UNUSED" in str(w.message) for w in caught)


def test_explicit_symbolic_sizes_still_warn_unused():
    # Counterfactual for the old defaults: a caller who explicitly wires bare
    # ``m``/``n`` symbols gets the unused-mapping warning -- the validator is
    # not suppressed; only the dead defaults are gone.
    sdfg = dace.SDFG("ger_explicit_symbolic_sizes")
    sdfg.add_array("A", [4, 3], dace.float64)
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("y", [3], dace.float64)
    sdfg.add_array("res", [4, 3], dace.float64)
    state = sdfg.add_state()
    node = Ger("ger", m=dace.symbolic.symbol("m"), n=dace.symbolic.symbol("n"), alpha=1.5)
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_A", dace.Memlet.from_array("A", sdfg.arrays["A"]))
    state.add_edge(state.add_read("x"), None, node, "_x", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(state.add_read("y"), None, node, "_y", dace.Memlet.from_array("y", sdfg.arrays["y"]))
    state.add_edge(node, "_res", state.add_write("res"), None, dace.Memlet.from_array("res", sdfg.arrays["res"]))
    sdfg.expand_library_nodes()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg.validate()
    assert any("unused symbol" in str(w.message) and "'m'" in str(w.message) for w in caught)


def _ger_operands():
    m, n = 300, 7
    return [("_A", "A", (m, n), False), ("_x", "x", (m,), False), ("_y", "y", (n,), False), ("_res", "A", (m, n), True)]


if __name__ == "__main__":
    test_ger_defaults_carry_no_dimension_symbols()
    test_ger_explicit_int_sizes_carry_no_symbols()
    test_ger_dispatch_and_metadata_preserved()
    test_ger_block_lowering_maps_no_dead_symbols()
    test_ger_block_lowering_code_is_the_lane_kernel()
    test_ger_pure_matches_numpy_on_the_host()
    test_ger_symbolic_shapes_still_map_the_shape_symbols()
    test_missing_mapping_is_rejected()
    test_extra_mapping_is_rejected()
    test_explicit_symbolic_sizes_still_warn_unused()
