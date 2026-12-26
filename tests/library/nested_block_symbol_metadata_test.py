# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

import dace
from dace.libraries.blas import Gemm
from dace.libraries.blas.nodes.gemm import ExpandGemmCuBLAS, ExpandGemmCUDABlock
from dace.libraries.lapack.nodes.potrf import ExpandPotrfBlock, Potrf


def make_gemm_parent(name):
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.symbol_repo.small.add("M")
    sdfg.add_array("A", ["M", "K"], dace.float64)
    sdfg.add_array("B", ["K", "N"], dace.float64)
    sdfg.add_array("C", ["M", "N"], dace.float64)
    state = sdfg.add_state()
    node = Gemm("gemm", alpha=1.0, beta=0.0)
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_a", dace.Memlet("A[0:M, 0:K]"))
    state.add_edge(state.add_read("B"), None, node, "_b", dace.Memlet("B[0:K, 0:N]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet("C[0:M, 0:N]"))
    sdfg.validate()
    return sdfg, state, node


def make_potrf_parent(name, shape=("n", "n")):
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("n", dace.int64)
    sdfg.symbol_repo.small.add("n")
    sdfg.add_array("x", list(shape), dace.float64)
    sdfg.add_array("res", [1], dace.int32)
    state = sdfg.add_state()
    node = Potrf("potrf")
    state.add_node(node)
    subset = f"x[0:{shape[0]}, 0:{shape[1]}]" if len(shape) == 2 else f"x[0:{shape[0]}]"
    state.add_edge(state.add_read("x"), None, node, "_xin", dace.Memlet(subset))
    state.add_edge(node, "_xout", state.add_write("x"), None, dace.Memlet(subset))
    state.add_edge(node, "_res", state.add_write("res"), None, dace.Memlet("res[0]"))
    return sdfg, state, node


def check_nested_symbols(nested, parent):
    assert set(nested.symbols) <= set(parent.symbols)
    assert not any(s.startswith("__") for s in nested.symbols)
    assert "__i0" not in nested.symbols and "__gi" not in nested.symbols
    for name, dtype in nested.symbols.items():
        assert dtype == parent.symbols[name]
        assert dtype == dace.int64 or dtype == dace.float64
        assert nested.symbol_repo.params.predicates.get(name, frozenset()) == parent.symbol_repo.params.predicates.get(
            name, frozenset()
        )
        assert (name in nested.symbol_repo.small) == (name in parent.symbol_repo.small)


def test_cuda_block_propagates_parent_symbols():
    sdfg, state, node = make_gemm_parent("cuda_block_parent")
    nested = ExpandGemmCUDABlock.expansion(node, state, sdfg)
    assert isinstance(nested, dace.SDFG)
    assert nested.symbols["M"] == dace.int64 and nested.symbols["K"] == dace.int64
    assert nested.symbols["N"] == dace.int64 and "M" in nested.symbol_repo.small
    check_nested_symbols(nested, sdfg)
    nested.validate()


def test_vendor_nested_gemm_propagates_parent_symbols():
    sdfg, state, node = make_gemm_parent("vendor_nested_parent")
    nested = ExpandGemmCuBLAS.expansion(node, state, sdfg)
    assert isinstance(nested, dace.SDFG)
    assert nested.symbols["M"] == dace.int64 and nested.symbols["K"] == dace.int64
    assert nested.symbols["N"] == dace.int64 and "M" in nested.symbol_repo.small
    check_nested_symbols(nested, sdfg)
    nested.validate()


def test_potrf_block_propagates_free_n():
    sdfg, state, node = make_potrf_parent("potrf_block_parent")
    sdfg.validate()
    nested = ExpandPotrfBlock.expansion(node, state, sdfg)
    assert isinstance(nested, dace.SDFG)
    assert nested.symbols["n"] == dace.int64 and "n" in nested.symbol_repo.small
    check_nested_symbols(nested, sdfg)
    nested.validate()


def test_potrf_block_refusal_still_declines_non_matrix():
    sdfg, state, node = make_potrf_parent("potrf_refuse_parent", shape=("n",))
    assert ExpandPotrfBlock.refusal(node, state, sdfg) is not None
    with pytest.raises(NotImplementedError):
        ExpandPotrfBlock.expansion(node, state, sdfg)


if __name__ == "__main__":
    test_cuda_block_propagates_parent_symbols()
    test_vendor_nested_gemm_propagates_parent_symbols()
    test_potrf_block_propagates_free_n()
    test_potrf_block_refusal_still_declines_non_matrix()
