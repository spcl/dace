# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tile expansion symbol declaration: subset/map-range symbols are declared, unparsable texts refuse."""

import math

import pytest

import dace
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.tile_expansions import (
    REDUCE_MAX_ELEMENTS,
    Expander,
    build_gemm,
    is_one,
    is_zero,
    reduce_tile_shape,
    scalar_text,
)

GPU = dace.StorageType.GPU_Global


class Unsympifiable:
    def _sympy_(self):
        raise RuntimeError("converter bug")


def gemm_with_symbolic_offset() -> tuple[dace.SDFG, dace.SDFGState, Gemm]:
    """A Gemm over windows starting at the symbol ``off`` with symbolic size ``M``."""
    sdfg = dace.SDFG("gemm_symbolic_offset")
    sdfg.add_symbol("off", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", [100, 8], dace.float32, storage=GPU)
    sdfg.add_array("B", [8, 8], dace.float32, storage=GPU)
    sdfg.add_array("C", [100, 8], dace.float32, storage=GPU)
    state = sdfg.add_state()
    node = Gemm("gemm", alpha=2.0, beta=0.5)
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_a", dace.Memlet("A[off:off+M, 0:8]"))
    state.add_edge(state.add_read("B"), None, node, "_b", dace.Memlet("B[0:8, 0:8]"))
    state.add_edge(state.add_read("C"), None, node, "_c", dace.Memlet("C[off:off+M, 0:8]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet("C[off:off+M, 0:8]"))
    return sdfg, state, node


def test_expansion_declares_symbols_that_only_subset_bounds_name() -> None:
    sdfg, state, node = gemm_with_symbolic_offset()
    inner = build_gemm(node, state, sdfg)
    assert "off" in inner.symbols
    assert "M" in inner.symbols


def test_declare_refuses_unparsable_text_instead_of_dropping_its_symbols() -> None:
    sdfg, state, node = gemm_with_symbolic_offset()
    expander = Expander(node, state, sdfg)
    expander.declare("M + 1")
    assert "M" in expander.inner.symbols
    with pytest.raises(NotImplementedError):
        expander.declare("")


def test_expander_has_no_dynamic_attributes() -> None:
    sdfg, state, node = gemm_with_symbolic_offset()
    expander = Expander(node, state, sdfg)
    with pytest.raises(AttributeError):
        expander.undeclared = 1


def test_scalar_helpers_refuse_or_count_undecidable_but_not_bugs() -> None:
    node = Gemm("gemm")
    with pytest.raises(NotImplementedError):
        scalar_text(node, [])
    assert is_zero(0.0) and not is_zero("alpha") and not is_zero(None)
    assert is_one(1) and not is_one("alpha") and not is_one(None)
    with pytest.raises(RuntimeError):
        is_zero(Unsympifiable())


def test_reduce_tile_shape_caps_three_dim_tiles_within_budget() -> None:
    """3-D reductions must not allocate ``(64, 64, 64)`` register tiles, while 2-D reductions keep ``(64, 64)``."""
    m, n, k = dace.symbol("M"), dace.symbol("N"), dace.symbol("K")
    assert reduce_tile_shape([5, 1500, 3], []) == (8, 64, 4)
    assert reduce_tile_shape([4096, 4096], []) == (64, 64)
    sym_3d = reduce_tile_shape([m, n, k], [])
    assert math.prod(sym_3d) <= REDUCE_MAX_ELEMENTS and all(w > 0 and (w & (w - 1)) == 0 for w in sym_3d)


if __name__ == "__main__":
    test_expansion_declares_symbols_that_only_subset_bounds_name()
    test_declare_refuses_unparsable_text_instead_of_dropping_its_symbols()
    test_expander_has_no_dynamic_attributes()
    test_scalar_helpers_refuse_or_count_undecidable_but_not_bugs()
    test_reduce_tile_shape_caps_three_dim_tiles_within_budget()
