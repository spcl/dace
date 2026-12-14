# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
"""TileOp symbol operands count as used symbols (no spurious unused-mapping warnings).

``TileBinop``/``TileFma``/``TileUnop``/``TileITE`` embed ``Symbol``-kind operand
expressions as plain strings; the generic ``LibraryNode.free_symbols`` walker
only collects ``SymbolicProperty`` values, so a mapped symbol used solely by an
embedded expression (e.g. ``mean[j] /= N`` after tiling correlation's
``comp_mean_i``) looked unused and tripped ``NestedSDFG.validate``'s
unused-mapping warning. The base class now reports those expressions (plus
``lane_bounds``).
"""

import warnings

import numpy as np

import dace
from dace.libraries.tileops.nodes.tile_binop import TileBinop
from dace.libraries.tileops.nodes.tile_fma import TileFMA
from dace.libraries.tileops.nodes.tile_ite import TileITE
from dace.libraries.tileops.nodes.tile_unop import TileUnop
from dace.memlet import Memlet
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")
M = dace.symbol("M")


def test_binop_symbol_operands_are_free_symbols():
    left = TileBinop("l", widths=(8,), op="+", kind_a="Symbol", expr_a="P + Q", kind_b="Tile")
    assert {"P", "Q"} <= left.free_symbols
    right = TileBinop("r", widths=(8,), op="/", kind_a="Tile", kind_b="Symbol", expr_b="N")
    assert "N" in right.free_symbols
    plain = TileBinop("p", widths=(8,), op="+", kind_a="Tile", kind_b="Tile")
    assert plain.free_symbols == set()


def test_fma_unop_ite_symbol_operands_are_free_symbols():
    fma = TileFMA("f", widths=(8,), kind_a="Tile", kind_b="Tile", kind_c="Symbol", expr_c="K * 2")
    assert "K" in fma.free_symbols
    unop = TileUnop("u", widths=(8,), op="neg", kind_a="Symbol", expr_a="S")
    assert "S" in unop.free_symbols
    ite = TileITE("i", widths=(8,), kind_mask="Symbol", expr_mask="T > 0", kind_t="Tile", kind_e="Symbol", expr_e="E")
    assert {"T", "E"} <= ite.free_symbols


def test_lane_bounds_symbols_are_free_symbols():
    node = TileBinop("lb", widths=(8,), op="+", kind_a="Tile", kind_b="Tile")
    node.lane_bounds = ["min(remaining, W)"]
    assert "remaining" in node.free_symbols and "W" in node.free_symbols


def test_symbol_kind_gates_free_symbol_inclusion():
    # Only Symbol-kind operands embed their expression; Tile-kind nodes never claim it.
    sym = TileBinop("s", widths=(8,), op="/", kind_a="Tile", kind_b="Symbol", expr_b="N")
    assert "N" in sym.free_symbols
    plain = TileBinop("p", widths=(8,), op="/", kind_a="Tile", kind_b="Tile")
    assert plain.free_symbols == set()


@dace.program
def mean_mini(data: dace.float64[N, M], mean: dace.float64[M]):
    @dace.mapscope
    def col(j: _[0:M]):
        @dace.map
        def row(i: _[0:N]):
            v << data[i, j]
            acc >> mean(1, lambda x, y: x + y, 0)[j]
            acc = v

    @dace.map
    def scale(j: _[0:M]):
        val << mean[j]
        out >> mean[j]
        out = val / N


def test_tiled_symbol_divide_leaves_no_unused_mapping():
    sdfg = mean_mini.to_sdfg(simplify=True)
    sdfg.name = "mean_mini_tile"
    canonicalize(sdfg, validate=True)
    cfg = VectorizeConfig(
        widths=(8,),
        target_isa=ISA.SCALAR,
        remainder_strategy=RemainderStrategy.MASKED_TAIL,
        branch_mode=BranchMode.MERGE,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        VectorizeCPUMultiDim(cfg).apply_pass(sdfg, {})
    assert not [w for w in caught if "unused symbol" in str(w.message)]
    with warnings.catch_warnings(record=True) as validate_caught:
        warnings.simplefilter("always")
        sdfg.validate()
    assert not [w for w in validate_caught if "unused symbol" in str(w.message)]
    rng = np.random.default_rng(0)
    data = rng.random((9, 11))
    mean = np.zeros(11)
    sdfg(data=data, mean=mean, N=9, M=11)
    assert np.allclose(mean, data.mean(axis=0))


def test_truly_unused_mapping_still_warns():
    sdfg = dace.SDFG("unused_mapping")
    sdfg.add_symbol("Z", dace.int64)
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state()
    inner = dace.SDFG("inner_unused")
    inner.add_array("a", [4], dace.float64)
    inner.add_state()
    node = state.add_nested_sdfg(inner, {"a"}, {}, symbol_mapping={"Z": "Z"})
    state.add_edge(state.add_read("A"), None, node, "a", Memlet("A[0:4]"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg.validate()
    assert any("unused symbol" in str(w.message) for w in caught)


def test_missing_required_mapping_still_rejects():
    sdfg = dace.SDFG("missing_mapping")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("X", ["M"], dace.float64)
    state = sdfg.add_state()
    inner = dace.SDFG("inner_missing")
    inner.add_symbol("M", dace.int64)
    inner.add_array("a", ["M"], dace.float64)
    istate = inner.add_state()
    t = istate.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    # ``M`` is used by the inner descriptor but deliberately left unmapped.
    node = state.add_nested_sdfg(inner, {"a"}, {"o"}, symbol_mapping={})
    state.add_edge(state.add_read("X"), None, node, "a", Memlet("X[0:M]"))
    state.add_edge(node, "o", state.add_write("X"), None, Memlet("X[0:M]"))
    del node.symbol_mapping["M"]
    try:
        sdfg.validate()
    except Exception as ex:
        assert "symbol mapping" in str(ex) or "Missing symbols" in str(ex)
    else:
        raise AssertionError("validate accepted a nested SDFG with an unmapped required symbol")


if __name__ == "__main__":
    test_binop_symbol_operands_are_free_symbols()
    test_fma_unop_ite_symbol_operands_are_free_symbols()
    test_lane_bounds_symbols_are_free_symbols()
    test_symbol_kind_gates_free_symbol_inclusion()
    test_tiled_symbol_divide_leaves_no_unused_mapping()
    test_truly_unused_mapping_still_warns()
    test_missing_required_mapping_still_rejects()
