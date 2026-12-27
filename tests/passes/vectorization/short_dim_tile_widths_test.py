# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A tiled map dim shorter than its tile width gets the least power-of-two tile covering it.

One iteration is a width-1 tile, three are one masked tile of four, a ``SMALL`` or fact-bounded symbolic extent
the power of two above its bound; the widths stay what the original extents gave after the split and stride.
"""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim
from tests.passes.vectorization.tile_assertions import assert_tiled

M = dace.symbol("M", dtype=dace.int64)


def scale_rows_sdfg(name: str, rows: str) -> dace.SDFG:
    """``B[r, j] = 2 * A[r, j] + 1`` over ``rows`` x ``N``."""
    sdfg = dace.SDFG(name)
    for symbol in ("N", *(str(free) for free in symbolic.pystr_to_symbolic(rows).free_symbols)):
        sdfg.add_symbol(symbol, dace.int64)
    for array in ("A", "B"):
        sdfg.add_array(array, [rows, "N"], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "scale",
        {"r": f"0:{rows}", "j": "0:N"},
        {"a": dace.Memlet("A[r, j]")},
        "b = 2.0 * a + 1.0",
        {"b": dace.Memlet("B[r, j]")},
        external_edges=True,
    )
    return sdfg


def tiled_steps(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    """The two steps of every two-param map in ``sdfg``."""
    return [
        tuple(str(step) for begin, end, step in node.map.range.ranges)
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and len(node.map.params) == 2
    ]


def vectorized_matches_numpy(sdfg: dace.SDFG, widths: tuple[int, int], rows: int, **symbols: int) -> dace.SDFG:
    reference = dace.SDFG.from_json(sdfg.to_json())
    reference.name = f"{sdfg.name}_ref"
    VectorizeCPUMultiDim(VectorizeConfig(widths=widths, target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    assert_tiled(sdfg, reference)
    a = np.random.default_rng(7).random((rows, 13))
    b = np.zeros_like(a)
    sdfg(A=a, B=b, N=13, **symbols)
    np.testing.assert_allclose(b, 2.0 * a + 1.0)
    return sdfg


def test_a_one_row_map_tiles_its_row_dim_one_wide():
    sdfg = vectorized_matches_numpy(scale_rows_sdfg("one_row_tile", "1"), (4, 8), 1)

    assert tiled_steps(sdfg) and all(steps == ("1", "8") for steps in tiled_steps(sdfg))


def test_a_three_row_map_tiles_its_row_dim_as_one_masked_tile_of_four():
    sdfg = vectorized_matches_numpy(scale_rows_sdfg("three_row_tile", "3"), (8, 8), 3)

    assert tiled_steps(sdfg) and all(steps == ("4", "8") for steps in tiled_steps(sdfg))


def test_a_small_symbol_row_dim_tiles_at_most_the_small_extent_bound():
    sdfg = scale_rows_sdfg("small_row_tile", "O + 1")
    sdfg.set_symbol_scale("O", symbolic.Scale.SMALL)

    sdfg = vectorized_matches_numpy(sdfg, (128, 8), 6, O=5)

    assert tiled_steps(sdfg) and all(steps == ("64", "8") for steps in tiled_steps(sdfg))


def test_a_fact_bounded_row_dim_tiles_the_power_of_two_above_its_bound():
    sdfg = scale_rows_sdfg("bounded_row_tile", "M")
    sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LE, M, 3))

    sdfg = vectorized_matches_numpy(sdfg, (8, 8), 3, M=3)

    assert tiled_steps(sdfg) and all(steps == ("4", "8") for steps in tiled_steps(sdfg))


# Reproducer (never remove): under assume_even a map shorter than its tile stayed scalar without a word
@pytest.mark.parametrize("rows,lanes", [("3", "4"), ("7", "8")])
def test_assume_even_tiles_a_short_row_dim_as_one_masked_tile(rows, lanes):
    sdfg = scale_rows_sdfg(f"even_short_{rows}", rows)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8, 8), target_isa=ISA.SCALAR, assume_even=True)).apply_pass(sdfg, {})
    a = np.random.default_rng(7).random((int(rows), 16))
    b = np.zeros_like(a)
    sdfg(A=a, B=b, N=16)

    np.testing.assert_allclose(b, 2.0 * a + 1.0)
    assert tiled_steps(sdfg) and all(steps == (lanes, "8") for steps in tiled_steps(sdfg))


@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
@pytest.mark.filterwarnings("ignore:AnnAssign.__init__ missing:DeprecationWarning")
def test_a_one_row_gpu_map_runs_one_wide_row_tiles_in_triton():
    import cupy

    from dace.transformation.passes.finalize.finalize import offload_to_gpu
    from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim

    sdfg = scale_rows_sdfg("one_row_triton", "1")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(16, 16), tile_programs=True)).apply_pass(sdfg, {})
    a = np.random.default_rng(3).random((1, 13))
    b = cupy.zeros((1, 13))

    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="triton"),
    ):
        compiled = sdfg.compile()
        compiled(A=cupy.asarray(a), B=b, N=13)

    np.testing.assert_allclose(b.get(), 2.0 * a + 1.0)
    source = compiled.path.read_text()
    assert "tl.arange(0, 1)[:, None]" in source and "tl.arange(0, 16)" not in source


if __name__ == "__main__":
    test_a_one_row_map_tiles_its_row_dim_one_wide()
    test_a_three_row_map_tiles_its_row_dim_as_one_masked_tile_of_four()
    test_a_small_symbol_row_dim_tiles_at_most_the_small_extent_bound()
    test_a_fact_bounded_row_dim_tiles_the_power_of_two_above_its_bound()
    test_assume_even_tiles_a_short_row_dim_as_one_masked_tile("3", "4")
    test_assume_even_tiles_a_short_row_dim_as_one_masked_tile("7", "8")
    test_a_one_row_gpu_map_runs_one_wide_row_tiles_in_triton()
