# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A tiled, vectorized map renders as a self-contained CPF unit.

Two leaks of the DaCe runtime kept such programs from compiling or from being scored:

* the remainder mask of a vectorized partial tile carried the tile bound as the runtime's ``Min(...)``, which a
  standalone unit does not declare (spcl/dace#2832);
* the lane loops carried the runtime's loop-hint macros ``DACE_LANE_SIMD`` / ``DACE_UNROLL``, which the CPF
  banned-text check refuses.
"""

import pytest

import dace
from dace import symbolic
from dace.codegen import cpf
from dace.cpf_lowering import Dialect, loop_pragmas_spell_out
from dace.libraries.tileops.nodes.tile_mask_gen import cpp_expression
from dace.sdfg import nodes
from dace.subsets import Range
from dace.transformation.dataflow.tiling import MapTiling
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeMap

N = dace.symbol("N")


@dace.program
def axpby(p: dace.float64[N, N, N], r: dace.float64[N, N, N], beta: dace.float64):
    for i, j, k in dace.map[0:N, 0:N, 0:N]:
        p[i, j, k] = r[i, j, k] + beta * p[i, j, k]


@dace.program
def axpby_plus_index(p: dace.float64[N, N, N], r: dace.float64[N, N, N], beta: dace.float64):
    # ``k`` as a value makes the vectorizer materialise a lane-index tile, the lane loops of which carry the hints
    for i, j, k in dace.map[0:N, 0:N, 0:N]:
        p[i, j, k] = r[i, j, k] + beta * p[i, j, k] + k


def top_map(sdfg: dace.SDFG) -> tuple[dace.SDFGState, nodes.MapEntry]:
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry) and state.entry_node(node) is None:
                return state, node
    raise AssertionError("no top-level map")


def tiled_and_vectorized(program) -> dace.SDFG:
    """``program`` tiled 32^3 with a partial last tile, its tile map then vectorized 8 wide."""
    sdfg = program.to_sdfg(simplify=True)
    state, entry = top_map(sdfg)
    MapTiling.apply_to(sdfg, map_entry=entry, options={"tile_sizes": (32, 32, 32), "divides_evenly": False})
    # The partial last tile's SymExpr bound by its exact expression, as an agent's untiling does
    entry.map.range = Range(
        [tuple(b.expr if isinstance(b, symbolic.SymExpr) else b for b in rng) for rng in entry.map.range]
    )
    state, outer = top_map(sdfg)
    config = VectorizeConfig(widths=(8,), target_isa=ISA.AUTO, expand_tile_nodes=True)
    VectorizeMap(config, state, outer).apply_pass(sdfg, {})
    return sdfg


def test_a_tile_bound_is_written_without_the_runtime_min():
    text = cpp_expression("Min(N - 1, tile_i + 31) + 1")
    assert "Min" not in text and "min" not in text
    assert "((tile_i + 31)) < ((N - 1))) ? ((tile_i + 31)) : ((N - 1))" in text


def test_a_nested_extreme_is_written_without_the_runtime_max():
    text = cpp_expression("Max(0, Min(N, t + 8))")
    assert "Min" not in text and "Max" not in text


@pytest.mark.parametrize("dialect", [Dialect.STANDALONE, Dialect.STANDALONE_C])
def test_a_host_unit_spells_each_loop_hint_as_its_pragmas(dialect: Dialect):
    code = "    DACE_UNROLL\n    for (;;) {\n        DACE_LANE_SIMD\n        for (;;) {}\n    }"
    spelled = loop_pragmas_spell_out(code, dialect)
    assert "DACE_" not in spelled
    assert "#pragma GCC unroll 64" in spelled and "#pragma omp simd" in spelled
    assert spelled.count("#endif") == 2


@pytest.mark.parametrize("dialect", [Dialect.STANDALONE_CUDA, Dialect.STANDALONE_HIP])
def test_a_device_unit_unrolls_every_loop_hint(dialect: Dialect):
    spelled = loop_pragmas_spell_out("DACE_UNROLL\nfor (;;) {\n  DACE_LANE_SIMD\n  for (;;) {}\n}", dialect)
    assert spelled.count("#pragma unroll") == 2 and "DACE_" not in spelled


def test_a_loop_hint_inside_a_line_is_left_for_the_banned_check():
    assert loop_pragmas_spell_out("DACE_UNROLL for (;;) {}", Dialect.STANDALONE) == "DACE_UNROLL for (;;) {}"


@pytest.mark.parametrize("program", [axpby, axpby_plus_index], ids=["mask", "lane_index"])
def test_a_tiled_vectorized_map_renders_a_compiling_unit(program):
    # Reproducer: render raised "'Min' was not declared" (mask) or refused DACE_LANE_SIMD (lane_index)
    rendering = cpf.render(tiled_and_vectorized(program))
    assert "DACE_" not in rendering.code
    assert "Min(" not in rendering.code


if __name__ == "__main__":
    test_a_tile_bound_is_written_without_the_runtime_min()
    test_a_nested_extreme_is_written_without_the_runtime_max()
    test_a_host_unit_spells_each_loop_hint_as_its_pragmas(Dialect.STANDALONE)
    test_a_host_unit_spells_each_loop_hint_as_its_pragmas(Dialect.STANDALONE_C)
    test_a_device_unit_unrolls_every_loop_hint(Dialect.STANDALONE_CUDA)
    test_a_device_unit_unrolls_every_loop_hint(Dialect.STANDALONE_HIP)
    test_a_loop_hint_inside_a_line_is_left_for_the_banned_check()
    test_a_tiled_vectorized_map_renders_a_compiling_unit(axpby)
    test_a_tiled_vectorized_map_renders_a_compiling_unit(axpby_plus_index)
