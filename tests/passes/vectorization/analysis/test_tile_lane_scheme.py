# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for lane/tile naming and the no-per-lane-scalars audit."""

import pytest

import dace
from dace.transformation.passes.vectorization.utils.name_schemes import (
    LaneIdScheme,
    TileNameScheme,
    assert_no_laneid_in_tile_path,
)


def test_tile_name_scheme_make_roundtrip():
    """``TileNameScheme.make_*`` produce the canonical suffixes."""
    assert TileNameScheme.make_tile("a") == "a_tile"
    assert TileNameScheme.make_idx("a") == "a_tile_idx"
    assert TileNameScheme.make_cond_mask("br") == "br_tile_cond_mask"
    assert TileNameScheme.ITER_MASK == "_tile_iter_mask"


def test_tile_name_scheme_is_tile_transient():
    """The classifier recognizes the four reserved suffixes."""
    assert TileNameScheme.is_tile_transient("a_tile")
    assert TileNameScheme.is_tile_transient("a_tile_idx")
    assert TileNameScheme.is_tile_transient("br_tile_cond_mask")
    assert TileNameScheme.is_tile_transient("_tile_iter_mask")
    assert not TileNameScheme.is_tile_transient("a")
    assert not TileNameScheme.is_tile_transient("a_vec")
    assert not TileNameScheme.is_tile_transient("a_packed")


def test_assert_no_laneid_passes_on_clean_sdfg():
    """A trivial SDFG with no per-lane names triggers no failure."""
    sdfg = dace.SDFG("clean")
    sdfg.add_array("A", (8,), dace.float64)
    state = sdfg.add_state("main")
    state.add_access("A")
    assert_no_laneid_in_tile_path(sdfg)


def test_assert_no_laneid_flags_chunked_form_in_symbols():
    """The audit catches a leaked Option B chunked-form symbol."""
    sdfg = dace.SDFG("leaked_kdim")
    sdfg.add_symbol(LaneIdScheme.make_multi("idx", [(0, 2), (1, 3)]), dace.int64)
    with pytest.raises(AssertionError, match="leaked"):
        assert_no_laneid_in_tile_path(sdfg)


def test_assert_no_laneid_walks_nested_sdfgs():
    """A leak inside a nested SDFG is also caught."""
    outer = dace.SDFG("outer_clean")
    outer.add_array("X", (4,), dace.float64)
    inner = dace.SDFG("inner_leaked")
    inner.add_array("y_lane0id_0", (1,), dace.float64)
    state = outer.add_state("main")
    state.add_nested_sdfg(inner, inputs=set(), outputs=set())
    with pytest.raises(AssertionError, match="leaked"):
        assert_no_laneid_in_tile_path(outer)


if __name__ == "__main__":
    test_tile_name_scheme_make_roundtrip()
    test_tile_name_scheme_is_tile_transient()
    test_assert_no_laneid_passes_on_clean_sdfg()
    test_assert_no_laneid_flags_chunked_form_in_symbols()
    test_assert_no_laneid_walks_nested_sdfgs()
