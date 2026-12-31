# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An example and test for the DoubleBuffering transformation."""

import numpy as np

import dace
from dace.transformation.dataflow import DoubleBuffering, InLocalStorage
from dace.transformation.passes.pattern_matching import match_patterns


@dace.program
def mm_double_buffered(A: dace.float32[256, 256], B: dace.float32[256, 256], C: dace.float32[256, 256]):
    # Write to C in 128x128 output tiles
    for tile_i, tile_j in dace.map[0:256:128, 0:256:128]:
        # Load inputs in increments of 8 (128x8 tiles)
        for tile_k in dace.map[0:256:8]:
            # Compute outer products on input tiles
            for k, i, j in dace.map[0:8, 0:128, 0:128]:
                with dace.tasklet:
                    a << A[tile_i + i, tile_k + k]
                    b << B[tile_k + k, tile_j + j]
                    c >> C(1, lambda x, y: x + y)[tile_i + i, tile_j + j]
                    c = a * b


def test_double_buffering():
    A = np.random.rand(256, 256).astype(np.float32)
    B = np.random.rand(256, 256).astype(np.float32)
    expected_C = A @ B
    C = np.zeros((256, 256), dtype=np.float32)

    sdfg = mm_double_buffered.to_sdfg()
    sdfg(A=A, B=B, C=C)

    diff = np.linalg.norm(expected_C - C) / (256 * 256)
    print("Difference (before):", diff)

    # Apply local storage transformation on inner map (last two transformations)
    sdfg.simplify()
    for i in range(2):
        for match in reversed(list(match_patterns(sdfg, InLocalStorage, states=[sdfg.node(0)]))):
            match.apply(sdfg.node(0), sdfg)
            break
        else:
            raise ValueError("Local storage transformation not applied")

    applied = sdfg.apply_transformations(DoubleBuffering)
    if applied != 1:
        raise ValueError("Double-buffering transformation not applied")
    C = np.zeros((256, 256), dtype=np.float32)
    sdfg(A=A, B=B, C=C)

    diff2 = np.linalg.norm(expected_C - C) / (256 * 256)
    print("Difference (after):", diff2)

    assert diff <= 1e-5 and diff2 <= 1e-5


ROWS, COLS = 4, 5


def _row_sum_body():
    """Sums a tile into ``o[k]``."""
    sdfg = dace.SDFG("row_sum")
    sdfg.add_array("t", [COLS], dace.float64)
    sdfg.add_array("o", [ROWS], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("r", dict(q="0:%d" % COLS))
    tasklet = state.add_tasklet("t", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(state.add_read("t"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("t[q]"))
    state.add_memlet_path(
        tasklet, exit_, state.add_write("o"), src_conn="y", memlet=dace.Memlet("o[k]", wcr="lambda a, b: a + b")
    )
    return sdfg


def test_double_buffering_final_computation_symbols():
    """The computation after the loop must not refer to the loop variable."""
    A = np.arange(ROWS * COLS, dtype=np.float64).reshape(ROWS, COLS).copy()

    sdfg = dace.SDFG("double_buffering_final_computation")
    sdfg.add_array("A", [ROWS, COLS], dace.float64)
    sdfg.add_array("B", [ROWS], dace.float64)
    sdfg.add_transient("tile", [COLS], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(k="0:%d" % ROWS))
    tile = state.add_access("tile")
    node = state.add_nested_sdfg(_row_sum_body(), {"t"}, {"o"}, {"k": "k"})
    state.add_memlet_path(state.add_read("A"), entry, tile, memlet=dace.Memlet("A[k, 0:%d]" % COLS))
    state.add_edge(tile, None, node, "t", dace.Memlet("tile[0:%d]" % COLS))
    state.add_memlet_path(
        node, exit_, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[0:%d]" % ROWS, wcr="lambda a, b: a + b")
    )

    DoubleBuffering.apply_to(sdfg, map_entry=entry, transient=tile, verify=True, save=False)
    sdfg.validate()
    final_states = [
        s for sd in sdfg.all_sdfgs_recursive() for s in sd.states() if s.label.endswith("_final_computation")
    ]
    assert len(final_states) == 1
    assert "k" not in final_states[0].free_symbols

    B = np.zeros(ROWS)
    sdfg(A=A, B=B)
    assert np.allclose(B, A.sum(axis=1))


def test_double_buffering_of_a_nested_sdfg_input():
    """The tile gains a buffer dimension, so the connector reading it becomes a view of one buffer."""
    A = np.arange(ROWS * COLS, dtype=np.float64).reshape(ROWS, COLS).copy()
    expected = A.sum(axis=1)

    sdfg = dace.SDFG("double_buffered_nested")
    sdfg.add_array("A", [ROWS, COLS], dace.float64)
    sdfg.add_array("B", [ROWS], dace.float64)
    sdfg.add_transient("tile", [COLS], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(k="0:%d" % ROWS))
    tile = state.add_access("tile")
    node = state.add_nested_sdfg(_row_sum_body(), {"t"}, {"o"}, {"k": "k"})
    state.add_memlet_path(state.add_read("A"), entry, tile, memlet=dace.Memlet("A[k, 0:%d]" % COLS))
    state.add_edge(tile, None, node, "t", dace.Memlet("tile[0:%d]" % COLS))
    state.add_memlet_path(
        node, exit_, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[k]", wcr="lambda a, b: a + b")
    )
    sdfg.validate()

    DoubleBuffering.apply_to(sdfg, map_entry=entry, transient=tile, verify=True, save=False)
    sdfg.validate()

    B = np.zeros(ROWS)
    sdfg(A=A, B=B)
    assert np.allclose(B, expected)


# Reproducer: the tile got a buffer dimension ahead of the loop, where ``k`` has no value
def test_double_buffering_declines_a_tile_sized_by_the_map_parameter():
    sdfg = dace.SDFG("double_buffering_growing_tile")
    sdfg.add_array("A", [ROWS, ROWS], dace.float64)
    sdfg.add_array("B", [ROWS], dace.float64)
    sdfg.add_transient("tile", ["k + 1"], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(k=f"0:{ROWS}"))
    tile = state.add_access("tile")
    last = state.add_tasklet("last", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(state.add_read("A"), entry, tile, memlet=dace.Memlet("A[k, 0:k + 1]"))
    state.add_edge(tile, None, last, "x", dace.Memlet("tile[k]"))
    state.add_memlet_path(last, exit_, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[k]"))

    assert not DoubleBuffering.can_be_applied_to(sdfg, map_entry=entry, transient=tile)
    sdfg.arrays["tile"].set_shape([ROWS])
    assert DoubleBuffering.can_be_applied_to(sdfg, map_entry=entry, transient=tile)


# Reproducer: the first read and the last computation stand outside of the loop and ran for an empty range too
def test_double_buffering_of_an_empty_range():
    """Only the rows ``low:high`` are summed, and none where the range is empty."""
    sdfg = dace.SDFG("double_buffered_window")
    sdfg.add_array("A", [ROWS, COLS], dace.float64)
    sdfg.add_array("B", [ROWS], dace.float64)
    sdfg.add_transient("tile", [COLS], dace.float64)
    for name in ("low", "high"):
        sdfg.add_symbol(name, dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(k="low:high"))
    tile = state.add_access("tile")
    node = state.add_nested_sdfg(_row_sum_body(), {"t"}, {"o"}, {"k": "k"})
    state.add_memlet_path(state.add_read("A"), entry, tile, memlet=dace.Memlet("A[k, 0:%d]" % COLS))
    state.add_edge(tile, None, node, "t", dace.Memlet("tile[0:%d]" % COLS))
    state.add_memlet_path(
        node, exit_, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[0:%d]" % ROWS, wcr="lambda a, b: a + b")
    )
    DoubleBuffering.apply_to(sdfg, map_entry=entry, transient=tile, verify=True, save=False)
    program = sdfg.compile()
    for low, high in ((0, 4), (1, 3), (2, 2), (3, 1)):
        B = np.zeros(ROWS)
        program(A=np.ones((ROWS, COLS)), B=B, low=low, high=high)
        expected = np.zeros(ROWS)
        expected[low:high] = COLS
        assert np.array_equal(B, expected), (low, high, B)


if __name__ == "__main__":
    test_double_buffering()
    test_double_buffering_final_computation_symbols()
    test_double_buffering_of_a_nested_sdfg_input()
    test_double_buffering_of_an_empty_range()
