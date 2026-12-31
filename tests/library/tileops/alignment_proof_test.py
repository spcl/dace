# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tile alignment proof places a strided tile access on its 16-byte word inside a thread-block map."""

import sympy

import dace
from dace import subsets, symbolic
from dace.libraries.tileops.alignment import TILE_MAIN_MARKER, align_template_arg, array_align_shift


def strided_tile_in_thread_block(dtype: dace.typeclass) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.Tasklet]:
    """``out[jc, jk:jk+w] = kin[jc, jk:jk+w]`` for ``jk`` a ``w``-strided tile map inside a thread-block map over
    ``t_jk``, the tile map's end clipped by a ``SymExpr`` (``Min(15, t_jk + w - 1)``, over-approximated by
    ``t_jk + w - 1``), as finalize leaves a vectorized kernel."""
    width = 16 // dtype.bytes
    sdfg = dace.SDFG(f"strided_tile_{dtype.to_string()}")
    for name in ("kin", "out"):
        sdfg.add_array(name, (97, 16), dtype, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    grid_entry, grid_exit = state.add_map(
        "grid", {"jc": "0:97", "t_jk": f"0:16:{width}"}, schedule=dace.ScheduleType.GPU_Device
    )
    t_jk = symbolic.pystr_to_symbolic("t_jk")
    end = symbolic.SymExpr(sympy.Min(15, t_jk + width - 1), t_jk + width - 1)
    tile_entry, tile_exit = state.add_map(
        f"tile{TILE_MAIN_MARKER}", {"jk": "0:1"}, schedule=dace.ScheduleType.Sequential
    )
    tile_entry.map.range = subsets.Range([(t_jk, end, width)])
    tasklet = state.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    read, write = state.add_read("kin"), state.add_write("out")
    state.add_memlet_path(
        read, grid_entry, tile_entry, tasklet, dst_conn="a", memlet=dace.Memlet(f"kin[jc, jk:jk + {width}]")
    )
    state.add_memlet_path(
        tasklet, tile_exit, grid_exit, write, src_conn="b", memlet=dace.Memlet(f"out[jc, jk:jk + {width}]")
    )
    return sdfg, state, tasklet


def test_a_strided_tile_inside_a_thread_block_map_is_on_its_16_byte_word():
    # Reproducer: the proof substituted only the tile map's ``jk`` (to ``t_jk + w*k``) and never the thread-block
    # param ``t_jk`` it brought in, so the offset stayed undecidable; the ``SymExpr`` end then raised a SympifyError.
    for dtype in (dace.float64, dace.float32, dace.float16):
        sdfg, state, tasklet = strided_tile_in_thread_block(dtype)
        width = 16 // dtype.bytes
        for edge in state.all_edges(tasklet):
            assert array_align_shift(tasklet, state, sdfg, edge, width, False) == (16, 0), (dtype, edge.data)
            assert align_template_arg(tasklet, state, sdfg, edge, "cuda", width) == ", 16", (dtype, edge.data)


def test_a_misaligned_row_keeps_the_element_alignment():
    # A 15-element row starts the odd rows off any 8-byte boundary: the proof must not claim a word.
    sdfg, state, tasklet = strided_tile_in_thread_block(dace.float64)
    sdfg.arrays["kin"].set_shape((97, 15))
    edge = state.in_edges(tasklet)[0]
    assert array_align_shift(tasklet, state, sdfg, edge, 2, False) == (8, 0)
    assert align_template_arg(tasklet, state, sdfg, edge, "cuda", 2) == ""


if __name__ == "__main__":
    test_a_strided_tile_inside_a_thread_block_map_is_on_its_16_byte_word()
    test_a_misaligned_row_keeps_the_element_alignment()
