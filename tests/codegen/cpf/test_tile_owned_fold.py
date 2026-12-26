# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A fold a column tile owns needs no atomic. ICON graupel's limiter sum ``rescaled = rescaled + sx2x[iqx, j]`` ran
an ``omp atomic update`` per element inside the column tiles: the strip-mining did not mark the tile's folds, and the
C lowering of an accumulating copy rebuilt the memlet without its non-atomic mark."""

import dace
from dace.codegen.cpf import explicit_accumulating_copies
from dace.sdfg import nodes
from dace.transformation.passes.cpu_specialization.strip_mine_interchange import (
    Statement,
    Target,
    mark_tile_owned_folds,
)

SUM = "lambda a, b: a + b"


def column_fold(first_element: bool) -> tuple[dace.SDFG, dace.SDFGState, nodes.MapEntry]:
    """``total[j] += part`` (or ``total[0]`` with ``first_element``) from a scalar ``part`` in a map over ``j``."""
    sdfg = dace.SDFG("column_fold")
    sdfg.add_array("q", [64], dace.float64)
    sdfg.add_array("total", [64], dace.float64)
    sdfg.add_scalar("part", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("columns", {"j": "0:64"}, schedule=dace.ScheduleType.CPU_Multicore)
    tasklet = state.add_tasklet("scale", {"inp"}, {"out"}, "out = 2 * inp")
    part = state.add_access("part")
    state.add_memlet_path(state.add_read("q"), entry, tasklet, dst_conn="inp", memlet=dace.Memlet("q[j]"))
    state.add_edge(tasklet, "out", part, None, dace.Memlet("part[0]"))
    written = "total[0]" if first_element else "total[j]"
    state.add_memlet_path(
        part, exit_node, state.add_write("total"), memlet=dace.Memlet(written, other_subset="0", wcr=SUM)
    )
    return sdfg, state, entry


def folds(sdfg: dace.SDFG) -> list[dace.Memlet]:
    return [e.data for e, _ in sdfg.all_edges_recursive() if isinstance(e.data, dace.Memlet) and e.data.wcr]


def test_a_tile_marks_its_own_folds_and_only_those():
    # Reproducer: icon_aes_graupel CPF C, `#pragma omp atomic update` on arr175[j5] inside the column tiles
    for first_element, owned in ((False, True), (True, False)):
        sdfg, state, entry = column_fold(first_element)
        mark_tile_owned_folds(Statement(state, entry, []), Target(entry, "j", None), {"total"})
        inner = [e.data for e in state.in_edges(state.exit_node(entry)) if e.data.wcr]
        assert [m.wcr_nonatomic for m in inner] == [owned]


def test_the_c_lowering_of_an_accumulating_copy_keeps_its_non_atomic_mark():
    # Reproducer: the tasklet it writes through took a fresh memlet, atomic again
    sdfg, state, entry = column_fold(False)
    for memlet in folds(sdfg):
        memlet.wcr_nonatomic = True
    explicit_accumulating_copies(sdfg)
    accumulates = [n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "accumulate"]
    assert accumulates, "the copy into the map exit was not lowered"
    assert all(m.wcr_nonatomic for m in folds(sdfg))
