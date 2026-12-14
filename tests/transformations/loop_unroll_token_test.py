# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Each unrolled copy of a loop body orders its code nodes through its own token.

``SDFGState.add_dependency`` orders two code nodes through a :class:`~dace.data.Token` that serves one pair, and
validation refuses a reused one. ``LoopUnroll`` gave every copy the token of the body, outside any map, so all copies
shared it: the SDFG no longer validated, and ``LoopToMap`` read the shared token's ``[0]`` as a store every iteration
of an enclosing loop makes to one element (CloudSC ``loop_jl_99`` stayed sequential, refused with
``NON_UNIQUE_WRITE`` on ``__dep_6`` after ``ConstantTables`` unrolled the species loop).
"""

import numpy as np

import dace
from dace import data
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.interstate.loop_unroll import LoopUnroll
from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes


def species_loop_in_cell_loop() -> tuple[dace.SDFG, LoopRegion, LoopRegion]:
    """``for i in 0..7: for k in 0..2: A[i, k] = 1; B[i, k] = 2`` with the two stores ordered by a token."""
    sdfg = dace.SDFG("loop_unroll_token")
    sdfg.add_array("A", [8, 3], dace.float64)
    sdfg.add_array("B", [8, 3], dace.float64)
    cells = LoopRegion("cells", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(cells, is_start_block=True)
    species = LoopRegion("species", "k < 3", "k", "k = 0", "k = k + 1")
    cells.add_node(species, is_start_block=True)
    state = species.add_state("body", is_start_block=True)
    first = state.add_tasklet("first", {}, {"o"}, "o = 1.0")
    second = state.add_tasklet("second", {}, {"o"}, "o = 2.0")
    state.add_edge(first, "o", state.add_write("A"), None, dace.Memlet("A[i, k]"))
    state.add_edge(second, "o", state.add_write("B"), None, dace.Memlet("B[i, k]"))
    state.add_dependency(first, second)
    sdfg.validate()
    return sdfg, cells, species


def tokens(sdfg: dace.SDFG) -> list[str]:
    return [
        node.data
        for state in sdfg.states()
        for node in state.data_nodes()
        if isinstance(sdfg.arrays[node.data], data.NonMaterial)
    ]


def test_unrolled_copies_own_their_tokens():
    # Reproducer: every unrolled copy shared the body's token, which validation refuses
    sdfg, _, species = species_loop_in_cell_loop()
    LoopUnroll.apply_to(sdfg, loop=species)
    names = tokens(sdfg)
    assert len(names) == 3 and len(set(names)) == 3
    sdfg.validate()


def test_enclosing_loop_parallelizes_after_unroll():
    # Reproducer: CloudSC loop_jl_99 stayed sequential, NON_UNIQUE_WRITE on the shared token __dep_6
    sdfg, cells, species = species_loop_in_cell_loop()
    LoopUnroll.apply_to(sdfg, loop=species)
    xform = LoopToMap()
    assert loop_parallelizes(cells, xform), xform.last_refusal


def test_unrolled_body_computes_the_stores():
    sdfg, _, species = species_loop_in_cell_loop()
    LoopUnroll.apply_to(sdfg, loop=species)
    a = np.zeros((8, 3))
    b = np.zeros((8, 3))
    sdfg(A=a, B=b)
    assert np.all(a == 1.0) and np.all(b == 2.0)
