# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A workspace zero-filled ahead of a loop that writes all of it before reading it every iteration loses the fill, and
the loop then privatizes it; a fill any read can observe stays (quatrex_rgf's energy loop stayed sequential)."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes import FillLibraryNode
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.passes.assignment_and_copy_kernel_to_memset_and_memcpy import (
    AssignmentAndCopyKernelToMemsetAndMemcpy,
)
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores, fill_map_entry
from dace.transformation.passes.simplify import SimplifyPass

NE, NB, BS = dace.symbol("NE"), dace.symbol("NB"), dace.symbol("BS")


@dace.program
def sweeps(a: dace.float64[NE, NB, BS], out: dace.float64[NE, NB, BS]):
    w = np.zeros((NB, BS), dtype=np.float64)
    for e in range(NE):
        w[0, :] = a[e, 0, :]
        for i in range(NB - 1):
            w[i + 1, :] = w[i, :] * 0.5 + a[e, i + 1, :]
        for i in range(NB - 1):
            w[NB - i - 2, :] = w[NB - i - 2, :] + w[NB - i - 1, :]
        out[e, :, :] = w[:, :]


@dace.program
def partial_rows(a: dace.float64[NE, NB, BS], out: dace.float64[NE, NB, BS]):
    w = np.zeros((NB, BS), dtype=np.float64)
    for e in range(NE):
        for i in range(NB - 1):
            w[i + 1, :] = a[e, i + 1, :]
        out[e, :, :] = w[:, :]


@dace.program
def read_first(a: dace.float64[NE, BS], out: dace.float64[NE, BS]):
    w = np.zeros((BS,), dtype=np.float64)
    for e in range(NE):
        out[e, :] = w[:]
        w[:] = a[e, :]


@dace.program
def read_after(a: dace.float64[NE, BS], out: dace.float64[BS]):
    w = np.zeros((BS,), dtype=np.float64)
    for e in range(NE):
        w[:] = a[e, :]
    out[:] = w[:]


@dace.program
def accumulated(a: dace.float64[NE, BS], out: dace.float64[NE, BS]):
    w = np.zeros((BS,), dtype=np.float64)
    for e in range(NE):
        w[:] = w[:] + a[e, :]
        out[e, :] = w[:]


def prepared(program, lifted: bool = True) -> dace.SDFG:
    """Simplified; ``lifted`` turns the zero-fill maps into ``FillLibraryNode``s, else they stay maps (canonicalization
    keeps them maps unless ``lift_copy`` is on)."""
    sdfg = program.to_sdfg(simplify=False)
    SimplifyPass().apply_pass(sdfg, {})
    if lifted:
        AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    return sdfg


def fills(sdfg: dace.SDFG) -> int:
    """The fill nodes and the fill maps."""
    return sum(
        1
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, FillLibraryNode)
        or (isinstance(node, dace.nodes.AccessNode) and fill_map_entry(state, node))
    )


lift_forms = pytest.mark.parametrize("lifted", [True, False], ids=["fill-node", "fill-map"])


# Reproducer: quatrex_rgf: the loop rule dropped only a FillLibraryNode, so a fill left a map (lift_copy off) survived
@lift_forms
def test_a_workspace_tiled_every_iteration_loses_its_fill_and_the_loop_maps(lifted: bool):
    sdfg = prepared(sweeps, lifted)
    reference = dace.SDFG.from_json(sdfg.to_json())
    reference.name = "sweeps_reference"
    assert fills(sdfg) == 1
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert fills(sdfg) == 0
    outer = next(r for r in sdfg.nodes() if isinstance(r, LoopRegion))
    xform = LoopToMap()
    xform.setup_match(sdfg, sdfg.cfg_id, -1, {LoopToMap.loop: sdfg.node_id(outer)}, 0, override=True)
    assert xform.can_be_applied(sdfg, 0, sdfg), xform.last_refusal
    rng = np.random.default_rng(0)
    a = rng.random((5, 6, 3))
    want, got = np.zeros((5, 6, 3)), np.zeros((5, 6, 3))
    reference(a=a, out=want, NE=5, NB=6, BS=3)
    sdfg(a=a, out=got, NE=5, NB=6, BS=3)
    assert np.allclose(got, want)


@lift_forms
def test_a_fill_an_unwritten_row_shows_stays(lifted: bool):
    """Row 0 is never written in the loop: its zeros reach ``out``."""
    sdfg = prepared(partial_rows, lifted)
    assert fills(sdfg) == 1
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert fills(sdfg) == 1


@lift_forms
def test_a_fill_the_first_iteration_reads_stays(lifted: bool):
    sdfg = prepared(read_first, lifted)
    assert fills(sdfg) == 1
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert fills(sdfg) == 1


@lift_forms
def test_a_fill_read_after_the_loop_stays(lifted: bool):
    """A zero-trip loop leaves the fill as the result."""
    sdfg = prepared(read_after, lifted)
    assert fills(sdfg) == 1
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert fills(sdfg) == 1


# Reproducer: LoopToMap carried analysis: an ordering edge does not order a read after its state's stores (d77bb4b596)
@lift_forms
def test_a_fill_read_first_behind_an_ordering_edge_stays(lifted: bool):
    """cloudsc's ``zcldtopdist`` accumulates over the levels: an empty edge into the access node that reads it orders
    that read after an unrelated map, not after the write of ``w`` later in the same state."""
    sdfg = prepared(accumulated, lifted)
    (state,) = [
        s
        for s in sdfg.states()
        if isinstance(s.parent_graph, LoopRegion)
        and any(n.data == "w" and s.in_degree(n) == 0 and s.out_degree(n) > 0 for n in s.data_nodes())
    ]
    (read,) = [n for n in state.data_nodes() if n.data == "w" and state.in_degree(n) == 0]
    state.add_nedge(state.add_access("a"), read, dace.Memlet())
    assert fills(sdfg) == 1
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert fills(sdfg) == 1


if __name__ == "__main__":
    for lifted in (True, False):
        test_a_workspace_tiled_every_iteration_loses_its_fill_and_the_loop_maps(lifted)
        test_a_fill_an_unwritten_row_shows_stays(lifted)
        test_a_fill_the_first_iteration_reads_stays(lifted)
        test_a_fill_read_after_the_loop_stays(lifted)
        test_a_fill_read_first_behind_an_ordering_edge_stays(lifted)
