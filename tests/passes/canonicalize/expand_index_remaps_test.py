# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Canonicalization expands ``np.roll`` (``CShift``) before fusion, so a stencil written with rolls is one map that
reads its grid at shifted indices -- not one full-size copy of the grid per roll (laplacian_stencil_3d)."""

import numpy as np

import dace
from dace.libraries.standard.nodes.broadcast import Broadcast
from dace.libraries.standard.nodes.cshift import CShift
from dace.libraries.standard.nodes.merge_node import MergeLibraryNode
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


@dace.program
def rolled_stencil(psi: dace.float64[N, N, N], lap: dace.float64[N, N, N]):
    lap[:] = (
        -6.0 * psi
        + np.roll(psi, 1, axis=0)
        + np.roll(psi, -1, axis=0)
        + np.roll(psi, 1, axis=1)
        + np.roll(psi, -1, axis=1)
        + np.roll(psi, 1, axis=2)
        + np.roll(psi, -1, axis=2)
    )


@dace.program
def broadcast_row(row: dace.float64[N], out: dace.float64[N, N]):
    out[:] = np.broadcast_to(row, (N, N)) * 2.0


@dace.program
def cfl_clip(z: dace.float64[N, N], h: dace.float64[N, N], dt: dace.float64):
    vcfl = z * dt / h
    lo = vcfl < -0.85
    hi = vcfl > 0.85
    z[:] = np.where(lo, -0.85 * h / dt, np.where(hi, 0.85 * h / dt, z))


@dace.program
def pairwise_sep(pos: dace.float64[N, 3], d: dace.float64[N, N]):
    x = pos[:, 0:1]
    d[:] = x.T - x


def full_size_transients(sdfg: dace.SDFG) -> list[str]:
    """The transients of ``sdfg`` (any nesting level) whose size grows with ``N``: a copy of a whole grid."""
    return [
        f"{sd.label}.{name}"
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient
        and "N" in {str(s) for s in dace.symbolic.pystr_to_symbolic(str(desc.total_size)).free_symbols}
    ]


def test_a_rolled_stencil_canonicalizes_to_one_map_and_no_shift_copies():
    sdfg = rolled_stencil.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    remaps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, (CShift, Broadcast))]
    assert not remaps, f"index remaps survived canonicalization: {remaps}"
    top_maps = [
        n
        for state in sdfg.states()
        for n in state.nodes()
        if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None
    ]
    assert len(top_maps) == 1, f"expected one fused map, got {[str(m) for m in top_maps]}"
    assert not full_size_transients(sdfg), f"full-size transients left: {full_size_transients(sdfg)}"

    size = 7
    psi = np.random.default_rng(0).standard_normal((size, size, size))
    lap = np.zeros_like(psi)
    sdfg(psi=psi, lap=lap, N=size)
    expected = -6.0 * psi
    for axis in (0, 1, 2):
        expected += np.roll(psi, 1, axis=axis) + np.roll(psi, -1, axis=axis)
    assert np.allclose(lap, expected)


def test_a_broadcast_fuses_into_its_consumer():
    sdfg = broadcast_row.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Broadcast)]
    assert not full_size_transients(sdfg), f"full-size transients left: {full_size_transients(sdfg)}"
    row = np.arange(5, dtype=np.float64)
    out = np.zeros((5, 5))
    sdfg(row=row, out=out, N=5)
    assert np.allclose(out, np.broadcast_to(row, (5, 5)) * 2.0)


def test_a_where_chain_fuses_into_one_map_without_temporaries():
    """``np.where`` of same-typed arrays is a ``MergeLibraryNode``; expanded before fusion it is one select map
    that fuses with the masks and operands around it. Kept, it cut the chain and left every mask and operand a
    full-size transient (velocity_tendencies' CFL clip kept five ``(nblks, nlev, nproma)`` ones per call)."""
    sdfg = cfl_clip.to_sdfg(simplify=True)
    assert any(isinstance(n, MergeLibraryNode) for n, _ in sdfg.all_nodes_recursive()), "no merge node to expand"
    canonicalize(sdfg, validate=True)
    merges = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, MergeLibraryNode)]
    assert not merges, f"merge nodes survived canonicalization: {merges}"
    assert not full_size_transients(sdfg), f"full-size transients left: {full_size_transients(sdfg)}"

    size = 9
    rng = np.random.default_rng(1)
    h = rng.uniform(0.5, 1.5, (size, size))
    z = rng.uniform(-2.0, 2.0, (size, size))
    vcfl = z * 0.7 / h
    expected = np.where(vcfl < -0.85, -0.85 * h / 0.7, np.where(vcfl > 0.85, 0.85 * h / 0.7, z))
    sdfg(z=z, h=h, dt=0.7, N=size)
    assert np.allclose(z, expected)


def test_a_column_transpose_becomes_a_gather_map():
    """``x.T`` of an ``(N, 1)`` column only reshapes; it expands to a gather map that the CPU recompute can inline."""
    from dace.libraries.linalg.nodes.transpose import Transpose

    sdfg = pairwise_sep.to_sdfg(simplify=True)
    assert any(isinstance(n, Transpose) for n, _ in sdfg.all_nodes_recursive()), "no transpose to expand"
    canonicalize(sdfg, validate=True)
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Transpose)]
    pos = np.random.default_rng(2).random((7, 3))
    d = np.zeros((7, 7))
    sdfg(pos=pos, d=d, N=7)
    assert np.allclose(d, pos[:, 0:1].T - pos[:, 0:1])


def test_rolls_and_wheres_are_maps_from_the_ingest_on():
    """The remaps and selects are expanded in ingest, before the first normalization pass, so no later pass meets
    an opaque ``CShift`` or ``MergeLibraryNode``: their nested SDFGs are already inlined by ingest's simplify."""
    from dace.transformation.passes.canonicalize.pipeline import ingest

    for prog in (rolled_stencil, cfl_clip):
        sdfg = prog.to_sdfg(simplify=True)
        assert any(isinstance(n, (CShift, MergeLibraryNode)) for n, _ in sdfg.all_nodes_recursive())
        for _, unit in ingest():
            unit.apply_pass(sdfg, {})
        left = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, (CShift, MergeLibraryNode))]
        assert not left, f"{prog.name}: library nodes survived ingest: {left}"
        nested = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
        assert not nested, f"{prog.name}: an expansion's nested SDFG survived ingest: {nested}"
        sdfg.validate()


if __name__ == "__main__":
    test_a_rolled_stencil_canonicalizes_to_one_map_and_no_shift_copies()
    test_a_broadcast_fuses_into_its_consumer()
    test_a_where_chain_fuses_into_one_map_without_temporaries()
    test_a_column_transpose_becomes_a_gather_map()
    test_rolls_and_wheres_are_maps_from_the_ingest_on()
