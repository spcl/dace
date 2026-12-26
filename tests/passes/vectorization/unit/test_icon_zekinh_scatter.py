# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON ``zekinh``-style SCATTER mirror — K-dim tile-only contract.

Symmetric to :file:`test_icon_zekinh_gather.py`: the destination is
``dst[edge_blk[jb, jc], jk, edge_idx[jb, jc]]`` with two data-dependent
scatter dims (0 and 2) and a tile-var-bound middle dim (1 = jk). The
source is fully bound at ``src[jb, jk, jc]``.

The K-dim descent (``PromoteNSDFGBodyToTiles`` + ``EmitTileOps``) at
K=2 (``widths=(8, 8)``) must lower the body to zero raw Tasklet nodes
and emit at least one :class:`TileScatter` (scatter).
"""

import pytest

import dace
from dace.libraries.tileops import TileScatter
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.bypass_trivial_assign_tasklets import is_assign_tasklet
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim
from tests.passes.vectorization.helpers.tile_probe import tasklet_reads_or_writes_tile

NB = dace.symbol("NB")
NLEV = dace.symbol("NLEV")
NPROMA = dace.symbol("NPROMA")

WIDTHS = (8, 8)


@dace.program
def _icon_zekinh_scatter(
    e_bln: dace.float64[NB, NPROMA],
    edge_idx: dace.int32[NB, NPROMA],
    edge_blk: dace.int32[NB, NPROMA],
    src: dace.float64[NB, NLEV, NPROMA],
    dst: dace.float64[NB, NLEV, NPROMA],
):
    """Write-side mirror of zekinh: scatter ``src`` into a data-indexed destination."""
    for jb in range(NB):
        for jk in range(NLEV):
            for jc in range(NPROMA):
                dst[edge_blk[jb, jc], jk, edge_idx[jb, jc]] = e_bln[jb, jc] * src[jb, jk, jc]


def _count_tasklets(sdfg: dace.SDFG) -> int:
    """Count raw tasklets that still touch TILE-shaped data after the descent.

    The K-dim tile-only invariant is "tile-shaped values flow only through tile
    lib nodes" -- so a tasklet is unlowered residue iff it reads/writes a tile
    (full ``widths`` or a ``ONE``-broadcast tile). Trivial assigns,
    ``tile_runtime_*`` trip guards, and the scalar ``__tile_k1_tail`` remainder
    (scalar-load -> scalar python tasklets, user direction 2026-06-15) touch no
    tile and are not counted.
    """
    return sum(
        1
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet)
        and not is_assign_tasklet(n)
        and not n.label.startswith("tile_runtime")
        and tasklet_reads_or_writes_tile(parent, n, WIDTHS)
    )


def _count_tile_scatters(sdfg: dace.SDFG) -> int:
    return sum(
        1 for n, node_state in sdfg.all_nodes_recursive() if (isinstance(n, TileScatter) and tuple(n.gather_dims))
    )


def test_icon_zekinh_scatter_descent_to_tile_only():
    """Mixed-scatter ICON-style kernel lowers to zero raw Tasklets at K=2."""
    sdfg = _icon_zekinh_scatter.to_sdfg()
    sdfg.validate()
    # The tiler's input contract -- canonical (or dace-parallelized) form.
    canonicalize(sdfg, validate=True)
    # Only the test knows the scatter index is injective; the vectorizer parallelizes nothing.
    sdfg.apply_transformations_repeated(LoopToMap, permissive=True, validate=False)

    VectorizeCPUMultiDim(
        VectorizeConfig(
            widths=(8, 8),
            target_isa=ISA.SCALAR,
            remainder_strategy=RemainderStrategy.SCALAR_POSTAMBLE,
            branch_mode=BranchMode.MERGE,
            scalar_remainder_emit="tile_k1",
            expand_tile_nodes=False,
        )
    ).apply_pass(sdfg, {})
    sdfg.validate()

    n_tasklet = _count_tasklets(sdfg)
    n_scatter = _count_tile_scatters(sdfg)
    assert n_tasklet == 0, (
        f"icon_zekinh_scatter must lower to tile lib nodes only at the K-dim layer; "
        f"got {n_tasklet} raw Tasklet nodes after the descent."
    )
    assert n_scatter >= 1, (
        f"The mixed-scatter destination must yield at least one TileScatter (scatter); got {n_scatter}."
    )

    # The scatter guard is HOISTED out of the loop's own single-block wrapper: leaving it there
    # makes that wrapper multi-state, a multi-state nested sdfg inside a map cannot be inlined, and
    # the surrounding nest then never collapses to the two params K=2 needs. A hoisted guard keeps its
    # key in the outer SDFG; the NLEV map it crosses is an independent injective axis (``jk`` indexes the
    # destination alone), so the key is projected to the NPROMA loop's extent.
    keys = [
        (sd, name, desc)
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if name.startswith("_scatter_joint_key")
    ]
    assert len(keys) == 1, f"expected the one joint key array; got {[n for _, n, _ in keys]}"
    assert keys[0][0] is sdfg, "the joint key must live in the outer SDFG: the guard was not hoisted"
    # Symbols resolve out of the shape itself: re-minting one from its bare name gives a
    # different dtype instance, and the subtraction then refuses to fold.
    extent = keys[0][2].shape[0]
    syms = {str(sym): sym for sym in extent.free_symbols}
    assert dace.symbolic.simplify(extent - syms["NPROMA"]) == 0, (
        f"the hoisted key must cover the NPROMA loop alone, with the independent NLEV axis projected out; got {extent}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
