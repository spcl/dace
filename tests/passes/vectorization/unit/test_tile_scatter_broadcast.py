# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``TileScatter`` broadcast source kinds.

The base ``TileScatter`` reads a tile-shaped transient (``src_kind="Tile"``,
default) and streams it to the destination. Two new source kinds let the
same lib node express constant / scalar broadcasts without a CPP fill
tasklet:

- ``src_kind="Symbol"`` — broadcast a symbolic expression / numeric
  literal (``src_expr``) to every lane. The ``_src`` connector is
  omitted.
- ``src_kind="Scalar"`` — broadcast a length-1 array value read via
  ``_src``.

The descent's ``PromoteNSDFGBodyToTiles._promote_const_stores`` uses
the Symbol kind to lower a body-level ``zqx_l[jk, jl] = 0.0`` constant
store to a single tile op (no nested-loop CPP fill).

The 2-D ``cloudsc_tidy_branch`` kernel exercises this end-to-end: the
guarded body sets six arrays to ``0.0`` inside the ``if`` arm. After
``VectorizeCPUMultiDim`` runs (``expand_tile_nodes=False`` so the lib
nodes survive), the SDFG must hold zero ``Tasklet`` nodes — every
constant store is now a ``TileScatter`` lib node.
"""

import pytest

import dace
from dace.transformation.passes.canonicalize.expand_fill_copy import ExpandFillCopy
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.bypass_trivial_assign_tasklets import is_assign_tasklet
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import (
    VectorizeCPUMultiDim,
)
from tests.passes.vectorization.helpers.tile_probe import tasklet_reads_or_writes_tile

KLEV = dace.symbol("KLEV")
KLON = dace.symbol("KLON")

WIDTHS = (8, 8)

PTSPHY = 50.0
RLMIN = 1.0e-8
RAMIN = 1.0e-8
RALVDCP = 2.5008e6 / 1004.7
RALSDCP = 2.8345e6 / 1004.7
ZQTMST = 1.0 / PTSPHY


@dace.program
def tidy_branch_program(
    zqx_l: dace.float64[KLEV, KLON],
    zqx_i: dace.float64[KLEV, KLON],
    zqx_v: dace.float64[KLEV, KLON],
    za: dace.float64[KLEV, KLON],
    ptend_q: dace.float64[KLEV, KLON],
    ptend_t: dace.float64[KLEV, KLON],
):
    # cloudsc_bottom_lower.F90 "Tidy up very small cloud cover or total
    # cloud water" — six guarded zero-memsets inside the same ``if``
    # arm, which is the canonical TileScatter broadcast pattern.
    for jk in range(KLEV):
        for jl in range(KLON):
            if zqx_l[jk, jl] + zqx_i[jk, jl] < RLMIN or za[jk, jl] < RAMIN:
                zqadj_l = zqx_l[jk, jl] * ZQTMST
                ptend_q[jk, jl] = ptend_q[jk, jl] + zqadj_l
                ptend_t[jk, jl] = ptend_t[jk, jl] - RALVDCP * zqadj_l
                zqx_v[jk, jl] = zqx_v[jk, jl] + zqx_l[jk, jl]
                zqx_l[jk, jl] = 0.0
                zqadj_i = zqx_i[jk, jl] * ZQTMST
                ptend_q[jk, jl] = ptend_q[jk, jl] + zqadj_i
                ptend_t[jk, jl] = ptend_t[jk, jl] - RALSDCP * zqadj_i
                zqx_v[jk, jl] = zqx_v[jk, jl] + zqx_i[jk, jl]
                zqx_i[jk, jl] = 0.0
                za[jk, jl] = 0.0


def tile_lib_node_count(sdfg: dace.SDFG) -> int:
    return sum(1 for n, parent in sdfg.all_nodes_recursive() if "tileops" in type(n).__module__)


def tasklet_count(sdfg: dace.SDFG) -> int:
    """Number of raw ``Tasklet`` nodes that still touch TILE-shaped data.

    The K-dim tile-only contract is "tile-shaped values flow only through tile
    lib nodes" -- so every constant store / broadcast in the tile body must be a
    tile lib node (here a ``TileGather(src_kind='Symbol')``), never a CPP fill.
    Excluded as legitimate: trivial assigns, ``tile_runtime_*`` trip guards, and
    the scalar ``__tile_k1_tail`` remainder (scalar-load -> scalar python
    tasklets, user direction 2026-06-15) -- none of those touch a tile."""
    return sum(
        1
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet)
        and not is_assign_tasklet(n)
        and not n.label.startswith("tile_runtime")
        and tasklet_reads_or_writes_tile(parent, n, WIDTHS)
    )


def test_tile_scatter_symbol_broadcast_minimal():
    """Constructing a ``TileScatter(src_kind='Symbol')`` declares no
    ``_src`` connector and embeds the literal in ``src_expr``."""
    from dace.libraries.tileops import TileScatter

    node = TileScatter("ts_sym", widths=(8, 8), src_kind="Symbol", src_expr="0.0")
    assert "_src" not in node.in_connectors, "Symbol-source TileScatter must not declare ``_src``"
    assert "_dst" in node.out_connectors
    assert node.src_expr == "0.0"


def test_tile_scatter_symbol_requires_expr():
    """``src_kind='Symbol'`` without a ``src_expr`` raises at
    construction (loud failure)."""
    from dace.libraries.tileops import TileScatter

    with pytest.raises(ValueError, match="src_expr"):
        TileScatter("ts_sym_bad", widths=(8,), src_kind="Symbol")


def test_tidy_branch_emits_zero_cpp_tasklets():
    """End-to-end: after ``VectorizeCPUMultiDim`` runs on the
    ``cloudsc_tidy_branch`` kernel (with ``expand_tile_nodes=False`` so
    the lib nodes survive), the SDFG must hold zero ``Tasklet`` nodes —
    every constant store is now a ``TileScatter`` lib node, no CPP fills."""
    sdfg = tidy_branch_program.to_sdfg()
    sdfg.name = "tidy_branch_tile_only"
    sdfg.validate()
    # The vectorizer's input contract: canonical form.
    canonicalize(sdfg, validate=True)
    # The tiler widens map bodies: the copies and fills canonicalize lifts to library nodes become maps again
    ExpandFillCopy().apply_pass(sdfg, {})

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

    n_tasklets = tasklet_count(sdfg)
    n_tile = tile_lib_node_count(sdfg)
    assert n_tasklets == 0, (
        f"tidy_branch must emit zero CPP tasklets after the descent — every store "
        f"should be a tile lib node; got {n_tasklets} Tasklet nodes (and {n_tile} "
        f"tile lib nodes)."
    )
    assert n_tile > 0, f"tile lib nodes must be present pre-expansion; got {n_tile}"


if __name__ == "__main__":
    test_tile_scatter_symbol_broadcast_minimal()
    test_tile_scatter_symbol_requires_expr()
    test_tidy_branch_emits_zero_cpp_tasklets()
