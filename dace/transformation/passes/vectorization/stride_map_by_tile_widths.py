# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``StrideMapByTileWidths`` -- set inner map step to the per-dim tile width on
every K-dim eligible inner map.

Rewrites ``map.range`` in place so the K innermost dims step by ``widths[k]``
(one tile per iteration). Masked iteration handles partial tiles at the trip
boundary; no main + remainder split.
"""

from typing import Any

import dace
from dace import properties, subsets, symbolic
from dace.libraries.tileops.alignment import TILE_MAIN_MARKER
from dace.sdfg.nodes import MapEntry
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.vectorization.split_map_for_tile_remainder import (
    SCALAR_TAIL_MARKER,
    TILE_K1_TAIL_MARKER,
)
from dace.transformation.passes.vectorization.utils.map_predicates import (
    STRIDED_MAPS_KEY,
    check_tile_widths,
    is_vectorizable_map,
    record_tile_widths,
    tile_widths_state,
)
from dace.transformation.passes.vectorization.utils.pass_invariants import (
    assert_invariant,
    no_memlet_dim_mismatch,
    no_strided_map_param_in_surviving_condition,
    tile_main_map_step_is_widths,
)
from dace.transformation.passes.vectorization.utils.tile_dims import TileDimSpec


@properties.make_properties
class StrideMapByTileWidths(ppl.Pass):
    """Stride every K-dim eligible inner map by ``widths``."""

    CATEGORY: str = "Vectorization Preparation"

    widths = properties.ListProperty(
        element_type=int,
        default=[8],
        desc="Per-dim tile widths, innermost-last; length in {1, 2, 3}.",
    )

    def __init__(self, widths: tuple[int, ...] = (8,)) -> None:
        """Build the pass.

        :param widths: Per-dim tile widths, innermost-last (1..3 entries).
        :raises ValueError: If ``widths`` length is not in ``{1, 2, 3}``.
        """
        super().__init__()
        check_tile_widths("StrideMapByTileWidths", widths)
        self.widths = list(widths)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def _stride_one(self, map_entry: MapEntry, widths: tuple[int, ...]) -> bool:
        K = len(widths)
        ranges = list(map_entry.map.range.ranges)
        if len(ranges) < K:
            return False
        prefix = ranges[:-K]
        new_inner: list = []
        rewritten = False
        for (lb, ub, step), w in zip(ranges[-K:], widths):
            if step == w or str(step) == str(w):
                new_inner.append((lb, ub, step))
                continue
            new_inner.append((lb, ub, symbolic.SymExpr(w)))
            rewritten = True
        if not rewritten:
            return False
        map_entry.map.range = subsets.Range(prefix + new_inner)
        return True

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any] | None) -> int | None:
        """Stride every map ``MarkTileDims`` tagged."""
        self.tile_widths = tile_widths_state(pipeline_results if pipeline_results is not None else {})
        specs: dict[MapEntry, TileDimSpec] | None = None
        if pipeline_results and "MarkTileDims" in pipeline_results:
            specs = pipeline_results["MarkTileDims"]
        # Recorded even if no map gets a stride: the passes after this one then have no map to tile
        strided: set[MapEntry] = set()
        if pipeline_results is not None:
            pipeline_results[STRIDED_MAPS_KEY] = strided
        rewritten = 0
        # Shared across every map: the gate's whole-SDFG body scan is what makes a per-map selection
        # loop quadratic, and ``_stride_one`` changes only a map range, which the scan never reads.
        scan_cache: dict[int, Any] = {}
        for n, g in list(sdfg.all_nodes_recursive()):
            if not isinstance(n, MapEntry) or not isinstance(g, dace.SDFGState):
                continue
            tileable = (specs is None or n in specs) and is_vectorizable_map(
                g, n, len(self.widths), scan_cache=scan_cache
            )
            if not tileable and n.map.label.endswith(TILE_MAIN_MARKER):
                # The split marked it from the map it was; nesting its body since made it untileable, so it stays a
                # step-1 loop and is no mask-free tile interior
                n.map.label = n.map.label.removesuffix(TILE_MAIN_MARKER)
            if not tileable:
                continue
            if n.map.label.endswith(SCALAR_TAIL_MARKER):  # scalar_postamble tail: keep step 1
                continue
            # ``__tile_k1_tail`` maps = K=1 widths=(1,): stride stays 1 (a per-element single-lane loop).
            if n.map.label.endswith(TILE_K1_TAIL_MARKER):
                map_widths = (1,)
            else:
                map_widths = record_tile_widths(g, n, tuple(self.widths), self.tile_widths)
            if not map_widths:
                continue
            strided.add(n)
            if self._stride_one(n, map_widths):
                rewritten += 1
        K = len(self.widths)
        assert_invariant(
            no_memlet_dim_mismatch(sdfg),
            "StrideMapByTileWidths",
            "memlet subset and other_subset have matching dimensionality",
        )
        assert_invariant(
            tile_main_map_step_is_widths(sdfg, K, tuple(self.widths), self.tile_widths),
            "StrideMapByTileWidths",
            "TILE_MAIN map's last-K dim steps equal widths",
        )
        assert_invariant(
            no_strided_map_param_in_surviving_condition(sdfg, K),
            "StrideMapByTileWidths",
            "no strided map still guards its own param in a surviving conditional",
        )
        return rewritten or None
