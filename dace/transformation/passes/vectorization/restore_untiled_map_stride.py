# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Give step 1 back to a map the tile emitters never tiled.

Striding sets ``step = W`` on every candidate map, but the emitters tile only
single-``NestedSDFG`` bodies. A strided map over a scalar body would silently
skip ``W - 1`` of every ``W`` iterations, so restore its step here. Tiled maps
are recognised by the tile nodes in their scope. Fail closed when the body
was already widened: un-striding it would miscompile, so refuse the kernel.
"""

from typing import Any

import dace
from dace import properties, subsets, symbolic
from dace.libraries.tileops.nodes import TILE_NODES, TileMaskGen
from dace.sdfg.nodes import MapEntry
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.vectorization.utils.errors import VectorizeUnsupported
from dace.transformation.passes.vectorization.utils.map_predicates import (
    check_tile_widths,
    map_tile_widths,
    tile_widths_state,
)


@properties.make_properties
class RestoreUntiledMapStride(ppl.Pass):
    """Undo the tile stride on every map the emitters left untiled."""

    CATEGORY: str = "Vectorization"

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
        check_tile_widths("RestoreUntiledMapStride", widths)
        self.widths = list(widths)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def steps_match_widths(self, map_entry: MapEntry, widths: tuple[int, ...]) -> bool:
        """Whether the tiled dims of ``map_entry`` step by ``widths``."""
        ranges = list(map_entry.map.range.ranges)
        if not widths or len(ranges) < len(widths):
            return False
        return all(str(step) == str(width) for (_lb, _ub, step), width in zip(ranges[-len(widths) :], widths))

    @staticmethod
    def scope_nodes(state: dace.SDFGState, map_entry: MapEntry) -> list[dace.nodes.Node]:
        """Every node in the map's scope, entry and exit excluded.

        Deliberately NOT ``all_nodes_between``: that answers with an empty set whenever the body
        holds a dead-end node, which is the very shape this pass exists to repair.

        :param state: The state holding ``map_entry``.
        :param map_entry: The map whose scope is wanted.
        :returns: The scope's nodes.
        """
        return list(state.scope_subgraph(map_entry, include_entry=False, include_exit=False).nodes())

    def body_was_widened(self, scope: list[dace.nodes.Node], widths: tuple[int, ...]) -> bool:
        """Whether the widener already gave this body per-lane buffers."""
        tile = [str(w) for w in (widths if widths[-1] == 1 else widths[-1:])]
        for node in scope:
            if isinstance(node, TileMaskGen):
                return True
            if not isinstance(node, dace.nodes.NestedSDFG):
                continue
            for desc in node.sdfg.arrays.values():
                if len(desc.shape) >= len(tile) and [str(d) for d in desc.shape[-len(tile) :]] == tile:
                    return True
        return False

    def restore_step(self, map_entry: MapEntry, K: int) -> None:
        """Put the K innermost steps of ``map_entry`` back to 1."""
        ranges = list(map_entry.map.range.ranges)
        repaired = [(lb, ub, symbolic.SymExpr(1)) for (lb, ub, _step) in ranges[-K:]]
        map_entry.map.range = subsets.Range(ranges[:-K] + repaired)

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Repair every W-strided map the emitters left untiled."""
        widths_state = tile_widths_state(pipeline_results)
        repaired = 0
        for node, graph in list(sdfg.all_nodes_recursive()):
            if not isinstance(node, MapEntry) or not isinstance(graph, dace.SDFGState):
                continue
            widths = map_tile_widths(graph, node, tuple(self.widths), widths_state)
            # A map of width-1 dims only was never strided
            if not self.steps_match_widths(node, widths) or all(w == 1 for w in widths):
                continue
            scope = self.scope_nodes(graph, node)
            # A map whose scope holds a tile node WAS tiled, whatever any predicate would say about its body now.
            if any(isinstance(n, TILE_NODES) for n in scope):
                continue
            if any(
                isinstance(inner, TILE_NODES)
                for n in scope
                if isinstance(n, dace.nodes.NestedSDFG)
                for inner, _ in n.sdfg.all_nodes_recursive()
            ):
                continue
            if self.body_was_widened(scope, widths):
                raise VectorizeUnsupported(
                    f"map {node.map.label!r} steps by {widths} over a body the "
                    f"emitters widened but never lowered to tile ops; the stride cannot be "
                    f"restored, so this kernel is refused"
                )
            self.restore_step(node, len(widths))
            repaired += 1
        return repaired or None
