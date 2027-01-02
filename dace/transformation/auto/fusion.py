# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Greedy subgraph fusion passes."""

from dataclasses import dataclass
from typing import Any

from dace import SDFG, dtypes, properties
from dace.libraries.standard.nodes import Reduce
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import AbstractControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.auto.repetition import AlternatingPipeline
from dace.transformation.dataflow import ReduceExpansion
from dace.transformation.estimator.enumeration import GreedyEnumerator
from dace.transformation.passes.full_map_fusion import FullMapFusion
from dace.transformation.passes.simplify import SimplifyPass
from dace.transformation.subgraph import helpers
from dace.transformation.subgraph.composite import CompositeFusion


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class SimplifyAndFuseMaps(AlternatingPipeline):
    """
    Alternates between simplification and the fusion of pairs of maps until no more maps can be fused. Map fusion removes
    data, which may allow simplification to fuse states, which brings more maps together.

    Passes that need a simplified SDFG with fused maps should depend on this pass, rather than on ``SimplifyPass`` and
    ``FullMapFusion`` separately. Separate dependencies would each run once, and miss the maps that can only be fused
    after another simplification. As one dependency, a pipeline also runs both once for the entire SDFG and shares the
    result between the passes that depend on it, repeating them only if the SDFG was modified in between.
    """

    CATEGORY: str = "Optimization"

    def __init__(self, validate_all: bool = False):
        super().__init__(
            [
                SimplifyPass(validate_all=validate_all),
                FullMapFusion(strict_dataflow=True, validate=False, validate_all=validate_all),
            ]
        )


@properties.make_properties
@transformation.explicit_cf_compatible
class GreedySubgraphFusion(ppl.Pass):
    """
    Greedily fuses the maps of every state with ``CompositeFusion``, including the maps in nested SDFGs. In a pipeline,
    the more trivial cases are fused with ``SimplifyAndFuseMaps`` first.
    """

    CATEGORY: str = "Optimization"

    recursive = properties.Property(
        dtype=bool, default=True, category="Parameters", desc="Also fuse the maps within (fused and unfused) maps."
    )
    permutations_only = properties.Property(
        dtype=bool, default=True, category="Parameters", desc="Do not split maps in order to fuse them."
    )
    expand_reductions = properties.Property(
        dtype=bool, default=False, category="Parameters", desc="Expand all Reduce nodes to maps before fusion."
    )

    def __init__(self, recursive: bool = True, permutations_only: bool = True, expand_reductions: bool = False):
        self.recursive = recursive
        self.permutations_only = permutations_only
        self.expand_reductions = expand_reductions

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Symbols | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets))

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return [SimplifyAndFuseMaps]

    def create_fusion(self) -> CompositeFusion:
        """
        Creates the transformation that is used to test and to fuse subgraphs.

        :return: A transformation object configured with the parameters of this pass.
        """
        fusion = CompositeFusion()
        fusion.allow_tiling = False
        fusion.expansion_split = not self.permutations_only
        return fusion

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        Fuses the maps of the given SDFG and its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of subgraphs that were fused, or None if nothing was fused.
        """
        return self.fuse(sdfg) or None

    def fuse(self, graph: AbstractControlFlowRegion | SDFGState | SubgraphView) -> int:
        """
        Fuses the maps of (a part of) an SDFG.

        :param graph: The SDFG, control flow region, state, or subgraph of a state to modify.
        :return: The number of subgraphs that were fused.
        """
        if self.expand_reductions:
            self._expand_reduce_nodes(graph)
        return self._fuse(graph)

    def report(self, pass_retval: int) -> str:
        return f"Applied {pass_retval} {type(self).__name__}"

    def _expand_reduce_nodes(self, graph: AbstractControlFlowRegion | SDFGState | SubgraphView):
        if isinstance(graph, AbstractControlFlowRegion):
            reductions = [(n, s) for n, s in graph.all_nodes_recursive() if isinstance(n, Reduce)]
        else:
            state = graph.graph if isinstance(graph, SubgraphView) else graph
            reductions = [(n, state) for n in graph.nodes() if isinstance(n, Reduce)]
        for node, state in reductions:
            try:
                ReduceExpansion.apply_to(state.sdfg, reduce=node)
            except ValueError:  # This reduction cannot be expanded
                continue

    def _fuse(self, graph: AbstractControlFlowRegion | SDFGState | SubgraphView) -> int:
        if isinstance(graph, AbstractControlFlowRegion):
            return sum(
                self._fuse(block)
                for block in graph.nodes()
                if isinstance(block, (SDFGState, AbstractControlFlowRegion))
            )

        state: SDFGState = graph.graph if isinstance(graph, SubgraphView) else graph
        sdfg = state.sdfg
        subgraph = graph if isinstance(graph, SubgraphView) else SubgraphView(state, state.nodes())
        applied = 0

        condition = self.create_fusion()
        condition.setup_match(SubgraphView(state, state.nodes()))

        # Fuse each enumerated component before enumerating the next one
        for map_entries in GreedyEnumerator(sdfg, state, subgraph, condition_function=condition.can_be_applied):
            scope_entry = map_entries[0]
            if len(map_entries) > 1:
                fusion = self.create_fusion()
                fusion.setup_match(helpers.subgraph_from_maps(sdfg, state, map_entries))
                fusion.apply(sdfg)
                scope_entry = fusion._global_map_entry
                applied += 1

            if self.recursive:
                applied += self._fuse(state.scope_subgraph(scope_entry, include_entry=False, include_exit=False))

        for node in graph.nodes():
            if isinstance(node, nodes.NestedSDFG):
                applied += self._fuse(node.sdfg)

        return applied


@properties.make_properties
@transformation.explicit_cf_compatible
class StencilFusion(GreedySubgraphFusion):
    """
    Greedily fuses the maps of stencil computations, which access neighboring elements of the data between them, by
    tiling the maps with overlap.
    """

    CATEGORY: str = "Optimization"

    tile_strides = properties.ShapeProperty(
        dtype=tuple, default=(1,), category="Parameters", desc="Strides of the stencil tiles in each dimension."
    )
    unroll_loops = properties.Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="Unroll the loops within stencil tiles, if all tile strides are one and the loops have a constant size.",
    )

    def __init__(self, tile_strides: tuple[int, ...] = (1,), unroll_loops: bool = False, recursive: bool = False):
        # Stencil tiling can only permute maps
        super().__init__(recursive=recursive, permutations_only=True, expand_reductions=False)
        self.tile_strides = tile_strides
        self.unroll_loops = unroll_loops

    def create_fusion(self) -> CompositeFusion:
        fusion = super().create_fusion()
        fusion.allow_tiling = True
        fusion.schedule_innermaps = dtypes.ScheduleType.Sequential
        fusion.stencil_strides = self.tile_strides
        fusion.stencil_unroll_loops = self.unroll_loops
        return fusion
