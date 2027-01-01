# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Auto-optimization pass that reduces the number of atomic operations in write-conflicted maps."""

from typing import Any

from dace import SDFG, Memlet, config, dtypes, properties
from dace import data as dt
from dace.codegen.targets import cpp
from dace.frontend import operations
from dace.sdfg import graph as gr
from dace.sdfg import nodes
from dace.sdfg.state import AbstractControlFlowRegion, SDFGState
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow import AccumulateTransient, MapTiling, StreamTransient

ConflictedEdges = list[tuple[gr.MultiConnectorEdge[Memlet], nodes.MapEntry]]


@properties.make_properties
@transformation.explicit_cf_compatible
class TileWCRs(ppl.Pass):
    """
    Reduces the number of atomic operations in maps with parallel write-conflict resolution (WCR), by extracting the
    map dimensions without conflicts, or by tiling the map and accumulating each tile on a transient. Maps that are
    smaller than a tile become sequential.
    """

    CATEGORY: str = "Optimization"

    tile_size = properties.Property(
        dtype=int,
        default=None,
        allow_none=True,
        category="Parameters",
        desc="Tile size, or None to use the configuration entry `optimizer.autotile_size`.",
    )
    prefer_partial_parallelism = properties.Property(
        dtype=bool,
        default=None,
        allow_none=True,
        category="Parameters",
        desc="Prefer extracting non-conflicted map dimensions over tiling (may not perform well if those dimensions "
        "are small), or None to use the configuration entry `optimizer.autotile_partial_parallelism`.",
    )

    def __init__(self, tile_size: int | None = None, prefer_partial_parallelism: bool | None = None):
        self.tile_size = tile_size
        self.prefer_partial_parallelism = prefer_partial_parallelism

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Symbols | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.Memlets))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        Transforms the write-conflicted maps of the given SDFG and its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of maps that were transformed, or None if there were none.
        """
        return sum(self.tile(nsdfg) for nsdfg in list(sdfg.all_sdfgs_recursive())) or None

    def tile(self, graph: AbstractControlFlowRegion | SDFGState | gr.SubgraphView) -> int:
        """
        Transforms the write-conflicted maps of (a part of) an SDFG, including the ones in loops and conditional
        branches, but without its nested SDFGs.

        :param graph: The SDFG, control flow region, state, or subgraph of either to modify.
        :return: The number of maps that were transformed.
        """
        parent = graph.graph if isinstance(graph, gr.SubgraphView) else graph
        if isinstance(parent, AbstractControlFlowRegion):
            blocks = [b for b in graph.nodes() if isinstance(b, (SDFGState, AbstractControlFlowRegion))]
            return sum(self.tile(block) for block in blocks)
        if not isinstance(parent, SDFGState):
            raise TypeError("Graph must be a state, an SDFG, a control flow region, or a subgraph of either")

        tile_size = self.tile_size
        if tile_size is None:
            tile_size = config.Config.get("optimizer", "autotile_size")
        partial_parallelism = self.prefer_partial_parallelism
        if partial_parallelism is None:
            partial_parallelism = config.Config.get_bool("optimizer", "autotile_partial_parallelism")

        conflicted_edges = self._find_conflicted_edges(parent, graph)
        transformed: set[nodes.MapEntry] = set()
        if partial_parallelism:
            transformed |= self._extract_parallel_dimensions(parent, conflicted_edges, tile_size)

        for _, map_entry in conflicted_edges:
            if map_entry not in transformed:
                self._tile_map(parent, map_entry, tile_size, self._conflicted_params(map_entry, conflicted_edges))
                transformed.add(map_entry)
        return len(transformed)

    def report(self, pass_retval: int) -> str:
        return f"Optimized {pass_retval} write-conflicted maps"

    def _find_conflicted_edges(self, state: SDFGState, graph: SDFGState | gr.SubgraphView) -> ConflictedEdges:
        """Finds the WCR edges that would generate atomics, with the map that causes the conflict."""
        result: ConflictedEdges = []
        for edge in graph.edges():
            if edge.data.wcr is None:
                continue
            if isinstance(edge.src, (nodes.MapExit, nodes.NestedSDFG)) or isinstance(edge.dst, nodes.MapEntry):
                # Do not consider intermediate edges
                continue
            reason = cpp.is_write_conflicted_with_reason(state, edge)
            if not isinstance(reason, nodes.MapEntry):
                # Do not consider edges that will not generate atomics or atomics we cannot transform
                continue
            if reason not in graph.nodes():
                # Skip if conflict exists outside of nested SDFG
                continue
            if self._reduction_identity(state.sdfg, edge.data) is None:
                continue
            result.append((edge, reason))
        return result

    def _reduction_identity(self, sdfg: SDFG, memlet: Memlet) -> Any | None:
        """Returns the identity value of the reduction on a WCR memlet, or None if it cannot be inferred."""
        reduction_type = operations.detect_reduction_type(memlet.wcr)
        return dtypes.reduction_identity(sdfg.arrays[memlet.data].dtype, reduction_type)

    def _conflicted_params(self, map_entry: nodes.MapEntry, conflicted_edges: ConflictedEdges) -> set[str]:
        """Returns the map parameters whose iterations write to the same location. This is empty if only different
        memlets of the map conflict with each other."""
        conflicts: set[str] = set()
        for edge, me in conflicted_edges:
            if me is map_entry:
                conflicts |= set(cpp.write_conflicted_map_params(map_entry, edge))
        return conflicts

    def _extract_parallel_dimensions(
        self, state: SDFGState, conflicted_edges: ConflictedEdges, tile_size: int
    ) -> set[nodes.MapEntry]:
        """Moves the dimensions without conflicts of partially conflicted maps to an outer parallel map."""
        transformed: set[nodes.MapEntry] = set()
        for map_entry in dict.fromkeys(me for _, me in conflicted_edges):
            conflicts = self._conflicted_params(map_entry, conflicted_edges)
            dims = [i for i, p in enumerate(map_entry.params) if p not in conflicts]
            if not dims:
                continue
            sizes = map_entry.range.size()
            if (dt._prod(sizes[i] for i in dims) < tile_size) == True:
                # Map has a small range, extracting parallelism may not be beneficial
                continue
            xfh.extract_map_dims(state.sdfg, map_entry, dims)
            transformed.add(map_entry)
        return transformed

    def _tile_map(self, state: SDFGState, map_entry: nodes.MapEntry, tile_size: int, conflicts: set[str]):
        """
        Tiles a map and accumulates its conflicted output, or makes the map sequential if it is small.

        :param state: The state that contains the map.
        :param map_entry: The map to tile.
        :param tile_size: The size of a tile in every tiled dimension.
        :param conflicts: The write-conflicted map parameters. Only these are tiled, such that the accumulated transient
                          has no other dimensions. If empty, all dimensions are tiled.
        """
        # NOTE: The test "(x < y) == True" below is crafted for SymPy to be "definitely True"
        if all((s < tile_size) == True for s in map_entry.map.range.size()):
            map_entry.map.schedule = dtypes.ScheduleType.Sequential
            return

        # MapTiling -> AccumulateTransient / StreamTransient
        sdfg = state.sdfg
        tile_sizes = [tile_size if not conflicts or p in conflicts else 1 for p in map_entry.map.params]
        outer_map_entry = MapTiling.apply_to(sdfg, dict(tile_sizes=tile_sizes), map_entry=map_entry)
        map_exit = state.exit_node(map_entry)
        outer_map_exit = state.exit_node(outer_map_entry)

        # Tuples of (transformation type, options, pattern) for all outgoing WCR and stream edges
        candidates: list[tuple[type[transformation.PatternTransformation], dict[str, Any], dict[str, nodes.Node]]] = []
        for e in state.out_edges(map_exit):
            if not e.data.is_empty() and isinstance(sdfg.arrays[e.data.data], dt.Stream):
                path = state.memlet_path(e)
                tasklet = path[0].src
                if not isinstance(tasklet, nodes.Tasklet) or len(path) != 3:
                    # TODO(later): Implement StreamTransient independently of tasklet
                    continue
                pattern = dict(tasklet=tasklet, map_exit=map_exit, outer_map_exit=outer_map_exit)
                candidates.append((StreamTransient, {}, pattern))
            else:
                if (
                    e.data.is_empty()
                    or e.data.wcr is None
                    or e.data.wcr_nonatomic
                    or (e.data.dst_subset is not None and e.data.dst_subset.num_elements() != 0 and e.data.dynamic)
                ):
                    continue
                identity = self._reduction_identity(sdfg, e.data)
                if identity is None:  # Cannot infer identity value
                    continue
                options = dict(identity=identity, array=e.data.data)
                candidates.append(
                    (AccumulateTransient, options, dict(map_exit=map_exit, outer_map_exit=outer_map_exit))
                )

        # Make transient only if there is one WCR/stream
        if len(candidates) == 1:
            xform, options, pattern = candidates[0]
            xform.apply_to(sdfg, options=options, **pattern)
