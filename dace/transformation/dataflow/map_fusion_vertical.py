# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import collections
import copy
import itertools
import warnings
from collections.abc import Collection, Iterable
from collections.abc import Set as AbstractSet
from typing import (
    Any,
)

from ordered_set import OrderedSet

import dace
from dace import data, properties, subsets, symbolic, transformation
from dace import graphlib as nx
from dace.sdfg import SDFG, SDFGState, dealias, graph, nodes, propagation
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.state import BreakBlock, ContinueBlock, ControlFlowRegion, LoopRegion, ReturnBlock, SymbolResolver
from dace.sdfg.type_inference import infer_expr_type
from dace.sdfg.utils import data_in_edges
from dace.transformation.dataflow import map_fusion_helper as mfhelper


def swept_range(sub: subsets.Range | None, ivar: str, lo, hi) -> subsets.Range | None:
    """Box ``sub`` covers as ``ivar`` runs over ``[lo, hi]`` with affine bounds, or ``None``."""
    if sub is None or lo is None or hi is None:
        return None
    itersym = symbolic.symbol(ivar)
    ranges = []
    for begin, end, step in sub.ndrange():
        if step != 1:
            return None
        bounds = []
        for bound, pick_low in ((begin, True), (end, False)):
            expr = symbolic.pystr_to_symbolic(str(bound))
            coeff = expr.diff(itersym)
            if coeff.free_symbols or expr.diff(itersym, 2) != 0:
                return None
            low, high = (lo, hi) if coeff >= 0 else (hi, lo)
            bounds.append(expr.subs(itersym, low if pick_low else high))
        ranges.append((bounds[0], bounds[1], 1))
    return subsets.Range(ranges)


def moving_params(map_: nodes.Map) -> list[str]:
    """The parameters of ``map_`` that take more than one value."""
    return [param for param, size in zip(map_.params, map_.range.size()) if size != 1]


@properties.make_properties
class MapFusionVertical(transformation.SingleStateTransformation):
    """Fuse vertically adjacent Maps: ``MapExit -> AccessNode -> MapEntry``.

    The first Map's exit and the second Map's entry become one Map. Their iteration
    spaces must match, each intermediate must be read and written pointwise without
    read/write conflicts, and only data unused downstream may be removed; shared
    intermediates are rebuilt after the fused Map. In-place updates stay on the
    second Map's output. By default ``strict_dataflow`` preserves shape-1 dimensions
    and refuses shared intermediates read further downstream; relaxed mode admits
    more guarded ordering and safely separated or pointwise in-place updates.
    ``only_inner_maps`` / ``only_toplevel_maps`` restrict scope depth, and the
    ``require_*`` flags constrain accepted intermediates. If a pipeline supplies
    ``FindSingleUseData``, shared-data decisions use that cache instead of a scan.

    :param only_inner_maps: Only match Maps nested inside another Map.
    :param only_toplevel_maps: Only match top-level Maps.
    :param strict_dataflow: Conservatively refuse unhandled shared intermediates.
    :param assume_always_shared: Treat every intermediate as shared.
    :param require_exclusive_intermediates: Require all intermediates to be removable.
    :param require_all_intermediates: Require every first-Map output to feed the second Map.
    :param consolidate_edges_only_if_not_extending: Only reuse edges that do not widen subsets.
    :param never_consolidate_edges: Always create fresh connectors.
    """

    first_map_exit = transformation.transformation.PatternNode(nodes.MapExit)
    array = transformation.transformation.PatternNode(nodes.AccessNode)
    second_map_entry = transformation.transformation.PatternNode(nodes.MapEntry)

    # Settings
    only_toplevel_maps = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Only perform fusing if the Maps are in the top level.",
    )
    only_inner_maps = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Only perform fusing if the Maps are inner Maps, i.e., does not have top level scope.",
    )

    strict_dataflow = properties.Property(
        dtype=bool,
        default=True,
        category="Applicability",
        desc="If `True` then the transformation will ensure a more stricter data flow.",
    )

    relaxed_dataflow = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If `True` both Maps may update one container in place, and an ordering edge may join them, "
        "whatever `strict_dataflow` says.",
    )
    assume_always_shared = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If `True` then all intermediates will be classified as shared.",
    )
    require_exclusive_intermediates = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If `True` then all intermediates need to be 'exclusive', i.e., they will be removed by the fusion.",
    )
    require_all_intermediates = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If `True` all outputs of the first Map must be intermediate, i.e., going into the second Map.",
    )
    allow_intermediates_with_symbolic_size = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If `True` then intermediates with symbolic sizes are allowed. Set to `False` to avoid dynamic memory allocations inside Maps.",
    )

    never_consolidate_edges = properties.Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="If `True`, always create a new connector, instead of reusing one that referring to the same data.",
    )
    consolidate_edges_only_if_not_extending = properties.Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="Only consolidate if this does not lead to an extension of the subset.",
    )

    #: Set by a driving pass (`FuseMaps`): propagate the connectors a fusion changed instead of the whole Map scope, see
    #:  `map_fusion_helper.propagate_connectors()`.
    changed_connectors_only: bool = False
    #: What the probes share while the SDFG is unchanged, replaced by the driving pass at every rewrite. `None` derives
    #:  it per probe.
    probe: mfhelper.FusionProbe | None = None

    def __init__(
        self,
        only_inner_maps: bool | None = None,
        only_toplevel_maps: bool | None = None,
        strict_dataflow: bool | None = None,
        relaxed_dataflow: bool | None = None,
        assume_always_shared: bool | None = None,
        require_exclusive_intermediates: bool | None = None,
        require_all_intermediates: bool | None = None,
        allow_intermediates_with_symbolic_size: bool | None = None,
        consolidate_edges_only_if_not_extending: bool | None = None,
        never_consolidate_edges: bool | None = None,
        **kwargs: Any,
    ) -> None:

        # Undocumented `apply_to()` cache; pipeline results take precedence in `is_shared_data()`.
        self._single_use_data: dict[dace.SDFG, set[str]] | None = kwargs.pop("_single_use_data", None)

        super().__init__(**kwargs)
        if only_toplevel_maps is not None:
            self.only_toplevel_maps = only_toplevel_maps
        if only_inner_maps is not None:
            self.only_inner_maps = only_inner_maps
        if strict_dataflow is not None:
            self.strict_dataflow = strict_dataflow
        if relaxed_dataflow is not None:
            self.relaxed_dataflow = relaxed_dataflow
        if assume_always_shared is not None:
            self.assume_always_shared = assume_always_shared
        if require_exclusive_intermediates is not None:
            self.require_exclusive_intermediates = require_exclusive_intermediates
        if require_all_intermediates is not None:
            self.require_all_intermediates = require_all_intermediates
        if allow_intermediates_with_symbolic_size is not None:
            self.allow_intermediates_with_symbolic_size = allow_intermediates_with_symbolic_size
        if never_consolidate_edges is not None:
            self.never_consolidate_edges = never_consolidate_edges
        if consolidate_edges_only_if_not_extending is not None:
            self.consolidate_edges_only_if_not_extending = consolidate_edges_only_if_not_extending

        if self.assume_always_shared and self.require_exclusive_intermediates:
            raise ValueError(
                "Specified `assume_always_shared` and `require_exclusive_intermediates` at the same time which is contradictory."
            )
        # Configuration errors belong to the constructor, not `can_be_applied()`.
        if self.only_inner_maps and self.only_toplevel_maps:
            raise ValueError(
                "Only one of `only_inner_maps` and `only_toplevel_maps` is allowed per MapFusionVertical instance."
            )

    @classmethod
    def expressions(cls) -> Any:
        return [dace.sdfg.utils.node_path_graph(cls.first_map_exit, cls.array, cls.second_map_entry)]

    @staticmethod
    def tiled_producer_subset(
        producer_edges: list[graph.MultiConnectorEdge[dace.Memlet]],
        facts: symbolic.Facts,
    ) -> subsets.Range | None:
        """The per-iteration footprint several producer edges write into one intermediate.

        The reduced intermediate must hold the bounding box of every producer's ``dst_subset``,
        and only a tile (no holes or overlap) can be represented by that box. Non-``Range``
        subsets and unequal total volumes are refused.

        :param producer_edges: Edges entering the MapExit connector, at least one.
        :param facts: Facts holding where the producers write.
        :returns: The tiled bounding box, or ``None``.
        """
        subset: subsets.Range | None = None
        volume = 0
        for edge in producer_edges:
            # Bounding-box sizing needs `Range`; a `SubsetUnion` has no box to tile.
            if not isinstance(edge.data.dst_subset, subsets.Range):
                return None
            subset = (
                edge.data.dst_subset
                if subset is None
                else subsets.bounding_box_union(subset, edge.data.dst_subset, facts)
            )
            volume += edge.data.dst_subset.num_elements()
        if subset is None:
            return None
        if len(producer_edges) > 1 and symbolic.equal(volume, subset.num_elements()) is not True:
            return None
        return subset

    @staticmethod
    def ordering_sources_of_intermediates(
        state: dace.SDFGState,
        first_map_exit: nodes.MapExit,
        intermediates: Iterable[graph.MultiConnectorEdge[dace.Memlet]],
    ) -> OrderedSet[nodes.Node]:
        """Sources of ordering-only edges keeping an intermediate before the second Map.

        Empty memlets are happens-before edges. Fusing turns the intermediate into an output
        of the fused Map, reversing that path, so ``apply()`` re-anchors these sources on the
        surviving entry. ``first_map_exit`` itself is ignored.

        :param state: State holding both Maps.
        :param first_map_exit: Exit of the producer Map.
        :param intermediates: Exclusive and shared intermediate edges.
        :returns: Ordering-edge sources in insertion order.
        """
        sources: OrderedSet[nodes.Node] = OrderedSet()
        for edge in intermediates:
            if not isinstance(edge.dst, nodes.AccessNode):
                continue
            for iedge in state.in_edges(edge.dst):
                if iedge.src is not first_map_exit and iedge.data is not None and iedge.data.is_empty():
                    sources.add(iedge.src)
        return sources

    def can_be_applied(
        self,
        graph: dace.SDFGState,
        expr_index: int,
        sdfg: dace.SDFG,
        permissive: bool = False,
    ) -> bool:
        """Safety net around :meth:`can_be_applied_impl`.

        Matching must refuse malformed or half-rewritten graphs without raising; structural
        probes can still hit cycle or missing-symbol errors. The caught refusal is warned so
        swallowed defects stay visible. ``apply()`` is intentionally unwrapped.
        """
        try:
            return self.can_be_applied_impl(graph, expr_index, sdfg, permissive)
        except (
            ValueError,
            RuntimeError,
            KeyError,
            StopIteration,
            TypeError,
            AttributeError,
            AssertionError,
        ) as exception:
            warnings.warn(
                f"MapFusionVertical.can_be_applied() refused a malformed match: {type(exception).__name__}: {exception}"
            )
            return False

    def can_be_applied_impl(
        self,
        graph: dace.SDFGState,
        expr_index: int,
        sdfg: dace.SDFG,
        permissive: bool = False,
    ) -> bool:
        """Whether the matched Maps are structurally fusible and dependency-free."""
        # Matched nodes cannot be accessed after this point.
        first_map_exit: nodes.MapExit = self.first_map_exit
        second_map_entry: nodes.MapEntry = self.second_map_entry
        if not isinstance(first_map_exit, nodes.MapExit) or not isinstance(second_map_entry, nodes.MapEntry):
            return False
        if not isinstance(self.array, nodes.AccessNode):
            return False

        # A prior rewrite in the same round may have removed matched nodes; refuse if scope lacks them.
        # Read the cached dict without copying it per probe.
        scope = graph._scope_dict_toparent_cached
        if scope is None:
            scope = graph.scope_dict()
        if first_map_exit not in scope or second_map_entry not in scope or self.array not in scope:
            return False
        first_map_entry: nodes.MapEntry = scope[first_map_exit]
        if not isinstance(first_map_entry, nodes.MapEntry):
            return False

        # Structural check first (cheap refusal); it returns the parameter-renaming map or None.
        param_repl = mfhelper.can_topologically_be_fused(
            first_map_entry=first_map_entry,
            second_map_entry=second_map_entry,
            graph=graph,
            sdfg=sdfg,
            only_inner_maps=self.only_inner_maps,
            only_toplevel_maps=self.only_toplevel_maps,
            scope=scope,
            # Distinguish axes over one range by how both Maps index the intermediate.
            preferred=mfhelper.intermediate_index_pairs(graph, first_map_exit, self.array, second_map_entry),
        )
        if param_repl is None:
            return False

        second_map_exit: nodes.MapExit | None = mfhelper.safe_exit_node(graph, second_map_entry)
        if second_map_exit is None:
            return False

        # Whole IN_x/OUT_x connector groups are moved; a missing connector edge would split the rewrite.
        if not all(
            mfhelper.scope_connectors_are_sound(graph, scope_node)
            for scope_node in (first_map_entry, first_map_exit, second_map_entry, second_map_exit)
        ):
            return False

        # Initialize {@src,dst}_subset before reading subsets.
        probe = mfhelper.FusionProbe() if self.probe is None else self.probe
        for map_entry, map_exit in [(first_map_entry, first_map_exit), (second_map_entry, second_map_exit)]:
            # Missing descriptors make initialization and later desc() calls unsafe.
            if not probe.scope_data_is_known(graph, sdfg, map_entry, map_exit):
                return False
            probe.initialize_boundary(graph, sdfg, map_entry, map_exit)

        # Dependencies inside the Map bodies; scope-boundary dependencies follow separately.
        if self.has_inner_read_write_dependency(
            first_map_entry=first_map_entry,
            second_map_entry=second_map_entry,
            state=graph,
            sdfg=sdfg,
            param_repl=param_repl,
            symbols=probe.symbols,
        ):
            return False

        # Data dependencies through the scope nodes; subsets share the first Map's facts.
        symbols = probe.symbols
        if self.has_read_write_dependency(
            first_map_entry=first_map_entry,
            second_map_entry=second_map_entry,
            param_repl=param_repl,
            state=graph,
            sdfg=sdfg,
            symbols=symbols,
        ):
            return False

        # Fusion runs at the second Map's position; an earlier read must not pass a later write.
        if mfhelper.read_overtaken_by_write(graph, first_map_entry, first_map_exit, second_map_entry, probe):
            return False

        # Require a non-empty intermediate partition.
        in_place = self.in_place_intermediates(
            graph,
            sdfg,
            first_map_entry,
            second_map_exit,
            {e.dst.data for e in graph.out_edges(first_map_exit) if isinstance(e.dst, nodes.AccessNode)},
            symbols.facts_at(graph, first_map_exit),
        )
        output_partition = self.partition_first_outputs(
            state=graph,
            sdfg=sdfg,
            first_map_exit=first_map_exit,
            second_map_entry=second_map_entry,
            param_repl=param_repl,
            probe=probe,
            in_place=in_place,
        )
        if output_partition is None:
            return False
        _, exclusive_outputs, shared_outputs = output_partition
        if not (exclusive_outputs or shared_outputs):
            return False

        # InOut intermediates are split in `apply()` so renaming leaves valid output-only connectors;
        # split only when every inner access is a pure read or pure write. In-place intermediates keep their name.
        intermediate_names = {
            e.dst.data for e in (exclusive_outputs | shared_outputs) if isinstance(e.dst, nodes.AccessNode)
        } - in_place
        if intermediate_names:
            for inner in mfhelper.scope_contents(graph, first_map_entry):
                if not isinstance(inner, nodes.NestedSDFG):
                    continue
                for name in self.inout_connectors_into(graph, inner, intermediate_names):
                    if not self._inout_split_is_safe(inner, name):
                        return False

        # Re-anchoring an intermediate's ordering edges on the fused entry (see `apply`) works only
        #  while the source is not itself downstream of the Map: the edge would close a cycle, which
        #  says the ordering and the fusion cannot both hold.
        for src in self.ordering_sources_of_intermediates(graph, first_map_exit, exclusive_outputs | shared_outputs):
            if probe.reaches(graph, first_map_entry, src):
                return False

        return True

    @staticmethod
    def inout_connectors_into(
        graph: dace.SDFGState, nsdfg: nodes.NestedSDFG, intermediate_names: set[str]
    ) -> list[str]:
        """InOut connectors of ``nsdfg`` whose output path reaches a container in ``intermediate_names``.
        Match by the path's sink container, not by connector name."""
        inout_conns = set(nsdfg.in_connectors) & set(nsdfg.out_connectors)
        found: set[str] = set()
        for edge in graph.out_edges(nsdfg):
            if edge.src_conn not in inout_conns:
                continue
            sink = graph.memlet_path(edge)[-1].dst
            if isinstance(sink, nodes.AccessNode) and sink.data in intermediate_names:
                found.add(edge.src_conn)
        return sorted(found)

    @staticmethod
    def _inout_split_is_safe(nsdfg: nodes.NestedSDFG, name: str) -> bool:
        """Whether every inner access is a pure read source or pure write sink and no read can
        run after a write; mixed access modes are refused."""
        inner_sdfg = nsdfg.sdfg
        if inner_sdfg is None:
            return False
        reading_states, writing_states = OrderedSet(), OrderedSet()
        for state in inner_sdfg.states():
            for n in state.nodes():
                if not isinstance(n, nodes.AccessNode) or n.data != name:
                    continue
                in_d, out_d = state.in_degree(n), state.out_degree(n)
                if not ((in_d == 0 and out_d > 0) or (in_d > 0 and out_d == 0)):
                    return False
                (writing_states if in_d else reading_states).add(state)
        if not writing_states:
            return True
        from dace.transformation.passes.analysis import StateReachability  # Avoid import loop

        # Splitting binds reads to the incoming value; a read reachable after a write (later state
        # or next loop trip) would see stale data.
        after = StateReachability().apply_pass(inner_sdfg, {})[inner_sdfg.cfg_id]
        return not any(read in after.get(write, ()) for write in writing_states for read in reading_states)

    @staticmethod
    def _split_inout_for_intermediate(
        graph: dace.SDFGState,
        sdfg: dace.SDFG,
        first_map_entry: nodes.MapEntry,
        intermediate_names: set[str],
    ) -> None:
        """Split an InOut connector writing an intermediate into input plus fresh read-side buffer.

        Inner read accesses and their outgoing memlets rename to a fresh array; the outer
        NestedSDFG drops the old connector, adds the fresh input connector and redirects its
        incoming edge. The original connector becomes output-only for standard renaming.
        """
        first_scope = graph.scope_subgraph(first_map_entry, include_entry=False, include_exit=False)
        for inner in list(first_scope.nodes()):
            if not isinstance(inner, nodes.NestedSDFG):
                continue
            for orig in MapFusionVertical.inout_connectors_into(graph, inner, intermediate_names):
                inner_sdfg = inner.sdfg
                if inner_sdfg is None or orig not in inner_sdfg.arrays:
                    continue
                # 1. Fresh inner array.
                new_name = f"__map_fusion_split_{orig}"
                while new_name in inner_sdfg.arrays:
                    new_name += "_"
                new_desc = copy.deepcopy(inner_sdfg.arrays[orig])
                inner_sdfg._arrays[new_name] = new_desc
                # 2. Rename inner read-side accesses + their out-edge memlets.
                for st in inner_sdfg.states():
                    for n in list(st.nodes()):
                        if not isinstance(n, nodes.AccessNode) or n.data != orig:
                            continue
                        if st.in_degree(n) > 0:
                            continue
                        n.data = new_name
                        # The whole memlet path, through the scopes below the access node too
                        for e in st.out_edges(n):
                            for tree_edge in st.memlet_tree(e):
                                if tree_edge.data.data == orig:
                                    tree_edge.data.data = new_name
                # 3. Replace the InOut input connector on the NestedSDFG node.
                in_type = inner.in_connectors.get(orig)
                inner.remove_in_connector(orig)
                inner.add_in_connector(new_name, in_type)
                # 4. Redirect the outer edge feeding the old input connector.
                for e in list(graph.in_edges(inner)):
                    if e.dst_conn == orig:
                        graph.add_edge(e.src, e.src_conn, inner, new_name, e.data)
                        graph.remove_edge(e)

    def apply(
        self,
        graph: dace.SDFGState | dace.SDFG,
        sdfg: dace.SDFG,
    ) -> None:
        # Matched nodes cannot be accessed after this point.
        first_map_exit: nodes.MapExit = self.first_map_exit
        second_map_entry: nodes.MapEntry = self.second_map_entry
        assert isinstance(first_map_exit, nodes.MapExit)
        assert isinstance(second_map_entry, nodes.MapEntry)
        assert isinstance(self.array, nodes.AccessNode)
        assert not (self.assume_always_shared and self.require_exclusive_intermediates)

        second_map_exit: nodes.MapExit = graph.exit_node(self.second_map_entry)
        first_map_entry: nodes.MapEntry = graph.entry_node(self.first_map_exit)
        # The pairing `can_be_applied()` judged, read off the graph it saw
        preferred = mfhelper.intermediate_index_pairs(graph, first_map_exit, self.array, second_map_entry)

        # Rewriting offsets subsets throughout the memlet trees; initialize scope boundaries first.
        for map_entry in (first_map_entry, second_map_entry):
            for edge in mfhelper.scope_edges(graph, map_entry, mfhelper.scope_contents(graph, map_entry)):
                edge.data.try_initialize(sdfg, graph, edge)

        # Snapshot the scope mapping before mutating the graph.
        scope_dict: dict = graph.scope_dict().copy()

        # Rename the second Map's parameters to the first Map's before partitioning.
        mfhelper.rename_map_parameters(
            first_map=first_map_exit.map,
            second_map=second_map_entry.map,
            second_map_entry=second_map_entry,
            state=graph,
            preferred=preferred,
        )

        # Parameters are already renamed, so partitioning needs no further remapping.
        probe = mfhelper.FusionProbe() if self.probe is None else self.probe
        facts = probe.symbols.facts_at(graph, first_map_exit)
        in_place = self.in_place_intermediates(
            graph,
            sdfg,
            first_map_entry,
            second_map_exit,
            {e.dst.data for e in graph.out_edges(first_map_exit) if isinstance(e.dst, nodes.AccessNode)},
            facts,
        )
        output_partition = self.partition_first_outputs(
            state=graph,
            sdfg=sdfg,
            first_map_exit=first_map_exit,
            second_map_entry=second_map_entry,
            param_repl=dict(),
            probe=probe,
            in_place=in_place,
        )
        assert output_partition is not None  # Make MyPy happy.
        pure_outputs, exclusive_outputs, shared_outputs = output_partition
        assert (not self.require_exclusive_intermediates) or (len(shared_outputs) == 0)

        # See `partition_first_outputs()`: moved behind the fused Map it would close a cycle
        ordered: set[str] = set()
        enclosing_entry = graph.entry_node(first_map_entry)
        second_writes = {e.data.data for e in graph.out_edges(second_map_exit) if not e.data.is_empty()}
        waiting = [e.dst for e in graph.out_edges(second_map_exit) if e.data.is_empty()]
        for edge in list(pure_outputs):
            into_second = [e for e in graph.out_edges(edge.dst) if e.dst is second_map_entry]
            if (
                edge.data.is_empty()
                and isinstance(edge.dst, nodes.AccessNode)
                and into_second
                and all(e.data.is_empty() for e in into_second)
                and edge.dst.data not in second_writes
            ):
                # The node itself stays after the fused Map: a source node would read the container's earlier value
                for ordering in into_second:
                    graph.remove_edge(ordering)
                graph.remove_edge(edge)
                pure_outputs.remove(edge)
                graph.add_nedge(second_map_exit, edge.dst, dace.Memlet())
            elif edge.data.is_empty() and into_second:
                # The node's other readers ran after the first Map: they stay after the fused one
                for reader in OrderedSet(e.dst for e in graph.out_edges(edge.dst)) - {second_map_entry}:
                    graph.add_nedge(second_map_exit, reader, dace.Memlet())
                graph.remove_edge(edge)
                pure_outputs.remove(edge)
                # A node the first Map alone ordered stays in the scope both Maps share.
                if enclosing_entry is not None and graph.in_degree(edge.dst) == 0:
                    graph.add_nedge(enclosing_entry, edge.dst, dace.Memlet())
            for ordering in graph.edges_between(edge.dst, second_map_entry) if not edge.data.is_empty() else ():
                graph.remove_edge(ordering)
                ordered.add(edge.dst.data)

        # Also before the rewiring: the reads of the first Map the second Map's writes must stay behind
        anti_dependences = mfhelper.anti_dependences(graph, first_map_entry, second_map_exit)

        # Capture ordering dependencies before rewiring removes their edges.
        ordering_sources = self.ordering_sources_of_intermediates(
            graph, first_map_exit, exclusive_outputs | shared_outputs
        )

        # Split InOut intermediates first so they survive standard renaming; in-place intermediates keep their name.
        intermediate_names = {
            e.dst.data for e in (exclusive_outputs | shared_outputs) if isinstance(e.dst, nodes.AccessNode)
        } - in_place
        if intermediate_names:
            self._split_inout_for_intermediate(graph, sdfg, first_map_entry, intermediate_names)

        # Rewire each partition separately.
        rebuilt: list[str] = []
        if len(exclusive_outputs) != 0:
            self.handle_intermediate_set(
                intermediate_outputs=exclusive_outputs,
                state=graph,
                sdfg=sdfg,
                first_map_exit=first_map_exit,
                second_map_entry=second_map_entry,
                second_map_exit=second_map_exit,
                is_exclusive_set=True,
                facts=facts,
                in_place=in_place,
            )
        if len(shared_outputs) != 0:
            self.handle_intermediate_set(
                intermediate_outputs=shared_outputs,
                state=graph,
                sdfg=sdfg,
                first_map_exit=first_map_exit,
                second_map_entry=second_map_entry,
                second_map_exit=second_map_exit,
                is_exclusive_set=False,
                facts=facts,
                in_place=in_place,
                rebuilt=rebuilt,
            )

        assert pure_outputs == set(graph.out_edges(first_map_exit))
        # Always relocate: empty IN-edges are ordering dependencies not covered by `pure_outputs`.
        mfhelper.relocate_nodes(
            from_node=first_map_exit,
            to_node=second_map_exit,
            state=graph,
            sdfg=sdfg,
            scope_dict=scope_dict,
            never_consolidate_edges=self.never_consolidate_edges,
            consolidate_edges_only_if_not_extending=self.consolidate_edges_only_if_not_extending,
        )

        # Move the second Map's independent inputs to the first Map before deleting its entry.
        reused = mfhelper.relocate_nodes(
            from_node=second_map_entry,
            to_node=first_map_entry,
            state=graph,
            sdfg=sdfg,
            scope_dict=scope_dict,
            never_consolidate_edges=self.never_consolidate_edges,
            consolidate_edges_only_if_not_extending=self.consolidate_edges_only_if_not_extending,
        )

        mfhelper.keep_class_line(second_map_entry, first_map_entry)
        for node_to_remove in [first_map_exit, second_map_entry]:
            assert graph.degree(node_to_remove) == 0
            graph.remove_node(node_to_remove)

        # Order-independent label: keep the lexicographically smaller Map label.
        first_map_label = first_map_exit.map.label
        second_map_label = second_map_entry.map.label
        if second_map_label < first_map_label:
            first_map_exit.map.label = second_map_label

        # Now turn the second output node into the output node of the first Map.
        second_map_exit.map = first_map_entry.map

        mfhelper.keep_anti_dependences(graph, anti_dependences)
        self.join_in_place_outputs(graph, second_map_exit, in_place | ordered)
        for node in OrderedSet(e.dst for e in shared_outputs if e.dst.data not in in_place):
            self.join_ordered_reads(graph, second_map_exit, node, waiting)
        # The fused body now accesses them through nodes of its own: the analysis no longer holds for them.
        self.forget_single_use(sdfg, in_place)

        # Re-anchor ordering edges removed before rewiring.
        already_ordered = OrderedSet(iedge.src for iedge in graph.in_edges(first_map_entry) if iedge.data.is_empty())
        for src in ordering_sources:
            if src not in already_ordered:
                graph.add_edge(src, None, first_map_entry, None, dace.Memlet())

        # Propagate only connectors reused by consolidation; otherwise propagate the whole scope.
        if self.changed_connectors_only:
            mfhelper.propagate_connectors(graph, first_map_entry, reused)
            mfhelper.propagate_connectors(graph, second_map_exit, rebuilt)
        elif not self.never_consolidate_edges:
            propagation.propagate_memlets_map_scope(sdfg, graph, first_map_entry)

    def partition_first_outputs(
        self,
        state: dace.SDFGState,
        sdfg: dace.SDFG,
        first_map_exit: nodes.MapExit,
        second_map_entry: nodes.MapEntry,
        param_repl: dict[str, str],
        probe: mfhelper.FusionProbe | None = None,
        in_place: AbstractSet[str] = frozenset(),
    ) -> (
        tuple[
            OrderedSet[graph.MultiConnectorEdge[dace.Memlet]],
            OrderedSet[graph.MultiConnectorEdge[dace.Memlet]],
            OrderedSet[graph.MultiConnectorEdge[dace.Memlet]],
        ]
        | None
    ):
        """Partition first-Map output edges into pure, exclusive, and shared intermediates.

        Pure outputs do not reach the second Map and move to its exit. Exclusive
        intermediates feed only the second Map and can be removed; shared intermediates
        are used elsewhere and are rebuilt after the fused Map. ``strict_dataflow``
        controls shape-1 dimensions and downstream-read checks. Returns ``None`` when no
        decomposition exists.

        :param state: State holding both Maps.
        :param sdfg: Enclosing SDFG.
        :param first_map_exit: First Map's exit node.
        :param second_map_entry: Second Map's entry node.
        :param param_repl: Renaming of the second Map's parameters to the first Map's.
        :param probe: Shared probe for unchanged-state facts, if any.
        :param in_place: Intermediate names kept in place by the fused Map.
        """
        pure_outputs: set[graph.MultiConnectorEdge[dace.Memlet]] = OrderedSet()
        exclusive_outputs: set[graph.MultiConnectorEdge[dace.Memlet]] = OrderedSet()
        shared_outputs: set[graph.MultiConnectorEdge[dace.Memlet]] = OrderedSet()

        processed_inter_nodes: OrderedSet[nodes.Node] = OrderedSet()

        # Producer and renamed consumer subsets use the first Map's parameters.
        probe = mfhelper.FusionProbe() if probe is None else probe
        facts = probe.symbols.facts_at(state, first_map_exit)

        for out_edge in state.out_edges(first_map_exit):
            intermediate_node: nodes.Node = out_edge.dst

            # Multiple exits to one node are classified independently, grouped later into one reduced intermediate.
            processed_inter_nodes.add(intermediate_node)

            # No path to the second Map: the output is pure.
            if not probe.reaches(state, intermediate_node, second_map_entry):
                if self.require_all_intermediates:
                    return None
                pure_outputs.add(out_edge)
                continue

            # Relaxed: a node only ordering the second Map, which does not touch the container in its body,
            # relays no data; the fused Map performs both accesses and `apply()` drops the ordering edges.
            if (
                self.relaxed_dataflow
                and not self.require_all_intermediates
                and isinstance(intermediate_node, nodes.AccessNode)
                and not out_edge.data.is_empty()
                and all(
                    e.dst is second_map_entry and e.data.is_empty()
                    for e in state.out_edges(intermediate_node)
                    if e.dst is second_map_entry or probe.reaches(state, e.dst, second_map_entry)
                )
                and not any(
                    isinstance(n, nodes.AccessNode) and n.data == intermediate_node.data
                    for n in mfhelper.scope_contents(state, second_map_entry)
                )
            ):
                pure_outputs.add(out_edge)
                continue

            # Only writers fed by `first_map_exit` may join; other writes would race the pieces.
            for intermediate_node_iedge in state.in_edges(intermediate_node):
                if intermediate_node_iedge is out_edge or intermediate_node_iedge.src is first_map_exit:
                    continue
                if probe.reaches(state, first_map_exit, intermediate_node_iedge.src):
                    return None

            # Empty Memlets only make sense as pure outputs (MapExit); otherwise reject.
            # Relaxed: ordering the first Map before the second's readers matches the fused order,
            # provided no other reader reaches the second Map and `apply()` can re-anchor the rest.
            if out_edge.data.is_empty():
                readers = [e.dst for e in state.out_edges(intermediate_node)]
                if (
                    self.relaxed_dataflow
                    and any(reader is second_map_entry for reader in readers)
                    and all(e.data.is_empty() for e in state.edges_between(first_map_exit, intermediate_node))
                    and not any(
                        reader is not second_map_entry and probe.reaches(state, reader, second_map_entry)
                        for reader in readers
                    )
                ):
                    pure_outputs.add(out_edge)
                    continue
                return None

            # AccessNode-only, because consumers are reused as intermediates.
            if not isinstance(intermediate_node, nodes.AccessNode):
                return None
            intermediate_desc: dace.data.Data = intermediate_node.desc(sdfg)
            if self.is_view(intermediate_desc, sdfg):
                return None
            # Reduction handles Scalar/Array only; reject Stream/Structure/View before apply().
            if not isinstance(intermediate_desc, (data.Scalar, data.Array)):
                return None

            # A data edge without a connector has no `IN_`/`OUT_` pair to follow into the scope.
            if out_edge.src_conn is None or not out_edge.src_conn.startswith("OUT_"):
                return None

            # Collect all exits to this intermediate and their producers; together they must tile
            # the reduced intermediate, and all consumers are checked against the whole group.
            producer_edges: list[graph.MultiConnectorEdge[dace.Memlet]] = [
                pedge
                for oedge in state.out_edges(first_map_exit)
                if oedge.dst is intermediate_node and oedge.src_conn is not None and oedge.src_conn.startswith("OUT_")
                for pedge in state.in_edges_by_connector(first_map_exit, "IN_" + oedge.src_conn[4:])
            ]
            if not producer_edges:
                return None
            # In-place intermediates are not reduced; non-tiling pieces are rebuilt one by one.
            reduced = intermediate_node.data not in in_place
            group_subset = self.tiled_producer_subset(producer_edges, facts)
            if group_subset is None and reduced:
                return None

            # Shape apply() will build from the whole group.
            if group_subset is not None:
                raw_inter_shape, reduced_inter_shape, squeezed_dims = self.compute_reduced_intermediate(
                    producer_subset=group_subset, inter_desc=intermediate_desc
                )

            # Refuse new symbolically sized intermediates unless explicitly allowed.
            if (
                reduced
                and isinstance(intermediate_desc, dace.data.Array)
                and not self.allow_intermediates_with_symbolic_size
            ):
                if not all(str(dim).isdigit() for dim in reduced_inter_shape):
                    return None

            # NestedSDFG producers and their exit edges, used by the shared-mode coverage check.
            nsdfg_producer_leaves: list[tuple[nodes.NestedSDFG, graph.MultiConnectorEdge[dace.Memlet]]] = []

            # Producer constraints: no views, no WCR/Split-off reductions, no dynamic memlets,
            # and reductions must have an admissible shape; collect written subsets for tiling.
            producer_subsets: list[subsets.Subset] = []
            for producer_edge in producer_edges:
                if producer_edge.data.is_empty():
                    continue
                if isinstance(producer_edge.src, nodes.AccessNode) and self.is_view(producer_edge.src, sdfg):
                    return None
                # Reductions and folds onto prior output are handled by fusion passes that own those shapes.
                from dace.transformation.passes.analysis import analysis  # Avoid import loop

                if analysis.resolved_at_leaf(producer_edge):
                    return None
                # Conditional producers are only safe when the consumer runs under the same guard.
                if writes_conditionally(state, producer_edge) and not self.guarded_alike(
                    state, producer_edge, second_map_entry
                ):
                    return None
                # Reduced sizing requires a Range subset.
                if not isinstance(producer_edge.data.dst_subset, subsets.Range):
                    return None

                raw_inter_shape, reduced_inter_shape, squeezed_dims = self.compute_reduced_intermediate(
                    producer_subset=producer_edge.data.dst_subset, inter_desc=intermediate_desc
                )

                # If the fused Map would create a new intermediate with symbolic size,
                #  dynamic memory allocation may be required. Prevent this unless the
                #  user explicitly opted in via `allow_intermediates_with_symbolic_size`.
                if (
                    reduced
                    and isinstance(intermediate_desc, dace.data.Array)
                    and not self.allow_intermediates_with_symbolic_size
                ):
                    if not all(str(dim).isdigit() for dim in reduced_inter_shape):
                        return None

                # Reducing changes strides not captured by dependency checks; validate NestedSDFG use.
                for final_producer_edge in state.memlet_tree(producer_edge).leaves():
                    if final_producer_edge.data.is_empty():
                        continue
                    # Write-tree leaves orient producer -> MapExit; `.src` is the writer.
                    final_producer = final_producer_edge.src
                    if isinstance(final_producer, nodes.NestedSDFG):
                        final_producer_edge.data.try_initialize(sdfg, state, final_producer_edge)
                        if reduced and not self._check_if_nested_sdfg_can_be_handled(
                            state=state,
                            sdfg=sdfg,
                            nsdfg=final_producer,
                            intermediate=intermediate_node,
                            reduced_intermediate_shape=reduced_inter_shape,
                            outer_edge=final_producer_edge,
                        ):
                            return None
                        if reduced and self._nsdfg_producer_carries_intermediate(
                            final_producer, final_producer_edge, intermediate_node, first_map_exit, sdfg
                        ):
                            return None
                        nsdfg_producer_leaves.append((final_producer, final_producer_edge))

                producer_subsets.append(producer_edge.data.dst_subset)

            # Check if the producer do not intersect
            if len(producer_subsets) == 1:
                pass
            elif len(producer_subsets) == 2:
                if producer_subsets[0].intersects(producer_subsets[1], facts) is not symbolic.Truth.FALSE:
                    return None
            else:
                for i, psbs1 in enumerate(producer_subsets):
                    for j, psbs2 in enumerate(producer_subsets):
                        if i < j and psbs1.intersects(psbs2, facts) is not symbolic.Truth.FALSE:
                            return None

            # Consumers are the edges leaving the intermediate into the second Map.
            found_second_map = False
            for intermediate_consumer_edge in state.out_edges(intermediate_node):
                # A path to the second Map elsewhere would form a cycle.
                if intermediate_consumer_edge.dst is not second_map_entry:
                    if probe.reaches(state, intermediate_consumer_edge.dst, second_map_entry):
                        return None
                    continue

                # Ordering edge: no connector, and the data edge beside it already sequences the Maps.
                if intermediate_consumer_edge.data.is_empty():
                    continue
                found_second_map = True

                # A dynamic Map range needs a connector a consumer subset can follow.
                if intermediate_consumer_edge.dst_conn is None or not intermediate_consumer_edge.dst_conn.startswith(
                    "IN_"
                ):
                    return None

                # Consumer subsets still use the second Map's parameters; dynamic memlets are allowed
                # here so data is considered present even if not read.
                has_found_a_consumer = False
                for inner_consumer_edge in state.out_edges_by_connector(
                    second_map_entry, "OUT_" + intermediate_consumer_edge.dst_conn[3:]
                ):
                    # An empty Memlet on a data connector is a shape the rewrite can not express.
                    if inner_consumer_edge.data.is_empty():
                        return None
                    consumer_subset = inner_consumer_edge.data.src_subset
                    # Consumer offset computation needs a Range subset.
                    if not isinstance(consumer_subset, subsets.Range):
                        return None

                    # Express consumer subsets in the first Map's parameters.
                    if param_repl:
                        consumer_subset = copy.deepcopy(consumer_subset)
                        symbolic.safe_replace(mapping=param_repl, replace_callback=consumer_subset.replace)

                    # Every consumed element must be covered by one producer iteration.
                    prospective_producers = [
                        producer_subset
                        for producer_subset in producer_subsets
                        if producer_subset.covers(consumer_subset, facts)
                    ]
                    # In place, uncovered elements stay valid when no other iteration writes them.
                    if len(prospective_producers) != 1 and not (
                        intermediate_node.data in in_place
                        and all(e.src is first_map_exit for e in state.in_edges(intermediate_node))
                        and self.other_iterations_miss(
                            first_map_exit.map, list(producer_subsets), [consumer_subset], facts
                        )
                    ):
                        return None

                    # Shrinking under a View or NestedSDFG requires adjusted strides and rank.
                    for final_consumer_edge in state.memlet_tree(inner_consumer_edge).leaves():
                        final_consumer = final_consumer_edge.dst
                        if isinstance(final_consumer, nodes.AccessNode) and self.is_view(final_consumer, sdfg):
                            return None
                        if reduced and isinstance(final_consumer, nodes.NestedSDFG):
                            if not self._check_if_nested_sdfg_can_be_handled(
                                state=state,
                                sdfg=sdfg,
                                nsdfg=final_consumer,
                                intermediate=intermediate_node,
                                reduced_intermediate_shape=reduced_inter_shape,
                                outer_edge=final_consumer_edge,
                            ):
                                return None

                    has_found_a_consumer = True

                # A dead IN_x has no consumer subset to reroute.
                if not has_found_a_consumer:
                    return None
            # Ordering edges alone do not feed the second Map.
            if not found_second_map:
                return None

            # Decide whether the intermediate is exclusive/removable or shared/rebuilt.
            if self.is_shared_data(data=intermediate_node, state=state, sdfg=sdfg):
                if self.require_exclusive_intermediates:
                    return None

                # Strict mode refuses shared intermediates read past the fused Map; relaxed mode
                # validates accesses per iteration instead.
                if self.strict_dataflow and reduced:
                    if self._is_data_accessed_downstream(
                        data=intermediate_node.data,
                        graph=state,
                        begin=intermediate_node,  # is ignored itself.
                        avoid=second_map_entry if self.relaxed_dataflow else None,
                    ):
                        return None

                # Rebuilding reuses the pre-exit memlet verbatim, so it must name the intermediate.
                if producer_edges[0].data.data != intermediate_node.data:
                    return None

                # Shared intermediates are privatized and written back. A NestedSDFG producer's
                # connector claim may be widened beyond what its body defines; copying back
                # undefined buffer elements would corrupt shared data, so require real coverage.
                for nsdfg_producer, producer_leaf_edge in nsdfg_producer_leaves:
                    if reduced and not self._nsdfg_producer_fully_defines_intermediate(
                        nsdfg=nsdfg_producer,
                        producer_leaf_edge=producer_leaf_edge,
                        intermediate_node=intermediate_node,
                        first_map_exit=first_map_exit,
                        sdfg=sdfg,
                    ):
                        return None

                shared_outputs.add(out_edge)
            else:
                # The intermediate can be removed, as it is not used anywhere else.
                exclusive_outputs.add(out_edge)

        assert set(processed_inter_nodes) == {e.dst for e in (pure_outputs | exclusive_outputs | shared_outputs)}
        return (pure_outputs, exclusive_outputs, shared_outputs)

    @staticmethod
    def _in_a_cycle(state: dace.SDFGState) -> bool:
        """Whether control flow in the SDFG of `state` can run `state` again, through a loop region or a back edge."""
        block = state
        while not isinstance(block, SDFG):
            region = block.parent_graph
            if isinstance(region, LoopRegion):
                return True
            if any(nx.has_path(region.nx, successor, block) for successor in region.successors(block)):
                return True
            block = region
        return False

    def _reduce_producer_tree(
        self,
        state: dace.SDFGState,
        new_pre_exit_edge: graph.MultiConnectorEdge[dace.Memlet],
        inter_name: str,
        inter_desc: data.Data,
        new_inter_name: str,
        new_inter_desc: data.Data,
        producer_offset: subsets.Range,
        squeezed_dims: list[int],
        is_scalar: bool,
    ) -> None:
        """Retarget one producer's memlet tree onto the reduced intermediate (offsets, squeezed dims, nested strides)."""
        for producer_tree in state.memlet_tree(new_pre_exit_edge).traverse_children(include_self=False):
            producer_edge = producer_tree.edge

            # Ignore empty edges
            if producer_edge.data.is_empty():
                continue

            # Preserve memlet direction: change `.data` only when it names the old intermediate.
            if producer_edge.data.data == inter_name:
                producer_edge.data.data = new_inter_name

            # Regardless of the intrinsic direction of the Memlet, the subset we care about
            #  is always `dst_subset`.
            if is_scalar:
                producer_edge.data.dst_subset = "0"
            elif producer_edge.data.dst_subset is not None:
                # Shift the write subset into the smaller intermediate.
                producer_edge.data.dst_subset.offset(producer_offset, negative=True)
                producer_edge.data.dst_subset.pop(squeezed_dims)

            # A nested SDFG below the MapExit addresses the old intermediate like the one at it: its
            #  accesses move to the reduced container's origin, not only its strides.
            if isinstance(producer_edge.src, nodes.NestedSDFG):
                self._updated_inner_strides_of_nested_sdfg(
                    nsdfg=producer_edge.src,
                    reduced_intermediate_desc=new_inter_desc,
                    inner_data=producer_edge.src_conn,
                    outer_edge=producer_edge,
                    old_intermediate_desc=inter_desc,
                    offset=producer_offset,
                    squeezed_dims=squeezed_dims,
                )

    def handle_intermediate_set(
        self,
        intermediate_outputs: OrderedSet[graph.MultiConnectorEdge[dace.Memlet]],
        state: dace.SDFGState,
        sdfg: SDFG,
        first_map_exit: nodes.MapExit,
        second_map_entry: nodes.MapEntry,
        second_map_exit: nodes.MapExit,
        is_exclusive_set: bool,
        facts: symbolic.Facts,
        in_place: AbstractSet[str] = frozenset(),
        rebuilt: list[str] | None = None,
    ) -> None:
        """Rewrite one intermediate group: remove exclusive nodes, rebuild shared ones after the second Map.
        Parameter renaming must already be complete; the state may be temporarily invalid during rewriting."""

        map_params = first_map_exit.map.params.copy()

        # Group by intermediate node so multiple exit pieces share one reduced intermediate.
        grouped: dict[nodes.AccessNode, list[graph.MultiConnectorEdge[dace.Memlet]]] = {}
        for out_edge in intermediate_outputs:
            grouped.setdefault(out_edge.dst, []).append(out_edge)

        # Now we will iterate over all intermediate nodes and process them.
        #  If not stated otherwise the comments assume that we run in exclusive mode.
        for inter_node, out_edges in grouped.items():
            # In shared mode recreate the intermediate after the second Map.
            out_edge = out_edges[0]
            inter_name = inter_node.data
            inter_desc = inter_node.desc(sdfg)

            # Size the new intermediate from the first Map's writes.
            pre_exit_edges = [
                e
                for oedge in out_edges
                for e in state.in_edges_by_connector(first_map_exit, "IN_" + oedge.src_conn[4:])
            ]
            is_in_place = inter_name in in_place
            producer_subset = self.tiled_producer_subset(pre_exit_edges, facts)
            if producer_subset is None and not is_in_place:
                raise NotImplementedError
            if is_in_place:
                new_inter_name, new_inter_desc, is_scalar = inter_name, inter_desc, False
                # An in-place intermediate already held in a node avoids a copy onto itself;
                # otherwise create a node so multiple pieces stay ordered.
                held = [
                    e.src for e in pre_exit_edges if isinstance(e.src, nodes.AccessNode) and e.src.data == inter_name
                ]
                if len(pre_exit_edges) == 1 and held:
                    new_inter_node = held[0]
                else:
                    new_inter_node = state.add_access(inter_name, copy.copy(inter_node.debuginfo))
            else:
                (new_inter_shape_raw, new_inter_shape, squeezed_dims) = self.compute_reduced_intermediate(
                    producer_subset=producer_subset,
                    inter_desc=inter_desc,
                )

                # Reduced intermediate stores one Map iteration; find_new_name handles collisions.
                new_inter_name: str = f"__map_fusion_{inter_name}"

                # Create scalar or array transient for the reduced intermediate.
                if len(new_inter_shape) == 0:
                    assert producer_subset.num_elements() == 1
                    is_scalar = True
                    new_inter_name, new_inter_desc = sdfg.add_scalar(
                        new_inter_name,
                        dtype=inter_desc.dtype,
                        transient=True,
                        find_new_name=True,
                    )

                else:
                    is_scalar = False
                    new_inter_name, new_inter_desc = sdfg.add_transient(
                        new_inter_name,
                        shape=new_inter_shape,
                        dtype=inter_desc.dtype,
                        find_new_name=True,
                    )
                # We reuse the old debug information.
                new_inter_node: nodes.AccessNode = state.add_access(new_inter_name, copy.copy(inter_node.debuginfo))
                new_inter_desc: data.Data = sdfg.arrays[new_inter_name]

                # Offset producers from the old write origin into the smaller intermediate.
                producer_offset = self.compute_offset_subset(
                    original_subset=producer_subset,
                    intermediate_desc=inter_desc,
                    map_params=map_params,
                    producer_offset=None,
                )

            # Each producer keeps its own piece of the reduced intermediate; with a single one
            #  that piece is the whole of it.
            for pre_exit_edge in pre_exit_edges:
                if is_in_place:
                    if pre_exit_edge.src in held:
                        # Already in the container: the node all pieces end in only has to come after it
                        if pre_exit_edge.src is not new_inter_node and not state.edges_between(
                            pre_exit_edge.src, new_inter_node
                        ):
                            state.add_nedge(pre_exit_edge.src, new_inter_node, dace.Memlet())
                    else:
                        state.add_edge(
                            pre_exit_edge.src,
                            pre_exit_edge.src_conn,
                            new_inter_node,
                            None,
                            copy.deepcopy(pre_exit_edge.data),
                        )
                    continue
                # Keep all memlet attributes and reverse orientation: update subsets only after insertion.
                assert pre_exit_edge.data.dst_subset is not None
                new_pre_exit_memlet_src_subset = copy.deepcopy(pre_exit_edge.data.src_subset)
                # From a node of the intermediate itself the memlet names the elements once, for both sides
                source = pre_exit_edge.src
                if new_pre_exit_memlet_src_subset is None and isinstance(source, nodes.AccessNode):
                    if source.data == inter_name:
                        new_pre_exit_memlet_src_subset = copy.deepcopy(pre_exit_edge.data.dst_subset)
                if len(pre_exit_edges) == 1:
                    new_pre_exit_memlet_dst_subset = subsets.Range.from_array(new_inter_desc)
                else:
                    new_pre_exit_memlet_dst_subset = copy.deepcopy(pre_exit_edge.data.dst_subset)
                    new_pre_exit_memlet_dst_subset.offset(producer_offset, negative=True)
                    new_pre_exit_memlet_dst_subset.pop(squeezed_dims)

                new_pre_exit_memlet = copy.deepcopy(pre_exit_edge.data)
                new_pre_exit_memlet.data = new_inter_name

                new_pre_exit_edge = state.add_edge(
                    pre_exit_edge.src,
                    pre_exit_edge.src_conn,
                    new_inter_node,
                    None,
                    new_pre_exit_memlet,
                )

                # We can update `{src, dst}_subset` only after we have inserted the
                #  edge, this is because the direction of the Memlet might change.
                new_pre_exit_edge.data.src_subset = new_pre_exit_memlet_src_subset
                new_pre_exit_edge.data.dst_subset = new_pre_exit_memlet_dst_subset

                # Modify the strides of the mapped data of the nested SDFG.
                if isinstance(new_pre_exit_edge.src, nodes.NestedSDFG):
                    self._updated_inner_strides_of_nested_sdfg(
                        nsdfg=new_pre_exit_edge.src,
                        reduced_intermediate_desc=new_inter_desc,
                        inner_data=new_pre_exit_edge.src_conn,
                        outer_edge=new_pre_exit_edge,
                        old_intermediate_desc=inter_desc,
                        offset=producer_offset,
                        squeezed_dims=squeezed_dims,
                    )

                self._reduce_producer_tree(
                    state=state,
                    new_pre_exit_edge=new_pre_exit_edge,
                    inter_name=inter_name,
                    inter_desc=inter_desc,
                    new_inter_name=new_inter_name,
                    new_inter_desc=new_inter_desc,
                    producer_offset=producer_offset,
                    squeezed_dims=squeezed_dims,
                    is_scalar=is_scalar,
                )

            # Reroute the second Map to consume the new intermediate instead of the old one.
            conn_names: OrderedSet[str] = OrderedSet()
            for inter_node_out_edge in list(state.out_edges(inter_node)):
                if inter_node_out_edge.dst == second_map_entry:
                    # Empty edge would become a self-loop when fused.
                    if inter_node_out_edge.data.is_empty():
                        state.remove_edge(inter_node_out_edge)
                        continue
                    assert inter_node_out_edge.dst_conn.startswith("IN_")
                    conn_names.add(inter_node_out_edge.dst_conn)
                else:
                    # Another consumer means the intermediate is shared, not exclusive.
                    assert not is_exclusive_set

            for in_conn_name in conn_names:
                out_conn_name = "OUT_" + in_conn_name[3:]

                for inner_edge in state.out_edges_by_connector(second_map_entry, out_conn_name):
                    if is_in_place:
                        state.remove_edge(inner_edge)
                        state.add_edge(
                            new_inter_node, None, inner_edge.dst, inner_edge.dst_conn, copy.deepcopy(inner_edge.data)
                        )
                        continue
                    # Offset consumer subsets by the same origin shift into the smaller intermediate.
                    assert inner_edge.data.src_subset is not None
                    consumer_offset = self.compute_offset_subset(
                        original_subset=inner_edge.data.src_subset,
                        intermediate_desc=inter_desc,
                        map_params=map_params,
                        producer_offset=producer_offset,
                    )

                    # Preserve memlet attributes and orientation; update data/subset only after insertion.
                    new_inner_memlet = copy.deepcopy(inner_edge.data)
                    if inner_edge.data.data == inter_name:
                        new_inner_memlet.data = new_inter_name

                    # Now we replace the edge from the SDFG.
                    state.remove_edge(inner_edge)
                    new_inner_edge = state.add_edge(
                        new_inter_node,
                        None,
                        inner_edge.dst,
                        inner_edge.dst_conn,
                        new_inner_memlet,
                    )

                    # Now modifying the Memlet, we do it after the insertion to make
                    #  sure that the Memlet was properly initialized.
                    if is_scalar:
                        new_inner_memlet.subset = "0"
                    elif new_inner_memlet.src_subset is not None:
                        new_inner_memlet.src_subset.offset(consumer_offset, negative=True)
                        new_inner_memlet.src_subset.pop(squeezed_dims)

                    # Modify the strides of the mapped data of the nested SDFG.
                    if isinstance(new_inner_edge.dst, nodes.NestedSDFG):
                        self._updated_inner_strides_of_nested_sdfg(
                            nsdfg=new_inner_edge.dst,
                            reduced_intermediate_desc=new_inter_desc,
                            inner_data=new_inner_edge.dst_conn,
                            outer_edge=new_inner_edge,
                            old_intermediate_desc=inter_desc,
                            offset=consumer_offset,
                            squeezed_dims=squeezed_dims,
                        )

                    # Now we have to make sure that all consumers are properly updated.
                    for consumer_tree in state.memlet_tree(new_inner_edge).traverse_children(include_self=False):
                        consumer_edge = consumer_tree.edge

                        # Ignore empty edges.
                        if consumer_edge.data.is_empty():
                            continue

                        # Only rename memlets referring to the old intermediate to preserve direction.
                        if consumer_edge.data.data == inter_name:
                            consumer_edge.data.data = new_inter_name

                        # Now we have to adapt the subsets.
                        if is_scalar:
                            consumer_edge.data.src_subset = "0"
                        elif consumer_edge.data.src_subset is not None:
                            consumer_edge.data.src_subset.offset(consumer_offset, negative=True)
                            consumer_edge.data.src_subset.pop(squeezed_dims)

                        # Modify the strides of the mapped data of the nested SDFG.
                        if isinstance(consumer_edge.dst, nodes.NestedSDFG):
                            self._updated_inner_strides_of_nested_sdfg(
                                nsdfg=consumer_edge.dst,
                                reduced_intermediate_desc=new_inter_desc,
                                inner_data=consumer_edge.dst_conn,
                                outer_edge=consumer_edge,
                                old_intermediate_desc=inter_desc,
                                offset=consumer_offset,
                                squeezed_dims=squeezed_dims,
                            )

                # Remove the old intermediate's connection to the second Map.
                for edge in list(state.in_edges_by_connector(second_map_entry, in_conn_name)):
                    assert edge.src == inter_node
                    state.remove_edge(edge)
                second_map_entry.remove_in_connector(in_conn_name)
                second_map_entry.remove_out_connector(out_conn_name)

            if is_exclusive_set and not is_in_place:
                # Exclusive: remove the now-unused old intermediate node and data descriptor.
                assert state.degree(inter_node) == len(out_edges)
                for oedge in out_edges:
                    state.remove_edge_and_connectors(oedge)
                state.remove_node(inter_node)

                for pre_exit_edge in pre_exit_edges:
                    state.remove_edge(pre_exit_edge)
                    first_map_exit.remove_in_connector(pre_exit_edge.dst_conn)
                for oedge in out_edges:
                    first_map_exit.remove_out_connector(oedge.src_conn)
                sdfg.remove_data(inter_name, validate=False)

            else:
                # Shared: rebuild the intermediate after the second Map, restoring the tiled box
                # (or each piece when fused in place).
                assert all(e.data.data == inter_name for e in pre_exit_edges)
                for pre_exit_edge in pre_exit_edges:
                    state.remove_edge(pre_exit_edge)
                    first_map_exit.remove_in_connector(pre_exit_edge.dst_conn)

                pieces = (
                    [producer_subset] if producer_subset is not None else [e.data.dst_subset for e in pre_exit_edges]
                )
                for piece in pieces:
                    final_pre_exit_memlet = copy.deepcopy(pre_exit_edges[0].data)
                    final_pre_exit_memlet.subset = copy.deepcopy(piece)
                    final_pre_exit_memlet.other_subset = (
                        copy.deepcopy(piece) if is_in_place else subsets.Range.from_array(new_inter_desc)
                    )

                    new_pre_exit_conn = second_map_exit.next_connector()
                    state.add_edge(
                        new_inter_node,
                        None,
                        second_map_exit,
                        "IN_" + new_pre_exit_conn,
                        final_pre_exit_memlet,
                    )
                    state.add_edge(
                        second_map_exit,
                        "OUT_" + new_pre_exit_conn,
                        inter_node,
                        out_edge.dst_conn,
                        copy.deepcopy(out_edge.data),
                    )
                    second_map_exit.add_in_connector("IN_" + new_pre_exit_conn)
                    second_map_exit.add_out_connector("OUT_" + new_pre_exit_conn)
                    if rebuilt is not None:
                        rebuilt.append(new_pre_exit_conn)

                for oedge in out_edges:
                    first_map_exit.remove_out_connector(oedge.src_conn)
                    state.remove_edge(oedge)

    def compute_reduced_intermediate(
        self,
        producer_subset: subsets.Range,
        inter_desc: dace.data.Data,
    ) -> tuple[tuple[dace.symbolic.SymbolicType, ...], tuple[dace.symbolic.SymbolicType, ...], list[int]]:
        """Return (raw shape, squeezed shape, squeezed dimension indices) for a reduced intermediate."""
        assert producer_subset is not None

        # Over-approximate shape first; keep shape-1 dimensions in strict mode.
        new_inter_shape_raw = symbolic.overapproximate(producer_subset.size())
        inter_shape = inter_desc.shape
        if not self.strict_dataflow:
            squeezed_dims: list[int] = []  # These are the dimensions we removed.
            new_inter_shape: list[dace.symbolic.SymbolicType] = []  # This is the final shape of the new intermediate.
            for dim, (proposed_dim_size, full_dim_size) in enumerate(zip(new_inter_shape_raw, inter_shape)):
                if full_dim_size == 1:  # Must be kept!
                    new_inter_shape.append(proposed_dim_size)
                elif proposed_dim_size == 1:  # This dimension was reduced, so we can remove it.
                    squeezed_dims.append(dim)
                else:
                    new_inter_shape.append(proposed_dim_size)
        else:
            squeezed_dims = []
            new_inter_shape = list(new_inter_shape_raw)

        return (tuple(new_inter_shape_raw), tuple(new_inter_shape), squeezed_dims)

    def compute_offset_subset(
        self,
        original_subset: subsets.Range,
        intermediate_desc: data.Data,
        map_params: list[str],
        producer_offset: subsets.Range | None,
    ) -> subsets.Range:
        """Offset that maps subsets from the original intermediate to the reduced one.

        With ``producer_offset=None`` this is the producer correction; with a prior producer
        offset it returns the consumer correction, accounting for over-approximated dimensions.
        """
        assert not isinstance(intermediate_desc, data.View)
        final_offset: subsets.Range = None
        if isinstance(intermediate_desc, data.Scalar):
            # If the intermediate was a scalar, then it will remain a scalar.
            #  Thus there is no correction that we must apply.
            return subsets.Range.from_string("0")

        elif isinstance(intermediate_desc, data.Array):
            basic_offsets = original_subset.min_element()
            offset_list = []
            for d in range(original_subset.dims()):
                d_range = subsets.Range([original_subset[d]])
                if d_range.free_symbols.intersection(map_params):
                    offset_list.append(d_range[0])
                else:
                    offset_list.append((basic_offsets[d], basic_offsets[d], 1))
            final_offset = subsets.Range(offset_list)

        else:
            raise TypeError(f"Does not know how to compute the subset offset for '{type(intermediate_desc).__name__}'.")

        if producer_offset is not None:
            # Combine producer and over-approximation shift so crops line up on both sides.
            final_offset.offset(
                final_offset.offset_new(
                    producer_offset,
                    negative=True,
                ),
                negative=True,
            )
        return final_offset

    def has_inner_read_write_dependency(
        self,
        first_map_entry: nodes.MapEntry,
        second_map_entry: nodes.MapEntry,
        state: dace.SDFGState,
        sdfg: SDFG,
        param_repl: dict[str, str] | None = None,
        symbols: SymbolResolver | None = None,
    ) -> bool:
        """Whether the Map bodies conflict: shared accessed data, non-transient accesses, or unsafe overlap.

        Views are resolved outside this check. Non-transient data common to both bodies is
        refused unless each access stays inside its own Map's boundary; transient common
        data is allowed only when iterations access disjoint elements.
        """
        first_map_body = mfhelper.scope_contents(state, first_map_entry)
        second_map_body = mfhelper.scope_contents(state, second_map_entry)

        # Views are handled by scope-boundary checks; compare body AccessNode containers.
        first_map_body_data, second_map_body_data = [
            {dnode.data for dnode in map_body if isinstance(dnode, nodes.AccessNode) and not self.is_view(dnode, sdfg)}
            for map_body in [first_map_body, second_map_body]
        ]

        facts = (SymbolResolver() if symbols is None else symbols).facts_at(state, state.exit_node(first_map_entry))
        # Global data touched only at its own Map boundary is checked by has_read_write_dependency().
        first_seen, second_seen = (
            OrderedSet(
                name
                for name in body_data
                if not sdfg.arrays[name].transient and self.accessed_within_boundary(name, entry, body, state, facts)
            )
            for entry, body, body_data in (
                (first_map_entry, first_map_body, first_map_body_data),
                (second_map_entry, second_map_body, second_map_body_data),
            )
        )

        # Common body data must be apart in every iteration when it may be shared.
        common = (first_map_body_data & second_map_body_data) - (first_seen & second_seen)
        if common:
            if param_repl is None:
                return True
            for name in common:
                accesses = [
                    access
                    for body, repl in ((first_map_body, None), (second_map_body, param_repl))
                    for access in self.body_accesses(name, body, state, repl)
                ]
                if any(a is None for a in accesses) or not self.apart_in_every_iteration(
                    first_map_entry.map, accesses, facts
                ):
                    return True

        # Non-transient data touched inside a body is forbidden.
        if any(
            not sdfg.arrays[data].transient
            for data in (first_map_body_data - first_seen) | (second_map_body_data - second_seen)
        ):
            return True

        return False

    @staticmethod
    def accessed_within_boundary(
        name: str, entry: nodes.MapEntry, body: list[nodes.Node], state: SDFGState, facts: symbolic.Facts
    ) -> bool:
        """Whether every access to ``name`` inside ``entry``'s body is written through to its exit, at a subset one
        edge into the exit writes in the same iteration; reads may also be ones an edge out of the entry reads."""
        exit_node = state.exit_node(entry)
        writes = [e.data.get_dst_subset(e, state) for e in state.in_edges(exit_node) if e.data.data == name]
        reads = [e.data.get_src_subset(e, state) for e in state.out_edges(entry) if e.data.data == name]
        if not writes or any(s is None for s in writes + reads):
            return False
        inner_reads, inner_writes = MapFusionVertical.body_accesses(name, body, state, None)
        if inner_reads is None or inner_writes is None:
            return False
        return all(any(w.covers(s, facts) for w in writes) for s in inner_writes) and all(
            any(b.covers(s, facts) for b in writes + reads) for s in inner_reads
        )

    @staticmethod
    def body_accesses(
        name: str, body: Iterable[nodes.Node], state: SDFGState, param_repl: dict[str, str] | None
    ) -> tuple[list[subsets.Subset] | None, list[subsets.Subset] | None]:
        """Subsets of ``name`` read then written by ``body`` with ``param_repl``; ``None`` if undescribable."""
        found: tuple[list[subsets.Subset], list[subsets.Subset]] = ([], [])
        for node in body:
            if not isinstance(node, nodes.AccessNode) or node.data != name:
                continue
            found[0].extend(e.data.get_src_subset(e, state) for e in state.out_edges(node) if not e.data.is_empty())
            found[1].extend(e.data.get_dst_subset(e, state) for e in state.in_edges(node) if not e.data.is_empty())
        if param_repl:
            found = copy.deepcopy(found)
            for subset in (s for side in found for s in side if s is not None):
                symbolic.safe_replace(param_repl, subset.replace)
        return tuple(None if any(s is None for s in side) else side for side in found)

    @staticmethod
    def written_disjointly(
        name: str,
        first_map_exit: nodes.MapExit,
        second_map_exit: nodes.MapExit,
        state: SDFGState,
        facts: symbolic.Facts,
    ) -> bool:
        """Whether everything ``first_map_exit`` writes to ``name`` provably misses everything ``second_map_exit`` writes."""
        sides = [
            [e for e in state.out_edges(exit_node) if e.data.data == name]
            for exit_node in (first_map_exit, second_map_exit)
        ]
        # Written through a View, the edges name the View: nothing here compares them.
        if not all(sides):
            return False
        first, second = ([e.data.dst_subset or e.data.subset for e in side] for side in sides)
        return all(
            a is not None and b is not None and subsets.intersects(a, b, facts) is symbolic.Truth.FALSE
            for a in first
            for b in second
        )

    def has_read_write_dependency(
        self,
        first_map_entry: nodes.MapEntry,
        second_map_entry: nodes.MapEntry,
        param_repl: dict[str, str],
        state: dace.SDFGState,
        sdfg: SDFG,
        symbols: SymbolResolver | None = None,
    ) -> bool:
        """Whether data dependencies through scope boundaries forbid fusing the two Maps.

        Refuses shared writes except provably disjoint or in-place pointwise accesses, View
        and WCR exchanges, and accesses to non-transient data that are not pointwise.
        """
        first_map_exit: nodes.MapExit | None = mfhelper.safe_exit_node(state, first_map_entry)
        second_map_exit: nodes.MapExit | None = mfhelper.safe_exit_node(state, second_map_entry)
        if first_map_exit is None or second_map_exit is None:
            return True
        # Every subset compared is written in the first Map's parameters
        facts = (SymbolResolver() if symbols is None else symbols).facts_at(state, first_map_exit)

        # Scope-boundary read/write access sets; views are resolved independently below.
        access_sets: list[dict[str, nodes.AccessNode]] = []
        # The container each access resolves to, Views followed, and the ones a scope node reaches more than once.
        resolved_sets: list[set[str]] = []
        repeated: list[set[str]] = []
        for scope_node in [first_map_entry, first_map_exit, second_map_entry, second_map_exit]:
            access_set = self.get_access_set(scope_node, state)
            access_sets.append({node.data: node for node in access_set})
            resolved_names: list[str] = []
            for node in access_set:
                tracked = self.track_view(node, state, sdfg) if self.is_view(node, sdfg) else node
                # A broken view chain hides what the access really touches.
                if tracked is None:
                    return True
                resolved_names.append(tracked.data)
            resolved_sets.append(set(resolved_names))
            repeated.append({name for name, count in collections.Counter(resolved_names).items() if count > 1})
        read_map_1, write_map_1, read_map_2, write_map_2 = access_sets
        # A read through the enclosing scope names no AccessNode, so nothing would route the first Map's value to it:
        #  fused, it runs in no order with the write
        if any(
            isinstance(e.src, nodes.EntryNode) and not e.data.is_empty() and e.data.data in resolved_sets[1]
            for e in state.in_edges(second_map_entry)
        ):
            return True
        # Multiple accesses to one container from a single scope node are unanalyzable here.
        written_twice = repeated[1] | repeated[3]
        reads = resolved_sets[0] | resolved_sets[2]
        if written_twice & reads or (repeated[0] | repeated[2]) & (resolved_sets[1] | resolved_sets[3]):
            return True
        real_read_map_1, real_write_map_1, real_read_map_2, real_write_map_2 = resolved_sets

        # Both Maps writing the same data is refused, except disjoint writes of unread data
        # or relaxed in-place updates whose other accesses miss each iteration.
        for name in real_write_map_1 & real_write_map_2:
            if (
                name not in real_read_map_1
                and name not in real_read_map_2
                and self.written_disjointly(name, first_map_exit, second_map_exit, state, facts)
            ):
                continue
            if (
                not self.relaxed_dataflow
                or name in written_twice
                or any(self.is_view(s[name], sdfg) for s in access_sets if name in s)
                or any(
                    e.data.data == name and e.data.wcr
                    for x in (first_map_exit, second_map_exit)
                    for e in state.out_edges(x)
                )
                # A write copied in at the exit happens after the fused body; only reads routed through the
                # second entry can see it, so refuse unless the second Map does not read this name.
                or (
                    name not in real_read_map_2
                    and any(
                        isinstance(e.src, nodes.AccessNode)
                        and e.src.data != name
                        and state.memlet_path(e)[-1].dst.data == name
                        for e in state.in_edges(first_map_exit)
                        if not e.data.is_empty()
                    )
                )
            ):
                return True
            accesses = self.map_accesses(name, access_sets, first_map_entry, second_map_entry, param_repl, state)
            touched = accesses and accesses[0] + accesses[1] + accesses[2] + accesses[3]
            if accesses is None or not self.other_iterations_miss(
                first_map_entry.map, accesses[1] + accesses[3], touched, facts
            ):
                return True

        # Data exchanged from first Map to second Map must pair AccessNodes one-to-one.
        exchange_names: set[str] = set(write_map_1.keys()).intersection(read_map_2.keys())
        exchange_nodes: set[nodes.AccessNode] = set(write_map_1.values()).intersection(read_map_2.values())

        # A read of the node ahead of the first Map's write exchanges nothing if that write misses it.
        apart = [n for n in exchange_names if self.relaxed_dataflow and write_map_1[n] is not read_map_2[n]]
        for name in apart:
            if self.is_view(write_map_1[name], sdfg) or self.is_view(read_map_2[name], sdfg):
                continue
            accesses = self.map_accesses(name, access_sets, first_map_entry, second_map_entry, param_repl, state)
            if accesses is not None and self.apart_in_every_iteration(first_map_entry.map, accesses, facts):
                exchange_names.remove(name)

        # Different AccessNodes for one exchanged name are treated as a race.
        if len(exchange_names) != len(exchange_nodes):
            return True
        assert all(exchange_node.data in exchange_names for exchange_node in exchange_nodes)

        if any(self.is_view(exchange_node, sdfg) for exchange_node in exchange_nodes):
            return True

        # Names read by the first Map and written by the second; data passes through the
        # fused intermediate, separating reads and writes.
        fused_inout_data_names: set[str] = set(read_map_1.keys()).intersection(write_map_2.keys())

        # Unresolved/View names can hide dependencies; exchanges may not also be outputs
        # outside relaxed in-place mode.
        if not (real_read_map_1 & real_write_map_2) <= fused_inout_data_names:
            return True

        if any(self.is_view(read_map_1[name], sdfg) for name in fused_inout_data_names):
            return True

        if not self.relaxed_dataflow and not fused_inout_data_names.isdisjoint(exchange_names):
            return True

        # First-Map reads and writes to an intermediate must be pointwise; otherwise check
        # whether the second Map's reads reach another iteration's write.
        read_write_map_1 = set(read_map_1.keys()).intersection(write_map_1.keys())
        datas_to_inspect = read_write_map_1.intersection(exchange_names)
        for data_to_inspect in datas_to_inspect:
            read_subsets = self.find_subsets(
                node=read_map_1[data_to_inspect],
                scope_node=first_map_entry,
                state=state,
                sdfg=sdfg,
                param_repl=None,
            )
            write_subsets = self.find_subsets(
                node=write_map_1[data_to_inspect],
                scope_node=first_map_exit,
                state=state,
                sdfg=sdfg,
                param_repl=None,
            )
            # Undescribable subsets leave pointwise safety unproven.
            if read_subsets is None or write_subsets is None:
                return True
            all_subsets: list[subsets.Subset] = read_subsets + write_subsets
            if not self.test_if_subsets_are_point_wise(all_subsets, facts, moving_params(first_map_entry.map)):
                # Pointwise failure is allowed only if in-place fusion separates iterations.
                second_reads = self.find_subsets(
                    node=read_map_2[data_to_inspect],
                    scope_node=second_map_entry,
                    state=state,
                    sdfg=sdfg,
                    param_repl=param_repl,
                )
                if second_reads is None or not self.other_iterations_miss(
                    first_map_entry.map, write_subsets, read_subsets + second_reads, facts
                ):
                    return True
            del all_subsets

        if len(fused_inout_data_names) == 0:
            return False

        # Input/output names must access the same locations per iteration (e.g. a += 1),
        # or no other iteration may write what the current reads.
        for inout_data_name in fused_inout_data_names:
            read_subsets = self.find_subsets(
                node=read_map_1[inout_data_name],
                scope_node=first_map_entry,
                state=state,
                sdfg=sdfg,
                param_repl=None,
            )
            # Writes come from the second MapExit and need parameter renaming.
            write_subsets = self.find_subsets(
                node=write_map_2[inout_data_name],
                scope_node=second_map_exit,
                state=state,
                sdfg=sdfg,
                param_repl=param_repl,
            )
            if read_subsets is None or write_subsets is None:
                return True
            all_subsets = read_subsets + write_subsets
            # Require pointwise subsets or that no other iteration writes the same elements.
            if not self.test_if_subsets_are_point_wise(
                all_subsets, facts, moving_params(first_map_entry.map)
            ) and not self.other_iterations_miss(first_map_entry.map, write_subsets, read_subsets, facts):
                return True
            del all_subsets

        # No read write dependency was found.
        return False

    @staticmethod
    def join_ordered_reads(
        state: SDFGState, map_exit: nodes.MapExit, rebuilt: nodes.AccessNode, waiting: list[nodes.Node]
    ) -> None:
        """Move the reads of ``rebuilt``'s data that only waited for the second Map (``waiting``) onto ``rebuilt``: the
        fused Map writes it, so the dataflow orders them, and the next fusion sees one container through one node."""
        for node in waiting:
            if (
                isinstance(node, nodes.AccessNode)
                and node.data == rebuilt.data
                and all(e.src is map_exit and e.data.is_empty() for e in state.in_edges(node))
            ):
                for edge in state.out_edges(node):
                    state.add_edge(rebuilt, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
                state.detach_node(node)

    @staticmethod
    def join_in_place_outputs(state: SDFGState, map_exit: nodes.MapExit, names: AbstractSet[str]) -> None:
        """Give an intermediate fused in place one output node: the node rebuilt behind the fused Map and that of the
        second Map's write, which would make the next fusion see one container through two nodes."""
        seen: dict[str, nodes.AccessNode] = {}
        for edge in list(state.out_edges(map_exit)):
            other = edge.dst
            if not isinstance(other, nodes.AccessNode) or other.data not in names:
                continue
            keep = seen.setdefault(other.data, other)
            if keep is other or other not in state.nodes():
                continue
            if mfhelper.is_node_reachable_from(state, keep, other) or mfhelper.is_node_reachable_from(
                state, other, keep
            ):
                continue
            for in_edge in state.in_edges(other):
                state.add_edge(in_edge.src, in_edge.src_conn, keep, in_edge.dst_conn, in_edge.data)
            for out_edge in state.out_edges(other):
                state.add_edge(keep, out_edge.src_conn, out_edge.dst, out_edge.dst_conn, out_edge.data)
            state.remove_node(other)
            # The rebuilt write of what the second Map overwrites anyway copies an element onto itself
            into_exit = [e for e in state.in_edges(map_exit) if e.data.data == other.data]
            written = [e.data.subset for e in into_exit if not isinstance(e.src, nodes.AccessNode)]
            for inner in into_exit:
                if (
                    isinstance(inner.src, nodes.AccessNode)
                    and inner.src.data == other.data
                    and inner.data.subset in written
                ):
                    for outer in state.out_edges_by_connector(map_exit, "OUT_" + inner.dst_conn[3:]):
                        state.remove_edge(outer)
                    map_exit.remove_out_connector("OUT_" + inner.dst_conn[3:])
                    state.remove_edge(inner)
                    map_exit.remove_in_connector(inner.dst_conn)

    def map_accesses(
        self,
        name: str,
        access_sets: list[dict[str, nodes.AccessNode]],
        first_map_entry: nodes.MapEntry,
        second_map_entry: nodes.MapEntry,
        param_repl: dict[str, str],
        state: SDFGState,
    ) -> list[list[subsets.Subset]] | None:
        """What the first Map reads and writes of ``name``, then the second, all in the first Map's parameters; None
        for an access no subset describes."""
        sdfg = state.sdfg
        scopes = (
            first_map_entry,
            state.exit_node(first_map_entry),
            second_map_entry,
            state.exit_node(second_map_entry),
        )
        accesses: list[list[subsets.Subset]] = []
        for index, (scope_node, access_set) in enumerate(zip(scopes, access_sets)):
            found: list[subsets.Subset] | None = []
            if name in access_set:
                repl = param_repl if index >= 2 else None
                found = self.find_subsets(access_set[name], scope_node, state, sdfg, repl)
            if found is None:
                return None
            accesses.append(found)
        return accesses

    def apart_in_every_iteration(
        self, first_map: nodes.Map, accesses: list[list[subsets.Subset]], facts: symbolic.Facts
    ) -> bool:
        """Whether, of the ``accesses`` of :meth:`map_accesses`, the writes of one Map miss all the other Map touches,
        in this iteration and the others."""
        reads_1, writes_1, reads_2, writes_2 = accesses
        for writes, touched in ((writes_1, reads_2 + writes_2), (writes_2, reads_1 + writes_1)):
            if not self.other_iterations_miss(first_map, writes, touched, facts):
                return False
            if any(a.intersects(b, facts) is not symbolic.Truth.FALSE for a in writes for b in touched):
                return False
        return True

    @staticmethod
    def other_iterations_miss(
        first_map: nodes.Map, writes: list[subsets.Subset], reads: list[subsets.Subset], facts: symbolic.Facts
    ) -> bool:
        """Whether ``writes``, swept over every iteration of ``first_map`` other than the current one, intersect none
        of ``reads`` of the current one. An iteration is another one if some parameter differs: that parameter is swept
        below and above its current value, the others over their whole range."""
        if any(not isinstance(subset, subsets.Range) for subset in writes + reads):
            return False
        params = [(param, begin, end) for param, (begin, end, step) in zip(first_map.params, first_map.range)]
        if any(step != 1 for _, _, step in first_map.range):
            return False
        # The sweep of one parameter below cannot see another's bound that names it
        if first_map.range.free_symbols & set(first_map.params):
            return False

        # The text of each single-index dimension, printed once for all the pairs below
        texts = {id(s): [str(b) if b == e else None for b, e, _ in s.ranges] for s in writes + reads}

        def indexed_by(write: subsets.Range, read: subsets.Range, param: str) -> bool:
            # One index both name, one to one in ``param`` alone: the cheap answer for all but offset accesses
            for (begin, _, _), text, read_text in zip(write.ranges, texts[id(write)], texts[id(read)]):
                if text is not None and text == read_text:
                    names = {symbol.name: symbol for symbol in begin.free_symbols}
                    if param in names and names.keys().isdisjoint(set(first_map.params) - {param}):
                        return abs(begin.diff(names[param])) == 1
            return False

        for param, begin, end in params:
            here = symbolic.symbol(param)
            for write in writes:
                left = [read for read in reads if not indexed_by(write, read, param)]
                if not left:
                    continue
                for lo, hi in ((begin, here - 1), (here + 1, end)):
                    swept = swept_range(write, param, lo, hi)
                    for other, other_begin, other_end in params:
                        if other != param:
                            swept = swept_range(swept, other, other_begin, other_end)
                    if swept is None:
                        return False
                    if any(swept.intersects(read, facts) is not symbolic.Truth.FALSE for read in left):
                        return False
        return True

    def in_place_intermediates(
        self,
        state: SDFGState,
        sdfg: SDFG,
        first_map_entry: nodes.MapEntry,
        second_map_exit: nodes.MapExit,
        names: set[str],
        facts: symbolic.Facts,
    ) -> set[str]:
        """The intermediates of ``names`` the first Map reads and writes other than point-wise, or the second Map writes
        as well (a buffer's write-back would undo that write), or writes conditionally (what it skips keeps its value,
        which a buffer would not hold): they are fused in place, see ``has_read_write_dependency()``."""
        first_map_exit = state.exit_node(first_map_entry)
        reads = {node.data: node for node in self.get_access_set(first_map_entry, state)}
        writes = {node.data: node for node in self.get_access_set(first_map_exit, state)}
        # A write may leave through enclosing scope exits before it reaches its access node
        written = (state.memlet_path(e)[-1].dst for e in state.out_edges(second_map_exit) if not e.data.is_empty())
        in_place = {node.data for node in written if isinstance(node, nodes.AccessNode)} & names
        for name in names & reads.keys() & writes.keys():
            accessed = [
                self.find_subsets(node=node, scope_node=scope_node, state=state, sdfg=sdfg, param_repl=None)
                for node, scope_node in ((reads[name], first_map_entry), (writes[name], first_map_exit))
            ]
            if None in accessed or not self.test_if_subsets_are_point_wise(
                accessed[0] + accessed[1], facts, moving_params(first_map_entry.map)
            ):
                in_place.add(name)
        for edge in state.out_edges(first_map_exit):
            if edge.src_conn is None or not isinstance(edge.dst, nodes.AccessNode) or edge.dst.data in in_place:
                continue
            producers = list(state.in_edges_by_connector(first_map_exit, "IN_" + edge.src_conn[4:]))
            # If this Map is the only writer and nothing else keeps the element alive, reading a skipped one is undefined
            if any(p.data.dynamic for p in producers) and (
                self.is_shared_data(edge.dst, state, sdfg)
                or not edge.dst.desc(sdfg).lifetime.is_automatic
                or self._in_a_cycle(state)
            ):
                in_place.add(edge.dst.data)
        return in_place

    def test_if_subsets_are_point_wise(
        self, subsets_to_check: list[subsets.Subset], facts: symbolic.Facts, params: Collection[str]
    ) -> bool:
        """Whether all subsets describe the same access, which follows every one of ``params``, and at least two
        subsets are present. ``params`` are the parameters of more than one value (:func:`moving_params`)."""
        # Fewer than two subsets means not both sides were observed; pointwise safety is unproven.
        if len(subsets_to_check) < 2:
            return False

        # Symmetric cover: compare every subset against the first.
        master_subset = subsets_to_check[0]
        for ssidx in range(1, len(subsets_to_check)):
            subset = subsets_to_check[ssidx]
            if not master_subset.covers(subset, facts):
                return False
            if not subset.covers(master_subset, facts):
                return False

        # An element no parameter of a repeating axis moves is met by every iteration along that axis
        if isinstance(master_subset, subsets.Range):
            followed = {str(symbol) for symbol in master_subset.free_symbols}
            if not set(params) <= followed:
                return False

        return True

    def forget_single_use(self, sdfg: SDFG, names: AbstractSet[str]) -> None:
        """Stop the cached `FindSingleUseData` result from calling ``names`` single use."""
        # Function-local import, see `is_shared_data()`.
        from dace.transformation.passes.analysis import FindSingleUseData

        cached = (self._pipeline_results or {}).get(FindSingleUseData.__name__)
        for single_use in (cached, self._single_use_data):
            if single_use is not None and sdfg in single_use:
                single_use[sdfg] -= set(names)

    def is_shared_data(
        self,
        data: nodes.AccessNode,
        state: dace.SDFGState,
        sdfg: dace.SDFG,
    ) -> bool:
        """Whether ``data`` is shared (used elsewhere and thus must survive fusion).

        Order: ``assume_always_shared``; non-transient data; multiple source/destination
        nodes in this state; then a covering ``FindSingleUseData`` cache, else a full scan.
        The degree check precedes the cache because the analysis ignores within-state reuse.
        """
        if self.assume_always_shared:
            return True

        if not data.desc(sdfg).transient:
            return True

        # Multiple source or destination nodes in this state mean shared data; check before cache.
        unique_sources = {iedge.src for iedge in state.in_edges(data)}
        if len(unique_sources) > 1:
            return True
        unique_destinations = {oedge.dst for oedge in state.out_edges(data)}
        if len(unique_destinations) > 1:
            return True

        # Pipeline results are installed before can_be_applied(); _single_use_data is for apply_to().
        # Local import avoids the transformation package import cycle.
        from dace.transformation.passes.analysis import FindSingleUseData

        single_use_data_key = FindSingleUseData.__name__
        single_use_data = None
        if self._pipeline_results is not None and single_use_data_key in self._pipeline_results:
            single_use_data = self._pipeline_results[single_use_data_key]
        elif self._single_use_data is not None:
            single_use_data = self._single_use_data

        if single_use_data is not None and sdfg in single_use_data:
            return data.data not in single_use_data[sdfg]

        # A cache built before this SDFG exists misses it; scan instead of asserting.
        return self._scan_sdfg_if_data_is_shared(data=data, state=state, sdfg=sdfg)

    def _scan_sdfg_if_data_is_shared(
        self,
        data: nodes.AccessNode,
        state: dace.SDFGState,
        sdfg: dace.SDFG,
    ) -> bool:
        """Scan ``sdfg`` for another reference to ``data`` beyond this access node and state."""
        # Caller guarantees these invariants before scanning.
        assert data.desc(sdfg).transient
        assert len({iedge.src for iedge in state.in_edges(data)}) <= 1
        assert len({oedge.dst for oedge in state.out_edges(data)}) <= 1

        data_name: str = data.data
        for state in sdfg.states():
            for dnode in state.data_nodes():
                if dnode.data == data_name:
                    if dnode is not data:
                        return True

        # Interstate edges and control-flow conditions also reference data.
        for edge in sdfg.edges():
            if data_name in edge.data.free_symbols:
                return True

        for cfr in sdfg.all_control_flow_regions():
            if data_name in cfr.used_symbols(all_symbols=True, with_contents=False):
                return True

        return False

    def _is_data_accessed_downstream(
        self,
        data: str,
        graph: dace.SDFGState,
        begin: nodes.Node,
        avoid: nodes.Node | None = None,
    ) -> bool:
        """Whether an AccessNode for ``data`` is reachable downstream of ``begin`` (excluding ``begin``). With ``avoid``,
        one only counts if it is written and every path to it passes ``avoid``."""

        def reached(skip: nodes.Node | None, first_only: bool) -> list[nodes.AccessNode]:
            # Track visited nodes to avoid exponential blowup from visiting
            # the same node multiple times via different paths in the DAG.
            to_visit: list[nodes.Node] = [edge.dst for edge in graph.out_edges(begin)]
            visited: set[nodes.Node] = set()
            found: list[nodes.AccessNode] = []
            while len(to_visit) > 0:
                node = to_visit.pop()
                if node in visited or node is skip:
                    continue
                visited.add(node)
                if isinstance(node, nodes.AccessNode) and node.data == data:
                    if first_only:
                        return [node]
                    found.append(node)
                to_visit.extend(edge.dst for edge in graph.out_edges(node))
            return found

        if avoid is None:
            return bool(reached(None, first_only=True))
        around = {id(node) for node in reached(avoid, first_only=False)}
        return any(id(node) not in around and data_in_edges(graph, node) for node in reached(None, first_only=False))

    def get_access_set(
        self,
        scope_node: nodes.MapEntry | nodes.MapExit,
        state: SDFGState,
    ) -> OrderedSet[nodes.AccessNode]:
        """AccessNodes connected to ``scope_node`` through non-empty data edges (views included), in edge order: a
        caller keeps the last node of each container."""
        if isinstance(scope_node, nodes.MapEntry):
            get_edges = lambda node: state.in_edges(node)  # noqa: E731 [lambda-assignment]
            other_node = lambda e: e.src  # noqa: E731 [lambda-assignment]
        else:
            get_edges = lambda node: state.out_edges(node)  # noqa: E731 [lambda-assignment]
            other_node = lambda e: e.dst  # noqa: E731 [lambda-assignment]
        # Ordering edges are not data accesses and would otherwise report undescribable subsets.
        return OrderedSet(
            node
            for node, edge in ((other_node(e), e) for e in get_edges(scope_node))
            if isinstance(node, nodes.AccessNode) and not edge.data.is_empty()
        )

    def find_subsets(
        self,
        node: nodes.AccessNode,
        scope_node: nodes.MapExit | nodes.MapEntry,
        state: dace.SDFGState,
        sdfg: SDFG,
        param_repl: dict[str, str] | None,
    ) -> list[subsets.Subset] | None:
        """Subsets accessing ``node`` through ``scope_node``; empty if only ordering/dynamic
        edges reach it, or ``None`` if an access has no describable subset."""
        # Only connector-bound edges describe data; ordering and dynamic-range edges carry no subset.
        if isinstance(scope_node, nodes.MapEntry):
            outer_edges_to_inspect = [
                e
                for e in state.in_edges(scope_node)
                if e.src == node and e.dst_conn is not None and e.dst_conn.startswith("IN_")
            ]
            get_subset = lambda e: e.data.src_subset  # noqa: E731 [lambda-assignment]
            get_inner_edges = (  # noqa: E731 [lambda-assignment]
                lambda e: state.out_edges_by_connector(scope_node, "OUT_" + e.dst_conn[3:])
            )
        else:
            outer_edges_to_inspect = [
                e
                for e in state.out_edges(scope_node)
                if e.dst == node and e.src_conn is not None and e.src_conn.startswith("OUT_")
            ]
            get_subset = lambda e: e.data.dst_subset  # noqa: E731 [lambda-assignment]
            get_inner_edges = (  # noqa: E731 [lambda-assignment]
                lambda e: state.in_edges_by_connector(scope_node, "IN_" + e.src_conn[4:])
            )

        found_subsets: list[subsets.Subset] = []
        for edge in outer_edges_to_inspect:
            found_subsets.extend(get_subset(e) for e in get_inner_edges(edge))
        # A blanked Memlet on a real connector describes an access with no subset. Dropping it
        #  would hide that access, so report "unanalyzable" instead.
        if any(subset is None for subset in found_subsets):
            return None

        if param_repl:
            found_subsets = copy.deepcopy(found_subsets)
            for subset in found_subsets:
                # Replace happens in place
                symbolic.safe_replace(param_repl, subset.replace)

        return found_subsets

    def is_view(
        self,
        node: nodes.AccessNode | data.Data,
        sdfg: SDFG,
    ) -> bool:
        """Tests if `node` points to a view or not."""
        node_desc: data.Data = node if isinstance(node, data.Data) else node.desc(sdfg)
        return isinstance(node_desc, data.View)

    def track_view(
        self,
        view: nodes.AccessNode,
        state: dace.SDFGState,
        sdfg: SDFG,
    ) -> nodes.AccessNode | None:
        """Resolve a View to its defining AccessNode, returning non-views unchanged; ``None`` if broken."""
        if not self.is_view(view, sdfg):
            return view

        defining_node = mfhelper.resolve_view_source(state, view)
        if not isinstance(defining_node, nodes.AccessNode):
            return None
        assert not self.is_view(defining_node, sdfg)
        return defining_node

    def _check_if_nested_sdfg_can_be_handled(
        self,
        state: dace.SDFGState,
        sdfg: dace.SDFG,
        nsdfg: nodes.NestedSDFG,
        intermediate: nodes.AccessNode,
        reduced_intermediate_shape: tuple[int, ...],
        outer_edge: graph.MultiConnectorEdge[dace.Memlet],
    ) -> bool:
        """Whether a reduced intermediate can be passed through ``nsdfg`` and its List/View accesses adjusted."""
        is_incomming_edge = outer_edge.dst is nsdfg
        assert (is_incomming_edge) or (outer_edge.src is nsdfg)

        inner_sdfg = nsdfg.sdfg
        inner_data = outer_edge.dst_conn if is_incomming_edge else outer_edge.src_conn
        # A connector with no matching inner array is a shape we can not reason about.
        if inner_sdfg is None or inner_data not in inner_sdfg.arrays:
            return False
        inner_desc = inner_sdfg.arrays[inner_data]

        # Connectors carry the inner name; write-side InOut connectors are split before renaming.
        if is_incomming_edge and inner_data in nsdfg.out_connectors:
            return False

        if not isinstance(inner_desc, (data.Array, data.Scalar)):
            return False

        # Scalars and (1,) arrays need no stride remapping.
        if isinstance(inner_desc, data.Scalar):
            return True
        if len(inner_desc.shape) == 1 and inner_desc.shape[0] == 1:
            return True

        if inner_desc.is_equivalent(intermediate.desc(sdfg)):
            # Views must have a rank compatible with the reduced intermediate (or be singleton).
            allowed_view_ranks = {len(reduced_intermediate_shape), sum(1 for s in reduced_intermediate_shape if s != 1)}
            for inner_state in inner_sdfg.states():
                for inner_node in inner_state.data_nodes():
                    if inner_node.data != inner_data:
                        continue
                    for other_node in itertools.chain(
                        inner_state.predecessors(inner_node), inner_state.successors(inner_node)
                    ):
                        if not isinstance(other_node, nodes.AccessNode):
                            continue
                        view_desc = other_node.desc(inner_sdfg)
                        if (
                            isinstance(view_desc, data.View)
                            and len(view_desc.shape) not in allowed_view_ranks
                            and not all(s == 1 for s in view_desc.shape)
                        ):
                            return False
            return True

        # No deeper nested-SDFG passing; inner data and views must be used in the outer's direction.
        for inner_state in inner_sdfg.states():
            for inner_node in inner_state.nodes():
                if isinstance(inner_node, nodes.AccessNode) and inner_node.data == inner_data:
                    if is_incomming_edge and inner_state.in_degree(inner_node) != 0:
                        return False
                    elif (not is_incomming_edge) and inner_state.out_degree(inner_node) != 0:
                        return False

                    edges_to_inspect = itertools.chain(
                        inner_state.in_edges(inner_node), inner_state.out_edges(inner_node)
                    )
                    for inner_edge in edges_to_inspect:
                        other_node = inner_edge.dst if inner_edge.src is inner_node else inner_edge.src
                        assert other_node is not inner_node
                        if isinstance(other_node, nodes.AccessNode) and isinstance(
                            other_node.desc(inner_sdfg), data.View
                        ):
                            return False

                elif isinstance(inner_node, nodes.NestedSDFG):
                    edges_to_inspect = itertools.chain(
                        inner_state.in_edges(inner_node), inner_state.out_edges(inner_node)
                    )
                    for inner_edge in edges_to_inspect:
                        if inner_edge.data.data == inner_data:
                            return False

        # Reduced intermediate passed whole: accept matching static shapes or mapped symbolic shapes.
        if len(inner_desc.shape) != len(reduced_intermediate_shape):
            pass
        elif len(nsdfg.symbol_mapping) == 0:
            if not all(str(s).isdigit() for s in inner_desc.shape):
                return False
            if reduced_intermediate_shape == inner_desc.shape:
                return True
        else:
            # Every inner shape symbol must come from the mapping to avoid aliasing; compare in outer symbols.
            free_symb_inner_shape = set()
            for s in inner_desc.shape:
                if isinstance(s, symbolic.sympy.Basic):
                    free_symb_inner_shape |= set(map(str, s.free_symbols))

            if not free_symb_inner_shape.issubset(map(str, nsdfg.symbol_mapping.keys())):
                return False

            inner_replaced_shape = list(inner_desc.shape)

            def replfunc(mapping):
                for i, s in enumerate(inner_replaced_shape):
                    if not str(s).isdigit():
                        inner_replaced_shape[i] = s.subs(mapping)

            symbolic.safe_replace(nsdfg.symbol_mapping, replfunc)

            if list(reduced_intermediate_shape) == inner_replaced_shape:
                return True

        return False

    @staticmethod
    def guarded_alike(
        state: SDFGState, producer_edge: graph.MultiConnectorEdge[dace.Memlet], second_map_entry: nodes.MapEntry
    ) -> bool:
        """Whether a conditional producer write and its second-Map consumers share a provably equal guard.

        Both sides must be single-branch guarded nested SDFGs with one state, no interstate
        assignments, and symbol-only condition independent of Map parameters.
        """
        from dace.transformation.interstate import move_loop_invariant_if_up
        from dace.transformation.interstate.move_if_into_map import single_meaningful_state
        from dace.transformation.passes.canonicalize.guards import (
            resolve_through_mapping,
            single_meaningful_conditional,
        )

        def guard(nsdfg: nodes.Node, params: list[str]) -> tuple[str, SDFGState] | None:
            if not isinstance(nsdfg, nodes.NestedSDFG) or any(e.data.assignments for e in nsdfg.sdfg.edges()):
                return None
            block = single_meaningful_conditional(nsdfg.sdfg)
            if block is None or len(block.branches) != 1 or block.branches[0][0] is None:
                return None
            body = single_meaningful_state(block.branches[0][1])
            condition, free = resolve_through_mapping(block.branches[0][0], nsdfg.symbol_mapping)
            if body is None or free & (set(nsdfg.in_connectors) | set(params)):
                return None
            return condition, body

        # Fused in place, the write reaches the Map exit through an access node inside the Map
        writer = producer_edge
        while isinstance(writer.src, nodes.AccessNode) and state.in_degree(writer.src) == 1:
            writer = state.in_edges(writer.src)[0]
        if not isinstance(writer.src, nodes.NestedSDFG):
            return False
        producer = guard(writer.src, state.entry_node(writer.src).map.params)
        if producer is None:
            return False
        written = [e for n in producer[1].data_nodes() if n.data == writer.src_conn for e in producer[1].in_edges(n)]
        if not written or any(e.data.dynamic for e in written):
            return False
        intermediate = state.memlet_path(producer_edge)[-1].dst
        for edge in state.out_edges(intermediate):
            if edge.dst is not second_map_entry or edge.dst_conn is None:
                continue
            for inner in state.out_edges_by_connector(second_map_entry, "OUT_" + edge.dst_conn[3:]):
                consumer = guard(inner.dst, second_map_entry.map.params)
                if consumer is None or not move_loop_invariant_if_up.guards_equal(producer[0], consumer[0]):
                    return False
        return True

    @staticmethod
    def _nsdfg_producer_carries_intermediate(
        nsdfg: nodes.NestedSDFG,
        producer_leaf_edge: graph.MultiConnectorEdge[dace.Memlet],
        intermediate_node: nodes.AccessNode,
        first_map_exit: nodes.MapExit,
        sdfg: SDFG,
    ) -> bool:
        """Whether a NestedSDFG producer carries the whole intermediate across iterations in place, so
        fusion would expose an intermediate recurrence to the consumer."""
        if producer_leaf_edge.src_conn not in nsdfg.in_connectors:
            return False
        if (first_map_exit.map.range.num_elements() == 1) == True:
            return False
        claimed = producer_leaf_edge.data.dst_subset
        if claimed is None:
            return True
        full_range = subsets.Range.from_array(intermediate_node.desc(sdfg))
        # Undecided counts as carrying: only a claim provably narrower than the array is let through.
        if claimed.dims() != full_range.dims():
            return True
        # A moving fixed window is not the whole array across iterations (singleton handled above).
        params = set(first_map_exit.map.params)
        for cb, ce, _ in claimed:
            begin = symbolic.pystr_to_symbolic(cb)
            moves = any(
                str(p) in params and (slope := begin.diff(p)).is_number and slope != 0 for p in begin.free_symbols
            )
            if moves and params.isdisjoint(map(str, symbolic.pystr_to_symbolic(ce - cb).free_symbols)):
                return False
        facts = sdfg.facts()
        for claimed_range, full_dim in zip(claimed, full_range):
            (cb, ce), (fb, fe) = claimed_range[:2], full_dim[:2]
            # Narrower than the array: starts inside it, ends inside it, or spans fewer elements
            if (
                symbolic.provably_le(fb + 1, cb, facts)
                or symbolic.provably_le(ce + 1, fe, facts)
                or symbolic.provably_le(ce - cb + 1, fe - fb, facts)
            ):
                return False
        return True

    def _nsdfg_producer_fully_defines_intermediate(
        self,
        nsdfg: nodes.NestedSDFG,
        producer_leaf_edge: graph.MultiConnectorEdge[dace.Memlet],
        intermediate_node: nodes.AccessNode,
        first_map_exit: nodes.MapExit,
        sdfg: SDFG,
    ) -> bool:
        """Whether a NestedSDFG producer's body fully defines the element range its connector claims.

        Connector claims may be conservatively widened, so shared-mode privatized buffers must
        not copy back undefined elements. At least one unconditional inner write, after symbol
        translation, must provably cover the claim; undecidable subsets and extra symbols refuse.
        """
        intermediate_desc = intermediate_node.desc(sdfg)
        claimed = producer_leaf_edge.data.dst_subset
        if claimed is None:
            return False
        inner_sdfg = nsdfg.sdfg
        inner_data = producer_leaf_edge.src_conn
        if inner_sdfg is None or inner_data not in inner_sdfg.arrays:
            return False
        # Another shape has other coordinates, unless it holds a one-element claim whole.
        holds_claim = not inner_sdfg.arrays[inner_data].is_equivalent(intermediate_desc)
        if holds_claim and claimed.num_elements() != 1:
            return False

        # Symbols a translated inner write may legitimately reference.
        allowed_symbols = (
            set(map(str, sdfg.symbols)) | set(map(str, first_map_exit.map.params)) | set(map(str, claimed.free_symbols))
        )

        for inner_state in self._unconditionally_executed_states(inner_sdfg):
            for inner_node in inner_state.nodes():
                if not (isinstance(inner_node, nodes.AccessNode) and inner_node.data == inner_data):
                    continue
                for inner_edge in inner_state.in_edges(inner_node):
                    if inner_edge.data.is_empty():
                        continue
                    # A View's binding edge names the window it aliases, not what is written through it.
                    if isinstance(inner_edge.src, nodes.AccessNode) and isinstance(
                        inner_edge.src.desc(inner_sdfg), data.View
                    ):
                        continue
                    if inner_edge.data.data == inner_data:
                        write_subset = inner_edge.data.dst_subset
                    else:
                        write_subset = inner_edge.data.other_subset
                    if write_subset is None:
                        # Missing subsets prove no coverage (copy shape may come from subset/offset zero).
                        continue
                    if holds_claim:
                        return True
                    write_subset = copy.deepcopy(write_subset)
                    symbolic.safe_replace(mapping=nsdfg.symbol_mapping, replace_callback=write_subset.replace)
                    if not set(map(str, write_subset.free_symbols)).issubset(allowed_symbols):
                        return False
                    if self._subset_definitely_covers(write_subset, claimed, sdfg.facts()):
                        return True
        return False

    @staticmethod
    def _subset_definitely_covers(outer: subsets.Subset, inner: subsets.Subset, facts: symbolic.Facts) -> bool:
        """Whether two equal-rank Range subsets definitely cover, avoiding truthy ``ValueError`` returns."""
        if not (isinstance(outer, subsets.Range) and isinstance(inner, subsets.Range)):
            return False
        if outer.dims() != inner.dims():
            return False
        return outer.covers(inner, facts)

    @staticmethod
    def _unconditionally_executed_states(inner_sdfg: SDFG) -> list[SDFGState]:
        """States every execution of ``inner_sdfg`` reaches; ``ReturnBlock`` anywhere disqualifies the SDFG."""
        if any(isinstance(block, ReturnBlock) for block in inner_sdfg.all_control_flow_blocks()):
            return []
        return MapFusionVertical.always_reached_states(inner_sdfg)

    @staticmethod
    def always_reached_states(region: ControlFlowRegion) -> list[SDFGState]:
        """The states of ``region`` that every pass through it reaches, entering the loops that run at least once."""
        root_blocks = region.nodes()
        if len(root_blocks) == 1:
            reached = root_blocks
        else:
            sinks = [block for block in root_blocks if region.out_degree(block) == 0]
            if len(sinks) == 0:
                return []
            all_dominators = cfg_analysis.all_dominators(region)
            reached = [
                block for block in root_blocks if all(block is sink or block in all_dominators[sink] for sink in sinks)
            ]
        states: list[SDFGState] = []
        for block in reached:
            if isinstance(block, SDFGState):
                states.append(block)
            elif isinstance(block, LoopRegion) and MapFusionVertical.runs_at_least_once(block):
                states += MapFusionVertical.always_reached_states(block)
        return states

    @staticmethod
    def runs_at_least_once(loop: LoopRegion) -> bool:
        """Whether ``loop`` provably runs at least once: constant positive-stride bounds and no break/continue."""
        from dace.transformation.passes.analysis import loop_analysis  # Avoid import cycle

        if any(isinstance(block, (BreakBlock, ContinueBlock)) for block in loop.all_control_flow_blocks()):
            return False
        bounds = [
            symbolic.simplify(bound)
            for bound in (
                loop_analysis.get_init_assignment(loop),
                loop_analysis.get_loop_end(loop),
                loop_analysis.get_loop_stride(loop),
            )
            if bound is not None
        ]
        if len(bounds) != 3 or not all(bound.is_Integer for bound in bounds):
            return False
        begin, end, stride = (int(bound) for bound in bounds)
        return stride > 0 and begin <= end

    def _updated_inner_strides_of_nested_sdfg(
        self,
        nsdfg: nodes.NestedSDFG,
        reduced_intermediate_desc: data.Data,
        inner_data: str,
        outer_edge: graph.MultiConnectorEdge[dace.Memlet],
        old_intermediate_desc: data.Data | None = None,
        offset: subsets.Subset | None = None,
        squeezed_dims: list[int] | None = None,
    ) -> None:
        inner_sdfg: dace.SDFG = nsdfg.sdfg
        inner_desc = inner_sdfg.arrays[inner_data]
        outer_sdfg: dace.SDFG = nsdfg.sdfg.parent_sdfg

        if old_intermediate_desc is not None and inner_desc.is_equivalent(old_intermediate_desc):
            dealias.reduce_connector(
                inner_sdfg,
                inner_data,
                reduced_intermediate_desc,
                offset=offset,
                squeeze=squeezed_dims or None,
            )
            return

        # Non-recursive: only remap this nested SDFG's descriptor.
        if isinstance(inner_desc, data.Scalar):
            return
        elif isinstance(inner_desc, data.Array) and inner_desc.shape == (1,):
            return

        # Express inner shape/strides through fresh unique symbols mapped to outer values.
        def compute_new_shape_or_stride(inner_values, outer_values, pattern):
            new_inner_values: list[int] = []
            for i, (inner_value, outer_value) in enumerate(zip(inner_values, outer_values)):
                if str(outer_value).isdigit():
                    new_inner_values.append(outer_value)
                else:
                    new_inner_value_sym = f"map_fusion_nsdfg_{pattern}_mapping_{inner_data}_{outer_edge.data.data}_{i}"
                    assert new_inner_value_sym not in nsdfg.symbol_mapping
                    assert new_inner_value_sym not in outer_sdfg.symbols
                    nsdfg.symbol_mapping[new_inner_value_sym] = outer_value
                    new_inner_values.append(symbolic.pystr_to_symbolic(new_inner_value_sym))

                    # New symbols are added to the nested SDFG and mapped to the outer values.
                    if str(outer_value) in outer_sdfg.symbols:
                        new_inner_value_type = outer_sdfg.symbols[str(outer_value)]
                    else:
                        new_inner_value_type = (
                            infer_expr_type(outer_value, outer_sdfg.symbols) or symbolic.DEFAULT_SYMBOL_TYPE
                        )
                    inner_sdfg.add_symbol(new_inner_value_sym, new_inner_value_type)
            return new_inner_values

        assert len(reduced_intermediate_desc.shape) == len(inner_desc.shape)
        new_inner_strides = compute_new_shape_or_stride(
            inner_values=inner_desc.strides,
            outer_values=reduced_intermediate_desc.strides,
            pattern="strides",
        )
        new_inner_shape = compute_new_shape_or_stride(
            inner_values=inner_desc.shape,
            outer_values=reduced_intermediate_desc.shape,
            pattern="shape",
        )

        # Update dependent sizes/strides; inner data is external, not allocated.
        inner_desc.set_shape(
            new_shape=tuple(new_inner_shape),
            strides=tuple(new_inner_strides),
        )


def writes_conditionally(state: SDFGState, edge: graph.MultiConnectorEdge) -> bool:
    """Whether a write may be skipped at run time; a copy from an AccessNode is conditional
    only if a write into that node is."""
    src = edge.src
    if not edge.data.dynamic:
        return False
    if not isinstance(src, nodes.AccessNode):
        return True
    writes = data_in_edges(state, src)
    return not writes or any(e.data.dynamic for e in writes)
