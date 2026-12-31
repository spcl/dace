# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import warnings
from typing import Any

from ordered_set import OrderedSet

import dace
from dace import properties, transformation
from dace.sdfg import SDFG, nodes, propagation
from dace.transformation.dataflow import map_fusion_helper as mfhelper


@properties.make_properties
class MapFusionHorizontal(transformation.SingleStateTransformation):
    """Implements the horizontal Map fusion transformation.

    This transformation allows to merge any two Maps as long as the following conditions hold:
    - The Maps are parallel, i.e. they are in concurrent subgraph or neither of the Maps is
        reachable from the other nodes.
    - Their Map ranges are compatible, essentially they iterate over the same space.
    - They are in the same scope.

    This is different from VerticalMapFusion that is restricted to the case that the two Maps
    have a linear/serial dependency between each other. Furthermore, this transformation will
    never reduce the memory footprint as no intermediate is ever removed.

    An example would be the following:
    ```python
    for i in range(N):
        T[i] = foo(A[i])
    for j in range(N):
        S[j] = bar(B[j], A[j + 1])
    ```
    which would be translated into:
    ```python
    for i in range(N):
        T[i] = foo(A[i])
        S[j] = bar(B[j], A[j + 1])
    ```

    :param only_inner_maps: Only match Maps that are internal, i.e. inside another Map.
    :param only_toplevel_maps: Only consider Maps that are at the top.
    :param only_if_common_ancestor: Only apply if the both Map have a direct common ancestor.
        Note that this does not mean that both Maps read from the same data, let's say `A`, as
        in the example above, they have to read from the same AccessNode.
    :param consolidate_edges_only_if_not_extending: If `True`, the default is `False`,
        the transformation will only consolidate edges if this does not lead to an
        extension of the subset.
    :param never_consolidate_edges: If `False`, the default, the function will never
        try to consolidate the edges. Thus Maps might have multiple connectors that
        goes to the same AccessNode.

    :note: This transformation modifies more nodes than it matches.
    :note: This function guarantees that `first_parallel_map_entry` and the corresponding
        MapExit node will remain inside the SDFG, i.e. the scope nodes constituting the
        second Map, will get removed. However, it does not guarantees that the Map label
        is remains stable. Instead it guarantees that the Map label is deterministically
        selected.
    :note: Since the Maps that should be fused can be everywhere all possible combinations,
        i.e. all pair of Maps, must be checked. It is thus advised to first run `VerticalMapFusion`
        or other transformations that reduces the numbers of Maps.
    """

    first_parallel_map_entry = transformation.transformation.PatternNode(nodes.MapEntry)
    second_parallel_map_entry = transformation.transformation.PatternNode(nodes.MapEntry)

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
        desc="Only perform fusing if the Maps are inner Maps, i.e. does not have top level scope.",
    )
    only_if_common_ancestor = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If `True` restrict parallel Map fusion to maps that have a direct common ancestor.",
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
        only_if_common_ancestor: bool | None = None,
        consolidate_edges_only_if_not_extending: bool | None = None,
        never_consolidate_edges: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if only_toplevel_maps is not None:
            self.only_toplevel_maps = only_toplevel_maps
        if only_inner_maps is not None:
            self.only_inner_maps = only_inner_maps
        if only_if_common_ancestor is not None:
            self.only_if_common_ancestor = only_if_common_ancestor
        if never_consolidate_edges is not None:
            self.never_consolidate_edges = never_consolidate_edges
        if consolidate_edges_only_if_not_extending is not None:
            self.consolidate_edges_only_if_not_extending = consolidate_edges_only_if_not_extending

        # A configuration error belongs to the constructor; reporting it from `can_be_applied()`
        #  would turn it into a matcher crash.
        if self.only_inner_maps and self.only_toplevel_maps:
            raise ValueError(
                "Only one of `only_inner_maps` and `only_toplevel_maps` is allowed per MapFusionHorizontal instance."
            )

    @classmethod
    def expressions(cls) -> Any:
        map_fusion_parallel_match = dace.sdfg.graph.OrderedMultiDiConnectorGraph()
        map_fusion_parallel_match.add_nodes_from([cls.first_parallel_map_entry, cls.second_parallel_map_entry])
        return [map_fusion_parallel_match]

    def can_be_applied(
        self,
        graph: dace.SDFGState | SDFG,
        expr_index: int,
        sdfg: dace.SDFG,
        permissive: bool = False,
    ) -> bool:
        """Tests if the two matched Maps can be merged, see `can_be_applied_impl()`.

        Matching must never crash, not even on a malformed or half-rewritten state, so this
        wrapper is the outermost safety net for what the structural guards inside can still not
        rule out cheaply -- `SDFGState.scope_dict()`, which is the very first thing this
        transformation does, raises for a cycle anywhere in the state, even one completely
        disjoint from the matched Maps. What it catches is reported so a swallowed defect stays
        visible, and `apply()` is deliberately NOT wrapped.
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
                f"MapFusionHorizontal.can_be_applied() refused a malformed match:"
                f" {type(exception).__name__}: {exception}"
            )
            return False

    def can_be_applied_impl(
        self,
        graph: dace.SDFGState | SDFG,
        expr_index: int,
        sdfg: dace.SDFG,
        permissive: bool = False,
    ) -> bool:
        # NOTE: The after this point it is not legal to access the matched nodes
        first_map_entry: nodes.MapEntry = self.first_parallel_map_entry
        second_map_entry: nodes.MapEntry = self.second_parallel_map_entry
        if not isinstance(first_map_entry, nodes.MapEntry) or not isinstance(second_map_entry, nodes.MapEntry):
            return False

        # Since we matched any two Maps in the state, we have to ensure that they
        #  are in the same scope (e.g. same state, or same parent Map), otherwise it could be that one is inside one Map
        #  while the other is inside another one.
        # The cached dict is only read here: `scope_dict()` copies it per call.
        scope = graph._scope_dict_toparent_cached
        if scope is None:
            scope = graph.scope_dict()
        # A match another transformation of the same round invalidated names removed nodes.
        if first_map_entry not in scope or second_map_entry not in scope:
            return False
        if scope[first_map_entry] != scope[second_map_entry]:
            return False

        # Test if they have they share a node as direct ancestor.
        if self.only_if_common_ancestor:
            first_ancestors: set[nodes.Node] = {e1.src for e1 in graph.in_edges(first_map_entry)}
            if not any(e2.src in first_ancestors for e2 in graph.in_edges(second_map_entry)):
                return False

        # Check the structural properties of the Maps. The function will return
        #  the `dict` that describes how the parameters must be renamed (for caching)
        #  or `None` if the maps can not be structurally fused. This comes first because it
        #  refuses nearly every one of the all-pairs candidates, and every check below it walks
        #  the state; `scope` is this probe's own, so it need not be read again.
        param_repl = mfhelper.can_topologically_be_fused(
            first_map_entry=first_map_entry,
            second_map_entry=second_map_entry,
            graph=graph,
            sdfg=sdfg,
            only_inner_maps=self.only_inner_maps,
            only_toplevel_maps=self.only_toplevel_maps,
            scope=scope,
        )
        if param_repl is None:
            return False

        first_map_exit = mfhelper.safe_exit_node(graph, first_map_entry)
        second_map_exit = mfhelper.safe_exit_node(graph, second_map_entry)
        if first_map_exit is None or second_map_exit is None:
            return False

        # `relocate_nodes()` moves whole `IN_x`/`OUT_x` groups between the scope nodes, so a
        #  connector without an edge (or a data edge without a connector) breaks it half way
        #  through; and `apply()` is the one that calls `Memlet.try_initialize()`, which raises
        #  for a Memlet naming an array whose descriptor is gone.
        probe = mfhelper.FusionProbe() if self.probe is None else self.probe
        for map_entry, map_exit in [(first_map_entry, first_map_exit), (second_map_entry, second_map_exit)]:
            if not mfhelper.scope_connectors_are_sound(graph, map_entry):
                return False
            if not mfhelper.scope_connectors_are_sound(graph, map_exit):
                return False
            if not probe.scope_data_is_known(graph, sdfg, map_entry, map_exit):
                return False

        # The fused Map runs after the predecessors of both: neither Map's reads may move past a write.
        if mfhelper.read_overtaken_by_write(
            graph, first_map_entry, first_map_exit, second_map_entry, probe
        ) or mfhelper.read_overtaken_by_write(graph, second_map_entry, second_map_exit, first_map_entry, probe):
            return False

        # Maps that are only ordered by happens-before edges, the shape `StateFusionExtended`
        #  produces for a WAR/WAW hazard, are not parallel but can still be fused if no
        #  iteration can collide with a different one. See `analyze_happens_before_fusion()`.
        # The two reachability walks are paid only here, where the answer is actually read.
        if not probe.is_parallel(graph, first_map_entry, second_map_entry):
            return (
                mfhelper.analyze_happens_before_fusion(
                    state=graph,
                    sdfg=sdfg,
                    first_map_entry=first_map_entry,
                    second_map_entry=second_map_entry,
                    param_repl=param_repl,
                    probe=probe,
                )
                is not None
            )

        # Unordered, the Maps must not touch what the other writes: the fused body orders them arbitrarily.
        return not mfhelper.conflicting_accesses(
            graph, (first_map_entry, first_map_exit), (second_map_entry, second_map_exit)
        )

    def apply(
        self,
        graph: dace.SDFGState | dace.SDFG,
        sdfg: dace.SDFG,
    ) -> None:
        # NOTE: The after this point it is not legal to access the matched nodes
        first_map_entry: nodes.MapEntry = self.first_parallel_map_entry
        second_map_entry: nodes.MapEntry = self.second_parallel_map_entry
        assert isinstance(first_map_entry, nodes.MapEntry)
        assert isinstance(second_map_entry, nodes.MapEntry)

        first_map_exit: nodes.MapExit = graph.exit_node(first_map_entry)
        second_map_exit: nodes.MapExit = graph.exit_node(second_map_entry)

        # To ensures that the `{src,dst}_subset` are properly set, run initialization.
        #  See [issue 1708](https://github.com/spcl/dace/issues/1703)
        #  Because we do not need to look at them, we were able to skip them in the
        #  `can_be_applied()` function, but now we have to do it.
        for map_entry, map_exit in [(first_map_entry, first_map_exit), (second_map_entry, second_map_exit)]:
            inner_subgraph = graph.scope_subgraph(map_entry)
            for edge in inner_subgraph.edges():
                edge.data.try_initialize(sdfg, graph, edge)
            for iedge in graph.in_edges(map_entry):
                iedge.data.try_initialize(sdfg, graph, iedge)
            for oedge in graph.out_edges(map_exit):
                oedge.data.try_initialize(sdfg, graph, oedge)

        # If the two Maps are not parallel but merely ordered by happens-before edges, then
        #  those edges have to go (they would become a self loop on the fused Map) and the
        #  ordering they encoded has to be re-established inside the fused scope, where it
        #  now only has to hold per iteration. `can_be_applied()` proved that this is enough.
        inner_ordering_pairs: list[tuple[nodes.Node, nodes.Node]] = []
        if not mfhelper.is_parallel(graph=graph, node1=first_map_entry, node2=second_map_entry):
            plan = mfhelper.analyze_happens_before_fusion(
                state=graph,
                sdfg=sdfg,
                first_map_entry=first_map_entry,
                second_map_entry=second_map_entry,
                param_repl=mfhelper.find_parameter_remapping(first_map_entry.map, second_map_entry.map),
            )
            assert plan is not None, "The Maps are neither parallel nor safely ordered."
            ordering_edges, inner_ordering_pairs = plan
            for ordering_edge in ordering_edges:
                graph.remove_edge(ordering_edge)
            # A node between the Maps that carried their order and no data is of no use to the fused one
            for relay in OrderedSet(e.dst for e in ordering_edges) - {second_map_entry}:
                if graph.in_degree(relay) == 0 and all(e.data.is_empty() for e in graph.out_edges(relay)):
                    graph.remove_node(relay)

        # We have to get the scope_dict before we start mutating the graph.
        scope_dict: dict = graph.scope_dict().copy()

        # Before we do anything we perform the renaming, i.e. we will rename the
        #  parameters of the second Map such that they match the one of the first Map.
        mfhelper.rename_map_parameters(
            first_map=first_map_entry.map,
            second_map=second_map_entry.map,
            second_map_entry=second_map_entry,
            state=graph,
        )

        # Select the label of the fused Maps in a deterministic way.
        first_map_label = first_map_entry.map.label
        second_map_label = second_map_entry.map.label
        if second_map_label < first_map_label:
            first_map_entry.map.label = second_map_label

        # Now we relocate all connectors from the second to the first Map and remove
        #  the respective node of the second Map.
        mfhelper.keep_class_line(second_map_entry, first_map_entry)
        reused = []
        for to_node, from_node in [
            (first_map_entry, second_map_entry),
            (first_map_exit, second_map_exit),
        ]:
            reused += mfhelper.relocate_nodes(
                from_node=from_node,
                to_node=to_node,
                state=graph,
                sdfg=sdfg,
                scope_dict=scope_dict,
                never_consolidate_edges=self.never_consolidate_edges,
                consolidate_edges_only_if_not_extending=self.consolidate_edges_only_if_not_extending,
            )
            # The relocate function does not remove the node, so we must do it.
            graph.remove_node(from_node)

        # Now that both bodies live in the same scope the per-iteration ordering can be
        #  expressed. Adding the edges earlier would have made them cross a scope boundary.
        for first_node, second_node in inner_ordering_pairs:
            graph.add_order(first_node, second_node)

        # If we have "consolidated" edges, i.e. reused existing edges, then the set
        #  of that might have expanded, thus we have to propagate them. However,
        #  in case we never consolidated, i.e. all edges were preserved, then we
        #  can skip that step.
        if self.changed_connectors_only:
            mfhelper.propagate_connectors(graph, first_map_entry, reused)
        elif not self.never_consolidate_edges:
            propagation.propagate_memlets_map_scope(sdfg, graph, first_map_entry)
